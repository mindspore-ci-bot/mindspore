/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "pynative/lazy_scheduler_replay.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "frontend/jit/ps/parse/data_converter.h"
#include "include/utils/tensor_utils.h"
#include "include/utils/tensor_py.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/pynative/utils/pynative_execute.h"
#include "include/pynative/utils/pynative_utils.h"
#include "pynative/utils/runtime/lazy_scheduler_cost_registry.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "tools/profiler/profiler.h"
#include "utils/ms_context.h"
#include "ir/tensor.h"

namespace mindspore::pynative {
namespace {
using SteadyClock = std::chrono::steady_clock;
thread_local std::vector<std::function<void()>> *g_replay_release_batch = nullptr;

void EnqueueReplayRelease(std::function<void()> release_func) {
  if (g_replay_release_batch != nullptr) {
    g_replay_release_batch->push_back(std::move(release_func));
    return;
  }
  auto release_task = std::make_shared<runtime::DeviceLaunchTask>(std::move(release_func));
  release_task->set_task_id(runtime::AsyncTask::MakeId());
  runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(release_task->task_id());
  runtime::Pipeline::Get().launch_stage()->Push(release_task);
}

size_t SaturatingAddBytes(size_t left, size_t right) {
  return right > std::numeric_limits<size_t>::max() - left ? std::numeric_limits<size_t>::max() : left + right;
}

uint64_t ElapsedNanoseconds(const SteadyClock::time_point &start) {
  return static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - start).count());
}

bool ReplayPhaseTimingEnabled() {
  static const bool enabled = []() {
    const auto *value = std::getenv("MS_DEV_LAZY_REPLAY_PROFILE");
    return value != nullptr && std::string(value) == "1";
  }();
  return enabled;
}

bool WholeAclGraphReplayEnabled() {
  // Read the diagnostic switch at replay boundaries so A/B measurements can
  // reuse the SAME recorded graph, allocations and kernel selection.
  const auto *value = std::getenv("MS_DEV_LAZY_ACLGRAPH_FAST_REPLAY");
  return value == nullptr || value[0] != '0' || value[1] != '\0';
}

bool AclGraphMemoryReuseEnabled() {
  // Automatic only for large static regions; 0 disables, 1 forces the
  // eligibility-checked path for diagnostics. Never key this on model names.
  const auto *value = std::getenv("MS_DEV_LAZY_ACLGRAPH_MEMORY_REUSE");
  return value == nullptr || value[0] != '0' || value[1] != '\0';
}

bool AclGraphMemoryReuseForced() {
  const auto *value = std::getenv("MS_DEV_LAZY_ACLGRAPH_MEMORY_REUSE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

constexpr size_t kAclGraphAutomaticReuseMinBytes = 128 * 1024 * 1024;

std::optional<size_t> AclGraphArenaAllocationStream(const device::DeviceContext *context) {
  // Native graph capture also allocates from a separate stream-keyed pool
  // while executing on stream0. Reuse one allocation domain per live device
  // context, not a fresh domain per shape/plan. Runtime teardown owns streams.
  static std::mutex mutex;
  static std::unordered_map<const device::DeviceContext *, std::pair<std::weak_ptr<device::DeviceContext>, size_t>>
    streams;
  std::lock_guard<std::mutex> lock(mutex);
  const auto found = streams.find(context);
  if (found != streams.end() && found->second.first.lock().get() == context &&
      context->device_res_manager_->GetStream(found->second.second) != nullptr) {
    return found->second.second;
  }
  const auto owner = device::DeviceContextManager::GetInstance().GetDeviceContext("Ascend");
  if (owner.get() != context) return std::nullopt;
  size_t stream = 0;
  if (!context->device_res_manager_->CreateStream(&stream)) return std::nullopt;
  streams[context] = std::make_pair(std::weak_ptr<device::DeviceContext>(owner), stream);
  return stream;
}

class ReplayPhaseTimer {
 public:
  explicit ReplayPhaseTimer(uint64_t *counter) : counter_(counter) {
    if (counter_ != nullptr) {
      start_ = SteadyClock::now();
    }
  }
  ~ReplayPhaseTimer() {
    if (counter_ != nullptr) {
      *counter_ += ElapsedNanoseconds(start_);
    }
  }

 private:
  uint64_t *counter_;
  SteadyClock::time_point start_{};
};

size_t ReplayDtypeBytes(std::string dtype) {
  std::transform(dtype.begin(), dtype.end(), dtype.begin(),
                 [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
  if (dtype.find("64") != std::string::npos) {
    return 8;
  }
  if (dtype.find("16") != std::string::npos) {
    return 2;
  }
  if (dtype.find("8") != std::string::npos || dtype.find("bool") != std::string::npos) {
    return 1;
  }
  return 4;
}

size_t ReplayTensorBytes(const ReplayTensorMetadata &metadata) {
  size_t elements = 1;
  for (const auto dim : metadata.shape) {
    if (dim < 0 || dim == 0) {
      return 0;
    }
    const auto extent = static_cast<size_t>(dim);
    if (elements > std::numeric_limits<size_t>::max() / extent) {
      return std::numeric_limits<size_t>::max();
    }
    elements *= extent;
  }
  const auto item_size = ReplayDtypeBytes(metadata.dtype);
  return elements > std::numeric_limits<size_t>::max() / item_size ? std::numeric_limits<size_t>::max()
                                                                   : elements * item_size;
}

bool LazySchedulerReplayVerboseEnabled() {
  auto runtime_conf = runtime::RuntimeConf::GetInstance();
  return runtime_conf != nullptr && runtime_conf->pynative_lazy_scheduler_verbose();
}

std::string GetReplayOpName(const PyboostOpRunInfoPtr &op_run_info) {
  return (op_run_info != nullptr && op_run_info->op_prim != nullptr) ? op_run_info->op_prim->name() : "Unknown";
}

std::string GetReplayOpName(const session::BackendOpRunInfoPtr &op_run_info) {
  if (op_run_info == nullptr) {
    return "Unknown";
  }
  if (op_run_info->op_prim != nullptr) {
    return op_run_info->op_prim->name();
  }
  return op_run_info->base_op_run_info.op_name.empty() ? "Unknown" : op_run_info->base_op_run_info.op_name;
}

std::string NormalizeReplayInputDtype(const TypePtr &dtype) { return dtype == nullptr ? "Unknown" : dtype->ToString(); }

std::string LegacyAclGraphProfileName(const std::string &op_name) {
  if (op_name == "BatchNorm") {
    return "BNInfer";
  }
  if (op_name == "BNInfer" || op_name == "Gather" || op_name == "LayerNorm" || op_name == "MatMul" ||
      op_name == "BiasAdd") {
    return op_name;
  }
  return "";
}

bool LookupReplayOpCost(const std::string &op_name, const std::vector<ReplayTensorMetadata> &inputs,
                        runtime::LazySchedulerCostRegistry::OpCost *cost) {
  MS_EXCEPTION_IF_NULL(cost);
  std::vector<ShapeVector> input_shapes;
  std::vector<std::string> input_dtypes;
  input_shapes.reserve(inputs.size());
  input_dtypes.reserve(inputs.size());
  for (const auto &input : inputs) {
    input_shapes.push_back(input.shape);
    input_dtypes.push_back(input.dtype);
  }
  return runtime::LazySchedulerCostRegistry::GetInstance().Lookup(op_name, input_shapes, input_dtypes, cost);
}

bool LookupLegacyAclGraphCost(const std::string &op_name, const std::vector<ReplayTensorMetadata> &inputs,
                              runtime::LazySchedulerCostRegistry::OpCost *cost) {
  const auto profile_name = LegacyAclGraphProfileName(op_name);
  return !profile_name.empty() && LookupReplayOpCost(profile_name, inputs, cost);
}

bool IsReplayCapturable(const PyboostOpRunInfoPtr &op_run_info) {
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr || op_run_info->op_prim == nullptr || op_run_info->requires_grad) {
    return false;
  }
  return lazy_metadata->lazy_output_stub_count != 0;
}

void FlattenStubNodesFromValue(const ValuePtr &value, std::vector<stub::StubNodePtr> *stub_nodes) {
  MS_EXCEPTION_IF_NULL(stub_nodes);
  if (value == nullptr) {
    return;
  }
  if (value->isa<stub::StubNode>()) {
    stub::FlattenStubNode(value->cast<stub::StubNodePtr>(), stub_nodes);
    return;
  }
  if (value->isa<ValueSequence>()) {
    const auto &seq = value->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(seq);
    for (const auto &item : seq->value()) {
      FlattenStubNodesFromValue(item, stub_nodes);
    }
    return;
  }
  if (value->isa<ValueDictionary>()) {
    const auto &dict_value = value->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dict_value);
    for (const auto &item : dict_value->value()) {
      FlattenStubNodesFromValue(item.second, stub_nodes);
    }
  }
}

void FlattenStubNodesFromPyObject(const py::handle &output, std::vector<stub::StubNodePtr> *stub_nodes) {
  MS_EXCEPTION_IF_NULL(stub_nodes);
  if (tensor::IsTensorPy(output)) {
    FlattenStubNodesFromValue(tensor::ConvertToValue(output), stub_nodes);
    return;
  }
  if (py::isinstance<py::tuple>(output) || py::isinstance<py::list>(output)) {
    for (const auto &item : output) {
      FlattenStubNodesFromPyObject(item, stub_nodes);
    }
    return;
  }
  if (py::isinstance<py::dict>(output)) {
    for (const auto &item : py::reinterpret_borrow<py::dict>(output)) {
      FlattenStubNodesFromPyObject(item.second, stub_nodes);
    }
    return;
  }
  const auto value = parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(output), true);
  FlattenStubNodesFromValue(value, stub_nodes);
}

void FlattenTensorObjectsFromPyObject(const py::handle &output, std::vector<py::object> *tensor_objects,
                                      std::vector<uint64_t> *resource_ids) {
  MS_EXCEPTION_IF_NULL(tensor_objects);
  MS_EXCEPTION_IF_NULL(resource_ids);
  if (tensor::IsTensorPy(output)) {
    const auto value = PyNativeAlgo::Common::StubNodeToValue(tensor::ConvertToValue(output));
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(value, &tensors);
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      MS_LOG(EXCEPTION) << "LazyScheduler captured Tensor output does not resolve to exactly one tensor";
    }
    tensor_objects->push_back(py::reinterpret_borrow<py::object>(output));
    resource_ids->push_back(static_cast<uint64_t>(tensors.front()->id()));
    return;
  }
  if (py::isinstance<py::tuple>(output) || py::isinstance<py::list>(output)) {
    for (const auto &item : output) {
      FlattenTensorObjectsFromPyObject(item, tensor_objects, resource_ids);
    }
    return;
  }
  if (py::isinstance<py::dict>(output)) {
    for (const auto &item : py::reinterpret_borrow<py::dict>(output)) {
      FlattenTensorObjectsFromPyObject(item.second, tensor_objects, resource_ids);
    }
  }
}

bool SharesTensorStorage(const tensor::TensorPtr &lhs, const tensor::TensorPtr &rhs) {
  if (lhs == nullptr || rhs == nullptr) {
    return false;
  }
  if (lhs->id() == rhs->id()) {
    return true;
  }
  const auto &lhs_address = lhs->device_address();
  const auto &rhs_address = rhs->device_address();
  if (lhs_address == nullptr || rhs_address == nullptr) {
    return false;
  }
  if (lhs_address.get() == rhs_address.get()) {
    return true;
  }
  return lhs_address->GetPtr() != nullptr && lhs_address->GetPtr() == rhs_address->GetPtr();
}

void AppendTensorSignatures(const ValuePtr &value, std::vector<ShapeVector> *shapes, std::vector<std::string> *dtypes) {
  MS_EXCEPTION_IF_NULL(shapes);
  MS_EXCEPTION_IF_NULL(dtypes);
  if (value == nullptr) {
    return;
  }
  auto materialized = PyNativeAlgo::Common::StubNodeToValue(value);
  if (materialized == nullptr) {
    return;
  }
  if (materialized->isa<tensor::Tensor>()) {
    const auto &tensor = materialized->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    shapes->push_back(tensor->shape());
    dtypes->push_back(NormalizeReplayInputDtype(tensor->Dtype()));
    return;
  }
  if (materialized->isa<ValueSequence>()) {
    const auto &seq = materialized->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(seq);
    for (const auto &item : seq->value()) {
      AppendTensorSignatures(item, shapes, dtypes);
    }
    return;
  }
  if (materialized->isa<ValueDictionary>()) {
    const auto &dict_value = materialized->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dict_value);
    for (const auto &item : dict_value->value()) {
      AppendTensorSignatures(item.second, shapes, dtypes);
    }
  }
}

void AppendReplayTensorMetadata(const ValuePtr &value, std::vector<ReplayTensorMetadata> *metadata,
                                std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> *tensor_refs,
                                bool overwrite_tensor_ref = true) {
  MS_EXCEPTION_IF_NULL(metadata);
  MS_EXCEPTION_IF_NULL(tensor_refs);
  if (value == nullptr) {
    return;
  }
  auto materialized = PyNativeAlgo::Common::StubNodeToValue(value);
  if (materialized == nullptr) {
    return;
  }
  if (materialized->isa<tensor::Tensor>()) {
    const auto &tensor = materialized->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    const auto resource_id = static_cast<uint64_t>(tensor->id());
    metadata->push_back(ReplayTensorMetadata{resource_id, tensor->shape(), NormalizeReplayInputDtype(tensor->Dtype())});
    const auto iter = tensor_refs->find(resource_id);
    if (overwrite_tensor_ref || iter == tensor_refs->end() || iter->second.expired()) {
      (*tensor_refs)[resource_id] = tensor;
    }
    return;
  }
  if (materialized->isa<ValueSequence>()) {
    const auto &sequence = materialized->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(sequence);
    for (const auto &item : sequence->value()) {
      AppendReplayTensorMetadata(item, metadata, tensor_refs, overwrite_tensor_ref);
    }
    return;
  }
  if (materialized->isa<ValueDictionary>()) {
    const auto &dictionary = materialized->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dictionary);
    for (const auto &item : dictionary->value()) {
      AppendReplayTensorMetadata(item.second, metadata, tensor_refs, overwrite_tensor_ref);
    }
  }
}

void AppendMaterializedTensors(const ValuePtr &value, std::vector<tensor::TensorPtr> *tensors) {
  MS_EXCEPTION_IF_NULL(tensors);
  if (value == nullptr) {
    return;
  }
  const auto materialized = PyNativeAlgo::Common::StubNodeToValue(value);
  if (materialized == nullptr) {
    return;
  }
  if (materialized->isa<tensor::Tensor>()) {
    tensors->push_back(materialized->cast<tensor::TensorPtr>());
    return;
  }
  if (materialized->isa<ValueSequence>()) {
    const auto &sequence = materialized->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(sequence);
    for (const auto &item : sequence->value()) {
      AppendMaterializedTensors(item, tensors);
    }
    return;
  }
  if (materialized->isa<ValueDictionary>()) {
    const auto &dictionary = materialized->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dictionary);
    for (const auto &item : dictionary->value()) {
      AppendMaterializedTensors(item.second, tensors);
    }
  }
}

std::vector<ReplayTensorMetadata> ConvertReplayTensorMetadata(
  const std::vector<runtime::PyBoostDeviceTask::TensorMetadata> &metadata,
  std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> *tensor_refs, bool overwrite_tensor_ref = true) {
  MS_EXCEPTION_IF_NULL(tensor_refs);
  std::vector<ReplayTensorMetadata> result;
  result.reserve(metadata.size());
  for (const auto &item : metadata) {
    result.push_back(ReplayTensorMetadata{item.resource_id, item.shape, item.dtype});
    const auto iter = tensor_refs->find(item.resource_id);
    if (overwrite_tensor_ref || iter == tensor_refs->end() || iter->second.expired()) {
      (*tensor_refs)[item.resource_id] = item.tensor;
    }
  }
  return result;
}

bool IsFrontendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  return replay_task != nullptr && replay_task->replay_stage() == runtime::ReplayTaskStage::kPyBoostTask &&
         (std::dynamic_pointer_cast<CapturedPyboostReplayTask>(replay_task) != nullptr ||
          std::dynamic_pointer_cast<CapturedLegacyReplayTask>(replay_task) != nullptr);
}

bool IsBackendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  if (replay_task == nullptr || replay_task->replay_stage() != runtime::ReplayTaskStage::kDeviceTask) {
    return false;
  }
  return std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(replay_task) != nullptr ||
         std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task) != nullptr;
}

std::unordered_set<uint64_t> IntraOpProducedInputs(const std::vector<std::shared_ptr<runtime::AsyncTask>> &tasks) {
  std::unordered_set<uint64_t> produced;
  std::unordered_set<uint64_t> external_reads;
  std::unordered_set<uint64_t> internal_inputs;
  for (const auto &task : tasks) {
    const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
    if (pyboost == nullptr) continue;
    const auto &meta = pyboost->dispatch_meta();
    for (const auto resource : meta.read_resources) {
      if (produced.count(resource) == 0) {
        external_reads.insert(resource);
      } else if (external_reads.count(resource) == 0) {
        internal_inputs.insert(resource);
      }
    }
    produced.insert(meta.write_resources.begin(), meta.write_resources.end());
  }
  return internal_inputs;
}

std::shared_ptr<runtime::AsyncTask> GetRunnableReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  if (replay_task == nullptr) {
    return nullptr;
  }
  const auto replay_stage = replay_task->replay_stage();
  if (replay_stage == runtime::ReplayTaskStage::kPyBoostTask) {
    return replay_task;
  }
  if (replay_stage != runtime::ReplayTaskStage::kDeviceTask) {
    return nullptr;
  }
  if (std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(replay_task) != nullptr) {
    return replay_task;
  }
  const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task);
  if (backend_op_task == nullptr) {
    return nullptr;
  }
  auto runnable_task = backend_op_task->CloneForReplay();
  if (runnable_task != nullptr) {
    runnable_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  }
  return runnable_task;
}

bool PrepareBackendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  if (replay_task == nullptr || replay_task->replay_stage() != runtime::ReplayTaskStage::kDeviceTask) {
    return false;
  }
  const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(replay_task);
  if (pyboost_task != nullptr) {
    pyboost_task->PrepareForReplay();
    return true;
  }
  const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task);
  if (backend_op_task == nullptr) {
    return false;
  }
  // DeviceOpRunTask::Run prepares its graph after waiting for the preceding
  // launch work. Preparing it here as well mutates shared OpCompilerInfo state
  // before the task reaches the serialized device worker, which requires a
  // full pipeline drain whenever a compiled operator is reused. Gradient
  // workloads reuse those entries heavily, so the redundant caller-side
  // preparation serializes replay. Leave the just-in-time preparation to
  // DeviceOpRunTask::Run.
  return true;
}

bool PushBackendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task, runtime::OpExecutor *executor) {
  MS_EXCEPTION_IF_NULL(executor);
  if (replay_task == nullptr || replay_task->replay_stage() != runtime::ReplayTaskStage::kDeviceTask) {
    return false;
  }
  const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(replay_task);
  if (pyboost_task != nullptr) {
    executor->PushOpRunTask(pyboost_task);
    return true;
  }
  const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task);
  if (backend_op_task == nullptr) {
    return false;
  }
  executor->PushOpRunTask(backend_op_task);
  return true;
}

void ClearDeviceOpRunTaskEdges(const std::shared_ptr<runtime::DeviceOpRunTask> &backend_op_task) {
  if (backend_op_task == nullptr || backend_op_task->context() == nullptr) {
    return;
  }
  const auto &op_compiler_info = backend_op_task->context()->op_compiler_info();
  if (op_compiler_info == nullptr || op_compiler_info->simple_graph_ == nullptr) {
    return;
  }
  for (const auto &edge : op_compiler_info->simple_graph_->all_edges_) {
    if (edge != nullptr && edge->type_ != pynative::EdgeType::kValueNodeEdge) {
      edge->kernel_tensor_ = nullptr;
    }
  }
}

struct ReleasedStorageStats {
  size_t released_count{0};
  size_t detached_alias_count{0};
};

void AddProtectedStorage(const tensor::TensorPtr &tensor, std::unordered_set<const void *> *address_objects,
                         std::unordered_set<const void *> *device_pointers, std::unordered_set<const void *> *memory) {
  MS_EXCEPTION_IF_NULL(address_objects);
  MS_EXCEPTION_IF_NULL(device_pointers);
  MS_EXCEPTION_IF_NULL(memory);
  if (tensor == nullptr || tensor->device_address() == nullptr) {
    return;
  }
  const auto &address = tensor->device_address();
  address_objects->insert(address.get());
  if (address->device_pointer() != nullptr) {
    device_pointers->insert(address->device_pointer().get());
  }
  if (address->GetPtr() != nullptr) {
    memory->insert(address->GetPtr());
  }
}

void AddProtectedStorageKeys(const tensor::TensorPtr &tensor, std::unordered_set<const void *> *storage_keys) {
  MS_EXCEPTION_IF_NULL(storage_keys);
  if (tensor == nullptr || tensor->device_address() == nullptr) {
    return;
  }
  const auto &address = tensor->device_address();
  storage_keys->insert(address.get());
  if (address->device_pointer() != nullptr) {
    storage_keys->insert(address->device_pointer().get());
  }
  if (address->GetPtr() != nullptr) {
    storage_keys->insert(address->GetPtr());
  }
}

bool IsStorageProtected(const std::shared_ptr<const std::unordered_set<const void *>> &keys, const void *address,
                        const void *device_pointer, const void *device_ptr) {
  return keys != nullptr &&
         (keys->count(address) != 0 || (device_pointer != nullptr && keys->count(device_pointer) != 0) ||
          (device_ptr != nullptr && keys->count(device_ptr) != 0));
}

ReleasedStorageStats ReleaseTensorStorage(
  const std::vector<tensor::TensorPtr> &tensors, const std::vector<tensor::TensorPtr> &protected_tensors = {},
  const std::shared_ptr<const std::unordered_set<const void *>> &protected_storage_keys = nullptr) {
  std::unordered_set<const void *> protected_address_objects;
  std::unordered_set<const void *> protected_device_pointers;
  std::unordered_set<const void *> protected_memory;
  for (const auto &tensor : protected_tensors) {
    AddProtectedStorage(tensor, &protected_address_objects, &protected_device_pointers, &protected_memory);
  }

  std::unordered_set<const void *> released_addresses;
  std::unordered_set<const void *> released_device_pointers;
  std::unordered_set<const void *> released_memory;
  ReleasedStorageStats stats;
  for (const auto &tensor : tensors) {
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      continue;
    }
    const auto &address = tensor->device_address();
    const auto device_pointer = address->device_pointer() == nullptr ? nullptr : address->device_pointer().get();
    const auto device_ptr = address->GetPtr();
    const bool protected_by_snapshot =
      IsStorageProtected(protected_storage_keys, address.get(), device_pointer, device_ptr);
    if (device_ptr == nullptr || protected_by_snapshot || protected_address_objects.count(address.get()) != 0 ||
        (device_pointer != nullptr && protected_device_pointers.count(device_pointer) != 0) ||
        protected_memory.count(device_ptr) != 0) {
      continue;
    }
    // Distinct DevicePointer owners may still describe one inplace/view
    // allocation. Free it once and invalidate every remaining alias.
    if (released_memory.count(device_ptr) != 0) {
      address->SetDevicePtr(nullptr);
      ++stats.detached_alias_count;
      continue;
    }
    if (released_addresses.count(address.get()) != 0 ||
        (device_pointer != nullptr && released_device_pointers.count(device_pointer) != 0)) {
      continue;
    }
    released_addresses.insert(address.get());
    if (device_pointer != nullptr) {
      released_device_pointers.insert(device_pointer);
    }
    released_memory.insert(device_ptr);
    address->ClearDeviceMemory();
    ++stats.released_count;
  }
  return stats;
}
}  // namespace

void LazySchedulerReplayHandle::BeginCapture(const py::tuple &static_args, const py::dict &static_kwargs) {
  capture_open_.store(false, std::memory_order_release);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  ClearCaptureData();
  owner_thread_ = std::this_thread::get_id();
  state_ = State::kCapturing;
  frontend_replay_available_ = true;
  backend_replay_available_ = true;
  last_invalid_reason_.clear();
  try {
    CaptureStaticInputSignature(static_args, static_kwargs);
  } catch (const std::exception &e) {
    state_ = State::kInvalid;
    last_invalid_reason_ = e.what();
    throw;
  }
  capture_open_.store(true, std::memory_order_release);
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] begin capture"
                 << ", args=" << static_args_.size() << ", kwargs=" << static_kwargs_.size()
                 << ", input_tensor_count=" << static_input_shapes_.size();
  }
  try {
    PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(shared_from_this());
  } catch (...) {
    capture_open_.store(false, std::memory_order_release);
    state_ = State::kInvalid;
    throw;
  }
}

void LazySchedulerReplayHandle::CancelCapture() {
  std::exception_ptr wait_exception = nullptr;
  try {
    PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
  } catch (...) {
    wait_exception = std::current_exception();
  }
  capture_open_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    ClearCaptureData();
    state_ = State::kInvalid;
    last_invalid_reason_ = "capture cancelled";
  }
  if (wait_exception != nullptr) {
    std::rethrow_exception(wait_exception);
  }
}

void LazySchedulerReplayHandle::AbortOutputCapture(const std::exception &error) {
  std::exception_ptr wait_exception = nullptr;
  try {
    PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
  } catch (...) {
    wait_exception = std::current_exception();
  }
  capture_open_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    state_ = State::kInvalid;
    last_invalid_reason_ = error.what();
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] finish capture failed during output flatten"
                   << ", reason=" << last_invalid_reason_;
    }
  }
  if (wait_exception != nullptr) {
    std::rethrow_exception(wait_exception);
  }
}

void LazySchedulerReplayHandle::AdoptCapturedOutputStorage() {
  // Compact replay descriptors do not participate in the capture run.
  // Adopt the real final-output allocation once and publish the compact
  // descriptor through the existing StubNode and Python wrapper. All
  // intermediate compact descriptors remain allocation-free.
  for (size_t i = 0; i < captured_output_tensor_objects_.size(); ++i) {
    auto capture_tensor = tensor::ConvertToTensor(captured_output_tensor_objects_[i]);
    uint64_t resource_id = i < captured_output_resource_order_.size() ? captured_output_resource_order_[i] : 0;
    if (i < captured_output_stubs_.size() && captured_output_stubs_[i] != nullptr) {
      std::vector<tensor::TensorPtr> producer_tensors;
      tensor::FlattenOutputs(captured_output_stubs_[i]->WaitValue(), &producer_tensors);
      if (producer_tensors.size() == 1 && producer_tensors.front() != nullptr) {
        capture_tensor = producer_tensors.front();
        resource_id = static_cast<uint64_t>(capture_tensor->id());
      }
    }
    const auto ref_iter = tensor_refs_.find(resource_id);
    const auto replay_tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
    if (capture_tensor == nullptr || replay_tensor == nullptr) {
      continue;
    }
    if (replay_tensor != capture_tensor) {
      replay_tensor->shallow_copy_from(*capture_tensor);
    }
    captured_output_resource_ids_.insert(resource_id);
    if (i < captured_output_stubs_.size() && captured_output_stubs_[i] != nullptr) {
      captured_output_stubs_[i]->SetValue(replay_tensor);
    }
    tensor::SetTensorValue(captured_output_tensor_objects_[i], replay_tensor);
  }
}

void LazySchedulerReplayHandle::RememberCaptureAddresses(const BackendDispatchMetadata &original,
                                                         const BackendDispatchMetadata &persistent) {
  if (!IsGradientCapture() || !persistent.uses_compact_replay_descriptors) {
    return;
  }
  for (size_t i = 0; i < original.output_tensors.size(); ++i) {
    const auto tensor = original.output_tensors[i].tensor.lock();
    if (tensor != nullptr) {
      capture_addresses_.emplace_back(persistent.output_tensors[i].tensor, tensor->device_address());
    }
  }
}

void LazySchedulerReplayHandle::AdoptLiveCaptureAddresses() {
  // Aliases retained by autograd or by an unmodified kernel must keep seeing
  // the producer's address object when its allocation is replaced on replay.
  const auto addresses = std::move(capture_addresses_);
  for (const auto &[tensor_ref, address_ref] : addresses) {
    const auto tensor = tensor_ref.lock();
    const auto address = address_ref.lock();
    if (tensor != nullptr && address != nullptr) {
      tensor->set_device_address(address);
    }
  }
}

void LazySchedulerReplayHandle::ResolveCapturedOutputMetadata(const py::object &output) {
  AdoptLiveCaptureAddresses();
  CaptureOutputResources(output);
  const bool outputs_bound = BindCapturedOutputStubs();
  if (!outputs_bound) {
    DisableFrontendReplay("captured output tensors cannot be bound to replay producer stubs");
  } else {
    AdoptCapturedOutputStorage();
  }
  // Some view-style Frontend nodes have no replayable backend dispatch
  // metadata. Recover their stable capture resource ids from the completed
  // promises so a later Frontend replay can publish its fresh tensor back to
  // the wrapper consumed by downstream Device bridge tasks.
  for (auto &entry : replay_queue_) {
    if (!entry.output_metadata.empty() || entry.output_stubs.empty()) {
      continue;
    }
    std::vector<ReplayTensorMetadata> frontend_output_metadata;
    for (const auto &stub : entry.output_stubs) {
      if (stub != nullptr) {
        AppendReplayTensorMetadata(stub->WaitValue(), &frontend_output_metadata, &tensor_refs_);
      }
    }
    if (!frontend_output_metadata.empty()) {
      entry.output_metadata = std::move(frontend_output_metadata);
    }
  }
  CompileFrontendIdentityBridges();
}

bool LazySchedulerReplayHandle::FinalizeReplayAvailability() {
  if (state_ == State::kInvalid) {
    return false;
  }
  if (frontend_replay_available_ && !HasFrontendReplayEntries()) {
    DisableFrontendReplay("no replayable frontend tasks were captured");
  }
  if (frontend_replay_available_ && captured_output_stubs_.empty()) {
    DisableFrontendReplay("captured output is not backed by replayable stub tensors");
  }
  if (backend_replay_available_ && !HasBackendReplayEntries()) {
    DisableBackendReplay("no replayable backend device tasks were captured");
  }
  if (requires_backend_replay_ && !backend_replay_available_) {
    state_ = State::kInvalid;
    RefreshLastInvalidReason();
    return false;
  }
  if (!AnyReplayTierAvailable()) {
    state_ = State::kInvalid;
    RefreshLastInvalidReason();
    return false;
  }
  state_ = State::kCaptured;
  return true;
}

void LazySchedulerReplayHandle::BindSymIntBackendSources() {
  for (auto &item : symint_sources_) {
    const auto producer = std::find_if(replay_queue_.begin(), replay_queue_.end(), [&](const auto &entry) {
      return std::any_of(entry.output_metadata.begin(), entry.output_metadata.end(),
                         [&](const auto &output) { return output.resource_id == item.first; });
    });
    if (producer != replay_queue_.end() && producer->frontend_task == nullptr) {
      const auto tensor = tensor_refs_.find(item.first);
      if (tensor != tensor_refs_.end()) {
        item.second->tensor = tensor->second;
        item.second->stub = nullptr;
      }
    }
  }
}

bool LazySchedulerReplayHandle::BuildCapturedReplayPlans() {
  // The captured closures are reusable descriptors, not owners of live
  // intermediate allocations. Once the capture execution completes, drop
  // intermediate stub values and device buffers until replay needs them.
  GilReleaseWithCheck no_gil;
  runtime::Pipeline::Get().WaitAll();
  CaptureStorageAliases();
  BuildPythonShapeGuardPlan();
  if (replay_reorder_enabled_) {
    const auto reorder_start = SteadyClock::now();
    CompileReplaySchedule();
    timing_counters_.planning_ns += ElapsedNanoseconds(reorder_start);
  }
  // The schedule changes positions, not logical resource IDs. Rebuild the
  // position-sensitive guard/lifetime/binding plans before any replay.
  if (replay_schedule_.moved_nodes != 0) BuildPythonShapeGuardPlan();
  if (symint_enabled_ &&
      (IsGradientCapture() || std::any_of(replay_queue_.begin(), replay_queue_.end(),
                                          [](const auto &entry) { return entry.mutates_external_state; }))) {
    state_ = State::kInvalid;
    last_invalid_reason_ = "SymInt inference replay cannot capture autograd or external mutations yet";
    return false;
  }
  if (!BuildDeviceBindingPlans()) {
    state_ = State::kInvalid;
  } else {
    BuildLifetimePlan();
    CompileFrontendStubReplay();
    BindSymIntBackendSources();
    runtime_tensors_ = BuildRuntimeTensorBindings();
    runtime_shapes_ = BuildRuntimeShapes();
    CompileRootDeviceGuards();
    const auto stage_planning_start = SteadyClock::now();
    PrecompileDeviceReplayStages();
    CompileDeviceBufferRetention();
    timing_counters_.planning_ns += ElapsedNanoseconds(stage_planning_start);
    ReleaseIntermediateResources();
  }
  return true;
}

void LazySchedulerReplayHandle::FinishCapture(const py::object &output) {
  std::vector<stub::StubNodePtr> captured_output_stubs;
  try {
    FlattenOutputStubNodes(output, &captured_output_stubs);
  } catch (const std::exception &e) {
    AbortOutputCapture(e);
    return;
  }
  PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
  capture_open_.store(false, std::memory_order_release);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!EnsureOwnerThread()) {
    state_ = State::kInvalid;
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] finish capture rejected by owner-thread check"
                   << ", reason=" << last_invalid_reason_;
    }
    return;
  }
  captured_output_stubs_ = std::move(captured_output_stubs);
  try {
    ResolveCapturedOutputMetadata(output);
  } catch (const std::exception &e) {
    state_ = State::kInvalid;
    last_invalid_reason_ = e.what();
    return;
  }
  if (!FinalizeReplayAvailability()) return;
  const auto planning_start = SteadyClock::now();
  const bool replay_levels_resolved = ResolveReplayLevels();
  timing_counters_.planning_ns += ElapsedNanoseconds(planning_start);
  ++timing_counters_.planning_calls;
  if (!replay_levels_resolved) {
    state_ = State::kInvalid;
    RefreshLastInvalidReason();
    return;
  }
  RefreshLastInvalidReason();
  if (!BuildCapturedReplayPlans()) return;
  if (state_ == State::kInvalid) {
    RefreshLastInvalidReason();
    return;
  }
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] finish capture done"
                 << ", state=" << static_cast<int>(state_) << ", replay_queue_entries=" << replay_queue_.size()
                 << ", frontend_entries=" << HasFrontendReplayEntries()
                 << ", backend_entries=" << HasBackendReplayEntries()
                 << ", output_stubs=" << captured_output_stubs_.size()
                 << ", frontend_replay_available=" << frontend_replay_available_
                 << ", backend_replay_available=" << backend_replay_available_
                 << ", external_input_descriptors=" << external_input_tensors_.size()
                 << ", compact_output_descriptors=" << produced_tensor_descriptors_.size()
                 << ", requires_backend_replay=" << requires_backend_replay_ << ", reason=" << last_invalid_reason_;
  }
}

bool LazySchedulerReplayHandle::Replay() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  ++timing_counters_.replay_calls;
  if (!EnsureOwnerThread()) {
    ++timing_counters_.replay_failures;
    return false;
  }
  if (state_ != State::kCaptured) {
    ++timing_counters_.replay_failures;
    return false;
  }
  const auto static_guard_start = SteadyClock::now();
  const bool replay_inputs_valid = ValidateReplayInputs();
  timing_counters_.static_guard_ns += ElapsedNanoseconds(static_guard_start);
  ++timing_counters_.static_guard_calls;
  if (!replay_inputs_valid) {
    state_ = State::kInvalid;
    ++timing_counters_.replay_failures;
    return false;
  }
  try {
    bool replay_succeeded = false;
    if (retained_device_buffers_active_) ++timing_counters_.retained_buffer_replay_calls;
    if (replay_schedule_.moved_nodes != 0) ++timing_counters_.reordered_replay_calls;
    if (frontend_replay_only_) {
      // Keep the Frontend worker's execution context, but submit the complete
      // ordered replay once. Per-entry Frontend queue round trips otherwise
      // cost more than the Python work that this replay boundary bypasses.
      auto replay_task = std::make_shared<PassthroughFrontendTask>(
        [this, &replay_succeeded]() { replay_succeeded = ReplayCapturedQueue(); },
        [this]() {
          const auto error = std::current_exception();
          for (const auto &entry : replay_queue_) {
            if (entry.frontend_task != nullptr) {
              entry.frontend_task->SetException(error);
            }
          }
        });
      GilReleaseWithCheck no_gil;
      runtime::Pipeline::Get().WaitAll();
      runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(replay_task->task_id());
      runtime::Pipeline::Get().frontend_stage()->Push(replay_task);
      // AsyncRQueue::Wait drains the queue and its running task before
      // propagating an exception, so the callback cannot outlive this frame.
      runtime::Pipeline::Get().WaitAll();
    } else if (inline_device_dispatch_requested_ && retained_no_release_actions_) {
      ++timing_counters_.inline_device_replay_calls;
      replay_succeeded = ReplayCapturedQueue();
    } else if (device_batch_eligible_ && cached_replay_stages_.size() == replay_queue_.size() &&
               !runtime::OpExecutor::NeedSync()) {
      ++timing_counters_.backend_batch_replay_calls;
      replay_succeeded = ReplayCapturedQueue(true);
    } else {
      replay_succeeded = ReplayCapturedQueue();
    }
    if (replay_succeeded) {
      return true;
    }
  } catch (...) {
    state_ = State::kInvalid;
    ++timing_counters_.replay_failures;
    throw;
  }
  if (!AnyReplayTierAvailable()) {
    state_ = State::kInvalid;
  }
  RefreshLastInvalidReason();
  ++timing_counters_.replay_failures;
  return false;
}

bool LazySchedulerReplayHandle::IsReplayable() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return state_ == State::kCaptured && AnyReplayTierAvailable();
}

bool LazySchedulerReplayHandle::IsCaptured() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return state_ != State::kIdle && state_ != State::kCapturing;
}

bool LazySchedulerReplayHandle::RequiresBackendReplay() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return requires_backend_replay_;
}

bool LazySchedulerReplayHandle::IsGradientCapture() const { return gradient_capture_.load(std::memory_order_acquire); }

std::string LazySchedulerReplayHandle::LastInvalidReason() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return last_invalid_reason_;
}

py::dict LazySchedulerReplayHandle::TimingStats(bool log_summary) const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto to_us = [](uint64_t ns) { return static_cast<double>(ns) / 1000.0; };
  const auto average_us = [&to_us](uint64_t ns, uint64_t calls) {
    return calls == 0 ? 0.0 : to_us(ns) / static_cast<double>(calls);
  };
  const auto guard_ns = timing_counters_.static_guard_ns + timing_counters_.device_region_guard_ns;
  py::dict result;
  result["planning_total_us"] = to_us(timing_counters_.planning_ns);
  result["reordered_replay_calls"] = timing_counters_.reordered_replay_calls;
  result["retained_buffer_replay_calls"] = timing_counters_.retained_buffer_replay_calls;
  result["inline_device_replay_calls"] = timing_counters_.inline_device_replay_calls;
  result["planning_avg_us"] = average_us(timing_counters_.planning_ns, timing_counters_.planning_calls);
  result["planning_calls"] = timing_counters_.planning_calls;
  result["static_guard_total_us"] = to_us(timing_counters_.static_guard_ns);
  result["static_guard_avg_us"] = average_us(timing_counters_.static_guard_ns, timing_counters_.static_guard_calls);
  result["static_guard_calls"] = timing_counters_.static_guard_calls;
  result["symbolic_guard_total_us"] = to_us(timing_counters_.symbolic_guard_ns);
  result["symbolic_guard_avg_per_op_us"] =
    average_us(timing_counters_.symbolic_guard_ns, timing_counters_.symbolic_guard_calls);
  result["symbolic_guard_calls"] = timing_counters_.symbolic_guard_calls;
  result["device_region_guard_total_us"] = to_us(timing_counters_.device_region_guard_ns);
  result["device_region_guard_avg_us"] =
    average_us(timing_counters_.device_region_guard_ns, timing_counters_.device_region_guard_calls);
  result["device_region_guard_calls"] = timing_counters_.device_region_guard_calls;
  result["device_regions_avg_per_replay"] = timing_counters_.replay_calls == 0
                                              ? 0.0
                                              : static_cast<double>(timing_counters_.device_region_guard_calls) /
                                                  static_cast<double>(timing_counters_.replay_calls);
  result["guard_validation_total_us"] = to_us(guard_ns);
  result["guard_validation_avg_per_replay_us"] = average_us(guard_ns, timing_counters_.static_guard_calls);
  result["replay_calls"] = timing_counters_.replay_calls;
  result["backend_batch_replay_calls"] = timing_counters_.backend_batch_replay_calls;
  result["backend_batch_submissions"] = timing_counters_.backend_batch_submissions;
  result["coalesced_release_launches"] = release_batch_counters_->launches.load(std::memory_order_relaxed);
  result["coalesced_release_actions"] = release_batch_counters_->actions.load(std::memory_order_relaxed);
  result["compiled_release_hits"] = timing_counters_.compiled_release_hits;
  result["async_binding_copies"] = timing_counters_.async_binding_copies;
  result["legacy_edge_cleanup_entries"] = timing_counters_.legacy_edge_cleanup_entries;
  result["profiled_replay_handles"] = ReplayPhaseTimingEnabled() ? 1 : 0;
  result["replay_setup_us"] = to_us(timing_counters_.replay_setup_ns);
  result["storage_protection_builds"] = timing_counters_.storage_protection_builds;
  result["storage_protection_resources"] = timing_counters_.storage_protection_resources;
  result["storage_protection_total_us"] = to_us(timing_counters_.storage_protection_ns);
  result["replay_binding_us"] = to_us(timing_counters_.replay_binding_ns);
  result["replay_output_rebind_us"] = to_us(timing_counters_.replay_output_rebind_ns);
  result["replay_tensor_bind_us"] = to_us(timing_counters_.replay_tensor_bind_ns);
  result["replay_view_bind_us"] = to_us(timing_counters_.replay_view_bind_ns);
  for (const auto &item : timing_counters_.binding_op_ns) {
    result[py::str("binding_op_" + item.first + "_us")] = to_us(item.second);
  }
  result["replay_release_setup_us"] = to_us(timing_counters_.replay_release_setup_ns);
  result["replay_submit_us"] = to_us(timing_counters_.replay_submit_ns);
  result["replay_output_check_us"] = to_us(timing_counters_.replay_output_check_ns);
  result["replay_drain_us"] = to_us(timing_counters_.replay_drain_ns);
  result["replay_failures"] = timing_counters_.replay_failures;
  result["frontend_replay_entries"] = timing_counters_.frontend_replay_entries;
  result["device_replay_entries"] = timing_counters_.device_replay_entries;
  result["aclgraph_planning_total_us"] = to_us(timing_counters_.aclgraph_planning_ns);
  result["aclgraph_planning_calls"] = timing_counters_.aclgraph_planning_calls;
  result["aclgraph_execute_total_us"] = to_us(timing_counters_.aclgraph_execute_ns);
  result["aclgraph_execute_calls"] = timing_counters_.aclgraph_execute_calls;
  result["aclgraph_binding_us"] = to_us(timing_counters_.aclgraph_binding_ns);
  result["aclgraph_pointer_guard_us"] = to_us(timing_counters_.aclgraph_pointer_guard_ns);
  result["aclgraph_output_refresh_us"] = to_us(timing_counters_.aclgraph_output_refresh_ns);
  result["aclgraph_fast_replay_calls"] = timing_counters_.aclgraph_fast_replay_calls;
  result["aclgraph_fast_guard_misses"] = timing_counters_.aclgraph_fast_guard_misses;
  if (log_summary) {
    MS_LOG(INFO) << "[DyGEOverhead] planning_us=" << to_us(timing_counters_.planning_ns)
                 << ", planning_calls=" << timing_counters_.planning_calls
                 << ", static_guard_us=" << to_us(timing_counters_.static_guard_ns)
                 << ", device_region_guard_us=" << to_us(timing_counters_.device_region_guard_ns)
                 << ", device_region_guard_calls=" << timing_counters_.device_region_guard_calls
                 << ", raw_per_entry_guard_us=" << to_us(timing_counters_.symbolic_guard_ns)
                 << ", guard_avg_per_replay_us=" << average_us(guard_ns, timing_counters_.static_guard_calls)
                 << ", symbolic_guard_calls=" << timing_counters_.symbolic_guard_calls
                 << ", replay_calls=" << timing_counters_.replay_calls
                 << ", replay_failures=" << timing_counters_.replay_failures;
  }
  return result;
}

bool LazySchedulerReplayHandle::HasStableReplayFootprint() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  // Successful retained all-Device replay cannot change descriptor identities,
  // map sizes or inferred extents. Any failed boundary rejects the plan before
  // execution; mixed/dynamic/graph plans keep ordinary live accounting.
  return state_ == State::kCaptured && retained_no_release_actions_ && device_batch_eligible_ && !symint_enabled_ &&
         !enable_aclgraph_lowering_ && !ReplayPhaseTimingEnabled() &&
         cached_replay_stages_.size() == replay_queue_.size() && cached_device_regions_.size() == 1;
}

bool LazySchedulerReplayHandle::HasStableAclGraphFootprint() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCaptured || !retain_device_buffers_requested_ || !enable_aclgraph_lowering_ ||
      symint_enabled_ || enable_compatible_frontend_replay_ || ReplayPhaseTimingEnabled() ||
      !aclgraph_plan_structure_stable_ || cached_aclgraph_regions_.empty()) {
    return false;
  }
  return std::all_of(cached_aclgraph_regions_.begin(), cached_aclgraph_regions_.end(), [](const auto &region) {
    return region.active && region.task != nullptr && region.task->is_recorded() &&
           !region.recorded_boundary_pointers.empty() &&
           region.recorded_boundary_pointers.size() == region.boundary_resource_ids.size();
  });
}

size_t LazySchedulerReplayHandle::EstimatedPinnedDeviceBytes() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  // Captured metadata and region membership do not change during replay.
  // Invalidate this estimate whenever the region table is rebuilt, including
  // a dynamic fallback. Runtime fallback still retains the pinned regions.
  if (cached_aclgraph_pinned_device_bytes_.has_value()) {
    return *cached_aclgraph_pinned_device_bytes_;
  }
  std::unordered_set<uint64_t> pinned_resources(retained_device_resources_.begin(), retained_device_resources_.end());
  size_t pinned_device_bytes = retained_device_buffer_bytes_;
  for (const auto &region : cached_aclgraph_regions_) {
    for (size_t index = region.begin; index < region.end && index < replay_queue_.size(); ++index) {
      for (const auto &output : replay_queue_[index].output_metadata) {
        if (pinned_resources.insert(output.resource_id).second) {
          const auto bytes = ReplayTensorBytes(output);
          pinned_device_bytes = bytes > std::numeric_limits<size_t>::max() - pinned_device_bytes
                                  ? std::numeric_limits<size_t>::max()
                                  : pinned_device_bytes + bytes;
        }
      }
    }
  }
  cached_aclgraph_pinned_device_bytes_ = pinned_device_bytes;
  return pinned_device_bytes;
}

py::dict LazySchedulerReplayHandle::AclGraphStats() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  py::dict result;
  result["lowering_enabled"] = enable_aclgraph_lowering_;
  result["candidate_regions"] = aclgraph_candidate_region_count_;
  result["lowered_regions"] = aclgraph_lowered_region_count_;
  result["lowered_ops"] = aclgraph_lowered_op_count_;
  result["runtime_fallbacks"] = aclgraph_runtime_fallback_count_;
  result["representative_profile_entries"] = std::count_if(
    replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) { return entry.profile_is_representative; });
  result["view_only_profile_entries"] = std::count_if(replay_queue_.begin(), replay_queue_.end(),
                                                      [](const auto &entry) { return entry.profile_is_view_only; });
  result["transparent_bridge_entries"] = std::count_if(
    replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) { return entry.profile_is_transparent_bridge; });
  result["conservative_connector_entries"] =
    std::count_if(replay_queue_.begin(), replay_queue_.end(),
                  [](const auto &entry) { return entry.profile_is_conservative_connector; });
  result["predicted_device_host_us"] = aclgraph_predicted_device_host_us_;
  result["predicted_graph_host_us"] = aclgraph_predicted_graph_host_us_;
  result["predicted_savings_us"] = aclgraph_predicted_device_host_us_ - aclgraph_predicted_graph_host_us_;
  result["estimated_pinned_device_bytes"] = EstimatedPinnedDeviceBytes();
  result["plan_cache_budget_bytes"] = plan_cache_budget_bytes_;
  result["captured_output_bytes"] = captured_output_bytes_;
  result["budget_rejected_regions"] = aclgraph_budget_rejected_region_count_;
  result["budget_rejected_device_bytes"] = aclgraph_budget_rejected_device_bytes_;
  result["last_reject_reason"] = aclgraph_last_reject_reason_;
  py::list regions;
  for (const auto &region : cached_aclgraph_regions_) {
    py::dict description;
    description["begin"] = region.begin;
    description["end"] = region.end;
    description["active"] = region.active;
    description["recorded"] = region.task != nullptr && region.task->is_recorded();
    description["backend_tasks"] = region.decision.backend_task_count;
    description["memory_reuse_candidates"] = region.reuse_resources.size();
    description["memory_reuse_buffers"] = region.arena_bindings.size();
    description["memory_reuse_slots"] = region.arena_owners.size();
    description["memory_reuse_pool_stream"] =
      region.arena_owners.empty() ? 0 : region.arena_owners.front()->stream_id();
    description["memory_reuse_original_bytes"] = region.arena_original_bytes;
    description["memory_reuse_arena_bytes"] = region.arena_bytes;
    description["memory_reuse_reason"] = region.arena_reason;
    description["device_host_cost_lower_bound_us"] = region.decision.device_replay_host_us;
    description["graph_host_cost_estimate_us"] = region.decision.aclgraph_host_us;
    py::list operators;
    size_t unknown_cost_connectors = 0;
    for (size_t index = region.begin; index < region.end; ++index) {
      operators.append(replay_queue_[index].op_name);
      unknown_cost_connectors += replay_queue_[index].profile_is_conservative_connector ? 1 : 0;
    }
    description["operators"] = std::move(operators);
    description["unknown_cost_connectors"] = unknown_cost_connectors;
    regions.append(std::move(description));
  }
  result["regions"] = std::move(regions);
  py::list rejected_entries;
  for (size_t index = 0; index < replay_queue_.size(); ++index) {
    const auto reason = AclGraphRejectReason(replay_queue_[index]);
    if (reason.empty()) {
      continue;
    }
    py::dict rejected;
    rejected["entry_index"] = index;
    rejected["op_name"] = replay_queue_[index].op_name;
    rejected["reason"] = reason;
    rejected_entries.append(std::move(rejected));
  }
  result["rejected_entries"] = std::move(rejected_entries);
  return result;
}

void LazySchedulerReplayHandle::AppendReorderPlanStats(const py::dict &result) const {
  result["operator_entries"] = replay_queue_.size();
  result["reorder_requested"] = replay_reorder_enabled_;
  result["reorder_policy"] = replay_order_override_.empty() ? "cost_ranked" : "explicit_validated_order";
  result["reorder_reason"] = replay_reorder_reason_;
  result["reorder_moved_nodes"] = replay_schedule_.moved_nodes;
  result["reorder_maximum_frontier"] = replay_schedule_.maximum_frontier;
  result["reorder_dependency_edges"] = replay_schedule_.dependency_edges;
  result["reorder_fence_nodes"] = replay_schedule_.fence_nodes;
  result["reorder_all_costs_known"] = replay_schedule_.all_costs_known;
  result["reorder_predicted_source_makespan_us"] = replay_schedule_.original_makespan_us;
  result["reorder_predicted_makespan_us"] = replay_schedule_.scheduled_makespan_us;
  result["reorder_predicted_source_idle_us"] = replay_schedule_.original_idle_us;
  result["reorder_predicted_idle_us"] = replay_schedule_.scheduled_idle_us;
  result["reorder_order"] = replay_schedule_.order;
  std::vector<size_t> execution_order;
  if (replay_reorder_enabled_) {
    execution_order.reserve(replay_queue_.size());
    for (const auto &entry : replay_queue_) execution_order.push_back(entry.capture_id);
  }
  result["reorder_execution_order"] = execution_order;
  py::list order_nodes;
  for (size_t index = 0; index < replay_schedule_nodes_.size(); ++index) {
    const auto &node = replay_schedule_nodes_[index];
    py::dict record;
    record["source_index"] = index;
    record["operator"] = node.name;
    record["predecessors"] = node.predecessors;
    record["fence"] = node.fence;
    record["cost_known"] = node.cost_known;
    record["host_lanes_us"] = node.host_us;
    record["device_us"] = node.device_us;
    order_nodes.append(std::move(record));
  }
  result["reorder_nodes"] = std::move(order_nodes);
}

py::list LazySchedulerReplayHandle::LargeExternalTensorStats() const {
  // Diagnose capture-owned intermediates accidentally retained as constants.
  // Only metadata is reported; this is outside replay and never reads tensor data.
  std::unordered_map<uint64_t, std::string> first_readers;
  for (const auto &entry : replay_queue_) {
    for (const auto &input : entry.input_metadata) first_readers.emplace(input.resource_id, entry.op_name);
    for (const auto &task : entry.backend_tasks) {
      const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      if (pyboost == nullptr) continue;
      for (const auto &input : pyboost->dispatch_meta().input_tensors) {
        first_readers.emplace(input.resource_id, entry.op_name);
      }
    }
  }
  py::list retained_external;
  for (const auto &item : external_input_tensors_) {
    const auto &tensor = item.second;
    if (tensor == nullptr || tensor->device_address() == nullptr) continue;
    const auto bytes =
      ReplayTensorBytes(ReplayTensorMetadata{item.first, tensor->shape(), NormalizeReplayInputDtype(tensor->Dtype())});
    if (bytes < 1024 * 1024) continue;
    py::dict record;
    record["resource_id"] = item.first;
    record["shape"] = tensor->shape();
    record["bytes"] = bytes;
    record["first_reader"] = first_readers.count(item.first) != 0 ? first_readers.at(item.first) : "Unknown";
    record["has_captured_producer"] = captured_produced_resource_ids_.count(item.first) != 0;
    retained_external.append(std::move(record));
  }
  return retained_external;
}

void LazySchedulerReplayHandle::AppendReplayStateStats(const py::dict &result) const {
  result["frontend_stub_replay"] = frontend_stub_replay_;
  result["capture_precompiled_device_stages"] = capture_precompiled_device_stages_;
  result["device_batch_eligible"] = device_batch_eligible_;
  result["retain_device_buffers_requested"] = retain_device_buffers_requested_;
  result["retained_device_buffers_active"] = retained_device_buffers_active_;
  result["retained_device_buffer_bytes"] = retained_device_buffer_bytes_;
  result["retained_device_buffer_resources"] = retained_device_resources_.size();
  result["retained_no_release_actions"] = retained_no_release_actions_;
  result["inline_device_dispatch_requested"] = inline_device_dispatch_requested_;
  result["inline_device_dispatch_active"] = inline_device_dispatch_requested_ && retained_no_release_actions_;
  result["streamed_device_dispatch_requested"] = streamed_device_dispatch_requested_;
  result["streamed_device_dispatch_active"] = streamed_device_dispatch_requested_ && retained_no_release_actions_ &&
                                              device_batch_eligible_ && !runtime::OpExecutor::NeedSync();
  result["retained_device_buffer_reason"] = retained_device_buffer_reason_;
  result["exact_dtype_device_regions"] =
    std::count_if(cached_device_regions_.begin(), cached_device_regions_.end(), [](const auto &region) {
      return !region.boundary_inputs.empty() && region.exact_dtypes.size() == region.boundary_inputs.size();
    });
  result["tier_coverage_cached"] = tier_coverage_cache_valid_;
  result["plan_structure_bytes_cached"] = cached_device_plan_structure_bytes_ != 0;
  result["aclgraph_fast_replay_ready"] = cached_aclgraph_regions_.size() == 1 &&
                                         cached_aclgraph_regions_.front().active &&
                                         cached_aclgraph_regions_.front().fast_replay_ready;
  result["aclgraph_fast_guard_tensors"] =
    cached_aclgraph_regions_.size() == 1 ? cached_aclgraph_regions_.front().tensor_guards.size() : 0;
  result["legacy_edge_cleanup_tasks"] = legacy_edge_cleanup_tasks_.size();
  result["compiled_release_actions"] =
    std::count_if(release_after_entry_.begin(), release_after_entry_.end(),
                  [](const auto &action) { return action.compiled_payload != nullptr; });
  result["frontend_stub_replay_reject_reason"] = frontend_stub_replay_reject_reason_;
}

py::dict LazySchedulerReplayHandle::PlanStats() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  size_t frontend_closures = 0;
  size_t backend_tasks = 0;
  size_t precise_shape_entries = 0;
  for (const auto &entry : replay_queue_) {
    frontend_closures += entry.frontend_task == nullptr ? 0 : 1;
    backend_tasks += entry.backend_tasks.size();
    precise_shape_entries += SymbolicShapeAnalyzer::IsPrecise(entry.symbolic_output_shapes) ? 1 : 0;
  }
  size_t frontend_selected = 0;
  size_t device_selected = 0;
  size_t symint_device_selected = 0;
  size_t per_task_device_dispatches = 0;
  if (cached_replay_stages_.size() == replay_queue_.size()) {
    for (size_t index = 0; index < cached_replay_stages_.size(); ++index) {
      if (cached_replay_stages_[index] == runtime::ReplayTaskStage::kPyBoostTask) {
        ++frontend_selected;
      } else if (cached_replay_stages_[index] == runtime::ReplayTaskStage::kDeviceTask) {
        ++device_selected;
        symint_device_selected += replay_queue_[index].symint_bindings == nullptr ? 0 : 1;
        per_task_device_dispatches += replay_queue_[index].backend_tasks.size();
      }
    }
  }
  const size_t graph_dispatches = std::count_if(cached_aclgraph_regions_.begin(), cached_aclgraph_regions_.end(),
                                                [](const auto &region) { return region.active; });
  const size_t lowered_backend_tasks = std::accumulate(
    cached_aclgraph_regions_.begin(), cached_aclgraph_regions_.end(), static_cast<size_t>(0),
    [](size_t value, const auto &region) { return value + (region.active ? region.decision.backend_task_count : 0); });
  py::dict result;
  AppendReorderPlanStats(result);
  result["symint_enabled"] = symint_enabled_;
  result["symint_frontend_entries"] = symint_frontend_entries_.size();
  result["symint_guarded_device_entries"] = symint_device_selected;
  result["symint_sources"] = symint_sources_.size();
  result["large_external_tensors"] = LargeExternalTensorStats();
  AppendReplayStateStats(result);
  result["frontend_closures"] = frontend_closures;
  result["shape_invariant_identity_entries"] = std::count_if(
    replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) { return entry.shape_invariant_identity; });
  size_t materialized_bindings = 0;
  for (const auto &entry : replay_queue_) {
    materialized_bindings += std::count_if(entry.frontend_input_bindings.begin(), entry.frontend_input_bindings.end(),
                                           [](const auto &binding) { return binding.replay_source != nullptr; });
  }
  result["frontend_materialized_replay_bindings"] = materialized_bindings;
  size_t shape_guard_sync_entries = 0;
  size_t shape_guard_inferred_entries = 0;
  for (const auto &entry : replay_queue_) {
    const bool has_guard = std::any_of(
      entry.output_metadata.begin(), entry.output_metadata.end(),
      [this](const auto &output) { return python_shape_guards_by_resource_.count(output.resource_id) != 0; });
    if (!has_guard) continue;
    if (symint_enabled_ && entry.backend_shape_specializable) {
      ++shape_guard_inferred_entries;
    } else {
      ++shape_guard_sync_entries;
    }
  }
  result["frontend_shape_guard_sync_entries"] = shape_guard_sync_entries;
  result["frontend_shape_guard_inferred_entries"] = shape_guard_inferred_entries;
  result["backend_task_closures"] = backend_tasks;
  result["precise_symbolic_shape_entries"] = precise_shape_entries;
  result["imprecise_symbolic_shape_entries"] = replay_queue_.size() - precise_shape_entries;
  result["selected_frontend_entries"] = frontend_selected;
  result["selected_device_entries"] = device_selected;
  result["device_regions"] = cached_device_regions_.size();
  result["per_task_device_dispatches"] = per_task_device_dispatches;
  result["lowered_backend_task_dispatches"] = lowered_backend_tasks;
  result["aclgraph_dispatches"] = graph_dispatches;
  result["expected_host_dispatches"] = frontend_selected + per_task_device_dispatches -
                                       std::min(per_task_device_dispatches, lowered_backend_tasks) + graph_dispatches;
  return result;
}

size_t LazySchedulerReplayHandle::EstimatedPlanBytes() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  // Optimizer updates change tensor contents, but the structure of an exact
  // Backend-only training plan stays fixed until its stage cache is rebuilt.
  const bool fixed_training_plan = IsGradientCapture() && capture_precompiled_device_stages_ &&
                                   cached_device_regions_.size() == 1 && cached_device_regions_.front().begin == 0 &&
                                   cached_device_regions_.front().end == replay_queue_.size();
  const bool stable = device_batch_eligible_ || fixed_training_plan || aclgraph_plan_structure_stable_;
  size_t bytes = stable ? cached_device_plan_structure_bytes_ : 0;
  if (bytes == 0) {
    bytes = EstimatePlanStructureBytes();
    if (stable) {
      cached_device_plan_structure_bytes_ = bytes;
    }
  }
  auto add = [&bytes](size_t value) {
    bytes = value > std::numeric_limits<size_t>::max() - bytes ? std::numeric_limits<size_t>::max() : bytes + value;
  };
  add(tensor_refs_.size() * (sizeof(uint64_t) + sizeof(std::weak_ptr<tensor::Tensor>) + sizeof(void *) * 2));
  add(runtime_tensors_.size() * (sizeof(uint64_t) + sizeof(tensor::TensorPtr) + sizeof(void *) * 2));
  add(runtime_shapes_.size() * (sizeof(uint64_t) + sizeof(ShapeVector) + sizeof(void *) * 2));
  return bytes;
}

size_t LazySchedulerReplayHandle::EstimatePlanStructureBytes() const {
  size_t bytes = sizeof(*this);
  auto add = [&bytes](size_t value) {
    bytes = value > std::numeric_limits<size_t>::max() - bytes ? std::numeric_limits<size_t>::max() : bytes + value;
  };
  add(replay_queue_.capacity() * sizeof(ReplayQueueEntry));
  add(replay_schedule_.order.capacity() * sizeof(size_t));
  add(replay_order_override_.capacity() * sizeof(size_t));
  add(retained_device_resources_.capacity() * sizeof(uint64_t));
  add(retained_device_buffer_reason_.capacity());
  add(replay_schedule_nodes_.capacity() * sizeof(ReplayScheduleNode));
  for (const auto &node : replay_schedule_nodes_) {
    add(node.predecessors.capacity() * sizeof(size_t));
    add(node.name.capacity());
  }
  add(legacy_edge_cleanup_tasks_.capacity() * sizeof(std::shared_ptr<runtime::DeviceOpRunTask>));
  add(root_device_guards_.capacity() * sizeof(RootDeviceGuard));
  for (const auto &entry : replay_queue_) {
    add(entry.op_name.capacity());
    add(entry.backend_tasks.capacity() * sizeof(std::shared_ptr<runtime::AsyncTask>));
    add(entry.input_metadata.capacity() * sizeof(ReplayTensorMetadata));
    add(entry.output_metadata.capacity() * sizeof(ReplayTensorMetadata));
    for (const auto &metadata : entry.input_metadata) {
      add(metadata.shape.capacity() * sizeof(int64_t));
      add(metadata.dtype.capacity());
    }
    for (const auto &metadata : entry.output_metadata) {
      add(metadata.shape.capacity() * sizeof(int64_t));
      add(metadata.dtype.capacity());
    }
    add(entry.frontend_input_bindings.capacity() * sizeof(FrontendTensorBinding));
    add(entry.input_stubs.capacity() * sizeof(stub::StubNodePtr));
    add(entry.output_stubs.capacity() * sizeof(stub::StubNodePtr));
    add(entry.device_tensor_bindings.capacity() * sizeof(DeviceTensorBinding));
    add(entry.device_view_bindings.capacity() * sizeof(DeviceViewBinding));
    add(entry.device_output_bindings.capacity() * sizeof(DeviceOutputBinding));
    add(entry.device_output_stub_bindings.capacity() * sizeof(DeviceOutputStubBinding));
    add(entry.retained_view_outputs.capacity() * sizeof(tensor::TensorPtr));
    for (const auto &shape : entry.symbolic_output_shapes) {
      add(sizeof(SymbolicShape) + shape.capacity() * sizeof(SymbolicDim));
    }
  }
  add(cached_replay_stages_.capacity() * sizeof(runtime::ReplayTaskStage));
  add(frontend_stub_output_targets_.capacity() * sizeof(tensor::TensorPtr));
  add(frontend_stub_replay_reject_reason_.capacity());
  add(frontend_stub_release_after_.capacity() * sizeof(std::vector<stub::StubNodePtr>));
  for (const auto &stubs : frontend_stub_release_after_) {
    add(stubs.capacity() * sizeof(stub::StubNodePtr));
  }
  add(cached_device_regions_.capacity() * sizeof(DeviceRegionGuard));
  for (const auto &region : cached_device_regions_) {
    add(region.boundary_inputs.capacity() * sizeof(ReplayTensorMetadata));
    add(region.exact_dtypes.capacity() * sizeof(TypeId));
  }
  add(cached_aclgraph_regions_.capacity() * sizeof(AclGraphRegion));
  for (const auto &region : cached_aclgraph_regions_) {
    add(region.boundary_resource_ids.capacity() * sizeof(uint64_t));
    add(region.recorded_boundary_pointers.capacity() * sizeof(AclGraphBoundaryPointer));
    add(region.tensor_guards.capacity() * sizeof(AclGraphTensorGuard));
    add(region.reuse_resources.capacity() * sizeof(uint64_t));
    add(region.reuse_lifetimes.capacity() * sizeof(AclGraphBufferLifetime));
    add(region.arena_owners.capacity() * sizeof(device::DeviceAddressPtr));
    add(region.arena_owners.size() * (sizeof(device::DeviceAddress) + sizeof(DevicePointer)));
    add(region.arena_bindings.capacity() * sizeof(decltype(region.arena_bindings)::value_type));
    add(region.arena_reason.capacity());
    for (const auto &guard : region.tensor_guards) {
      add(guard.shape.capacity() * sizeof(int64_t));
      if (guard.storage.has_value()) {
        const auto &storage = *guard.storage;
        add((storage.shape.capacity() + storage.strides.capacity() + storage.ori_shape.capacity() +
             storage.ori_strides.capacity()) *
            sizeof(int64_t));
      }
    }
  }
  add(cached_device_region_by_entry_.capacity() * sizeof(size_t));
  add(cached_aclgraph_region_by_entry_.capacity() * sizeof(size_t));
  add(release_after_entry_.capacity() * sizeof(ReplayReleaseAction));
  add(sizeof(ReleaseBatchCounters) + 2 * sizeof(void *));
  for (const auto &action : release_after_entry_) {
    if (action.compiled_payload != nullptr) {
      add(sizeof(ReplayReleasePayload) + 2 * sizeof(void *));
      add(action.compiled_payload->tensors.capacity() * sizeof(tensor::TensorPtr));
      add(action.compiled_payload->stubs.capacity() * sizeof(stub::StubNodePtr));
    }
  }
  return bytes;
}

void LazySchedulerReplayHandle::ResetTimingStats() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  timing_counters_ = TimingCounters{};
  release_batch_counters_->launches.store(0, std::memory_order_relaxed);
  release_batch_counters_->actions.store(0, std::memory_order_relaxed);
}

void LazySchedulerReplayHandle::CaptureFrontendBindings(const PyboostOpRunInfoPtr &op_run_info,
                                                        ReplayQueueEntry *entry) {
  const auto &lazy_metadata = *op_run_info->lazy_scheduler_metadata;
  if (op_run_info->stub_output != nullptr) {
    stub::FlattenStubNode(op_run_info->stub_output, &entry->output_stubs);
  } else {
    for (const auto &output_stub : lazy_metadata.lazy_output_stubs) {
      if (output_stub != nullptr) {
        stub::FlattenStubNode(output_stub, &entry->output_stubs);
      }
    }
  }
  for (const auto &input_ref : lazy_metadata.lazy_direct_input_tensors) {
    const auto input = input_ref.lock();
    if (input == nullptr) {
      continue;
    }
    const auto resource_id = static_cast<uint64_t>(input->id());
    entry->frontend_input_bindings.push_back(FrontendTensorBinding{resource_id, input});
    const auto iter = tensor_refs_.find(resource_id);
    if (iter == tensor_refs_.end() || iter->second.expired()) {
      tensor_refs_[resource_id] = input;
    }
  }
}

bool LazySchedulerReplayHandle::CapturePyBoostTask(const PyboostOpRunInfoPtr &op_run_info,
                                                   const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
                                                   const std::function<void()> &set_exception_func) {
  if (!capture_open_.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing || !EnsureOwnerThread() || op_run_info == nullptr) {
    return false;
  }
  if (op_run_info->requires_grad) {
    gradient_capture_.store(true, std::memory_order_release);
  }
  auto &lazy_metadata = *op_run_info->EnsureLazySchedulerMetadata();
  lazy_metadata.lazy_replay_supported = false;
  lazy_metadata.lazy_replay_capture_id = SIZE_MAX;
  lazy_metadata.lazy_replay_handle.reset();
  if (!IsReplayCapturable(op_run_info)) {
    if (op_run_info->requires_grad) {
      requires_backend_replay_ = true;
      if (captured_device_target_ == device::DeviceType::kUnknown) {
        captured_device_target_ = op_run_info->device_target;
      }
    }
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] skip frontend capture for op"
                   << ", op=" << GetReplayOpName(op_run_info) << ", requires_grad=" << op_run_info->requires_grad
                   << ", output_stub_count=" << lazy_metadata.lazy_output_stub_count;
    }
    return false;
  }
  if (captured_device_target_ == device::DeviceType::kUnknown) {
    captured_device_target_ = op_run_info->device_target;
  } else if (captured_device_target_ != op_run_info->device_target) {
    MarkUnsupported("captured replay queue spans multiple device targets");
    return false;
  }
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.op_name = GetReplayOpName(op_run_info);
  const auto &prim = op_run_info->op_prim;
  entry.has_unscoped_side_effect =
    prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
  const bool pure_graph_view = prim->graph_view_prim() && !prim->inplace_prim() && !entry.has_unscoped_side_effect;
  entry.writes_mutable_resources =
    prim->inplace_prim() || (prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) && !pure_graph_view);
  entry.profile_known = lazy_metadata.lazy_cost_known;
  entry.device_replay_host_us = lazy_metadata.lazy_cpu_us;
  entry.device_us = lazy_metadata.lazy_npu_us;
  entry.frontend_task = std::make_shared<CapturedPyboostReplayTask>(run_func, set_exception_func, op_run_info);
  entry.symint_bindings = op_run_info->symint_bindings;
  entry.frontend_task->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
  entry.input_stubs = lazy_metadata.lazy_input_stubs;
  CaptureFrontendBindings(op_run_info, &entry);
  replay_queue_.push_back(entry);
  lazy_metadata.lazy_replay_supported = true;
  if (op_run_info->symint_bindings != nullptr) {
    symint_frontend_entries_.insert(entry.capture_id);
  }
  lazy_metadata.lazy_replay_capture_id = entry.capture_id;
  lazy_metadata.lazy_replay_handle = shared_from_this();
  return true;
}

bool LazySchedulerReplayHandle::RejectBackendCapture(size_t capture_id, bool can_upgrade_frontend,
                                                     const std::string &reason) {
  if (can_upgrade_frontend) {
    auto &entry = replay_queue_[capture_id];
    entry.backend_capture_failed = true;
    entry.backend_tasks.clear();
  } else {
    DisableBackendReplay(reason);
  }
  return false;
}

bool LazySchedulerReplayHandle::CaptureBackendDeviceTarget(const PyboostOpRunInfoPtr &op_run_info, size_t capture_id,
                                                           bool can_upgrade_frontend) {
  if (op_run_info != nullptr) {
    if (captured_device_target_ == device::DeviceType::kUnknown) {
      captured_device_target_ = op_run_info->device_target;
    } else if (captured_device_target_ != op_run_info->device_target) {
      return RejectBackendCapture(capture_id, can_upgrade_frontend,
                                  "captured backend replay queue spans multiple device targets");
    }
    requires_backend_replay_ = true;
  } else {
    requires_backend_replay_ = true;
    if (captured_device_target_ == device::DeviceType::kUnknown) {
      auto ms_context = MsContext::GetInstance();
      if (ms_context != nullptr) {
        captured_device_target_ = device::GetDeviceTypeByName(ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
      }
    }
  }
  return true;
}

void LazySchedulerReplayHandle::RetainExternalBackendInputs(const BackendDispatchMetadata &dispatch_meta) {
  // A compact persistent closure owns allocation-free descriptors. Preserve
  // the real Tensor only when its logical resource has no producer in the
  // captured queue; otherwise the producer's compact output descriptor is
  // rebound at replay. This keeps implicit scalar operands alive without
  // restoring the activation-retention chain that compaction removes.
  for (const auto &input : dispatch_meta.input_tensors) {
    if (captured_produced_resource_ids_.count(input.resource_id) != 0 ||
        external_input_tensors_.count(input.resource_id) != 0) {
      continue;
    }
    const auto tensor = input.tensor.lock();
    if (tensor != nullptr) {
      external_input_tensors_.emplace(input.resource_id, tensor);
      tensor_refs_[input.resource_id] = tensor;
    }
  }
}

void LazySchedulerReplayHandle::CaptureBackendEffects(const BackendDispatchMetadata &dispatch_meta,
                                                      ReplayQueueEntry *entry) {
  const bool pure_view_alias = dispatch_meta.is_view && !dispatch_meta.is_inplace && !dispatch_meta.has_unknown_risk;
  const bool observable_side_effect = dispatch_meta.has_side_effect && !pure_view_alias;
  entry->has_unscoped_side_effect =
    entry->has_unscoped_side_effect || (observable_side_effect && dispatch_meta.write_resources.empty());
  entry->writes_mutable_resources =
    entry->writes_mutable_resources || observable_side_effect || dispatch_meta.is_inplace;
  if (observable_side_effect || dispatch_meta.is_inplace) {
    if (dispatch_meta.output_tensors.empty()) {
      entry->mutation_resources.insert(dispatch_meta.write_resources.begin(), dispatch_meta.write_resources.end());
    } else {
      for (const auto &output : dispatch_meta.output_tensors) {
        entry->mutation_resources.insert(output.resource_id);
      }
    }
  }
}

void LazySchedulerReplayHandle::RetainBackendViewOutputs(const BackendDispatchMetadata &persistent_dispatch_meta,
                                                         ReplayQueueEntry *entry) {
  if (persistent_dispatch_meta.is_view) {
    for (const auto &output : persistent_dispatch_meta.output_tensors) {
      const auto tensor = output.tensor.lock();
      if (tensor != nullptr) {
        entry->retained_view_outputs.push_back(tensor);
      }
    }
  }
}

bool LazySchedulerReplayHandle::AttachBackendTaskToFrontendEntry(
  size_t capture_id, const BackendDispatchMetadata &dispatch_meta,
  const std::shared_ptr<runtime::PyBoostDeviceTask> &persistent_task) {
  const auto &persistent_dispatch_meta = persistent_task->dispatch_meta();
  auto &entry = replay_queue_[capture_id];
  if (entry.backend_capture_failed || entry.capture_finalized) {
    return false;
  }
  const bool first_backend_task = entry.backend_tasks.empty();
  CaptureBackendEffects(dispatch_meta, &entry);
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  if (entry.input_metadata.empty()) {
    entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_, false);
  }
  if (!persistent_dispatch_meta.output_tensors.empty()) {
    entry.output_metadata = ConvertReplayTensorMetadata(persistent_dispatch_meta.output_tensors, &tensor_refs_, true);
  }
  RetainBackendViewOutputs(persistent_dispatch_meta, &entry);
  entry.backend_shape_specializable = first_backend_task
                                        ? !dispatch_meta.shape_value_dependent
                                        : entry.backend_shape_specializable && !dispatch_meta.shape_value_dependent;
  return true;
}

bool LazySchedulerReplayHandle::CaptureStandaloneBackendEntry(
  const PyboostOpRunInfoPtr &op_run_info, const PyboostLazySchedulerMetadata *lazy_metadata,
  const BackendDispatchMetadata &dispatch_meta, const std::shared_ptr<runtime::PyBoostDeviceTask> &persistent_task) {
  const auto &persistent_dispatch_meta = persistent_task->dispatch_meta();
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.op_name = GetReplayOpName(op_run_info);
  if (entry.op_name == "Unknown" && !dispatch_meta.op_name.empty()) {
    entry.op_name = dispatch_meta.op_name;
  }
  if (lazy_metadata != nullptr) {
    entry.profile_known = lazy_metadata->lazy_cost_known;
    entry.device_replay_host_us = lazy_metadata->lazy_cpu_us;
    entry.device_us = lazy_metadata->lazy_npu_us;
  }
  CaptureBackendEffects(dispatch_meta, &entry);
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_, false);
  entry.output_metadata =
    ConvertReplayTensorMetadata(persistent_task->dispatch_meta().output_tensors, &tensor_refs_, true);
  RetainBackendViewOutputs(persistent_dispatch_meta, &entry);
  entry.backend_shape_specializable = !dispatch_meta.shape_value_dependent;
  for (const auto &output : persistent_dispatch_meta.output_tensors) {
    captured_produced_resource_ids_.insert(output.resource_id);
    if (persistent_dispatch_meta.uses_compact_replay_descriptors) {
      const auto descriptor = output.tensor.lock();
      if (descriptor != nullptr) {
        produced_tensor_descriptors_[output.resource_id] = descriptor;
        tensor_refs_[output.resource_id] = descriptor;
      }
    }
  }
  replay_queue_.push_back(entry);
  return true;
}

bool LazySchedulerReplayHandle::CaptureBackendTask(const PyboostOpRunInfoPtr &op_run_info,
                                                   const std::shared_ptr<runtime::PyBoostDeviceTask> &task) {
  if (!capture_open_.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing || !backend_replay_available_ || task == nullptr) {
    return false;
  }
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  const size_t capture_id = lazy_metadata == nullptr ? SIZE_MAX : lazy_metadata->lazy_replay_capture_id;
  const bool can_upgrade_frontend =
    lazy_metadata != nullptr && lazy_metadata->lazy_replay_supported && capture_id < replay_queue_.size();
  const auto &dispatch_meta = task->dispatch_meta();
  if (!dispatch_meta.backend_replay_supported) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] backend task has no replay dispatch meta"
                   << ", op=" << GetReplayOpName(op_run_info)
                   << ", backend_replay_supported=" << dispatch_meta.backend_replay_supported
                   << ", has_side_effect=" << dispatch_meta.has_side_effect
                   << ", has_inplace_or_view=" << dispatch_meta.has_inplace_or_view
                   << ", has_unknown_risk=" << dispatch_meta.has_unknown_risk
                   << ", read_resources=" << dispatch_meta.read_resources.size()
                   << ", write_resources=" << dispatch_meta.write_resources.size();
    }
    if (!can_upgrade_frontend) requires_backend_replay_ = true;
    return RejectBackendCapture(capture_id, can_upgrade_frontend,
                                "captured backend device task does not expose reusable dispatch metadata");
  }
  if (!CaptureBackendDeviceTarget(op_run_info, capture_id, can_upgrade_frontend)) return false;
  const auto persistent_task = task->ClonePersistent();
  if (persistent_task == nullptr) {
    return RejectBackendCapture(capture_id, can_upgrade_frontend, "captured backend device task is not reusable");
  }
  RememberCaptureAddresses(dispatch_meta, persistent_task->dispatch_meta());
  RetainExternalBackendInputs(dispatch_meta);
  if (can_upgrade_frontend) {
    return AttachBackendTaskToFrontendEntry(capture_id, dispatch_meta, persistent_task);
  }
  return CaptureStandaloneBackendEntry(op_run_info, lazy_metadata, dispatch_meta, persistent_task);
}

void LazySchedulerReplayHandle::MarkFrontendIdentity(const PyboostOpRunInfoPtr &op_run_info, uint64_t input_resource) {
  if (!capture_open_.load(std::memory_order_acquire) || op_run_info == nullptr || op_run_info->requires_grad) return;
  const auto *metadata = op_run_info->lazy_scheduler_metadata.get();
  if (metadata == nullptr || !metadata->lazy_replay_supported) return;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing || metadata->lazy_replay_capture_id >= replay_queue_.size()) return;
  auto &entry = replay_queue_[metadata->lazy_replay_capture_id];
  entry.shape_invariant_identity = true;
  entry.identity_input_resource_id = input_resource;
}

bool LazySchedulerReplayHandle::IsReadOnlyEmbeddingEntry(const ReplayQueueEntry &entry) {
  return entry.op_name == "Embedding" && !entry.has_unscoped_side_effect &&
         std::all_of(entry.backend_tasks.begin(), entry.backend_tasks.end(), [](const auto &task) {
           const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
           return pyboost_task != nullptr && pyboost_task->dispatch_meta().op_name == "Embedding" &&
                  !pyboost_task->dispatch_meta().has_side_effect && !pyboost_task->dispatch_meta().is_inplace;
         });
}

void LazySchedulerReplayHandle::PublishCapturedBackendOutputs(const ReplayQueueEntry &entry) {
  // Publish producers only after every task in the PyBoost scope has been
  // observed. A partially captured entry may clear its backend task list; if
  // its outputs were published earlier, downstream inputs would be mistaken
  // for compact-produced resources with no surviving descriptor owner.
  for (const auto &backend_task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
    if (pyboost_task == nullptr) {
      continue;
    }
    const auto &meta = pyboost_task->dispatch_meta();
    for (const auto &output : meta.output_tensors) {
      captured_produced_resource_ids_.insert(output.resource_id);
      if (meta.uses_compact_replay_descriptors) {
        const auto descriptor = output.tensor.lock();
        if (descriptor != nullptr) {
          produced_tensor_descriptors_[output.resource_id] = descriptor;
          tensor_refs_[output.resource_id] = descriptor;
        }
      }
    }
  }
}

bool LazySchedulerReplayHandle::RequiresFrontendFallback(const ReplayQueueEntry &entry) {
  bool requires_frontend_fallback = !entry.backend_shape_specializable;
  for (const auto &task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
    if (pyboost_task == nullptr) return true;
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    const bool compact_view = dispatch_meta.is_view && dispatch_meta.uses_compact_replay_descriptors;
    requires_frontend_fallback = requires_frontend_fallback || dispatch_meta.shape_value_dependent ||
                                 (dispatch_meta.has_side_effect && !compact_view) || dispatch_meta.is_inplace ||
                                 (dispatch_meta.is_view && !dispatch_meta.uses_compact_replay_descriptors);
  }
  return requires_frontend_fallback;
}

void LazySchedulerReplayHandle::ReleaseIntraOpCapturedInputs(const ReplayQueueEntry &entry) {
  if (symint_enabled_ || (retain_device_buffers_requested_ && !IsGradientCapture())) {
    // An implicit cast can produce an operand consumed by a later task in
    // this same operator scope. Producer publication waits for finalization,
    // so the consumer initially retained it as a possible external constant.
    // Once the complete scope is known, drop that capture allocation. Inputs
    // read before their first write (including inplace roots) stay protected.
    for (const auto resource : IntraOpProducedInputs(entry.backend_tasks)) {
      if (static_input_resource_ids_.count(resource) == 0) external_input_tensors_.erase(resource);
    }
  }
}

void LazySchedulerReplayHandle::FinalizePyBoostCapture(const PyboostOpRunInfoPtr &op_run_info) {
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (!capture_open_.load(std::memory_order_acquire) || lazy_metadata == nullptr ||
      !lazy_metadata->lazy_replay_supported) {
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  const auto capture_id = lazy_metadata->lazy_replay_capture_id;
  if (state_ != State::kCapturing || capture_id >= replay_queue_.size()) {
    return;
  }
  auto &entry = replay_queue_[capture_id];
  if (entry.capture_finalized) {
    return;
  }
  entry.capture_finalized = true;
  if (entry.backend_capture_failed || entry.backend_tasks.empty()) {
    entry.backend_tasks.clear();
    entry.backend_shape_specializable = false;
    return;
  }

  // BuildDispatchMeta can prove the Ascend Embedding max_norm=None branch is
  // read-only. Clear the umbrella primitive's memory label only if every
  // captured task carries that proof; renorm and unknown/host effects remain
  // conservative. This also avoids unnecessary shape prechecks behind a
  // weight mutation that never occurs in this branch.
  if (IsReadOnlyEmbeddingEntry(entry)) {
    entry.writes_mutable_resources = false;
    entry.mutation_resources.clear();
  }

  PublishCapturedBackendOutputs(entry);

  ReleaseIntraOpCapturedInputs(entry);

  // Dynamic-shape, side-effect, and aliasing operators can require the
  // Frontend path even when a reusable Device task was captured.  In
  // particular, a value-dependent output cannot be rebound to the captured
  // Device output, while view/in-place semantics may require the Frontend
  // bridge to publish a fresh alias.  Keep the fallback for those entries.
  const bool requires_frontend_fallback = RequiresFrontendFallback(entry);
  if (requires_frontend_fallback || enable_compatible_frontend_replay_ || frontend_replay_only_ ||
      symint_frontend_entries_.count(capture_id) != 0) {
    return;
  }

  // A validated persistent Device task is the compact replay descriptor for
  // this operator. The generated Frontend closure captures every argument and
  // promise strongly; retaining it (and the per-entry StubNodes) would keep
  // the whole eager activation chain alive until FinishCapture. Device-only
  // replay is shape guarded and automatically recaptures if the boundary no
  // longer validates, so shed that heavyweight fallback as soon as all tasks
  // in the operator scope have been observed.
  entry.frontend_task = nullptr;
  entry.frontend_input_bindings.clear();
  entry.input_stubs.clear();
  entry.output_stubs.clear();
}

void LazySchedulerReplayHandle::BindLegacyFrontendInput(const ValuePtr &value, ReplayQueueEntry *entry) {
  if (value->isa<stub::StubNode>()) {
    stub::FlattenStubNode(value->cast<stub::StubNodePtr>(), &entry->input_stubs);
  } else if (value->isa<tensor::Tensor>()) {
    const auto tensor = value->cast<tensor::TensorPtr>();
    const auto resource = static_cast<uint64_t>(tensor->id());
    entry->frontend_input_bindings.push_back(FrontendTensorBinding{resource, tensor});
    const auto iter = tensor_refs_.find(resource);
    if (iter == tensor_refs_.end() || iter->second.expired()) tensor_refs_[resource] = tensor;
  } else if (value->isa<ValueSequence>()) {
    for (const auto &item : value->cast<ValueSequencePtr>()->value()) BindLegacyFrontendInput(item, entry);
  }
}

bool LazySchedulerReplayHandle::IsLegacyFrontendReplayPrimitive(const PrimitivePtr &prim) {
  return !(prim == nullptr || prim->inplace_prim() || prim->graph_view_prim() ||
           prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN) ||
           prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM));
}

bool LazySchedulerReplayHandle::CaptureLegacyFrontendTask(
  const FrontendOpRunInfoPtr &op_run_info, const std::function<void(const FrontendOpRunInfoPtr &)> &run_func) {
  if (!capture_open_.load(std::memory_order_acquire) || !symint_enabled_) return false;
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing || !EnsureOwnerThread() || op_run_info == nullptr || !run_func ||
      op_run_info->requires_grad || op_run_info->stub_output == nullptr) {
    return false;
  }
  const auto capture_id = op_run_info->base_op_run_info.lazy_replay_capture_id;
  if (capture_id != SIZE_MAX) {
    // Complete metadata after the synchronous call. VM aliases have no
    // backend dispatch from which to recover their output resource identity.
    auto &entry = replay_queue_.at(capture_id);
    if (entry.output_metadata.empty() && op_run_info->real_out != nullptr) {
      AppendReplayTensorMetadata(op_run_info->real_out, &entry.output_metadata, &tensor_refs_);
      for (const auto &output : entry.output_metadata) captured_produced_resource_ids_.insert(output.resource_id);
    }
    return true;
  }
  const auto &prim = op_run_info->op_grad_info->op_prim;
  if (!IsLegacyFrontendReplayPrimitive(prim)) return false;
  if (captured_device_target_ == device::DeviceType::kUnknown) {
    captured_device_target_ = op_run_info->base_op_run_info.device_target;
  } else if (captured_device_target_ != op_run_info->base_op_run_info.device_target) {
    MarkUnsupported("captured legacy Frontend spans multiple device targets");
    return false;
  }
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.op_name = op_run_info->base_op_run_info.op_name;
  entry.frontend_task = std::make_shared<CapturedLegacyReplayTask>(run_func, op_run_info);
  entry.frontend_task->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
  stub::FlattenStubNode(op_run_info->stub_output, &entry.output_stubs);
  for (const auto &input : op_run_info->op_grad_info->input_value) {
    BindLegacyFrontendInput(input, &entry);
    AppendReplayTensorMetadata(input, &entry.input_metadata, &tensor_refs_, false);
  }
  op_run_info->base_op_run_info.lazy_replay_capture_id = entry.capture_id;
  replay_queue_.push_back(std::move(entry));
  return true;
}

void LazySchedulerReplayHandle::CaptureLegacyBackendMetadata(
  const session::BackendOpRunInfoPtr &op_run_info, const std::shared_ptr<runtime::DeviceOpRunTask> &persistent_task,
  ReplayQueueEntry *entry) {
  entry->op_name = GetReplayOpName(op_run_info);
  const auto &prim = op_run_info->op_prim;
  if (prim != nullptr) {
    entry->has_unscoped_side_effect =
      prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
    const bool pure_graph_view = prim->graph_view_prim() && !prim->inplace_prim() && !entry->has_unscoped_side_effect;
    entry->writes_mutable_resources =
      prim->inplace_prim() || (prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) && !pure_graph_view);
  }
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry->backend_tasks.push_back(persistent_task);
  for (const auto &input : op_run_info->base_op_run_info.expanded_input_values) {
    // A preceding compact PyBoost producer already owns the authoritative
    // replay descriptor for this resource. Preserve that binding instead of
    // replacing it with the legacy task's capture-time Tensor wrapper.
    AppendReplayTensorMetadata(input, &entry->input_metadata, &tensor_refs_, false);
  }
  for (const auto &output : op_run_info->base_op_run_info.output_tensors) {
    AppendReplayTensorMetadata(output, &entry->output_metadata, &tensor_refs_);
  }
  if (entry->writes_mutable_resources) {
    const auto &mutation_metadata = entry->output_metadata.empty() ? entry->input_metadata : entry->output_metadata;
    for (const auto &item : mutation_metadata) {
      entry->mutation_resources.insert(item.resource_id);
    }
  }
  for (const auto &output : entry->output_metadata) {
    captured_produced_resource_ids_.insert(output.resource_id);
  }
  entry->backend_shape_specializable =
    !op_run_info->base_op_run_info.has_dynamic_output && !op_run_info->base_op_run_info.use_dynamic_shape_process;
  runtime::LazySchedulerCostRegistry::OpCost cost;
  if (LookupLegacyAclGraphCost(entry->op_name, entry->input_metadata, &cost)) {
    entry->profile_known = true;
    entry->device_replay_host_us = cost.cpu_us;
    entry->device_us = cost.npu_us;
  }
}

bool LazySchedulerReplayHandle::CaptureBackendTask(const std::shared_ptr<runtime::DeviceOpRunTask> &task) {
  if (!capture_open_.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing || !backend_replay_available_ || task == nullptr || task->context() == nullptr) {
    return false;
  }
  const auto &op_run_info = task->context()->op_run_info();
  if (op_run_info == nullptr) {
    return false;
  }
  if (captured_device_target_ == device::DeviceType::kUnknown) {
    captured_device_target_ = op_run_info->base_op_run_info.device_target;
  } else if (captured_device_target_ != op_run_info->base_op_run_info.device_target) {
    DisableBackendReplay("captured backend replay queue spans multiple device targets");
    return false;
  }
  const auto persistent_task = task->ClonePersistent();
  if (persistent_task == nullptr) {
    DisableBackendReplay("captured backend op task is not reusable");
    return false;
  }
  const auto frontend_id = op_run_info->base_op_run_info.lazy_replay_capture_id;
  const bool has_frontend =
    frontend_id < replay_queue_.size() &&
    std::dynamic_pointer_cast<CapturedLegacyReplayTask>(replay_queue_[frontend_id].frontend_task) != nullptr;
  ReplayQueueEntry standalone_entry;
  auto &entry = has_frontend ? replay_queue_[frontend_id] : standalone_entry;
  if (!has_frontend) entry.capture_id = replay_queue_.size();
  if (has_frontend && entry.backend_tasks.empty()) entry.input_metadata.clear();
  CaptureLegacyBackendMetadata(op_run_info, persistent_task, &entry);
  if (!has_frontend) {
    replay_queue_.push_back(entry);
    requires_backend_replay_ = true;
  }
  return true;
}

uint64_t LazySchedulerReplayHandle::RegisterSymIntTensor(const py::object &object) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!symint_enabled_ || state_ != State::kCapturing || !EnsureOwnerThread()) {
    throw py::value_error("SymInt Tensor registration requires an enabled owner capture");
  }
  std::vector<stub::StubNodePtr> stubs;
  FlattenStubNodesFromPyObject(object, &stubs);
  const auto tensor = tensor::ConvertToTensor(object);
  if (tensor == nullptr) throw py::type_error("SymInt source must be a Tensor");
  const auto resource = static_cast<uint64_t>(tensor->id());
  if (stubs.empty()) {
    // Legacy APIs return materialized Python Tensors. Their replay promise is
    // owned by the queue, not attached to that Python wrapper.
    for (const auto &entry : replay_queue_) {
      for (size_t index = 0; index < entry.output_metadata.size() && index < entry.output_stubs.size(); ++index) {
        if (entry.output_metadata[index].resource_id == resource) {
          stubs = {entry.output_stubs[index]};
          break;
        }
      }
      if (!stubs.empty()) break;
    }
  }
  if (symint_sources_.count(resource) == 0) {
    symint_sources_.emplace(resource, std::make_shared<ReplaySymIntSource>(
                                        ReplaySymIntSource{tensor, stubs.size() == 1 ? stubs[0] : nullptr}));
    if (stubs.size() == 1) symint_retained_stubs_.insert(stubs[0].get());
  }
  return resource;
}

void LazySchedulerReplayHandle::RecordSymIntGuard(const py::tuple &records, int64_t expected) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!symint_enabled_ || state_ != State::kCapturing || !EnsureOwnerThread()) {
    throw py::value_error("SymInt guard registration requires an enabled owner capture");
  }
  ReplaySymIntExpr expression(records);
  for (const auto resource : expression.resources()) {
    if (symint_sources_.count(resource) == 0) throw py::value_error("Unregistered SymInt guard resource");
  }
  symint_guards_[replay_queue_.size()].push_back(SymIntGuard{std::move(expression), expected});
}

bool LazySchedulerReplayHandle::ValidateSymIntGuards(size_t boundary) {
  const auto iter = symint_guards_.find(boundary);
  if (iter == symint_guards_.end()) return true;
  for (const auto &guard : iter->second) {
    std::unordered_map<uint64_t, ShapeVector> shapes;
    for (const auto resource : guard.expression.resources()) {
      shapes.emplace(resource, symint_sources_.at(resource)->Shape());
    }
    if (guard.expression.Evaluate(shapes) != guard.expected) {
      last_invalid_reason_ = "Python SymInt guard changed; recapture is required";
      return false;
    }
  }
  return true;
}

void LazySchedulerReplayHandle::RecordPythonShapeGuard(const tensor::TensorPtr &tensor, int64_t dim, int64_t expected) {
  if (!capture_open_.load(std::memory_order_acquire) || tensor == nullptr) {
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing) {
    return;
  }
  const auto &shape = tensor->shape();
  const bool guards_rank = dim == -1;
  if (dim < -1 || (guards_rank && static_cast<int64_t>(shape.size()) != expected) ||
      (!guards_rank && (static_cast<size_t>(dim) >= shape.size() || shape[static_cast<size_t>(dim)] != expected))) {
    return;
  }
  const auto resource_id = static_cast<uint64_t>(tensor->id());
  auto &resource_guards = python_shape_guards_by_resource_[resource_id];
  const auto duplicate =
    std::any_of(resource_guards.begin(), resource_guards.end(),
                [dim, expected](const auto &guard) { return guard.dim == dim && guard.expected == expected; });
  if (!duplicate) {
    const PythonShapeGuard guard{resource_id, dim, expected};
    python_shape_guards_.push_back(guard);
    resource_guards.push_back(guard);
    // A compact producer may already own the authoritative replay descriptor
    // for this logical resource.  Do not replace it with the Python-visible
    // eager wrapper: that wrapper can die when the captured callable returns,
    // leaving downstream Device bindings with an expired weak reference.
    const auto ref_iter = tensor_refs_.find(resource_id);
    if (ref_iter == tensor_refs_.end() || ref_iter->second.expired()) {
      tensor_refs_[resource_id] = tensor;
    }
  }
}

void LazySchedulerReplayHandle::MarkBackendUnsupported(const std::string &reason) {
  if (!capture_open_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing) {
    return;
  }
  DisableBackendReplay(reason);
}

void LazySchedulerReplayHandle::MarkUnsupported(const std::string &reason) {
  if (!capture_open_.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing) {
    return;
  }
  state_ = State::kInvalid;
  DisableFrontendReplay(reason);
  DisableBackendReplay(reason);
  last_invalid_reason_ = reason;
}

bool LazySchedulerReplayHandle::EnsureOwnerThread() {
  if (owner_thread_ == std::thread::id{}) {
    owner_thread_ = std::this_thread::get_id();
    return true;
  }
  if (owner_thread_ == std::this_thread::get_id()) {
    return true;
  }
  last_invalid_reason_ = "true lazy-scheduler replay only supports the capture thread";
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] owner-thread mismatch"
                 << ", reason=" << last_invalid_reason_;
  }
  return false;
}

void LazySchedulerReplayHandle::SetReplayOrderOverride(const std::vector<size_t> &order) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kIdle || !replay_reorder_enabled_) {
    throw std::invalid_argument("An explicit replay order requires reorder enabled and a fresh capture handle");
  }
  replay_order_override_ = order;
}

void LazySchedulerReplayHandle::SetRetainDeviceBuffers(bool enabled) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kIdle) {
    throw std::invalid_argument("Device buffer retention must be configured on a fresh capture handle");
  }
  retain_device_buffers_requested_ = enabled;
}

void LazySchedulerReplayHandle::SetInlineDeviceDispatch(bool enabled) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kIdle ||
      (enabled && (!retain_device_buffers_requested_ || streamed_device_dispatch_requested_))) {
    throw std::invalid_argument("Inline Device dispatch requires buffer retention on a fresh capture handle");
  }
  inline_device_dispatch_requested_ = enabled;
}

void LazySchedulerReplayHandle::SetStreamedDeviceDispatch(bool enabled) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kIdle || (enabled && (!retain_device_buffers_requested_ || inline_device_dispatch_requested_))) {
    throw std::invalid_argument("Streamed Device dispatch requires buffer retention on a fresh capture handle");
  }
  streamed_device_dispatch_requested_ = enabled;
}

bool LazySchedulerReplayHandle::CollectRetainedOutput(const ReplayTensorMetadata &output,
                                                      std::unordered_map<uint64_t, size_t> *group_bytes,
                                                      std::unordered_set<uint64_t> *resources) {
  if (protected_lifetime_resource_ids_.count(output.resource_id) != 0) return true;
  const auto found = runtime_tensors_.find(output.resource_id);
  if (found == runtime_tensors_.end() || found->second == nullptr || found->second->device_address() == nullptr) {
    retained_device_buffer_reason_ = "captured output descriptor is unavailable";
    return false;
  }
  const auto aliases = storage_aliases_.find(output.resource_id);
  const auto group = aliases == storage_aliases_.end() || aliases->second.empty()
                       ? output.resource_id
                       : *std::min_element(aliases->second.begin(), aliases->second.end());
  const auto bytes = std::max(ReplayTensorBytes(output), found->second->device_address()->GetSize());
  (*group_bytes)[group] = std::max((*group_bytes)[group], bytes);
  resources->insert(output.resource_id);
  if (aliases != storage_aliases_.end()) resources->insert(aliases->second.begin(), aliases->second.end());
  return true;
}

bool LazySchedulerReplayHandle::SupportsBufferRetention(const BackendDispatchMetadata &meta) {
  const bool pure_view = meta.is_view && !meta.is_inplace && !meta.has_unknown_risk;
  return !(!meta.backend_replay_supported || !meta.has_valid_resources || meta.has_unknown_risk ||
           meta.shape_value_dependent || meta.is_inplace || (meta.has_side_effect && !pure_view) ||
           (meta.has_inplace_or_view && !pure_view) || meta.default_stream_id != kDefaultStreamIndex);
}

void LazySchedulerReplayHandle::ApplyDeviceBufferRetention(const std::unordered_set<uint64_t> &resources,
                                                           size_t candidate_bytes) {
  retained_device_resources_.assign(resources.begin(), resources.end());
  retained_device_buffer_bytes_ = candidate_bytes;
  protected_lifetime_resource_ids_.insert(resources.begin(), resources.end());
  for (auto &action : release_after_entry_) {
    action.resource_ids.erase(std::remove_if(action.resource_ids.begin(), action.resource_ids.end(),
                                             [&resources](uint64_t id) { return resources.count(id) != 0; }),
                              action.resource_ids.end());
    // Payloads were compiled before the retention decision. Rebuild them so
    // no queued last-use action can clear an allocation now owned by the plan.
    action.compiled_payload = nullptr;
  }
  CompileDeviceReleasePayloads();
  retained_device_buffers_active_ = true;
  retained_no_release_actions_ = std::all_of(release_after_entry_.begin(), release_after_entry_.end(),
                                             [](const auto &action) { return action.empty(); });
  retained_device_buffer_reason_ = "budgeted static intermediate buffers retained across Device replay";
  CompileDeviceRegionDtypeGuards();
  cached_device_plan_structure_bytes_ = 0;
  cached_aclgraph_pinned_device_bytes_.reset();
}

void LazySchedulerReplayHandle::CompileDeviceBufferRetention() {
  if (!retain_device_buffers_requested_) return;
  retained_device_buffer_reason_ = "requires pure, exact-shape Device inference without ACLGraph";
  if (!device_batch_eligible_ || symint_enabled_ || enable_aclgraph_lowering_ || IsGradientCapture()) return;
  std::unordered_map<uint64_t, size_t> group_bytes;
  std::unordered_set<uint64_t> resources;
  for (const auto &entry : replay_queue_) {
    for (const auto &task : entry.backend_tasks) {
      const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      if (pyboost == nullptr) {
        retained_device_buffer_reason_ = "legacy task lacks the required tensor-resource contract";
        return;
      }
      const auto &meta = pyboost->dispatch_meta();
      // Both compact and ordinary persistent PyBoost closures have stable
      // descriptor ownership in a precompiled Device plan. Compaction controls
      // capture-time memory retention, not whether replay may reuse a buffer.
      if (!SupportsBufferRetention(meta)) {
        retained_device_buffer_reason_ = "task has an unsafe effect, alias, shape or stream contract";
        return;
      }
      // A composite primitive can own temporary task outputs not exposed by
      // its formal output list (for example Dense's transposed weight).
      // Count and protect them, rather than treating them as external constants.
      for (const auto &output : meta.output_tensors) {
        if (!CollectRetainedOutput(ReplayTensorMetadata{output.resource_id, output.shape, output.dtype}, &group_bytes,
                                   &resources))
          return;
      }
    }
    for (const auto &output : entry.output_metadata) {
      if (!CollectRetainedOutput(output, &group_bytes, &resources)) return;
    }
  }
  const auto add = [](size_t left, size_t right) {
    return right > std::numeric_limits<size_t>::max() - left ? std::numeric_limits<size_t>::max() : left + right;
  };
  size_t candidate_bytes = 0;
  for (const auto &group : group_bytes) candidate_bytes = add(candidate_bytes, group.second);
  // Include a conservative allowance for the new resource vector/set nodes.
  const size_t resource_overhead = resources.size() > std::numeric_limits<size_t>::max() / 128
                                     ? std::numeric_limits<size_t>::max()
                                     : resources.size() * 128;
  if (!FitsAclGraphPlanBudget(add(EstimatedPlanBytes(), resource_overhead), 0, candidate_bytes, captured_output_bytes_,
                              plan_cache_budget_bytes_)) {
    retained_device_buffer_reason_ = "retained buffers would exceed the estimated plan-cache budget";
    return;
  }
  if (resources.empty()) {
    retained_device_buffer_reason_ = "no unprotected intermediate buffers to retain";
    return;
  }
  ApplyDeviceBufferRetention(resources, candidate_bytes);
}

void LazySchedulerReplayHandle::CompileDeviceRegionDtypeGuards() {
  for (auto &region : cached_device_regions_) {
    region.exact_dtypes.clear();
    for (const auto &input : region.boundary_inputs) {
      const auto found = runtime_tensors_.find(input.resource_id);
      if (found == runtime_tensors_.end() || found->second == nullptr ||
          NormalizeReplayInputDtype(found->second->Dtype()) != input.dtype) {
        region.exact_dtypes.clear();
        break;
      }
      region.exact_dtypes.push_back(found->second->data_type());
    }
  }
  cached_device_plan_structure_bytes_ = 0;
}

uint64_t LazySchedulerReplayHandle::StorageAliasGroup(uint64_t resource) const {
  const auto aliases = storage_aliases_.find(resource);
  return aliases == storage_aliases_.end() || aliases->second.empty()
           ? resource
           : *std::min_element(aliases->second.begin(), aliases->second.end());
}

ReplayScheduleNode LazySchedulerReplayHandle::BuildReplayScheduleNode(const ReplayQueueEntry &entry) const {
  ReplayScheduleNode node;
  node.name = entry.op_name;
  node.cost_known = entry.profile_known || entry.device_identity_bridge;
  // Legacy CPU totals are only coalesced-lane candidate hints. Stage-specific
  // profiles can refine the three-lane model without changing dependency legality.
  node.host_us = {0.0, entry.device_replay_host_us, 0.0};
  node.device_us = entry.device_us;
  if (!node.cost_known) {
    // Explicit capture preserves source order without online cost ranking.
    // Resolve exact offline cost signatures independently for replay planning.
    runtime::LazySchedulerCostRegistry::OpCost cost;
    if (LookupReplayOpCost(entry.op_name, entry.input_metadata, &cost)) {
      node.cost_known = true;
      node.host_us = {0.0, cost.cpu_us, 0.0};
      node.device_us = cost.npu_us;
    }
  }
  node.fence = entry.has_unscoped_side_effect || entry.writes_mutable_resources || entry.mutates_external_state ||
               !entry.backend_shape_specializable || entry.backend_capture_failed ||
               (entry.backend_tasks.empty() && !entry.device_identity_bridge);
  return node;
}

LazySchedulerReplayHandle::ReplayEntryResources LazySchedulerReplayHandle::CollectReplayEntryResources(
  const ReplayQueueEntry &entry, ReplayScheduleNode *node) {
  ReplayEntryResources resources;
  std::unordered_set<uint64_t> internally_produced;
  for (const auto &metadata : entry.input_metadata) resources.inputs.insert(metadata.resource_id);
  for (const auto &metadata : entry.output_metadata) resources.outputs.insert(metadata.resource_id);
  for (const auto &task : entry.backend_tasks) {
    const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
    if (pyboost == nullptr) {
      // Legacy graph tasks lack a complete per-task alias/effect contract.
      // Keep their source-order boundaries rather than guessing legality.
      node->fence = true;
      continue;
    }
    const auto &meta = pyboost->dispatch_meta();
    node->fence = node->fence || meta.has_unknown_risk || !meta.has_valid_resources;
    for (const auto &input : meta.input_tensors) {
      if (internally_produced.count(input.resource_id) == 0) resources.inputs.insert(input.resource_id);
    }
    for (const auto &output : meta.output_tensors) {
      resources.outputs.insert(output.resource_id);
      internally_produced.insert(output.resource_id);
    }
  }
  const auto intra_op = IntraOpProducedInputs(entry.backend_tasks);
  for (const auto resource : intra_op) resources.inputs.erase(resource);
  return resources;
}

void LazySchedulerReplayHandle::AppendReplayDependencies(const ReplayQueueEntry &entry,
                                                         const ReplayEntryResources &resources, size_t index,
                                                         ReplayDependencyState *dependencies, ReplayScheduleNode node) {
  std::unordered_set<size_t> predecessors;
  std::unordered_set<uint64_t> read_groups;
  for (const auto resource : resources.inputs) {
    const auto producer = dependencies->logical_producers.find(resource);
    if (producer != dependencies->logical_producers.end()) predecessors.insert(producer->second);
    const auto group = StorageAliasGroup(resource);
    read_groups.insert(group);
    const auto writer = dependencies->last_writer.find(group);
    if (writer != dependencies->last_writer.end()) predecessors.insert(writer->second);
  }
  std::unordered_set<uint64_t> write_groups;
  for (const auto resource : resources.outputs) {
    const auto group = StorageAliasGroup(resource);
    // Views and identity bridges create metadata, not a write to aliased
    // tensor data. Exact logical producer edges still order their consumers.
    if (read_groups.count(group) == 0 || entry.writes_mutable_resources) write_groups.insert(group);
  }
  for (const auto resource : entry.mutation_resources) write_groups.insert(StorageAliasGroup(resource));
  for (const auto group : write_groups) {
    const auto writer = dependencies->last_writer.find(group);
    if (writer != dependencies->last_writer.end()) predecessors.insert(writer->second);
    const auto prior_readers = dependencies->readers.find(group);
    if (prior_readers != dependencies->readers.end()) {
      predecessors.insert(prior_readers->second.begin(), prior_readers->second.end());
    }
  }
  node.predecessors.assign(predecessors.begin(), predecessors.end());
  std::sort(node.predecessors.begin(), node.predecessors.end());
  replay_schedule_nodes_.push_back(std::move(node));
  for (const auto group : read_groups) dependencies->readers[group].insert(index);
  for (const auto group : write_groups) {
    dependencies->last_writer[group] = index;
    dependencies->readers[group].clear();
  }
  for (const auto resource : resources.outputs) dependencies->logical_producers[resource] = index;
}

void LazySchedulerReplayHandle::CompileReplaySchedule() {
  if (!replay_reorder_enabled_) {
    if (!replay_order_override_.empty()) throw std::invalid_argument("Explicit replay order requires reorder enabled");
    return;
  }
  if (symint_enabled_ || frontend_replay_only_ || enable_compatible_frontend_replay_ || IsGradientCapture()) {
    replay_reorder_reason_ = "replay reorder currently requires an exact-shape inference plan";
    if (!replay_order_override_.empty()) throw std::invalid_argument(replay_reorder_reason_);
    return;
  }
  ReplayDependencyState dependencies;
  replay_schedule_nodes_.reserve(replay_queue_.size());
  for (size_t index = 0; index < replay_queue_.size(); ++index) {
    const auto &entry = replay_queue_[index];
    auto node = BuildReplayScheduleNode(entry);
    const auto resources = CollectReplayEntryResources(entry, &node);
    AppendReplayDependencies(entry, resources, index, &dependencies, std::move(node));
  }
  replay_schedule_ = BuildReplaySchedule(replay_schedule_nodes_, replay_reorder_window_, replay_order_override_);
  if (replay_schedule_.moved_nodes == 0) {
    replay_reorder_reason_ = replay_order_override_.empty()
                               ? "source order retained by dependency/cost/nonworsening checks"
                               : "explicit validated identity order";
    return;
  }
  std::vector<ReplayQueueEntry> reordered;
  reordered.reserve(replay_queue_.size());
  for (const auto index : replay_schedule_.order) reordered.push_back(std::move(replay_queue_[index]));
  replay_queue_ = std::move(reordered);
  replay_reorder_reason_ = replay_order_override_.empty() ? "validated cached topological replay order"
                                                          : "explicit validated topological replay order";
}

void LazySchedulerReplayHandle::ClearCaptureData() {
  retained_device_buffers_active_ = false;
  retained_no_release_actions_ = false;
  retained_device_buffer_bytes_ = 0;
  retained_device_resources_.clear();
  retained_device_buffer_reason_.clear();
  cached_aclgraph_pinned_device_bytes_.reset();
  aclgraph_plan_structure_stable_ = false;
  replay_schedule_ = ReplayScheduleResult{};
  replay_schedule_nodes_.clear();
  replay_reorder_reason_.clear();
  symint_sources_.clear();
  symint_guards_.clear();
  symint_retained_stubs_.clear();
  symint_frontend_entries_.clear();
  tier_coverage_cache_valid_ = false;
  cached_device_plan_structure_bytes_ = 0;
  frontend_stub_replay_ = false;
  capture_precompiled_device_stages_ = false;
  device_batch_eligible_ = false;
  frontend_stub_replay_reject_reason_.clear();
  frontend_stub_output_targets_.clear();
  frontend_stub_release_after_.clear();
  frontend_replay_available_ = false;
  backend_replay_available_ = false;
  replay_queue_.clear();
  legacy_edge_cleanup_tasks_.clear();
  cached_replay_stages_.clear();
  cached_device_regions_.clear();
  cached_device_region_by_entry_.clear();
  cached_aclgraph_regions_.clear();
  cached_aclgraph_region_by_entry_.clear();
  captured_output_stubs_.clear();
  captured_output_tensor_objects_.clear();
  captured_output_resource_order_.clear();
  static_args_ = py::tuple();
  static_kwargs_ = py::dict();
  static_input_shapes_.clear();
  static_input_dtypes_.clear();
  tensor_refs_.clear();
  runtime_tensors_.clear();
  root_device_guards_.clear();
  runtime_shapes_.clear();
  external_input_tensors_.clear();
  produced_tensor_descriptors_.clear();
  capture_addresses_.clear();
  captured_produced_resource_ids_.clear();
  storage_aliases_.clear();
  release_after_entry_.clear();
  planned_release_stubs_.clear();
  protected_lifetime_resource_ids_.clear();
  static_input_resource_ids_.clear();
  captured_output_resource_ids_.clear();
  python_shape_guards_.clear();
  python_shape_guards_by_resource_.clear();
  python_root_shape_guards_.clear();
  python_shape_prechecks_.clear();
  captured_device_target_ = device::DeviceType::kUnknown;
  gradient_capture_.store(false, std::memory_order_release);
  requires_backend_replay_ = false;
  frontend_unavailable_reason_.clear();
  backend_unavailable_reason_.clear();
  last_invalid_reason_.clear();
  aclgraph_candidate_region_count_ = 0;
  aclgraph_lowered_region_count_ = 0;
  aclgraph_lowered_op_count_ = 0;
  aclgraph_runtime_fallback_count_ = 0;
  aclgraph_predicted_device_host_us_ = 0.0;
  aclgraph_predicted_graph_host_us_ = 0.0;
  aclgraph_budget_rejected_region_count_ = 0;
  aclgraph_budget_rejected_device_bytes_ = 0;
  aclgraph_last_reject_reason_.clear();
}

void LazySchedulerReplayHandle::CaptureStaticInputSignature(const py::tuple &static_args,
                                                            const py::dict &static_kwargs) {
  static_args_ = static_args;
  static_kwargs_ = static_kwargs;
  static_input_shapes_.clear();
  static_input_dtypes_.clear();
  for (const auto &arg : static_args_) {
    const auto value = parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(arg), false);
    AppendTensorSignatures(value, &static_input_shapes_, &static_input_dtypes_);
    std::vector<ReplayTensorMetadata> ignored;
    AppendReplayTensorMetadata(value, &ignored, &tensor_refs_);
    for (const auto &item : ignored) {
      static_input_resource_ids_.insert(item.resource_id);
    }
  }
  for (const auto &item : static_kwargs_) {
    const auto value = parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(item.second), false);
    AppendTensorSignatures(value, &static_input_shapes_, &static_input_dtypes_);
    std::vector<ReplayTensorMetadata> ignored;
    AppendReplayTensorMetadata(value, &ignored, &tensor_refs_);
    for (const auto &metadata : ignored) {
      static_input_resource_ids_.insert(metadata.resource_id);
    }
  }
}

void LazySchedulerReplayHandle::FlattenOutputStubNodes(const py::object &output,
                                                       std::vector<stub::StubNodePtr> *captured_output_stubs) {
  MS_EXCEPTION_IF_NULL(captured_output_stubs);
  FlattenStubNodesFromPyObject(output, captured_output_stubs);
}

void LazySchedulerReplayHandle::CaptureOutputResources(const py::object &output) {
  captured_output_tensor_objects_.clear();
  captured_output_resource_order_.clear();
  FlattenTensorObjectsFromPyObject(output, &captured_output_tensor_objects_, &captured_output_resource_order_);
  const auto output_value = parse::data_converter::PyObjToValue(output, true);
  std::vector<ReplayTensorMetadata> output_metadata;
  // Preserve a compact Device replay descriptor if the producer supplied one;
  // it will adopt the real final-output allocation after producer resolution.
  AppendReplayTensorMetadata(output_value, &output_metadata, &tensor_refs_, false);
  for (const auto &metadata : output_metadata) {
    captured_output_resource_ids_.insert(metadata.resource_id);
  }
}

LazySchedulerReplayHandle::OutputProducerList LazySchedulerReplayHandle::CollectProducerStubValues() const {
  OutputProducerList values;
  for (auto entry_iter = replay_queue_.rbegin(); entry_iter != replay_queue_.rend(); ++entry_iter) {
    for (auto stub_iter = entry_iter->output_stubs.rbegin(); stub_iter != entry_iter->output_stubs.rend();
         ++stub_iter) {
      if (*stub_iter == nullptr) {
        continue;
      }
      std::vector<tensor::TensorPtr> tensors;
      tensor::FlattenOutputs((*stub_iter)->WaitValue(), &tensors);
      if (tensors.size() == 1 && tensors.front() != nullptr) {
        values.emplace_back(tensors.front(), *stub_iter);
      }
    }
  }

  return values;
}

LazySchedulerReplayHandle::CapturedOutputProducers LazySchedulerReplayHandle::CollectCapturedOutputProducers() const {
  CapturedOutputProducers producers;
  for (const auto &stub : captured_output_stubs_) {
    if (stub == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    if (tensors.size() == 1 && tensors.front() != nullptr) {
      producers.stubs[static_cast<uint64_t>(tensors.front()->id())] = stub;
    }
  }
  for (const auto &entry : replay_queue_) {
    const auto count = std::min(entry.output_metadata.size(), entry.output_stubs.size());
    for (size_t i = 0; i < count; ++i) {
      if (entry.output_stubs[i] != nullptr) {
        producers.stubs[entry.output_metadata[i].resource_id] = entry.output_stubs[i];
      }
    }
    for (const auto &output : entry.output_metadata) {
      producers.direct_ids.insert(output.resource_id);
      const auto ref_iter = tensor_refs_.find(output.resource_id);
      const auto tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
      if (tensor != nullptr) {
        producers.direct_values.push_back(tensor);
      }
    }
    for (const auto &backend_task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      for (const auto &output : pyboost_task->dispatch_meta().output_tensors) {
        producers.direct_ids.insert(output.resource_id);
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr) {
          producers.direct_values.push_back(tensor);
        }
      }
    }
  }

  producers.aliased_values = CollectProducerStubValues();
  return producers;
}

bool LazySchedulerReplayHandle::BindCapturedOutputStubs() {
  if (captured_output_tensor_objects_.empty() ||
      captured_output_tensor_objects_.size() != captured_output_resource_order_.size()) {
    return false;
  }
  if (captured_output_stubs_.size() == captured_output_tensor_objects_.size()) {
    return true;
  }

  const auto producers = CollectCapturedOutputProducers();
  std::vector<stub::StubNodePtr> resolved_stubs;
  resolved_stubs.reserve(captured_output_resource_order_.size());
  for (size_t i = 0; i < captured_output_resource_order_.size(); ++i) {
    const auto resource_id = captured_output_resource_order_[i];
    const auto iter = producers.stubs.find(resource_id);
    if (iter != producers.stubs.end() && iter->second != nullptr) {
      resolved_stubs.push_back(iter->second);
      continue;
    }
    const auto captured_tensor = tensor::ConvertToTensor(captured_output_tensor_objects_[i]);
    auto producer_iter =
      std::find_if(producers.aliased_values.begin(), producers.aliased_values.end(),
                   [&captured_tensor](const auto &item) { return SharesTensorStorage(captured_tensor, item.first); });
    if (producer_iter == producers.aliased_values.end()) {
      const bool is_direct_output =
        producers.direct_ids.count(resource_id) != 0 ||
        std::any_of(producers.direct_values.begin(), producers.direct_values.end(),
                    [&captured_tensor](const auto &tensor) { return SharesTensorStorage(captured_tensor, tensor); });
      if (!is_direct_output) {
        return false;
      }
      // Autograd may return a final backend Tensor directly, without a
      // frontend StubNode. Its Python wrapper remains the replay target and
      // the captured backend task writes into the protected allocation.
      resolved_stubs.push_back(nullptr);
      continue;
    }
    resolved_stubs.push_back(producer_iter->second);
  }
  captured_output_stubs_ = std::move(resolved_stubs);
  return true;
}

bool LazySchedulerReplayHandle::PublishCapturedOutputs() {
  if (captured_output_tensor_objects_.size() != captured_output_stubs_.size()) {
    last_invalid_reason_ = "captured Python output and producer-stub counts differ (" +
                           std::to_string(captured_output_tensor_objects_.size()) + " vs " +
                           std::to_string(captured_output_stubs_.size()) + ")";
    return false;
  }
  for (size_t i = 0; i < captured_output_stubs_.size(); ++i) {
    if (!tensor::IsTensorPy(captured_output_tensor_objects_[i])) {
      last_invalid_reason_ = "captured output " + std::to_string(i) + " is no longer a Python Tensor";
      return false;
    }
    if (captured_output_stubs_[i] == nullptr) {
      const auto tensor = tensor::ConvertToTensor(captured_output_tensor_objects_[i]);
      const auto &address = tensor == nullptr ? nullptr : tensor->device_address();
      if (address == nullptr || (address->GetPtr() == nullptr && address->device_pointer() == nullptr)) {
        last_invalid_reason_ = "captured direct backend output " + std::to_string(i) + " has no live allocation";
        return false;
      }
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(captured_output_stubs_[i]->WaitValue(), &tensors);
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      last_invalid_reason_ = "captured output " + std::to_string(i) + " producer stub resolved to " +
                             std::to_string(tensors.size()) + " tensors";
      return false;
    }
    tensor::SetTensorValue(captured_output_tensor_objects_[i], tensors.front());
  }
  return true;
}

void LazySchedulerReplayHandle::CompileRootDeviceGuards() {
  root_device_guards_.clear();
  if (frontend_replay_only_) return;
  std::unordered_set<uint64_t> seen;
  for (const auto &entry : replay_queue_) {
    for (const auto &binding : entry.device_tensor_bindings) {
      if (!IsReplayRootResource(binding.resource_id) || !seen.insert(binding.resource_id).second) continue;
      const auto found = runtime_tensors_.find(binding.resource_id);
      if (found == runtime_tensors_.end() || found->second == nullptr) continue;
      const auto &tensor = found->second;
      const auto &address = tensor->device_address();
      root_device_guards_.push_back(
        RootDeviceGuard{tensor, address == nullptr ? device::DeviceType::kUnknown : address->GetDeviceType(),
                        address == nullptr ? 0 : address->device_id()});
    }
  }
}

bool LazySchedulerReplayHandle::ValidateReplayInputs() {
  auto ms_context = MsContext::GetInstance();
  // DeviceAddress::device_id() reads this same global context. Snapshot it
  // once, not once per closure input/weight; retain each address/type check.
  if (!root_device_guards_.empty()) MS_EXCEPTION_IF_NULL(ms_context);
  const auto current_device_id = ms_context == nullptr ? 0 : ms_context->get_param<uint32_t>(MS_CTX_DEVICE_ID);
  // Device closures cannot perform the Frontend's input-device conversion.
  // Reject before dispatch, including before any caller-visible mutation.
  for (const auto &guard : root_device_guards_) {
    const auto &address = guard.tensor->device_address();
    const auto type = address == nullptr ? device::DeviceType::kUnknown : address->GetDeviceType();
    const auto id = address == nullptr ? 0 : current_device_id;
    if (type != guard.device_type || id != guard.device_id) {
      last_invalid_reason_ = "input tensor device changed since capture; Frontend materialization is required";
      return false;
    }
  }
  std::vector<ShapeVector> current_shapes;
  std::vector<std::string> current_dtypes;
  current_shapes.reserve(static_input_shapes_.size());
  current_dtypes.reserve(static_input_dtypes_.size());
  for (const auto &arg : static_args_) {
    AppendTensorSignatures(parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(arg), false),
                           &current_shapes, &current_dtypes);
  }
  for (const auto &item : static_kwargs_) {
    AppendTensorSignatures(parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(item.second), false),
                           &current_shapes, &current_dtypes);
  }
  if (current_shapes.size() != static_input_shapes_.size() || current_dtypes != static_input_dtypes_) {
    last_invalid_reason_ = "static input tensor count or dtype changed since capture";
    return false;
  }
  for (size_t i = 0; i < current_shapes.size(); ++i) {
    if (current_shapes[i].size() != static_input_shapes_[i].size()) {
      last_invalid_reason_ = "static input rank changed since capture";
      return false;
    }
  }
  if (ms_context == nullptr) {
    return true;
  }
  const auto current_target = device::GetDeviceTypeByName(ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
  if (captured_device_target_ != device::DeviceType::kUnknown && current_target != device::DeviceType::kUnknown &&
      current_target != captured_device_target_) {
    last_invalid_reason_ = "device target changed since capture";
    return false;
  }
  return true;
}

std::unordered_map<uint64_t, tensor::TensorPtr> LazySchedulerReplayHandle::CollectFrontendInputTensors(
  const ReplayQueueEntry &entry) {
  std::unordered_map<uint64_t, tensor::TensorPtr> unique_inputs;
  for (const auto &stub : entry.input_stubs) {
    if (stub == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    for (const auto &tensor : tensors) {
      if (tensor != nullptr) {
        unique_inputs.emplace(static_cast<uint64_t>(tensor->id()), tensor);
      }
    }
  }
  for (const auto &binding : entry.frontend_input_bindings) {
    const auto tensor = binding.tensor.lock();
    if (tensor != nullptr) {
      unique_inputs.emplace(binding.resource_id, tensor);
    }
  }
  return unique_inputs;
}

tensor::TensorPtr LazySchedulerReplayHandle::FindIdentityInput(
  const ReplayQueueEntry &entry, const std::unordered_map<uint64_t, tensor::TensorPtr> &unique_inputs,
  const tensor::TensorPtr &output) {
  tensor::TensorPtr input = nullptr;
  for (const auto &item : unique_inputs) {
    const auto &candidate = item.second;
    if (entry.shape_invariant_identity && static_cast<uint64_t>(candidate->id()) != entry.identity_input_resource_id) {
      continue;
    }
    if (candidate->shape() != output->shape() ||
        NormalizeReplayInputDtype(candidate->Dtype()) != NormalizeReplayInputDtype(output->Dtype()) ||
        !SharesTensorStorage(candidate, output)) {
      continue;
    }
    if (candidate->id() == output->id()) {
      input = candidate;
      break;
    }
    if (input != nullptr) {
      input = nullptr;
      break;
    }
    input = candidate;
  }
  return input;
}

void LazySchedulerReplayHandle::CompileFrontendIdentityBridges() {
  if (frontend_replay_only_) {
    return;
  }
  for (auto &entry : replay_queue_) {
    // Same-dtype ToDtype and explicitly proven shape-invariant identity
    // branches have no backend task to capture. Elide the
    // heavyweight Frontend closure only when capture proves that its sole
    // output has unchanged shape/dtype and aliases the sole Tensor input.
    if ((entry.op_name != "ToDtype" && !entry.shape_invariant_identity) || !entry.backend_tasks.empty() ||
        !IsFrontendReplayTask(entry.frontend_task) || entry.output_metadata.size() != 1 ||
        entry.output_stubs.size() != 1 || entry.output_stubs.front() == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> outputs;
    tensor::FlattenOutputs(entry.output_stubs.front()->WaitValue(), &outputs);
    if (outputs.size() != 1 || outputs.front() == nullptr) {
      continue;
    }
    const auto &output = outputs.front();
    const auto unique_inputs = CollectFrontendInputTensors(entry);
    const auto input = FindIdentityInput(entry, unique_inputs, output);
    if (input == nullptr) {
      continue;
    }
    const auto input_resource_id = static_cast<uint64_t>(input->id());
    const auto output_resource_id = static_cast<uint64_t>(output->id());
    entry.input_metadata = {
      ReplayTensorMetadata{input_resource_id, input->shape(), NormalizeReplayInputDtype(input->Dtype())}};
    entry.output_metadata = {
      ReplayTensorMetadata{output_resource_id, output->shape(), NormalizeReplayInputDtype(output->Dtype())}};
    tensor_refs_[input_resource_id] = input;
    tensor_refs_[output_resource_id] = output;
    entry.identity_input_resource_id = input_resource_id;
    entry.identity_output_resource_id = output_resource_id;
    entry.device_identity_bridge = true;
    entry.backend_shape_specializable = true;
    entry.retained_view_outputs.push_back(output);
    entry.frontend_task = nullptr;
    entry.frontend_input_bindings.clear();
  }
}

bool LazySchedulerReplayHandle::ResolveReplayLevels() {
  if (replay_queue_.empty()) {
    last_invalid_reason_ = "captured replay queue is empty";
    return false;
  }
  SymbolicShapeAnalyzer analyzer;
  for (auto &entry : replay_queue_) {
    const bool allow_specialization = entry.backend_shape_specializable;
    if (symint_enabled_) {
      // In SymInt mode, Python expressions, not observed-dimension matching,
      // drive dynamic scalar arguments. Device tasks require exact-input
      // specializations plus matching SymInt argument values; value-dependent
      // outputs remain Frontend.
      entry.symbolic_output_shapes.clear();
      if (allow_specialization) {
        entry.symbolic_output_shapes = SymbolicShapeAnalyzer::Specialize(entry.input_metadata, entry.output_metadata);
      } else {
        for (const auto &output : entry.output_metadata) {
          entry.symbolic_output_shapes.emplace_back(output.shape.size(), SymbolicDim::Any());
        }
      }
    } else {
      entry.symbolic_output_shapes =
        analyzer.Analyze(entry.op_name, entry.input_metadata, entry.output_metadata, allow_specialization);
    }
    const bool has_device_boundary = entry.device_identity_bridge || !entry.backend_tasks.empty();
    const bool device_legal = backend_replay_available_ && has_device_boundary &&
                              SymbolicShapeAnalyzer::IsPrecise(entry.symbolic_output_shapes);
    const bool frontend_legal = frontend_replay_available_ && entry.frontend_task != nullptr;
    if (frontend_replay_only_ && !frontend_legal) {
      last_invalid_reason_ = "Frontend-only replay is unavailable for operator '" + entry.op_name + "'";
      return false;
    }
    if (!device_legal && !frontend_legal) {
      last_invalid_reason_ = "operator '" + entry.op_name +
                             "' has no legal replay boundary (Device output shape is Any and Frontend is absent)";
      return false;
    }
  }
  return true;
}

tensor::TensorPtr LazySchedulerReplayHandle::FindCapturedTensor(uint64_t resource_id) const {
  const auto iter = tensor_refs_.find(resource_id);
  return iter == tensor_refs_.end() ? nullptr : iter->second.lock();
}

bool LazySchedulerReplayHandle::RejectDeviceBinding(const ReplayQueueEntry &entry, const std::string &detail) {
  last_invalid_reason_ = "cannot compile Device tensor bindings for operator '" + entry.op_name + "': " + detail;
  return false;
}

bool LazySchedulerReplayHandle::AppendDeviceTensorBinding(ReplayQueueEntry *entry, uint64_t resource_id,
                                                          const tensor::TensorPtr &target, bool compact,
                                                          bool target_required) {
  const auto source = FindCapturedTensor(resource_id);
  if (source == nullptr) {
    return RejectDeviceBinding(*entry, "source resource " + std::to_string(resource_id) + " is unavailable");
  }
  if (target == nullptr) {
    return target_required
             ? RejectDeviceBinding(*entry, "target resource " + std::to_string(resource_id) + " is unavailable")
             : true;
  }
  DeviceTensorBinding binding;
  binding.resource_id = resource_id;
  binding.target = target;
  binding.source = source;
  binding.compact = compact;
  binding.target_required = target_required;
  entry->device_tensor_bindings.push_back(std::move(binding));
  return true;
}

bool LazySchedulerReplayHandle::BuildLegacyTaskBindings(
  ReplayQueueEntry *entry, const std::shared_ptr<runtime::DeviceOpRunTask> &device_op_task) {
  // Record the legacy subset while capture already classifies tasks.
  // Pure PyBoost plans need no graph-edge cleanup scans during replay.
  legacy_edge_cleanup_tasks_.push_back(device_op_task);
  const auto &context = device_op_task->context();
  const auto &op_run_info = context == nullptr ? nullptr : context->op_run_info();
  if (op_run_info == nullptr) {
    return RejectDeviceBinding(*entry, "legacy backend task context is unavailable");
  }
  std::vector<tensor::TensorPtr> captured_inputs;
  for (const auto &input : op_run_info->base_op_run_info.expanded_input_values) {
    AppendMaterializedTensors(input, &captured_inputs);
  }
  if (captured_inputs.size() != entry->input_metadata.size()) {
    return RejectDeviceBinding(*entry, "legacy backend input tensor count changed");
  }
  for (size_t i = 0; i < captured_inputs.size(); ++i) {
    if (!AppendDeviceTensorBinding(entry, entry->input_metadata[i].resource_id, captured_inputs[i], false, true)) {
      return false;
    }
  }
  const auto &captured_outputs = op_run_info->base_op_run_info.output_tensors;
  if (captured_outputs.size() != entry->output_metadata.size()) {
    return RejectDeviceBinding(*entry, "legacy backend output tensor count changed");
  }
  for (size_t i = 0; i < captured_outputs.size(); ++i) {
    if (!AppendDeviceTensorBinding(entry, entry->output_metadata[i].resource_id, captured_outputs[i], false, true)) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::BuildPyBoostTaskBindings(ReplayQueueEntry *entry,
                                                         const BackendDispatchMetadata &dispatch_meta,
                                                         std::unordered_set<uint64_t> *output_resources) {
  for (const auto &input : dispatch_meta.input_tensors) {
    if (!AppendDeviceTensorBinding(entry, input.resource_id, input.tensor.lock(),
                                   dispatch_meta.uses_compact_replay_descriptors, false)) {
      return false;
    }
  }
  if (dispatch_meta.is_inplace) {
    for (const auto &output : dispatch_meta.output_tensors) {
      if (!AppendDeviceTensorBinding(entry, output.resource_id, output.tensor.lock(), false, false)) {
        return false;
      }
    }
  }
  if (dispatch_meta.is_view && !dispatch_meta.input_tensors.empty()) {
    DeviceViewBinding binding;
    binding.input_resource_id = dispatch_meta.input_tensors.front().resource_id;
    const auto input = FindCapturedTensor(binding.input_resource_id);
    if (input == nullptr) {
      return RejectDeviceBinding(
        *entry, "view input resource " + std::to_string(binding.input_resource_id) + " is unavailable");
    }
    binding.input = input;
    for (const auto &output : dispatch_meta.output_tensors) {
      const auto tensor = output.tensor.lock();
      if (tensor == nullptr) {
        return RejectDeviceBinding(*entry,
                                   "view output resource " + std::to_string(output.resource_id) + " is unavailable");
      }
      binding.outputs.push_back(DeviceViewOutputBinding{output.resource_id, output.shape, tensor});
    }
    entry->device_view_bindings.push_back(std::move(binding));
  }
  for (const auto &output : dispatch_meta.output_tensors) {
    const auto tensor = output.tensor.lock();
    if (tensor != nullptr && output_resources->insert(output.resource_id).second) {
      entry->device_output_bindings.push_back(DeviceOutputBinding{output.resource_id, tensor});
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::BuildEntryOutputBindings(ReplayQueueEntry *entry,
                                                         std::unordered_set<uint64_t> *output_resources) {
  for (const auto &output : entry->output_metadata) {
    if (output_resources->count(output.resource_id) != 0) {
      continue;
    }
    const auto tensor = FindCapturedTensor(output.resource_id);
    if (tensor != nullptr) {
      output_resources->insert(output.resource_id);
      entry->device_output_bindings.push_back(DeviceOutputBinding{output.resource_id, tensor});
    }
  }
  if (!entry->output_stubs.empty()) {
    if (entry->output_stubs.size() != entry->output_metadata.size()) {
      return RejectDeviceBinding(*entry, "Device output stub count changed");
    }
    for (size_t i = 0; i < entry->output_stubs.size(); ++i) {
      const auto tensor = FindCapturedTensor(entry->output_metadata[i].resource_id);
      if (entry->output_stubs[i] == nullptr || tensor == nullptr) {
        return RejectDeviceBinding(*entry, "Device output resource " +
                                             std::to_string(entry->output_metadata[i].resource_id) + " is unavailable");
      }
      const auto exact_dtype = NormalizeReplayInputDtype(tensor->Dtype()) == entry->output_metadata[i].dtype
                                 ? tensor->data_type()
                                 : kTypeUnknown;
      entry->device_output_stub_bindings.push_back(
        DeviceOutputStubBinding{entry->output_stubs[i], tensor, exact_dtype});
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::BuildDeviceBindingPlans() {
  aclgraph_plan_structure_stable_ = false;
  legacy_edge_cleanup_tasks_.clear();
  cached_device_plan_structure_bytes_ = 0;
  for (auto &entry : replay_queue_) {
    entry.device_tensor_bindings.clear();
    entry.device_view_bindings.clear();
    entry.device_output_bindings.clear();
    entry.device_output_stub_bindings.clear();
    if (entry.device_identity_bridge) {
      const auto output = FindCapturedTensor(entry.identity_output_resource_id);
      if (output == nullptr ||
          !AppendDeviceTensorBinding(&entry, entry.identity_input_resource_id, output, false, true)) {
        return RejectDeviceBinding(entry, "same-dtype identity bridge tensors are unavailable");
      }
    }

    std::unordered_set<uint64_t> output_resources;
    for (const auto &backend_task : entry.backend_tasks) {
      const auto device_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(backend_task);
      if (device_op_task != nullptr) {
        if (!BuildLegacyTaskBindings(&entry, device_op_task)) return false;
        continue;
      }

      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      if (!BuildPyBoostTaskBindings(&entry, pyboost_task->dispatch_meta(), &output_resources)) return false;
    }
    if (!BuildEntryOutputBindings(&entry, &output_resources)) return false;
  }
  return true;
}

void LazySchedulerReplayHandle::PrecompileDeviceReplayStages() {
  // A fully shape-specialized Device trace already has every required tensor
  // descriptor after capture. Compile its exact-boundary guarded partition now
  // rather than rediscovering it on the first cache-hit request. Mixed traces
  // and ACLGraph keep the observed-first-replay path: a Frontend boundary can
  // publish new identities, and graph lowering must not execute during capture.
  if (frontend_replay_only_ || enable_compatible_frontend_replay_ || enable_aclgraph_lowering_) {
    return;
  }
  SymbolicEvaluationCache evaluation_cache;
  std::vector<runtime::ReplayTaskStage> stages;
  stages.reserve(replay_queue_.size());
  for (const auto &entry : replay_queue_) {
    const auto stage = SelectReplayStage(entry, runtime_shapes_, runtime_tensors_, &evaluation_cache);
    if (stage != runtime::ReplayTaskStage::kDeviceTask) {
      return;
    }
    stages.push_back(stage);
  }
  BuildReplayStageCache(stages);
  capture_precompiled_device_stages_ = cached_replay_stages_.size() == replay_queue_.size();
  // Batch only pure, fully Device traces. Keep input binding on the caller so
  // it overlaps Backend preparation; each queued batch preserves task order.
  // A failed region guard rejects the plan before submitting any batch.
  device_batch_eligible_ =
    capture_precompiled_device_stages_ && !IsGradientCapture() && cached_device_regions_.size() == 1;
  for (const auto &entry : replay_queue_) {
    if (entry.has_unscoped_side_effect || entry.writes_mutable_resources || entry.mutates_external_state ||
        entry.symint_bindings != nullptr) {
      device_batch_eligible_ = false;
    }
    for (const auto &task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      if (pyboost_task != nullptr && pyboost_task->dispatch_meta().prepare_replay_func != nullptr) {
        device_batch_eligible_ = false;
      }
    }
  }
  if (device_batch_eligible_) {
    CompileDeviceReleasePayloads();
  }
}

void LazySchedulerReplayHandle::CompileDeviceReleasePayloads() {
  // A guarded all-Device plan preserves Tensor identities. Resolve its
  // last-use targets once, retaining the same deduplication as the general
  // path. Shared payload ownership also keeps queued releases safe if an
  // exception causes the controller to retire the plan.
  for (auto &action : release_after_entry_) {
    if (action.empty()) {
      continue;
    }
    auto payload = std::make_shared<ReplayReleasePayload>();
    payload->stubs = action.stubs;
    std::unordered_set<const tensor::Tensor *> seen;
    for (const auto resource_id : action.resource_ids) {
      const auto runtime_iter = runtime_tensors_.find(resource_id);
      if (runtime_iter != runtime_tensors_.end() && runtime_iter->second != nullptr &&
          seen.insert(runtime_iter->second.get()).second) {
        payload->tensors.push_back(runtime_iter->second);
      }
      const auto ref_iter = tensor_refs_.find(resource_id);
      const auto tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
      if (tensor != nullptr && seen.insert(tensor.get()).second) {
        payload->tensors.push_back(tensor);
      }
    }
    action.compiled_payload = std::move(payload);
  }
}

void LazySchedulerReplayHandle::BuildReplayStageCache(const std::vector<runtime::ReplayTaskStage> &stages) {
  cached_aclgraph_pinned_device_bytes_.reset();
  aclgraph_plan_structure_stable_ = false;
  // A later dynamic fallback can replace Tensor identities. Only capture-time
  // precompilation may install payloads for the proven fixed-identity path.
  device_batch_eligible_ = false;
  cached_device_plan_structure_bytes_ = 0;
  for (auto &action : release_after_entry_) {
    action.compiled_payload = nullptr;
  }
  cached_replay_stages_.clear();
  cached_device_regions_.clear();
  cached_device_region_by_entry_.clear();
  cached_aclgraph_regions_.clear();
  cached_aclgraph_region_by_entry_.clear();
  if (stages.size() != replay_queue_.size() || std::any_of(stages.begin(), stages.end(), [](const auto stage) {
        return stage == runtime::ReplayTaskStage::kNone;
      })) {
    return;
  }
  cached_replay_stages_ = stages;
  cached_device_region_by_entry_.assign(stages.size(), SIZE_MAX);
  size_t index = 0;
  while (index < stages.size()) {
    if (stages[index] != runtime::ReplayTaskStage::kDeviceTask) {
      ++index;
      continue;
    }
    DeviceRegionGuard region;
    region.begin = index;
    std::unordered_set<uint64_t> produced;
    std::unordered_set<uint64_t> boundary_resources;
    while (index < stages.size() && stages[index] == runtime::ReplayTaskStage::kDeviceTask) {
      const auto &entry = replay_queue_[index];
      for (const auto &input : entry.input_metadata) {
        if (produced.count(input.resource_id) == 0 && boundary_resources.insert(input.resource_id).second) {
          region.boundary_inputs.push_back(input);
        }
      }
      for (const auto &output : entry.output_metadata) {
        produced.insert(output.resource_id);
      }
      ++index;
    }
    region.end = index;
    cached_device_region_by_entry_[region.begin] = cached_device_regions_.size();
    cached_device_regions_.push_back(std::move(region));
  }
  OptimizeDeviceBindingPlans();
  BuildAclGraphRegionCache();
  if (enable_aclgraph_lowering_ && retain_device_buffers_requested_ && !symint_enabled_ &&
      !enable_compatible_frontend_replay_) {
    CompileDeviceRegionDtypeGuards();
  }
}

bool LazySchedulerReplayHandle::HasConsistentIdentityBridge(const ReplayQueueEntry &entry) {
  return !(!entry.backend_tasks.empty() || entry.input_metadata.size() != 1 || entry.output_metadata.size() != 1 ||
           entry.identity_input_resource_id != entry.input_metadata.front().resource_id ||
           entry.identity_output_resource_id != entry.output_metadata.front().resource_id ||
           entry.input_metadata.front().shape != entry.output_metadata.front().shape ||
           entry.input_metadata.front().dtype != entry.output_metadata.front().dtype);
}

std::string LazySchedulerReplayHandle::LegacyTaskAclGraphRejectReason(
  const std::shared_ptr<runtime::DeviceOpRunTask> &device_op_task, const std::string &op_name) {
  const auto &context = device_op_task == nullptr ? nullptr : device_op_task->context();
  if (context == nullptr || context->op_run_info() == nullptr || context->device_context() == nullptr) {
    return op_name + ": legacy backend task context is unavailable";
  }
  if (LegacyAclGraphProfileName(op_name).empty()) {
    return op_name + ": legacy backend task is not in the proven ACLGraph allowlist";
  }
  if (context->is_pynative_infer() != context->op_run_info()->is_infer) {
    return op_name + ": legacy inference metadata is inconsistent";
  }
  if (!context->op_run_info()->is_infer || context->device_context()->GetDeviceType() != device::DeviceType::kAscend) {
    return op_name + ": legacy backend task is not static Ascend inference";
  }
  return "";
}

std::string LazySchedulerReplayHandle::PyBoostTaskAclGraphRejectReason(const BackendDispatchMetadata &meta,
                                                                       const std::string &op_name) {
  if (!meta.is_mint_api || !meta.backend_replay_supported || !meta.has_valid_resources) {
    return op_name + ": backend replay/resource metadata is incomplete";
  }
  const bool pure_view_alias = meta.is_view && !meta.is_inplace && !meta.has_unknown_risk;
  if ((meta.has_side_effect && !pure_view_alias) || meta.is_inplace || meta.has_unknown_risk) {
    return op_name + ": backend task has an effect, in-place write, or unknown risk";
  }
  if (meta.has_inplace_or_view && !meta.is_view) {
    return op_name + ": backend task alias metadata is inconsistent";
  }
  if (meta.shape_value_dependent) {
    return op_name + ": backend task has a value-dependent shape";
  }
  if (meta.default_stream_id != kDefaultStreamIndex) {
    return op_name + ": backend task does not use the default stream";
  }
  return "";
}

std::string LazySchedulerReplayHandle::AclGraphRejectReason(const ReplayQueueEntry &entry) const {
  const auto op_name = entry.op_name.empty() ? std::string("Unknown") : entry.op_name;
  if (!entry.backend_shape_specializable || !SymbolicShapeAnalyzer::IsPrecise(entry.symbolic_output_shapes)) {
    return op_name + ": output shape is value-dependent or imprecise";
  }
  if (entry.has_unscoped_side_effect || entry.writes_mutable_resources || entry.mutates_external_state ||
      !entry.mutation_resources.empty()) {
    return op_name + ": has a side effect, mutation, or alias write";
  }
  // A precise, effect-free region may speculatively execute before checking a
  // Python-observed output shape. Region-boundary input guards validate memory
  // safety before launch, and a post-execution Python guard miss discards only
  // pure work before eager replanning; no user-visible mutation is duplicated.
  if (entry.device_identity_bridge) {
    if (!HasConsistentIdentityBridge(entry)) {
      return op_name + ": identity bridge metadata is inconsistent";
    }
    // Capture proved that this same-dtype conversion aliases its input. Its
    // compiled binding action runs before graph launch, so it contributes no
    // backend task and may transparently connect the surrounding tasks.
    return "";
  }
  if (entry.backend_tasks.empty()) {
    return op_name + ": no capturable backend task";
  }
  // Capture legality is independent of cost coverage. An unknown cost can
  // contribute a conservative zero lower bound to a region's profitability;
  // it must not split otherwise compatible backend tasks into graph islands.
  for (const auto &task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
    if (pyboost_task == nullptr) {
      const auto reason =
        LegacyTaskAclGraphRejectReason(std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(task), op_name);
      if (!reason.empty()) return reason;
      continue;
    }
    const auto reason = PyBoostTaskAclGraphRejectReason(pyboost_task->dispatch_meta(), op_name);
    if (!reason.empty()) return reason;
  }
  return "";
}

void LazySchedulerReplayHandle::PopulateAclGraphProfileCosts() {
  // Prefer an exact shape/dtype profile. If runtime descriptors cannot
  // reproduce a profiler signature, use the minimum observed host cost for
  // that operator, so a region is selected only when even the cheapest
  // profiled instance pays for ACLGraph. Pure view-only entries have no NPU
  // event by design; they are replayed through the precompiled binding plan
  // and therefore contribute zero recurring host cost inside a captured
  // region.
  auto &cost_registry = runtime::LazySchedulerCostRegistry::GetInstance();
  for (auto &entry : replay_queue_) {
    if (entry.device_identity_bridge) {
      entry.profile_known = true;
      entry.profile_is_transparent_bridge = true;
      entry.device_replay_host_us = 0.0;
      entry.device_us = 0.0;
      continue;
    }
    if (entry.profile_known) {
      continue;
    }
    runtime::LazySchedulerCostRegistry::OpCost fallback_cost;
    if (cost_registry.LookupConservativeOpCost(entry.op_name, &fallback_cost)) {
      entry.profile_known = true;
      entry.profile_is_representative = true;
      entry.device_replay_host_us = fallback_cost.cpu_us;
      entry.device_us = fallback_cost.npu_us;
      continue;
    }
    const bool pure_view_only =
      !entry.backend_tasks.empty() &&
      std::all_of(entry.backend_tasks.begin(), entry.backend_tasks.end(), [](const auto &task) {
        const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
        if (pyboost == nullptr) {
          return false;
        }
        const auto &meta = pyboost->dispatch_meta();
        return meta.is_view && !meta.is_inplace && !meta.has_unknown_risk && meta.backend_replay_supported &&
               meta.has_valid_resources && meta.default_stream_id == kDefaultStreamIndex;
      });
    if (pure_view_only) {
      entry.profile_known = true;
      entry.profile_is_view_only = true;
      entry.device_replay_host_us = 0.0;
      entry.device_us = 0.0;
      continue;
    }
    // Missing measurements do not make an operator free, nor unsafe to
    // capture. Count zero SAVED dispatch cost for an unknown connector; all
    // launch/preparation charges and independent legality checks still apply.
    // The region must be profitable using only its known-cost members. Keep
    // profile_known false so diagnostics never advertise a measured zero.
    entry.profile_is_conservative_connector = true;
    entry.device_replay_host_us = 0.0;
    entry.device_us = 0.0;
  }
}

void LazySchedulerReplayHandle::CaptureAclGraphRegionPointers(AclGraphRegion *region) const {
  std::unordered_set<uint64_t> produced;
  std::unordered_set<uint64_t> pointer_resources;
  for (size_t index = region->begin; index < region->end; ++index) {
    for (const auto &input : replay_queue_[index].input_metadata) {
      if (produced.count(input.resource_id) == 0 && pointer_resources.insert(input.resource_id).second) {
        region->boundary_resource_ids.push_back(input.resource_id);
      }
    }
    for (const auto &output : replay_queue_[index].output_metadata) {
      produced.insert(output.resource_id);
      if (pointer_resources.insert(output.resource_id).second) {
        region->boundary_resource_ids.push_back(output.resource_id);
      }
    }
  }
}

bool LazySchedulerReplayHandle::CanReuseAclGraphMemory(size_t begin, size_t end,
                                                       size_t candidate_pinned_device_bytes) const {
  return AclGraphMemoryReuseEnabled() &&
         (AclGraphMemoryReuseForced() || candidate_pinned_device_bytes >= kAclGraphAutomaticReuseMinBytes) &&
         begin == 0 && end == replay_queue_.size() && retain_device_buffers_requested_ && !symint_enabled_ &&
         !enable_compatible_frontend_replay_ && !IsGradientCapture() && legacy_edge_cleanup_tasks_.empty();
}

void LazySchedulerReplayHandle::CaptureAclGraphReuseLifetimes(AclGraphRegion *region,
                                                              size_t candidate_pinned_device_bytes) const {
  if (!CanReuseAclGraphMemory(region->begin, region->end, candidate_pinned_device_bytes)) return;
  // Save the ORIGINAL last-use plan before graph protection removes its
  // releases. Only private buffers already proven releasable may share storage.
  std::unordered_map<uint64_t, size_t> last_uses;
  for (size_t index = region->begin; index < region->end; ++index) {
    for (const auto resource : release_after_entry_[index].resource_ids) last_uses[resource] = index;
  }
  for (size_t index = region->begin; index < region->end; ++index) {
    for (const auto &output : replay_queue_[index].output_metadata) {
      const auto last = last_uses.find(output.resource_id);
      if (last == last_uses.end() || last->second < index || ReplayTensorBytes(output) == 0) continue;
      region->reuse_resources.push_back(output.resource_id);
      region->reuse_lifetimes.push_back({index, last->second, ReplayTensorBytes(output)});
    }
  }
}

void LazySchedulerReplayHandle::ConsiderAclGraphRegion(size_t begin, size_t end, const AclGraphCostModel &cost_model,
                                                       std::unordered_set<uint64_t> *pinned_resources,
                                                       size_t *pinned_device_bytes) {
  if (begin >= end) {
    return;
  }
  ++aclgraph_candidate_region_count_;
  std::vector<AclGraphCandidateCost> candidates;
  std::vector<AclGraphReplayTask::BackendTaskRef> task_refs;
  candidates.reserve(end - begin);
  for (size_t index = begin; index < end; ++index) {
    const auto &entry = replay_queue_[index];
    candidates.push_back(AclGraphCandidateCost{index, entry.backend_tasks.size(), entry.device_replay_host_us,
                                               entry.profile_known, entry.profile_is_conservative_connector});
    for (const auto &task : entry.backend_tasks) {
      AclGraphReplayTask::BackendTaskRef task_ref;
      task_ref.pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      task_ref.device_op = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(task);
      task_refs.push_back(std::move(task_ref));
    }
  }
  auto decision = DecideAclGraphRegion(candidates, cost_model);
  if (!decision.lower) {
    if (aclgraph_last_reject_reason_.empty()) {
      aclgraph_last_reject_reason_ = decision.reason;
    }
    return;
  }
  std::unordered_set<uint64_t> candidate_pinned_resources;
  size_t candidate_pinned_device_bytes = 0;
  for (size_t index = begin; index < end; ++index) {
    for (const auto &output : replay_queue_[index].output_metadata) {
      if (pinned_resources->count(output.resource_id) == 0 &&
          candidate_pinned_resources.insert(output.resource_id).second) {
        candidate_pinned_device_bytes = SaturatingAddBytes(candidate_pinned_device_bytes, ReplayTensorBytes(output));
      }
    }
  }
  const auto reject_for_budget = [this, candidate_pinned_device_bytes]() {
    ++aclgraph_budget_rejected_region_count_;
    aclgraph_budget_rejected_device_bytes_ =
      candidate_pinned_device_bytes > std::numeric_limits<size_t>::max() - aclgraph_budget_rejected_device_bytes_
        ? std::numeric_limits<size_t>::max()
        : aclgraph_budget_rejected_device_bytes_ + candidate_pinned_device_bytes;
    aclgraph_last_reject_reason_ = "region would exceed the configured plan-cache footprint budget";
  };
  if (!FitsAclGraphPlanBudget(EstimatedPlanBytes(), *pinned_device_bytes, candidate_pinned_device_bytes,
                              captured_output_bytes_, plan_cache_budget_bytes_)) {
    reject_for_budget();
    return;
  }
  constexpr uint32_t kStreamId = 0;
  auto graph_task = AclGraphReplayTask::BuildFromBackendSegment(std::move(task_refs), kStreamId);
  if (graph_task == nullptr) {
    if (aclgraph_last_reject_reason_.empty()) {
      aclgraph_last_reject_reason_ = "Ascend runtime could not create an ACLGraph capture object";
    }
    return;
  }
  AclGraphRegion region;
  region.begin = begin;
  region.end = end;
  region.task = std::move(graph_task);
  region.decision = std::move(decision);
  CaptureAclGraphRegionPointers(&region);
  cached_aclgraph_region_by_entry_[begin] = cached_aclgraph_regions_.size();
  CaptureAclGraphReuseLifetimes(&region, candidate_pinned_device_bytes);
  cached_aclgraph_regions_.push_back(std::move(region));
  if (!FitsAclGraphPlanBudget(EstimatedPlanBytes(), *pinned_device_bytes, candidate_pinned_device_bytes,
                              captured_output_bytes_, plan_cache_budget_bytes_)) {
    cached_aclgraph_region_by_entry_[begin] = SIZE_MAX;
    cached_aclgraph_regions_.pop_back();
    reject_for_budget();
    return;
  }
  auto &stored_region = cached_aclgraph_regions_.back();
  ProtectAclGraphRegionResources(stored_region);
  pinned_resources->insert(candidate_pinned_resources.begin(), candidate_pinned_resources.end());
  *pinned_device_bytes = SaturatingAddBytes(*pinned_device_bytes, candidate_pinned_device_bytes);
  ++aclgraph_lowered_region_count_;
  aclgraph_lowered_op_count_ += end - begin;
  aclgraph_predicted_device_host_us_ += stored_region.decision.device_replay_host_us;
  aclgraph_predicted_graph_host_us_ += stored_region.decision.aclgraph_host_us;
}

void LazySchedulerReplayHandle::BuildAclGraphRegionCache() {
  cached_aclgraph_pinned_device_bytes_.reset();
  aclgraph_plan_structure_stable_ = false;
  cached_device_plan_structure_bytes_ = 0;
  cached_aclgraph_regions_.clear();
  cached_aclgraph_region_by_entry_.assign(replay_queue_.size(), SIZE_MAX);
  aclgraph_candidate_region_count_ = 0;
  aclgraph_lowered_region_count_ = 0;
  aclgraph_lowered_op_count_ = 0;
  aclgraph_predicted_device_host_us_ = 0.0;
  aclgraph_predicted_graph_host_us_ = 0.0;
  aclgraph_budget_rejected_region_count_ = 0;
  aclgraph_budget_rejected_device_bytes_ = 0;
  aclgraph_last_reject_reason_.clear();
  if (!enable_aclgraph_lowering_) {
    return;
  }
  const auto planning_start = SteadyClock::now();
  ++timing_counters_.aclgraph_planning_calls;
  auto finish_planning = [this, &planning_start]() {
    timing_counters_.aclgraph_planning_ns += ElapsedNanoseconds(planning_start);
  };
  if (captured_device_target_ != device::DeviceType::kAscend) {
    aclgraph_last_reject_reason_ = "captured device target is not Ascend";
    finish_planning();
    return;
  }
  runtime::LazySchedulerCostRegistry::AclGraphCost registry_cost;
  if (!runtime::LazySchedulerCostRegistry::GetInstance().LookupAclGraphCost(&registry_cost)) {
    aclgraph_last_reject_reason_ = "ACLGraph cost profile is unavailable";
    finish_planning();
    return;
  }
  const AclGraphCostModel cost_model{registry_cost.launch_us, registry_cost.prepare_us_per_op,
                                     registry_cost.min_savings_us, registry_cost.min_ops, true};

  PopulateAclGraphProfileCosts();

  std::unordered_set<uint64_t> pinned_resources;
  size_t pinned_device_bytes = 0;

  for (const auto &device_region : cached_device_regions_) {
    size_t index = device_region.begin;
    while (index < device_region.end) {
      const auto reject_reason = AclGraphRejectReason(replay_queue_[index]);
      if (!reject_reason.empty()) {
        if (aclgraph_last_reject_reason_.empty()) {
          aclgraph_last_reject_reason_ = reject_reason;
        }
        ++index;
        continue;
      }
      const size_t begin = index;
      while (index < device_region.end && AclGraphRejectReason(replay_queue_[index]).empty()) {
        ++index;
      }
      ConsiderAclGraphRegion(begin, index, cost_model, &pinned_resources, &pinned_device_bytes);
    }
  }
  if (aclgraph_lowered_region_count_ != 0 && aclgraph_budget_rejected_region_count_ == 0) {
    aclgraph_last_reject_reason_.clear();
  } else if (aclgraph_last_reject_reason_.empty()) {
    aclgraph_last_reject_reason_ = "no Device-legal ACLGraph candidate region was found";
  }
  aclgraph_plan_structure_stable_ =
    !cached_aclgraph_regions_.empty() && cached_replay_stages_.size() == replay_queue_.size() &&
    std::all_of(cached_replay_stages_.begin(), cached_replay_stages_.end(),
                [](const auto stage) { return stage == runtime::ReplayTaskStage::kDeviceTask; });
  finish_planning();
}

void LazySchedulerReplayHandle::ProtectAclGraphRegionResources(const AclGraphRegion &region) {
  std::unordered_set<uint64_t> protected_resources(region.boundary_resource_ids.begin(),
                                                   region.boundary_resource_ids.end());
  protected_lifetime_resource_ids_.insert(protected_resources.begin(), protected_resources.end());
  for (auto &action : release_after_entry_) {
    action.resource_ids.erase(
      std::remove_if(action.resource_ids.begin(), action.resource_ids.end(),
                     [&protected_resources](uint64_t id) { return protected_resources.count(id) != 0; }),
      action.resource_ids.end());
  }
}

bool LazySchedulerReplayHandle::ValidateAclGraphBoundaryPointers(AclGraphRegion *region,
                                                                 const ReplayTensorBindings &runtime_tensors) {
  ReplayPhaseTimer timer(ReplayPhaseTimingEnabled() ? &timing_counters_.aclgraph_pointer_guard_ns : nullptr);
  MS_EXCEPTION_IF_NULL(region);
  MS_EXCEPTION_IF_NULL(region->task);
  if (!region->task->is_recorded()) {
    return true;
  }
  const bool record = region->recorded_boundary_pointers.empty();
  if (!record && region->recorded_boundary_pointers.size() != region->boundary_resource_ids.size()) {
    aclgraph_last_reject_reason_ = "ACLGraph pointer guard resource count changed";
    return false;
  }
  if (record) {
    region->recorded_boundary_pointers.reserve(region->boundary_resource_ids.size());
    cached_device_plan_structure_bytes_ = 0;
  }
  for (size_t index = 0; index < region->boundary_resource_ids.size(); ++index) {
    const auto resource_id = region->boundary_resource_ids[index];
    const auto iter = runtime_tensors.find(resource_id);
    if (iter == runtime_tensors.end() || iter->second == nullptr || iter->second->device_address() == nullptr) {
      aclgraph_last_reject_reason_ = "ACLGraph pointer guard cannot resolve resource " + std::to_string(resource_id);
      return false;
    }
    const auto &address = iter->second->device_address();
    const AclGraphBoundaryPointer actual{
      resource_id, address.get(), address->device_pointer() == nullptr ? nullptr : address->device_pointer().get(),
      address->GetPtr()};
    if (record) {
      region->recorded_boundary_pointers.push_back(actual);
      continue;
    }
    const auto &expected = region->recorded_boundary_pointers[index];
    if (actual.resource_id != expected.resource_id || actual.address_object != expected.address_object ||
        actual.device_pointer != expected.device_pointer || actual.memory != expected.memory) {
      aclgraph_last_reject_reason_ = "ACLGraph pointer guard failed for resource " + std::to_string(actual.resource_id);
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::PrepareAclGraphBindings(AclGraphRegion *region, ReplayTensorBindings *runtime_tensors) {
  ReplayPhaseTimer timer(ReplayPhaseTimingEnabled() ? &timing_counters_.aclgraph_binding_ns : nullptr);
  for (size_t index = region->begin; index < region->end; ++index) {
    const auto &entry = replay_queue_[index];
    if (!RebindDeviceOutputs(entry) || !PrepareDeviceTensorBindings(entry, runtime_tensors)) {
      DisableAclGraphRegion(region, "ACLGraph region tensor bindings are no longer valid");
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ReplayAclGraphRegion(AclGraphRegion *region, ReplayTensorBindings *runtime_tensors,
                                                     ReplayRuntimeShapes *runtime_shapes,
                                                     bool *has_pending_backend_tasks) {
  MS_EXCEPTION_IF_NULL(region);
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  MS_EXCEPTION_IF_NULL(runtime_shapes);
  MS_EXCEPTION_IF_NULL(has_pending_backend_tasks);
  if (!region->active || region->task == nullptr || region->begin >= region->end ||
      region->end > replay_queue_.size()) {
    return false;
  }
  if (*has_pending_backend_tasks || !region->task->is_recorded()) {
    runtime::Pipeline::Get().WaitAll();
    *has_pending_backend_tasks = false;
  }
  if (!region->task->is_recorded()) PrepareAclGraphMemoryReuse(region);
  if (!PrepareAclGraphBindings(region, runtime_tensors)) return false;
  if (!ValidateAclGraphBoundaryPointers(region, *runtime_tensors)) {
    DisableAclGraphRegion(region, aclgraph_last_reject_reason_);
    return false;
  }
  if (!region->task->Prepare()) {
    DisableAclGraphRegion(region, "ACLGraph replay task preparation failed");
    return false;
  }
  const auto execute_start = SteadyClock::now();
  const bool executed = region->task->Execute();
  timing_counters_.aclgraph_execute_ns += ElapsedNanoseconds(execute_start);
  ++timing_counters_.aclgraph_execute_calls;
  if (!executed) {
    DisableAclGraphRegion(region, "ACLGraph capture or execution failed");
    return false;
  }
  *has_pending_backend_tasks = true;
  {
    ReplayPhaseTimer timer(ReplayPhaseTimingEnabled() ? &timing_counters_.aclgraph_output_refresh_ns : nullptr);
    for (size_t index = region->begin; index < region->end; ++index) {
      const auto &entry = replay_queue_[index];
      if (!RefreshDeviceOutputs(entry, runtime_tensors, runtime_shapes) ||
          !ValidatePythonShapeGuards(entry, *runtime_shapes)) {
        DisableAclGraphRegion(region, "ACLGraph output shape or alias guard failed");
        return false;
      }
    }
  }
  if (!ValidateAclGraphBoundaryPointers(region, *runtime_tensors)) {
    DisableAclGraphRegion(region, aclgraph_last_reject_reason_);
    return false;
  }
  return true;
}

bool LazySchedulerReplayHandle::CollectAclGraphReusableBuffers(const AclGraphRegion *region,
                                                               std::vector<device::DeviceAddressPtr> *addresses,
                                                               std::vector<AclGraphBufferLifetime> *buffers) const {
  std::unordered_set<const device::DeviceAddress *> unique_addresses;
  for (size_t i = 0; i < region->reuse_resources.size(); ++i) {
    const auto resource = region->reuse_resources[i];
    if (IsReplayRootResource(resource) || captured_output_resource_ids_.count(resource) != 0) continue;
    const auto aliases = storage_aliases_.find(resource);
    if (aliases != storage_aliases_.end() && aliases->second.size() > 1) continue;
    const auto found = runtime_tensors_.find(resource);
    if (found == runtime_tensors_.end() || found->second == nullptr || found->second->storage_info() != nullptr) {
      continue;
    }
    const auto &address = found->second->device_address();
    if (address == nullptr || address->GetDeviceType() != device::DeviceType::kAscend || address->GetPtr() != nullptr ||
        address->GetSize() < region->reuse_lifetimes[i].bytes)
      continue;
    if (!unique_addresses.insert(address.get()).second) return false;
    addresses->push_back(address);
    auto lifetime = region->reuse_lifetimes[i];
    lifetime.bytes = address->GetSize();
    buffers->push_back(lifetime);
  }
  return true;
}

void LazySchedulerReplayHandle::InstallAclGraphArena(AclGraphRegion *region, const AclGraphBufferReusePlan &plan,
                                                     const std::vector<device::DeviceAddressPtr> &addresses) {
  auto context = runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend);
  MS_EXCEPTION_IF_NULL(context);
  MS_EXCEPTION_IF_NULL(context->device_res_manager_);
  // One-time preparation, BEFORE CaptureBegin: prior queued executions must
  // finish before the allocator can repurpose their former storage.
  if (!context->device_res_manager_->SyncAllStreams()) {
    region->arena_reason = "cannot synchronize before arena preparation";
    return;
  }
  const auto allocation_stream = AclGraphArenaAllocationStream(context);
  if (!allocation_stream.has_value()) {
    region->arena_reason = "cannot create the graph arena allocation domain";
    return;
  }
  std::vector<device::DeviceAddressPtr> owners;
  owners.reserve(plan.slot_bytes.size());
  for (const auto bytes : plan.slot_bytes) {
    owners.push_back(std::make_shared<device::DeviceAddress>(nullptr, bytes, device::DeviceType::kAscend,
                                                             static_cast<uint32_t>(*allocation_stream)));
  }
  // Let the existing allocator align and split one continuous allocation.
  // Independent best-fit allocations otherwise inherit preceding workloads'
  // heap fragmentation and scatter this graph's repeatedly used working set.
  constexpr size_t kAlignmentAllowance = 1024;
  if (plan.slot_bytes.size() > SIZE_MAX / kAlignmentAllowance ||
      plan.arena_bytes > SIZE_MAX - plan.slot_bytes.size() * kAlignmentAllowance)
    return;
  const auto pointers = context->device_res_manager_->AllocateContinuousMemory(plan.slot_bytes, *allocation_stream);
  if (pointers.size() != owners.size()) {
    for (auto *pointer : pointers) {
      if (pointer != nullptr) context->device_res_manager_->FreeMemory(pointer);
    }
    region->arena_reason = "continuous arena allocation declined";
    return;
  }
  // Each suballocation is independently tracked by the pool. Adopt all of
  // them before any further operation that can throw; standard deleters suffice.
  for (size_t i = 0; i < owners.size(); ++i) {
    owners[i]->set_from_mem_pool(true);
    owners[i]->set_ptr(pointers[i]);
  }
  region->arena_owners = std::move(owners);
  for (const auto &address : addresses) region->arena_bindings.emplace_back(address, address->device_pointer());
  cached_device_plan_structure_bytes_ = 0;
  // The original sum of pinned outputs remains a conservative Device budget
  // upper bound; include all NEW host planning metadata as well.
  if (!FitsAclGraphPlanBudget(EstimatedPlanBytes(), EstimatedPinnedDeviceBytes(), 0, captured_output_bytes_,
                              plan_cache_budget_bytes_)) {
    region->arena_bindings.clear();
    region->arena_owners.clear();
    region->arena_reason = "arena metadata exceeds the plan budget";
    cached_device_plan_structure_bytes_ = 0;
    return;
  }
  for (size_t i = 0; i < addresses.size(); ++i) {
    addresses[i]->set_device_pointer(region->arena_owners[plan.assignments[i]]->device_pointer());
  }
  region->arena_original_bytes = plan.original_bytes;
  region->arena_bytes = plan.arena_bytes;
  region->arena_reason = "non-overlapping last-use intervals share graph-owned contiguous slots";
  cached_device_plan_structure_bytes_ = 0;
}

void LazySchedulerReplayHandle::PrepareAclGraphMemoryReuse(AclGraphRegion *region) {
  if (region->arena_attempted || region->reuse_resources.empty()) return;
  region->arena_attempted = true;
  region->arena_reason = "candidate descriptors must be released, private, unaliased Device outputs";
  for (const auto &entry : replay_queue_) {
    for (const auto &task : entry.backend_tasks) {
      const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      if (pyboost == nullptr || pyboost->dispatch_meta().prepare_replay_func != nullptr) return;
    }
  }
  std::vector<device::DeviceAddressPtr> addresses;
  std::vector<AclGraphBufferLifetime> buffers;
  if (!CollectAclGraphReusableBuffers(region, &addresses, &buffers)) return;
  const auto plan = PlanAclGraphBufferReuse(buffers);
  if (!plan.valid || plan.arena_bytes >= plan.original_bytes) {
    region->arena_reason = "no released private-buffer lifetimes can share storage";
    return;
  }
  if (!AclGraphMemoryReuseForced() &&
      (plan.original_bytes < kAclGraphAutomaticReuseMinBytes || plan.arena_bytes > plan.original_bytes / 2)) {
    region->arena_reason = "automatic reuse requires at least128MiB of private buffers and50% capacity savings";
    return;
  }
  InstallAclGraphArena(region, plan, addresses);
}

void LazySchedulerReplayHandle::DisableAclGraphRegion(AclGraphRegion *region, const std::string &reason) {
  if (region->active) ++aclgraph_runtime_fallback_count_;
  region->active = false;
  region->fast_replay_ready = false;
  aclgraph_last_reject_reason_ = reason;
  if (region->arena_bindings.empty()) return;
  // The graph destructor synchronizes before destroying the recorded model.
  // Restore independent, originally released pointers before ordinary replay
  // can allocate differently sized outputs. No stale graph may run afterwards.
  region->task.reset();
  for (const auto &binding : region->arena_bindings) binding.first->set_device_pointer(binding.second);
  region->arena_bindings.clear();
  region->arena_owners.clear();
  region->tensor_guards.clear();
  cached_device_plan_structure_bytes_ = 0;
}

bool LazySchedulerReplayHandle::CanCompileWholeAclGraphReplay() const {
  if (!WholeAclGraphReplayEnabled() || !retain_device_buffers_requested_ || !enable_aclgraph_lowering_ ||
      symint_enabled_ || enable_compatible_frontend_replay_ || frontend_replay_only_ || IsGradientCapture() ||
      !aclgraph_plan_structure_stable_ || cached_aclgraph_regions_.size() != 1 || cached_device_regions_.size() != 1 ||
      !legacy_edge_cleanup_tasks_.empty()) {
    return false;
  }
  auto &region = cached_aclgraph_regions_.front();
  if (!region.active || region.task == nullptr || !region.task->is_recorded() || region.begin != 0 ||
      region.end != replay_queue_.size() || region.fast_replay_compile_attempted) {
    return false;
  }
  return true;
}

bool LazySchedulerReplayHandle::HasDirectAclGraphTasks() const {
  // Partial/mixed graphs, mutation, legacy tasks and replay callbacks keep
  // their existing path. A pure view may alias data but cannot modify it.
  for (const auto &entry : replay_queue_) {
    if (!AclGraphRejectReason(entry).empty() || entry.symint_bindings != nullptr) return false;
    for (const auto &task : entry.backend_tasks) {
      const auto pyboost = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
      if (pyboost == nullptr || pyboost->dispatch_meta().prepare_replay_func != nullptr) return false;
    }
  }
  return true;
}

void LazySchedulerReplayHandle::AppendAclGraphTensorGuard(const tensor::TensorPtr &tensor,
                                                          std::vector<AclGraphTensorGuard> *guards,
                                                          std::unordered_set<const tensor::Tensor *> *seen) {
  if (tensor == nullptr || !seen->insert(tensor.get()).second) return;
  const auto &address = tensor->device_address();
  AclGraphTensorGuard guard;
  guard.tensor = tensor;
  guard.shape = tensor->shape();
  guard.dtype = tensor->data_type();
  guard.address = address.get();
  guard.device_pointer = address == nullptr ? nullptr : address->device_pointer().get();
  guard.memory = address == nullptr ? nullptr : address->GetPtr();
  guard.bytes = address == nullptr ? 0 : address->GetSize();
  guard.device_type = address == nullptr ? device::DeviceType::kUnknown : address->GetDeviceType();
  const auto storage = tensor->storage_info();
  if (storage != nullptr) guard.storage = *storage;
  guards->push_back(std::move(guard));
}

LazySchedulerReplayHandle::AclGraphTensorGuards LazySchedulerReplayHandle::CollectAclGraphTensorGuards() const {
  std::vector<AclGraphTensorGuard> guards;
  std::unordered_set<const tensor::Tensor *> seen;
  // These references include roots, parameters, aliases, final outputs and
  // private descriptors, not just the graph's Python-visible input/output.
  for (const auto &item : runtime_tensors_) AppendAclGraphTensorGuard(item.second, &guards, &seen);
  for (const auto &entry : replay_queue_) {
    for (const auto &binding : entry.device_tensor_bindings) {
      AppendAclGraphTensorGuard(binding.target.lock(), &guards, &seen);
      AppendAclGraphTensorGuard(binding.source.lock(), &guards, &seen);
    }
    for (const auto &binding : entry.device_view_bindings) {
      AppendAclGraphTensorGuard(binding.input.lock(), &guards, &seen);
      for (const auto &output : binding.outputs) AppendAclGraphTensorGuard(output.tensor.lock(), &guards, &seen);
    }
    for (const auto &output : entry.device_output_bindings)
      AppendAclGraphTensorGuard(output.tensor.lock(), &guards, &seen);
    for (const auto &output : entry.device_output_stub_bindings)
      AppendAclGraphTensorGuard(output.tensor.lock(), &guards, &seen);
  }
  return guards;
}

void LazySchedulerReplayHandle::CompileWholeAclGraphReplay() {
  if (!CanCompileWholeAclGraphReplay()) return;
  auto &region = cached_aclgraph_regions_.front();
  region.fast_replay_compile_attempted = true;
  if (!HasDirectAclGraphTasks()) return;
  auto guards = CollectAclGraphTensorGuards();
  if (guards.empty()) return;
  region.tensor_guards = std::move(guards);
  cached_device_plan_structure_bytes_ = 0;
  if (!FitsAclGraphPlanBudget(EstimatedPlanBytes(), EstimatedPinnedDeviceBytes(), 0, captured_output_bytes_,
                              plan_cache_budget_bytes_)) {
    std::vector<AclGraphTensorGuard>().swap(region.tensor_guards);
    cached_device_plan_structure_bytes_ = 0;
    return;
  }
  region.fast_replay_ready = true;
}

bool LazySchedulerReplayHandle::ValidateAclGraphTensorGuard(const AclGraphTensorGuard &guard) {
  const auto &tensor = guard.tensor;
  const auto &address = tensor->device_address();
  if (tensor->shape() != guard.shape || tensor->data_type() != guard.dtype || address.get() != guard.address) {
    return false;
  }
  if (address != nullptr &&
      (address->device_pointer().get() != guard.device_pointer || address->GetPtr() != guard.memory ||
       address->GetSize() != guard.bytes || address->GetDeviceType() != guard.device_type))
    return false;
  const auto storage = tensor->storage_info();
  if ((storage != nullptr) != guard.storage.has_value()) return false;
  if (storage == nullptr) return true;
  const auto &expected = *guard.storage;
  return storage->shape == expected.shape && storage->strides == expected.strides &&
         storage->storage_offset == expected.storage_offset && storage->ori_shape == expected.ori_shape &&
         storage->ori_strides == expected.ori_strides && storage->is_contiguous == expected.is_contiguous &&
         storage->ori_size == expected.ori_size;
}

std::optional<bool> LazySchedulerReplayHandle::ReplayWholeAclGraph() {
  if (cached_aclgraph_regions_.size() != 1 || !WholeAclGraphReplayEnabled()) return std::nullopt;
  auto &region = cached_aclgraph_regions_.front();
  if (!region.active || !region.fast_replay_ready || !enable_aclgraph_lowering_) return std::nullopt;
  GilReleaseWithCheck no_gil;
  // Input copies/descriptor updates submitted before replay must have reached
  // the stream before checking their addresses. This does not synchronize NPU.
  runtime::Pipeline::Get().WaitAll();
  const auto guard_start = SteadyClock::now();
  const bool valid = std::all_of(region.tensor_guards.begin(), region.tensor_guards.end(), ValidateAclGraphTensorGuard);
  const auto guard_ns = ElapsedNanoseconds(guard_start);
  timing_counters_.device_region_guard_ns += guard_ns;
  timing_counters_.symbolic_guard_ns += guard_ns;
  ++timing_counters_.device_region_guard_calls;
  ++timing_counters_.symbolic_guard_calls;
  if (!valid) {
    // No graph has launched. Let the existing Device/Frontend path resolve
    // changed pointers, shapes or dtypes safely; never execute a stale graph.
    ++timing_counters_.aclgraph_fast_guard_misses;
    DisableAclGraphRegion(&region, "compiled whole-graph descriptor guard changed");
    return std::nullopt;
  }
  const auto execute_start = SteadyClock::now();
  const bool executed = region.task->Execute();
  timing_counters_.aclgraph_execute_ns += ElapsedNanoseconds(execute_start);
  ++timing_counters_.aclgraph_execute_calls;
  if (!executed) {
    last_invalid_reason_ = "compiled whole-graph execution failed";
    return false;
  }
  ++timing_counters_.aclgraph_fast_replay_calls;
  // Descriptors and aliases are unchanged; internal stubs need no rebinding.
  // Republish the public output in case its Python wrapper was replaced.
  py::gil_scoped_acquire acquire;
  if (!PublishCapturedOutputs()) return false;
  last_invalid_reason_.clear();
  return true;
}

void LazySchedulerReplayHandle::OptimizeDeviceTensorBinding(
  DeviceTensorBinding *binding, const std::unordered_set<uint64_t> &frontend_resources,
  const std::unordered_set<const tensor::Tensor *> &ambiguous_targets) {
  binding->async_rebind_safe = false;
  if (frontend_resources.count(binding->resource_id) != 0) {
    binding->dynamic_source = true;
    binding->stable_target = nullptr;
    binding->stable_source = nullptr;
    return;
  }
  binding->stable_target = binding->target.lock();
  binding->stable_source = binding->source.lock();
  binding->dynamic_source = false;
  const auto compact_source = produced_tensor_descriptors_.find(binding->resource_id);
  const bool stable_address_source =
    IsReplayRootResource(binding->resource_id) ||
    (compact_source != produced_tensor_descriptors_.end() && compact_source->second == binding->stable_source);
  binding->async_rebind_safe = stable_address_source && binding->stable_source != nullptr &&
                               binding->stable_target != nullptr &&
                               ambiguous_targets.count(binding->stable_target.get()) == 0;
}

void LazySchedulerReplayHandle::OptimizeDeviceBindingPlans() {
  // A compact descriptor only needs rebinding until it shares the stable
  // DeviceAddress object owned by its logical source. Clearing an allocation
  // preserves that address object, so Device-only chains continue to follow
  // later allocations without repeating the host-side copy. Resources that
  // can cross a Frontend boundary keep their actions because a fresh wrapper
  // may replace the address object on any replay.
  std::unordered_set<uint64_t> frontend_resources;
  std::unordered_map<const tensor::Tensor *, uint64_t> target_resources;
  std::unordered_set<const tensor::Tensor *> ambiguous_targets;
  for (const auto &entry : replay_queue_) {
    for (const auto &binding : entry.device_tensor_bindings) {
      const auto target = binding.target.lock();
      if (target != nullptr) {
        const auto inserted = target_resources.emplace(target.get(), binding.resource_id);
        if (!inserted.second && inserted.first->second != binding.resource_id) {
          ambiguous_targets.insert(target.get());
        }
      }
    }
  }
  for (const auto &entry : replay_queue_) {
    if (entry.frontend_task == nullptr) {
      continue;
    }
    for (const auto &output : entry.output_metadata) {
      frontend_resources.insert(output.resource_id);
      const auto alias_iter = storage_aliases_.find(output.resource_id);
      if (alias_iter != storage_aliases_.end()) {
        frontend_resources.insert(alias_iter->second.begin(), alias_iter->second.end());
      }
    }
  }
  for (auto &entry : replay_queue_) {
    auto &bindings = entry.device_tensor_bindings;
    for (auto &binding : bindings) {
      OptimizeDeviceTensorBinding(&binding, frontend_resources, ambiguous_targets);
    }
    // Pointer identity is the only replay-invariant no-op: the target is the
    // source Tensor itself, so replacing that Tensor's DeviceAddress needs no
    // propagation. DeviceAddress equality alone is not invariant and must not
    // be used to prune a binding.
    bindings.erase(std::remove_if(bindings.begin(), bindings.end(),
                                  [](const auto &binding) {
                                    return !binding.dynamic_source && binding.stable_target != nullptr &&
                                           binding.stable_target == binding.stable_source;
                                  }),
                   bindings.end());
    for (auto &binding : entry.device_view_bindings) {
      binding.dynamic_input = frontend_resources.count(binding.input_resource_id) != 0;
      binding.stable_input = binding.dynamic_input ? nullptr : binding.input.lock();
      for (auto &output : binding.outputs) {
        output.stable_tensor = output.tensor.lock();
      }
    }
    auto &outputs = entry.device_output_bindings;
    // Device-only outputs keep stable Tensor identities. Their ordinary
    // outputs need no map refresh, while view/in-place aliases are updated by
    // the compiled bindings above. Retain refreshes only for resources that a
    // Frontend boundary can replace with a new wrapper.
    outputs.erase(std::remove_if(outputs.begin(), outputs.end(),
                                 [&frontend_resources](const auto &output) {
                                   return frontend_resources.count(output.resource_id) == 0;
                                 }),
                  outputs.end());
  }
}

bool LazySchedulerReplayHandle::ValidateDeviceRegionGuard(const DeviceRegionGuard &region,
                                                          const ReplayTensorBindings &runtime_tensors) {
  for (size_t index = 0; index < region.boundary_inputs.size(); ++index) {
    const auto &input = region.boundary_inputs[index];
    const auto iter = runtime_tensors.find(input.resource_id);
    if (iter == runtime_tensors.end() || iter->second == nullptr) {
      last_invalid_reason_ = "Device region input resource " + std::to_string(input.resource_id) + " is unavailable";
      return false;
    }
    const auto &tensor = iter->second;
    const bool dtype_matches = region.exact_dtypes.size() == region.boundary_inputs.size()
                                 ? tensor->data_type() == region.exact_dtypes[index]
                                 : NormalizeReplayInputDtype(tensor->Dtype()) == input.dtype;
    if (tensor->shape() != input.shape || !dtype_matches) {
      last_invalid_reason_ =
        "Device region input shape or dtype changed for resource " + std::to_string(input.resource_id);
      return false;
    }
  }
  return true;
}

ReplayRuntimeShapes LazySchedulerReplayHandle::BuildRuntimeShapes() const {
  ReplayRuntimeShapes result;
  for (const auto &item : tensor_refs_) {
    const auto tensor = item.second.lock();
    if (tensor != nullptr) {
      result[item.first] = tensor->shape();
    }
  }
  return result;
}

void LazySchedulerReplayHandle::RegisterFrontendInputTensors() {
  // A Frontend-only consumer can retain an external Tensor solely through a
  // StubNode, so it may not have appeared in backend dispatch metadata. Add
  // completed capture values before grouping storage aliases.
  for (const auto &entry : replay_queue_) {
    for (const auto &stub : entry.input_stubs) {
      if (stub == nullptr) {
        continue;
      }
      std::vector<tensor::TensorPtr> tensors;
      tensor::FlattenOutputs(stub->WaitValue(), &tensors);
      for (const auto &tensor : tensors) {
        if (tensor != nullptr) {
          const auto resource_id = static_cast<uint64_t>(tensor->id());
          const auto iter = tensor_refs_.find(resource_id);
          if (iter == tensor_refs_.end() || iter->second.expired()) {
            tensor_refs_[resource_id] = tensor;
          }
        }
      }
    }
  }
}

void LazySchedulerReplayHandle::LinkStorageAlias(StorageAliasEdges *alias_edges, uint64_t lhs, uint64_t rhs) {
  if (lhs == rhs) return;
  (*alias_edges)[lhs].insert(rhs);
  (*alias_edges)[rhs].insert(lhs);
}

void LazySchedulerReplayHandle::AddViewStorageAliases(StorageAliasEdges *alias_edges) const {
  // Compact view descriptors have no capture-time allocation, so pointer
  // grouping cannot observe their alias. Record the graph-view relationship
  // directly from dispatch metadata before the pointer-based fallback below.
  for (const auto &entry : replay_queue_) {
    for (const auto &backend_task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      const auto &dispatch_meta = pyboost_task->dispatch_meta();
      if (!dispatch_meta.is_view || dispatch_meta.input_tensors.empty()) {
        continue;
      }
      const auto base_resource_id = dispatch_meta.input_tensors.front().resource_id;
      for (const auto &output : dispatch_meta.output_tensors) {
        LinkStorageAlias(alias_edges, base_resource_id, output.resource_id);
      }
    }
  }
}

LazySchedulerReplayHandle::StoragePointerGroups LazySchedulerReplayHandle::CollectInplaceStoragePointers() const {
  StoragePointerGroups inplace_pointer_ids;
  for (const auto &entry : replay_queue_) {
    for (const auto &backend_task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      const auto &dispatch_meta = pyboost_task->dispatch_meta();
      if (!dispatch_meta.is_inplace) {
        continue;
      }
      for (const auto &input : dispatch_meta.input_tensors) {
        const auto tensor = input.tensor.lock();
        if (tensor != nullptr && tensor->device_address() != nullptr && tensor->device_address()->GetPtr() != nullptr) {
          inplace_pointer_ids[tensor->device_address()->GetPtr()].push_back(static_cast<uint64_t>(tensor->id()));
        }
      }
      for (const auto &output : dispatch_meta.output_tensors) {
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr && tensor->device_address() != nullptr && tensor->device_address()->GetPtr() != nullptr) {
          inplace_pointer_ids[tensor->device_address()->GetPtr()].push_back(static_cast<uint64_t>(tensor->id()));
        }
      }
    }
  }

  return inplace_pointer_ids;
}

void LazySchedulerReplayHandle::BuildStorageAliasComponents(StorageAliasEdges *alias_edges) {
  std::unordered_set<uint64_t> visited;
  for (const auto &item : *alias_edges) {
    if (visited.count(item.first) != 0) {
      continue;
    }
    std::vector<uint64_t> component;
    std::vector<uint64_t> pending{item.first};
    visited.insert(item.first);
    while (!pending.empty()) {
      const auto resource_id = pending.back();
      pending.pop_back();
      component.push_back(resource_id);
      for (const auto alias_id : (*alias_edges)[resource_id]) {
        if (visited.insert(alias_id).second) {
          pending.push_back(alias_id);
        }
      }
    }
    if (component.size() < 2) {
      continue;
    }
    for (const auto resource_id : component) {
      storage_aliases_[resource_id] = component;
    }
  }
}

void LazySchedulerReplayHandle::CaptureStorageAliases() {
  storage_aliases_.clear();
  RegisterFrontendInputTensors();
  StorageAliasEdges alias_edges;
  AddViewStorageAliases(&alias_edges);
  // Python indexing can create a synchronous view without a replay queue
  // entry. A later Frontend closure then captures that view directly. Group
  // every Tensor that shares the same DevicePointer owner so replaying the
  // base can reconnect such an otherwise invisible view. TensorStorageInfo
  // remains on each Tensor and preserves its individual offset and strides.
  StoragePointerGroups device_pointer_groups;
  StoragePointerGroups raw_pointer_groups;
  for (const auto &item : tensor_refs_) {
    const auto tensor = item.second.lock();
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      continue;
    }
    const auto &address = tensor->device_address();
    if (address->device_pointer() != nullptr) {
      device_pointer_groups[address->device_pointer().get()].push_back(item.first);
    }
    if (address->GetPtr() != nullptr) {
      raw_pointer_groups[address->GetPtr()].push_back(item.first);
    }
  }
  for (const auto &group : device_pointer_groups) {
    const auto &resource_ids = group.second;
    for (size_t i = 1; i < resource_ids.size(); ++i) {
      LinkStorageAlias(&alias_edges, resource_ids.front(), resource_ids[i]);
    }
  }
  // A slice used only as an in-place destination may hold an equivalent raw
  // pointer through a distinct DevicePointer owner. Retain the raw-storage
  // fallback for those write targets.
  const auto inplace_pointer_ids = CollectInplaceStoragePointers();

  // Index exact raw pointers once instead of comparing every inplace tensor
  // with every tensor in the trace. Large training captures contain thousands
  // of each, so the quadratic scan can dominate capture finalization.
  for (const auto &item : inplace_pointer_ids) {
    const auto group_iter = raw_pointer_groups.find(item.first);
    if (group_iter == raw_pointer_groups.end() || group_iter->second.empty()) {
      continue;
    }
    const auto root_id = group_iter->second.front();
    for (size_t i = 1; i < group_iter->second.size(); ++i) {
      LinkStorageAlias(&alias_edges, root_id, group_iter->second[i]);
    }
    for (const auto inplace_id : item.second) {
      LinkStorageAlias(&alias_edges, root_id, inplace_id);
    }
  }

  BuildStorageAliasComponents(&alias_edges);
}

bool LazySchedulerReplayHandle::IsReplayRootResource(uint64_t resource_id) const {
  return static_input_resource_ids_.count(resource_id) != 0 || external_input_tensors_.count(resource_id) != 0 ||
         captured_produced_resource_ids_.count(resource_id) == 0;
}

void LazySchedulerReplayHandle::BuildPythonShapeGuardPlan() {
  python_root_shape_guards_.clear();
  python_shape_prechecks_.clear();

  auto aliases_replay_root = [this](uint64_t resource_id) {
    if (IsReplayRootResource(resource_id)) {
      return true;
    }
    const auto alias_iter = storage_aliases_.find(resource_id);
    return alias_iter != storage_aliases_.end() &&
           std::any_of(alias_iter->second.begin(), alias_iter->second.end(),
                       [this](uint64_t alias_id) { return IsReplayRootResource(alias_id); });
  };

  std::vector<bool> external_mutation_prefix(replay_queue_.size(), false);
  bool external_mutation_seen = false;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    auto &entry = replay_queue_[entry_index];
    entry.mutates_external_state = entry.has_unscoped_side_effect;
    if (!entry.mutates_external_state && entry.writes_mutable_resources) {
      // Missing write metadata is unsafe for a Frontend fallback: there is no
      // target that can be proven plan-local.
      entry.mutates_external_state =
        entry.mutation_resources.empty() ||
        std::any_of(entry.mutation_resources.begin(), entry.mutation_resources.end(), aliases_replay_root);
    }
    external_mutation_seen = external_mutation_seen || entry.mutates_external_state;
    external_mutation_prefix[entry_index] = external_mutation_seen;
  }

  std::unordered_map<uint64_t, std::pair<size_t, size_t>> resource_producers;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    for (size_t output_index = 0; output_index < entry.output_metadata.size(); ++output_index) {
      resource_producers[entry.output_metadata[output_index].resource_id] = {entry_index, output_index};
    }
  }

  for (const auto &guard : python_shape_guards_) {
    if (IsReplayRootResource(guard.resource_id)) {
      python_root_shape_guards_.push_back(guard);
    }
    const auto producer_iter = resource_producers.find(guard.resource_id);
    if (producer_iter == resource_producers.end()) {
      // A resource classified as produced but missing from the resolved
      // output table cannot be checked safely behind an observable mutation.
      if (!IsReplayRootResource(guard.resource_id) && external_mutation_seen) {
        python_shape_prechecks_.push_back(PythonShapePrecheck{guard, SIZE_MAX, SIZE_MAX});
      }
      continue;
    }
    const auto producer_index = producer_iter->second.first;
    if (external_mutation_prefix[producer_index]) {
      python_shape_prechecks_.push_back(PythonShapePrecheck{guard, producer_index, producer_iter->second.second});
    }
  }
}

void LazySchedulerReplayHandle::RememberLifetimeResource(LifetimeResourceState *state, uint64_t resource_id) const {
  state->group_members[StorageAliasGroup(resource_id)].insert(resource_id);
}

void LazySchedulerReplayHandle::SeedLifetimeResourceGroups(LifetimeResourceState *state) const {
  for (const auto &item : tensor_refs_) {
    RememberLifetimeResource(state, item.first);
  }
  for (const auto &item : storage_aliases_) {
    RememberLifetimeResource(state, item.first);
    for (const auto alias_id : item.second) {
      RememberLifetimeResource(state, alias_id);
    }
  }
}

void LazySchedulerReplayHandle::CollectStubLifetimeResources(const std::vector<stub::StubNodePtr> &stubs,
                                                             std::unordered_set<uint64_t> *resources,
                                                             LifetimeResourceState *state) {
  MS_EXCEPTION_IF_NULL(resources);
  for (const auto &stub : stubs) {
    if (stub == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    for (const auto &tensor : tensors) {
      if (tensor == nullptr) {
        continue;
      }
      const auto resource_id = static_cast<uint64_t>(tensor->id());
      resources->insert(resource_id);
      tensor_refs_[resource_id] = tensor;
      RememberLifetimeResource(state, resource_id);
    }
  }
}

LazySchedulerReplayHandle::ReplayEntryResources LazySchedulerReplayHandle::CollectEntryLifetimeResources(
  const ReplayQueueEntry &entry, LifetimeResourceState *state) {
  ReplayEntryResources resources;
  for (const auto &metadata : entry.input_metadata) {
    resources.inputs.insert(metadata.resource_id);
  }
  for (const auto &binding : entry.frontend_input_bindings) {
    resources.inputs.insert(binding.resource_id);
  }
  CollectStubLifetimeResources(entry.input_stubs, &resources.inputs, state);
  for (const auto &metadata : entry.output_metadata) {
    resources.outputs.insert(metadata.resource_id);
  }
  CollectStubLifetimeResources(entry.output_stubs, &resources.outputs, state);
  for (const auto &backend_task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
    if (pyboost_task == nullptr) {
      continue;
    }
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    resources.inputs.insert(dispatch_meta.read_resources.begin(), dispatch_meta.read_resources.end());
    resources.outputs.insert(dispatch_meta.write_resources.begin(), dispatch_meta.write_resources.end());
  }
  if (symint_enabled_ || (retain_device_buffers_requested_ && !IsGradientCapture())) {
    // Preserve task order within the entry: a cast temporary is written
    // before it is read, not an external input of the combined operator.
    // It remains an output with this entry as its initial last-use point.
    for (const auto resource : IntraOpProducedInputs(entry.backend_tasks)) {
      if (static_input_resource_ids_.count(resource) == 0) resources.inputs.erase(resource);
    }
  }
  return resources;
}

void LazySchedulerReplayHandle::RecordEntryLastUses(const ReplayEntryResources &entry_resources, size_t entry_index,
                                                    LifetimeResourceState *state) const {
  for (const auto resource_id : entry_resources.inputs) {
    RememberLifetimeResource(state, resource_id);
    const auto group_id = StorageAliasGroup(resource_id);
    if (state->produced_groups.count(group_id) == 0) {
      state->protected_groups.insert(group_id);
    }
    state->last_use[group_id] = entry_index;
  }
  for (const auto resource_id : entry_resources.outputs) {
    RememberLifetimeResource(state, resource_id);
    const auto group_id = StorageAliasGroup(resource_id);
    state->produced_groups.insert(group_id);
    state->last_use[group_id] = entry_index;
  }
}

void LazySchedulerReplayHandle::ProtectLifetimeRoots(LifetimeResourceState *state) {
  for (const auto resource_id : static_input_resource_ids_) {
    RememberLifetimeResource(state, resource_id);
    state->protected_groups.insert(StorageAliasGroup(resource_id));
  }
  for (const auto resource_id : captured_output_resource_ids_) {
    RememberLifetimeResource(state, resource_id);
    state->protected_groups.insert(StorageAliasGroup(resource_id));
  }
  for (const auto resource_id : captured_output_resource_order_) {
    RememberLifetimeResource(state, resource_id);
    state->protected_groups.insert(StorageAliasGroup(resource_id));
  }
  std::unordered_set<uint64_t> final_stub_resources;
  CollectStubLifetimeResources(captured_output_stubs_, &final_stub_resources, state);
  for (const auto resource_id : final_stub_resources) {
    RememberLifetimeResource(state, resource_id);
    state->protected_groups.insert(StorageAliasGroup(resource_id));
  }
}

void LazySchedulerReplayHandle::CompileStorageReleaseActions(const LifetimeResourceState &state) {
  for (const auto group_id : state.protected_groups) {
    const auto member_iter = state.group_members.find(group_id);
    if (member_iter == state.group_members.end()) {
      protected_lifetime_resource_ids_.insert(group_id);
      continue;
    }
    protected_lifetime_resource_ids_.insert(member_iter->second.begin(), member_iter->second.end());
  }
  for (const auto group_id : state.produced_groups) {
    if (state.protected_groups.count(group_id) != 0) {
      continue;
    }
    const auto use_iter = state.last_use.find(group_id);
    if (use_iter == state.last_use.end() || use_iter->second >= release_after_entry_.size()) {
      continue;
    }
    auto &resource_ids = release_after_entry_[use_iter->second].resource_ids;
    const auto member_iter = state.group_members.find(group_id);
    if (member_iter == state.group_members.end()) {
      resource_ids.push_back(group_id);
    } else {
      resource_ids.insert(resource_ids.end(), member_iter->second.begin(), member_iter->second.end());
    }
  }
}

LazySchedulerReplayHandle::StubLifetimeState LazySchedulerReplayHandle::CollectStubLifetimeState() const {
  StubLifetimeState state;
  for (const auto &stub : captured_output_stubs_) {
    if (stub != nullptr) {
      state.final_outputs.insert(stub.get());
    }
  }
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    for (const auto &stub : replay_queue_[entry_index].output_stubs) {
      if (stub == nullptr) {
        continue;
      }
      const auto inserted = state.producers.emplace(stub.get(), entry_index);
      if (!inserted.second && inserted.first->second != entry_index) {
        state.ambiguous.insert(stub.get());
      }
      state.references[stub.get()] = stub;
    }
  }
  state.last_use = state.producers;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    for (const auto &stub : replay_queue_[entry_index].input_stubs) {
      if (stub == nullptr) {
        continue;
      }
      const auto producer_iter = state.producers.find(stub.get());
      if (producer_iter != state.producers.end() && producer_iter->second <= entry_index) {
        state.last_use[stub.get()] = std::max(state.last_use[stub.get()], entry_index);
      }
    }
  }
  return state;
}

void LazySchedulerReplayHandle::CompileStubReleaseActions(const StubLifetimeState &state) {
  for (const auto &item : state.producers) {
    const auto *stub_ptr = item.first;
    if (state.final_outputs.count(stub_ptr) != 0 || state.ambiguous.count(stub_ptr) != 0) {
      continue;
    }
    const auto use_iter = state.last_use.find(stub_ptr);
    const auto ref_iter = state.references.find(stub_ptr);
    if (use_iter == state.last_use.end() || use_iter->second >= release_after_entry_.size() ||
        ref_iter == state.references.end()) {
      continue;
    }
    release_after_entry_[use_iter->second].stubs.push_back(ref_iter->second);
    planned_release_stubs_.insert(stub_ptr);
  }
}

void LazySchedulerReplayHandle::BuildLifetimePlan() {
  release_after_entry_.assign(replay_queue_.size(), ReplayReleaseAction{});
  planned_release_stubs_.clear();
  protected_lifetime_resource_ids_.clear();
  if (replay_queue_.empty()) {
    return;
  }

  LifetimeResourceState resources;
  SeedLifetimeResourceGroups(&resources);
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    const auto entry_resources = CollectEntryLifetimeResources(entry, &resources);
    RecordEntryLastUses(entry_resources, entry_index, &resources);
  }

  ProtectLifetimeRoots(&resources);

  CompileStorageReleaseActions(resources);

  const auto stub_lifetimes = CollectStubLifetimeState();
  CompileStubReleaseActions(stub_lifetimes);

  size_t action_count = 0;
  size_t resource_count = 0;
  for (auto &action : release_after_entry_) {
    std::sort(action.resource_ids.begin(), action.resource_ids.end());
    action.resource_ids.erase(std::unique(action.resource_ids.begin(), action.resource_ids.end()),
                              action.resource_ids.end());
    if (!action.empty()) {
      ++action_count;
      resource_count += action.resource_ids.size();
    }
  }
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] lifetime plan built"
                 << ", release_points=" << action_count << ", releasable_resources=" << resource_count
                 << ", releasable_stubs=" << planned_release_stubs_.size()
                 << ", protected_resources=" << protected_lifetime_resource_ids_.size();
  }
}

LazySchedulerReplayHandle::ReplayTensorBindings LazySchedulerReplayHandle::BuildRuntimeTensorBindings() const {
  ReplayTensorBindings result;
  for (const auto &item : tensor_refs_) {
    const auto tensor = item.second.lock();
    if (tensor != nullptr) {
      result[item.first] = tensor;
    }
  }
  return result;
}

bool LazySchedulerReplayHandle::RefreshStorageAliases(uint64_t resource_id, const tensor::TensorPtr &tensor,
                                                      ReplayTensorBindings *runtime_tensors,
                                                      ReplayRuntimeShapes *runtime_shapes) const {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  MS_EXCEPTION_IF_NULL(runtime_shapes);
  if (tensor == nullptr) {
    return false;
  }
  (*runtime_tensors)[resource_id] = tensor;
  (*runtime_shapes)[resource_id] = tensor->shape();
  const auto group_iter = storage_aliases_.find(resource_id);
  if (group_iter == storage_aliases_.end()) {
    return true;
  }
  const auto &source_address = tensor->device_address();
  if (source_address == nullptr || source_address->device_pointer() == nullptr) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] cannot refresh storage aliases: source address is unavailable"
                   << ", resource_id=" << resource_id;
    }
    return false;
  }
  for (const auto alias_id : group_iter->second) {
    if (alias_id == resource_id) {
      continue;
    }
    const auto ref_iter = tensor_refs_.find(alias_id);
    const auto alias_tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
    if (alias_tensor == nullptr || alias_tensor->device_address() == nullptr) {
      // Alias groups are observations from capture time. A weak member that
      // expired after an earlier replay is no longer owned by a reusable
      // closure and therefore needs no runtime binding. Members still needed
      // by a direct view/inplace task remain alive through that task closure.
      continue;
    }
    auto alias_address = alias_tensor->device_address();
    if (alias_address->device_pointer() != source_address->device_pointer()) {
      alias_address->set_device_pointer(source_address->device_pointer());
    }
    (*runtime_tensors)[alias_id] = alias_tensor;
    (*runtime_shapes)[alias_id] = alias_tensor->shape();
  }
  return true;
}

bool LazySchedulerReplayHandle::RefreshFrontendOutputs(const ReplayQueueEntry &entry,
                                                       ReplayTensorBindings *runtime_tensors,
                                                       ReplayRuntimeShapes *runtime_shapes) const {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  MS_EXCEPTION_IF_NULL(runtime_shapes);
  if (entry.output_metadata.empty()) {
    return true;
  }
  std::vector<tensor::TensorPtr> outputs;
  for (const auto &stub : entry.output_stubs) {
    if (stub == nullptr) {
      return false;
    }
    tensor::FlattenOutputs(stub->WaitValue(), &outputs);
  }
  if (outputs.size() != entry.output_metadata.size()) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] cannot refresh Frontend outputs: tensor count changed"
                   << ", op=" << entry.op_name << ", capture_id=" << entry.capture_id << ", outputs=" << outputs.size()
                   << ", metadata=" << entry.output_metadata.size();
    }
    return false;
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i] == nullptr) {
      return false;
    }
    const auto resource_id = entry.output_metadata[i].resource_id;
    auto rebound_tensor = outputs[i];
    const auto ref_iter = tensor_refs_.find(resource_id);
    const auto captured_tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
    if (captured_tensor != nullptr && captured_tensor != outputs[i]) {
      captured_tensor->shallow_copy_from(*outputs[i]);
      rebound_tensor = captured_tensor;
    }
    if (!RefreshStorageAliases(resource_id, rebound_tensor, runtime_tensors, runtime_shapes)) {
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] cannot refresh Frontend output aliases"
                     << ", op=" << entry.op_name << ", capture_id=" << entry.capture_id
                     << ", resource_id=" << resource_id;
      }
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::PrepareFrontendTensorBindings(const ReplayQueueEntry &entry,
                                                              const ReplayTensorBindings &runtime_tensors) const {
  // A compact Device-only producer drops its own output-stub references after
  // capture, while a downstream Frontend boundary still owns the corresponding
  // input StubNode. Publish the producer's current replay descriptor through
  // that surviving edge before re-entering DispatchOp. Identity-style
  // frontends such as same-dtype ToDtype otherwise read the freed capture
  // Tensor even though runtime_tensors already contains the fresh Device
  // output under the same logical resource id.
  for (const auto &stub : entry.input_stubs) {
    if (stub == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      continue;
    }
    const auto resource_id = static_cast<uint64_t>(tensors.front()->id());
    const auto runtime_iter = runtime_tensors.find(resource_id);
    if (runtime_iter == runtime_tensors.end() || runtime_iter->second == nullptr ||
        runtime_iter->second == tensors.front()) {
      continue;
    }
    stub->SetValue(runtime_iter->second);
  }
  for (const auto &binding : entry.frontend_input_bindings) {
    const auto captured_tensor = binding.tensor.lock();
    // Some generated calls expose a temporary materialized wrapper in their
    // input list while the replay closure itself retains only the source stub.
    // Once that wrapper expires there is no saved closure object to rebind.
    if (captured_tensor == nullptr) {
      continue;
    }
    const auto runtime_iter = runtime_tensors.find(binding.resource_id);
    if (runtime_iter == runtime_tensors.end() || runtime_iter->second == nullptr) {
      return false;
    }
    if (captured_tensor != runtime_iter->second) {
      captured_tensor->shallow_copy_from(*runtime_iter->second);
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::RejectRuntimeBinding(const ReplayQueueEntry &entry, const std::string &detail) {
  last_invalid_reason_ = "cannot prepare Device tensor bindings for operator '" + entry.op_name + "': " + detail;
  return false;
}

bool LazySchedulerReplayHandle::NeedsDeviceTensorCopy(const tensor::TensorPtr &target,
                                                      const tensor::TensorPtr &source) const {
  return target->device_address() != source->device_address() || target->shape() != source->shape() ||
         ((retained_device_buffers_active_ || (enable_aclgraph_lowering_ && retain_device_buffers_requested_ &&
                                               !symint_enabled_ && !enable_compatible_frontend_replay_))
            ? target->data_type() != source->data_type()
            : NormalizeReplayInputDtype(target->Dtype()) != NormalizeReplayInputDtype(source->Dtype())) ||
         target->need_pipeline_sync() != source->need_pipeline_sync();
}

void LazySchedulerReplayHandle::CopyDeviceTensor(const tensor::TensorPtr &target, const tensor::TensorPtr &source,
                                                 bool allow_async_rebind) {
  if (allow_async_rebind) {
    // Eager shallow_copy_from drains all lazy tasks. Here the checked
    // pure Device graph has a single logical source for this target:
    // roots are rebound before replay, compact producer addresses keep
    // their identity, and consumers execute in captured order. Binding
    // the descriptor must not drain that already ordered pipeline.
    const bool previous_sync = target->need_pipeline_sync();
    target->set_need_pipeline_sync(false);
    try {
      target->shallow_copy_from(*source);
    } catch (...) {
      target->set_need_pipeline_sync(previous_sync);
      throw;
    }
    // shallow_copy_from restores the source's synchronization flag.
    ++timing_counters_.async_binding_copies;
  } else {
    target->shallow_copy_from(*source);
  }
}

bool LazySchedulerReplayHandle::PrepareTensorBinding(const ReplayQueueEntry &entry, const DeviceTensorBinding &binding,
                                                     ReplayTensorBindings *runtime_tensors, bool allow_async_rebind) {
  tensor::TensorPtr source;
  tensor::TensorPtr target;
  if (binding.dynamic_source) {
    const auto runtime_iter = runtime_tensors->find(binding.resource_id);
    source = runtime_iter == runtime_tensors->end() ? binding.source.lock() : runtime_iter->second;
    target = binding.target.lock();
  } else {
    source = binding.stable_source;
    target = binding.stable_target;
  }
  if (source == nullptr) {
    return RejectRuntimeBinding(entry, "source resource " + std::to_string(binding.resource_id) + " is unavailable");
  }
  if (target == nullptr) {
    if (binding.target_required) {
      return RejectRuntimeBinding(entry, "target resource " + std::to_string(binding.resource_id) + " is unavailable");
    }
    return true;
  }
  if (target == source) {
    return true;
  }
  if (binding.compact) {
    const auto &runtime_address = source->device_address();
    if (runtime_address == nullptr) {
      return RejectRuntimeBinding(entry,
                                  "runtime input address " + std::to_string(binding.resource_id) + " is unavailable");
    }
    if (target->device_address() != runtime_address) {
      target->set_device_address(runtime_address);
    }
    if (target->shape() != source->shape()) {
      target->set_shape(source->shape());
    }
  } else {
    const auto &runtime_address = source->device_address();
    if (runtime_address == nullptr) {
      return RejectRuntimeBinding(entry,
                                  "runtime input address " + std::to_string(binding.resource_id) + " is unavailable");
    }
    if (NeedsDeviceTensorCopy(target, source)) {
      CopyDeviceTensor(target, source, allow_async_rebind && binding.async_rebind_safe);
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::PrepareViewBindings(const ReplayQueueEntry &entry,
                                                    ReplayTensorBindings *runtime_tensors) {
  // A view task creates its output wrapper synchronously and its queued Device
  // closure only prepares the input allocation. Reconnect the cached view
  // descriptors to the current logical input allocation.
  for (const auto &binding : entry.device_view_bindings) {
    tensor::TensorPtr input;
    if (binding.dynamic_input) {
      const auto runtime_iter = runtime_tensors->find(binding.input_resource_id);
      input = runtime_iter == runtime_tensors->end() ? binding.input.lock() : runtime_iter->second;
    } else {
      input = binding.stable_input;
    }
    if (input == nullptr || input->device_address() == nullptr) {
      return RejectRuntimeBinding(
        entry, "view input resource " + std::to_string(binding.input_resource_id) + " has no runtime address");
    }
    const auto &input_address = input->device_address();
    for (const auto &output : binding.outputs) {
      const auto tensor = output.stable_tensor == nullptr ? output.tensor.lock() : output.stable_tensor;
      if (tensor == nullptr || tensor->device_address() == nullptr || tensor->shape() != output.shape) {
        return RejectRuntimeBinding(
          entry, "view output descriptor " + std::to_string(output.resource_id) + " is unavailable or incompatible");
      }
      auto output_address = tensor->device_address();
      if (output_address->GetSize() != input_address->GetSize()) {
        output_address->SetSize(input_address->GetSize());
      }
      if (output_address->device_pointer() != input_address->device_pointer()) {
        output_address->set_device_pointer(input_address->device_pointer());
      }
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::PrepareDeviceTensorBindings(const ReplayQueueEntry &entry,
                                                            ReplayTensorBindings *runtime_tensors,
                                                            bool allow_async_rebind) {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  const bool profile_phases = ReplayPhaseTimingEnabled();
  const auto tensor_bind_start = profile_phases ? SteadyClock::now() : SteadyClock::time_point{};
  for (const auto &binding : entry.device_tensor_bindings) {
    if (!PrepareTensorBinding(entry, binding, runtime_tensors, allow_async_rebind)) return false;
  }
  if (profile_phases) {
    timing_counters_.replay_tensor_bind_ns += ElapsedNanoseconds(tensor_bind_start);
  }
  ReplayPhaseTimer view_timer(profile_phases ? &timing_counters_.replay_view_bind_ns : nullptr);
  return PrepareViewBindings(entry, runtime_tensors);
}

bool LazySchedulerReplayHandle::RefreshDeviceOutputs(const ReplayQueueEntry &entry,
                                                     ReplayTensorBindings *runtime_tensors,
                                                     ReplayRuntimeShapes *runtime_shapes) const {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  MS_EXCEPTION_IF_NULL(runtime_shapes);
  for (const auto &output : entry.device_output_bindings) {
    const auto tensor = output.tensor.lock();
    if (tensor != nullptr) {
      if (!RefreshStorageAliases(output.resource_id, tensor, runtime_tensors, runtime_shapes)) {
        return false;
      }
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ValidatePythonShapeGuard(const PythonShapeGuard &guard,
                                                         const ReplayRuntimeShapes &runtime_shapes) {
  const auto runtime_iter = runtime_shapes.find(guard.resource_id);
  if (runtime_iter == runtime_shapes.end()) {
    last_invalid_reason_ = "Python-visible tensor shape is unavailable during replay";
    return false;
  }
  const bool guards_rank = guard.dim == -1;
  if (guard.dim < -1 || (!guards_rank && static_cast<size_t>(guard.dim) >= runtime_iter->second.size())) {
    last_invalid_reason_ = "Python-visible tensor shape is unavailable during replay";
    return false;
  }
  const auto actual = guards_rank ? static_cast<int64_t>(runtime_iter->second.size())
                                  : runtime_iter->second[static_cast<size_t>(guard.dim)];
  if (actual != guard.expected) {
    std::ostringstream reason;
    reason << "Python-visible tensor " << (guards_rank ? "rank" : "extent") << " changed for resource "
           << guard.resource_id;
    if (!guards_rank) {
      reason << " at dim " << guard.dim;
    }
    reason << " (captured " << guard.expected << ", current " << actual << ")";
    last_invalid_reason_ = reason.str();
    return false;
  }
  return true;
}

bool LazySchedulerReplayHandle::ValidatePythonRootShapeGuards(const ReplayRuntimeShapes &runtime_shapes) {
  for (const auto &guard : python_root_shape_guards_) {
    if (!ValidatePythonShapeGuard(guard, runtime_shapes)) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ValidatePythonShapeGuardsBeforeReplay(const ReplayRuntimeShapes &runtime_shapes,
                                                                      SymbolicEvaluationCache *evaluation_cache) {
  MS_EXCEPTION_IF_NULL(evaluation_cache);
  for (const auto &precheck : python_shape_prechecks_) {
    if (precheck.producer_index >= replay_queue_.size()) {
      last_invalid_reason_ = "Python-visible tensor shape cannot be validated before an observable mutation";
      return false;
    }
    const auto &entry = replay_queue_[precheck.producer_index];
    if (precheck.output_index >= entry.symbolic_output_shapes.size()) {
      last_invalid_reason_ = "Python-visible tensor shape has no symbolic producer before an observable mutation";
      return false;
    }
    const auto &symbolic_shape = entry.symbolic_output_shapes[precheck.output_index];
    std::optional<int64_t> actual;
    if (precheck.guard.dim == -1) {
      const bool rank_is_stable =
        std::all_of(symbolic_shape.begin(), symbolic_shape.end(), [](const auto &dim) { return dim.IsPrecise(); });
      if (rank_is_stable) {
        actual = static_cast<int64_t>(symbolic_shape.size());
      }
    } else if (precheck.guard.dim >= 0 && static_cast<size_t>(precheck.guard.dim) < symbolic_shape.size()) {
      actual = symbolic_shape[static_cast<size_t>(precheck.guard.dim)].Evaluate(runtime_shapes, evaluation_cache);
    }
    if (!actual.has_value()) {
      last_invalid_reason_ = "Python-visible tensor shape cannot be resolved before an observable mutation";
      return false;
    }
    if (*actual != precheck.guard.expected) {
      std::ostringstream reason;
      reason << "Python-visible tensor " << (precheck.guard.dim == -1 ? "rank" : "extent") << " changed for resource "
             << precheck.guard.resource_id;
      if (precheck.guard.dim != -1) {
        reason << " at dim " << precheck.guard.dim;
      }
      reason << " (captured " << precheck.guard.expected << ", current " << *actual
             << ") before an observable mutation";
      last_invalid_reason_ = reason.str();
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ValidatePythonShapeGuards(const ReplayQueueEntry &entry,
                                                          const ReplayRuntimeShapes &runtime_shapes) {
  for (const auto &output : entry.output_metadata) {
    const auto guards_iter = python_shape_guards_by_resource_.find(output.resource_id);
    if (guards_iter == python_shape_guards_by_resource_.end()) {
      continue;
    }
    for (const auto &guard : guards_iter->second) {
      if (!ValidatePythonShapeGuard(guard, runtime_shapes)) {
        return false;
      }
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::InputDtypesMatch(const ReplayQueueEntry &entry,
                                                 const ReplayTensorBindings &runtime_tensors) const {
  for (const auto &metadata : entry.input_metadata) {
    const auto iter = runtime_tensors.find(metadata.resource_id);
    if (iter == runtime_tensors.end()) {
      return false;
    }
    const auto &tensor = iter->second;
    if (tensor == nullptr || tensor->shape().size() != metadata.shape.size() ||
        NormalizeReplayInputDtype(tensor->Dtype()) != metadata.dtype) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::DeviceOutputsAvailable(const ReplayQueueEntry &entry) const {
  if (entry.output_stubs.empty()) {
    return true;
  }
  if (entry.device_output_stub_bindings.size() != entry.output_stubs.size() ||
      entry.device_output_stub_bindings.size() != entry.output_metadata.size()) {
    return false;
  }
  for (size_t i = 0; i < entry.device_output_stub_bindings.size(); ++i) {
    const auto &binding = entry.device_output_stub_bindings[i];
    const auto tensor = binding.tensor.lock();
    if (binding.stub == nullptr || tensor == nullptr) {
      return false;
    }
    // Frontend replay reuses the captured logical resource id but may resize
    // its compact output descriptor. A later return to the captured input
    // shape must not select the persistent Device task until that descriptor
    // has been restored by Frontend inference; ACLNN validates the output
    // buffer shape before launch and would otherwise reject the stale tensor.
    const auto &metadata = entry.output_metadata[i];
    // The descriptor's expected dtype was verified against capture metadata.
    // Comparing TypeId preserves the same guard even after graph fallback.
    const bool use_exact_dtype =
      retained_device_buffers_active_ || (enable_aclgraph_lowering_ && retain_device_buffers_requested_ &&
                                          !symint_enabled_ && !enable_compatible_frontend_replay_);
    const bool dtype_matches = use_exact_dtype && binding.exact_dtype != kTypeUnknown
                                 ? tensor->data_type() == binding.exact_dtype
                                 : NormalizeReplayInputDtype(tensor->Dtype()) == metadata.dtype;
    if (tensor->shape() != metadata.shape || !dtype_matches) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::RebindDeviceOutputs(const ReplayQueueEntry &entry) const {
  if (!DeviceOutputsAvailable(entry)) {
    return false;
  }
  for (const auto &binding : entry.device_output_stub_bindings) {
    const auto tensor = binding.tensor.lock();
    if (tensor == nullptr) {
      return false;
    }
    binding.stub->SetValue(tensor);
  }
  return true;
}

runtime::ReplayTaskStage LazySchedulerReplayHandle::SelectReplayStage(const ReplayQueueEntry &entry,
                                                                      const ReplayRuntimeShapes &runtime_shapes,
                                                                      const ReplayTensorBindings &runtime_tensors,
                                                                      SymbolicEvaluationCache *evaluation_cache) const {
  if (frontend_replay_only_ ||
      (entry.symint_bindings != nullptr && !entry.symint_bindings->MatchesCapturedValues(runtime_shapes))) {
    return frontend_replay_available_ && entry.frontend_task != nullptr ? runtime::ReplayTaskStage::kPyBoostTask
                                                                        : runtime::ReplayTaskStage::kNone;
  }
  // A preceding Frontend replay may publish a fresh Tensor handle. Device
  // bindings are refreshed from runtime_tensors before dispatch, so legality
  // remains a per-operator decision instead of permanently forcing every
  // downstream operator back to Frontend.
  const bool has_device_boundary = entry.device_identity_bridge || !entry.backend_tasks.empty();
  if (backend_replay_available_ && has_device_boundary && InputDtypesMatch(entry, runtime_tensors) &&
      DeviceOutputsAvailable(entry) &&
      SymbolicShapeAnalyzer::GuardMatches(entry.symbolic_output_shapes, entry.output_metadata, runtime_shapes,
                                          evaluation_cache)) {
    return runtime::ReplayTaskStage::kDeviceTask;
  }
  if (frontend_replay_available_ && entry.frontend_task != nullptr) {
    return runtime::ReplayTaskStage::kPyBoostTask;
  }
  return runtime::ReplayTaskStage::kNone;
}

std::shared_ptr<const std::unordered_set<const void *>> LazySchedulerReplayHandle::BuildReplayStorageProtection() {
  if (retained_no_release_actions_) {
    return nullptr;
  }
  ReplayPhaseTimer timer(ReplayPhaseTimingEnabled() ? &timing_counters_.storage_protection_ns : nullptr);
  ++timing_counters_.storage_protection_builds;
  timing_counters_.storage_protection_resources += protected_lifetime_resource_ids_.size();
  auto storage_keys = std::make_shared<std::unordered_set<const void *>>();
  for (const auto resource_id : protected_lifetime_resource_ids_) {
    const auto runtime_iter = runtime_tensors_.find(resource_id);
    if (runtime_iter != runtime_tensors_.end()) {
      AddProtectedStorageKeys(runtime_iter->second, storage_keys.get());
    }
    const auto ref_iter = tensor_refs_.find(resource_id);
    if (ref_iter != tensor_refs_.end()) {
      AddProtectedStorageKeys(ref_iter->second.lock(), storage_keys.get());
    }
  }
  return storage_keys;
}

bool LazySchedulerReplayHandle::DispatchReleaseAction(
  size_t entry_index, const ReplayTensorBindings &runtime_tensors, bool async, runtime::OpExecutor *executor,
  const std::shared_ptr<const std::unordered_set<const void *>> &protected_storage_keys,
  const std::shared_ptr<runtime::PyBoostDeviceTask> &post_run_task) {
  ReplayPhaseTimer phase_timer(ReplayPhaseTimingEnabled() ? &timing_counters_.replay_release_setup_ns : nullptr);
  if (entry_index >= release_after_entry_.size() || release_after_entry_[entry_index].empty()) {
    return false;
  }
  const auto &action = release_after_entry_[entry_index];
  auto payload = cached_replay_stages_.size() == replay_queue_.size() ? action.compiled_payload : nullptr;
  if (payload != nullptr) {
    ++timing_counters_.compiled_release_hits;
  } else {
    auto resolved = std::make_shared<ReplayReleasePayload>();
    for (const auto &stub : action.stubs) {
      if (symint_retained_stubs_.count(stub.get()) == 0) resolved->stubs.push_back(stub);
    }
    std::unordered_set<const tensor::Tensor *> seen_tensors;
    for (const auto resource_id : action.resource_ids) {
      const auto iter = runtime_tensors.find(resource_id);
      if (iter != runtime_tensors.end() && iter->second != nullptr && seen_tensors.insert(iter->second.get()).second) {
        resolved->tensors.push_back(iter->second);
      }
      const auto ref_iter = tensor_refs_.find(resource_id);
      const auto tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
      if (tensor != nullptr && seen_tensors.insert(tensor.get()).second) {
        resolved->tensors.push_back(tensor);
      }
    }
    payload = std::move(resolved);
  }
  auto release_func = [payload = std::move(payload), protected_storage_keys]() {
    (void)ReleaseTensorStorage(payload->tensors, {}, protected_storage_keys);
    for (const auto &stub : payload->stubs) {
      if (stub != nullptr) {
        stub->ClearValue();
      }
    }
  };
  if (async) {
    MS_EXCEPTION_IF_NULL(executor);
    // Preserve backend/launch ordering without draining the launch queue for
    // every last use. The marker runs behind the producer/consumer backend
    // task and appends the actual release to the launch queue behind that
    // task's kernel launches. This is equivalent to waiting for launches to
    // be submitted, but it keeps subsequent backend preparation pipelined.
    auto enqueue_release = [release_func = std::move(release_func)]() mutable {
      EnqueueReplayRelease(std::move(release_func));
    };
    if (post_run_task != nullptr) {
      post_run_task->SetPostRunFunc(std::move(enqueue_release));
      return true;
    }
    auto release_marker = std::make_shared<runtime::PassthroughNoWaitDeviceTask>(std::move(enqueue_release));
    release_marker->set_task_id(runtime::AsyncTask::MakeId());
    executor->PushSimpleOpRunTask(release_marker);
  } else {
    runtime::Pipeline::Get().launch_stage()->Wait();
    release_func();
  }
  return true;
}

bool LazySchedulerReplayHandle::CollectFrontendOutputStubs(FrontendStubPlanState *state) {
  for (const auto &entry : replay_queue_) {
    for (const auto &stub : entry.output_stubs) {
      if (stub == nullptr || !state->all_outputs.insert(stub.get()).second) {
        frontend_stub_replay_reject_reason_ = "ambiguous output promise: " + entry.op_name;
        return false;
      }
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::RecordFrontendStubInputs(ReplayQueueEntry *entry, size_t entry_index,
                                                         FrontendStubPlanState *state) {
  for (const auto &stub : entry->input_stubs) {
    if (stub == nullptr ||
        (state->all_outputs.count(stub.get()) != 0 && state->produced_stubs.count(stub.get()) == 0)) {
      frontend_stub_replay_reject_reason_ = "non-topological promise: " + entry->op_name;
      return false;
    }
    if (state->all_outputs.count(stub.get()) == 0) {
      std::vector<tensor::TensorPtr> tensors;
      tensor::FlattenOutputs(stub->WaitValue(), &tensors);
      for (const auto &tensor : tensors) {
        if (tensor != nullptr) {
          state->roots.insert(static_cast<uint64_t>(tensor->id()));
        }
      }
    } else {
      state->last_use[stub.get()] = entry_index;
    }
  }
  for (auto &binding : entry->frontend_input_bindings) {
    if (binding.tensor.expired() || state->roots.count(binding.resource_id) != 0) {
      continue;
    }
    const auto aliases = storage_aliases_.find(binding.resource_id);
    const bool produced_alias = aliases != storage_aliases_.end() &&
                                std::any_of(aliases->second.begin(), aliases->second.end(), [state](uint64_t id) {
                                  return state->produced_resources.count(id) != 0 && state->roots.count(id) == 0;
                                });
    if (state->produced_resources.count(binding.resource_id) != 0 || produced_alias) {
      const auto source = state->source_stubs.find(binding.resource_id);
      if (source == state->source_stubs.end()) {
        frontend_stub_replay_reject_reason_ = "materialized input without producer promise: " + entry->op_name;
        return false;
      }
      binding.replay_source = source->second;
      state->last_use[source->second.get()] = entry_index;
      continue;
    }
    state->roots.insert(binding.resource_id);
  }
  return true;
}

bool LazySchedulerReplayHandle::RecordFrontendStubOutputs(const ReplayQueueEntry &entry, size_t entry_index,
                                                          FrontendStubPlanState *state) {
  for (size_t output_index = 0; output_index < entry.output_stubs.size(); ++output_index) {
    const auto &stub = entry.output_stubs[output_index];
    state->produced_stubs.insert(stub.get());
    state->last_use[stub.get()] = entry_index;
    state->stub_refs[stub.get()] = stub;
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    std::unordered_set<uint64_t> resource_ids{entry.output_metadata[output_index].resource_id};
    for (const auto &tensor : tensors) {
      if (tensor != nullptr) {
        resource_ids.insert(static_cast<uint64_t>(tensor->id()));
      }
    }
    for (const auto resource_id : resource_ids) {
      // Conditional aliasing can make two captured logical values share an
      // identity but diverge at another shape. Keep those traces on the
      // conservative path; dtype identities and explicit mutations are stable.
      if ((state->produced_resources.count(resource_id) != 0 || state->roots.count(resource_id) != 0) &&
          entry.op_name != "ToDtype" && entry.op_name != "Cast" && !entry.writes_mutable_resources &&
          !entry.mutates_external_state &&
          !(entry.shape_invariant_identity && entry.identity_input_resource_id == resource_id)) {
        frontend_stub_replay_reject_reason_ = "ambiguous tensor identity: " + entry.op_name;
        return false;
      }
      state->produced_resources.insert(resource_id);
      state->source_stubs[resource_id] = stub;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::BindFrontendStubFinalOutputs(const FrontendStubPlanState &state) {
  for (const auto &guard : python_root_shape_guards_) {
    if (state.roots.count(guard.resource_id) == 0) {
      frontend_stub_replay_reject_reason_ = "guarded materialized root";
      return false;
    }
  }
  for (const auto &stub : captured_output_stubs_) {
    std::vector<tensor::TensorPtr> tensors;
    if (stub != nullptr) {
      tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    }
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      frontend_stub_replay_reject_reason_ = "unbound final output";
      frontend_stub_output_targets_.clear();
      return false;
    }
    frontend_stub_output_targets_.push_back(tensors.front());
  }
  return true;
}

void LazySchedulerReplayHandle::CompileFrontendStubReleases(const FrontendStubPlanState &state) {
  std::unordered_set<const stub::StubNode *> final_stubs;
  for (const auto &stub : captured_output_stubs_) {
    final_stubs.insert(stub.get());
  }
  frontend_stub_release_after_.assign(replay_queue_.size(), {});
  for (const auto &item : state.last_use) {
    if (final_stubs.count(item.first) == 0) {
      frontend_stub_release_after_[item.second].push_back(state.stub_refs.at(item.first));
    }
  }
}

void LazySchedulerReplayHandle::CompileFrontendStubReplay() {
  frontend_stub_replay_ = false;
  frontend_stub_output_targets_.clear();
  if (!frontend_replay_only_) {
    return;
  }
  FrontendStubPlanState state;
  if (!CollectFrontendOutputStubs(&state)) return;
  state.roots = static_input_resource_ids_;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    auto &entry = replay_queue_[entry_index];
    if (entry.frontend_task == nullptr || entry.output_metadata.size() != entry.output_stubs.size()) {
      frontend_stub_replay_reject_reason_ = "missing Frontend or output metadata: " + entry.op_name;
      return;
    }
    if (!RecordFrontendStubInputs(&entry, entry_index, &state)) return;
    if (!RecordFrontendStubOutputs(entry, entry_index, &state)) return;
  }
  if (!BindFrontendStubFinalOutputs(state)) return;
  CompileFrontendStubReleases(state);
  frontend_stub_replay_reject_reason_.clear();
  frontend_stub_replay_ = true;
}

void LazySchedulerReplayHandle::ClearMaterializedFrontendInputs() const {
  for (const auto &entry : replay_queue_) {
    for (const auto &binding : entry.frontend_input_bindings) {
      const auto target = binding.tensor.lock();
      if (binding.replay_source != nullptr && target != nullptr &&
          std::find(frontend_stub_output_targets_.begin(), frontend_stub_output_targets_.end(), target) ==
            frontend_stub_output_targets_.end()) {
        // Detach this descriptor, not the shared address object: final
        // outputs and views may still own the same allocation.
        target->set_device_address(nullptr);
      }
    }
  }
}

bool LazySchedulerReplayHandle::CollectFrontendRebindings(const ReplayQueueEntry &entry,
                                                          FrontendSourceBindings *bound_sources,
                                                          PendingFrontendBindings *pending_bindings) {
  for (const auto &binding : entry.frontend_input_bindings) {
    const auto target = binding.tensor.lock();
    if (binding.replay_source == nullptr || target == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(binding.replay_source->WaitValue(), &tensors);
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      last_invalid_reason_ = "materialized Frontend input has no producer value";
      return false;
    }
    if (target != tensors.front() && (*bound_sources)[target.get()].lock() != tensors.front()) {
      pending_bindings->emplace_back(target, tensors.front());
    }
  }
  return true;
}

void LazySchedulerReplayHandle::ClearFrontendStubValues() const {
  for (const auto &stubs : frontend_stub_release_after_) {
    for (const auto &stub : stubs) stub->ClearValue();
  }
}

bool LazySchedulerReplayHandle::ValidateFrontendOutputShapeGuards(const ReplayQueueEntry &entry) {
  const bool has_python_guard =
    std::any_of(entry.output_metadata.begin(), entry.output_metadata.end(),
                [this](const auto &output) { return python_shape_guards_by_resource_.count(output.resource_id) != 0; });
  if (has_python_guard) {
    // A synchronous Frontend closure publishes inferred shapes through its
    // output promises before launch. Only a proven value-independent shape
    // can be inspected without draining unrelated backend/launch work.
    // Unknown and value-dependent operators retain the full barrier.
    if (!symint_enabled_ || !entry.backend_shape_specializable) {
      runtime::Pipeline::Get().WaitAll();
    }
    for (size_t output_index = 0; output_index < entry.output_metadata.size(); ++output_index) {
      std::vector<tensor::TensorPtr> tensors;
      tensor::FlattenOutputs(entry.output_stubs[output_index]->WaitValue(), &tensors);
      if (tensors.size() != 1 || tensors.front() == nullptr) {
        last_invalid_reason_ = "Frontend promise cannot provide a Python-visible shape";
        return false;
      }
      runtime_shapes_[entry.output_metadata[output_index].resource_id] = tensors.front()->shape();
    }
    if (!ValidatePythonShapeGuards(entry, runtime_shapes_)) {
      runtime::Pipeline::Get().WaitAll();
      ClearFrontendStubValues();
      ClearMaterializedFrontendInputs();
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::PublishFrontendStubOutputs() {
  for (size_t index = 0; index < captured_output_stubs_.size(); ++index) {
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(captured_output_stubs_[index]->WaitValue(), &tensors);
    if (tensors.size() != 1 || tensors.front() == nullptr) {
      last_invalid_reason_ = "Frontend promise cannot publish a final output";
      return false;
    }
    const auto &target = frontend_stub_output_targets_[index];
    if (target != tensors.front()) {
      target->shallow_copy_from(*tensors.front());
      captured_output_stubs_[index]->SetValue(target);
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ReplayFrontendStubs() {
  // The ordinary Frontend closures pass fresh tensors through their promises.
  // Materialized inputs have explicit producer promises and are rebound only
  // at a pipeline barrier. Other dataflow uses fresh tensors directly.
  GilReleaseWithCheck no_gil;
  if (!ValidateSymIntGuards(0)) return false;
  FrontendSourceBindings bound_sources;
  for (size_t index = 0; index < replay_queue_.size(); ++index) {
    const auto &entry = replay_queue_[index];
    PendingFrontendBindings pending_bindings;
    if (!CollectFrontendRebindings(entry, &bound_sources, &pending_bindings)) return false;
    const bool needs_effect_barrier = entry.HasSideEffects();
    if (needs_effect_barrier || !pending_bindings.empty()) {
      // A mutating Frontend can change descriptors still read by queued
      // backend/launch tasks. Preserve the original synchronization on both
      // sides of effects, while ordinary tensor dataflow remains pipelined.
      runtime::Pipeline::Get().WaitAll();
    }
    for (const auto &binding : pending_bindings) {
      binding.first->shallow_copy_from(*binding.second);
      bound_sources[binding.first.get()] = binding.second;
    }
    ++timing_counters_.frontend_replay_entries;
    entry.frontend_task->set_task_id(runtime::AsyncTask::MakeId());
    entry.frontend_task->Run();
    if (!ValidateSymIntGuards(index + 1)) return false;
    if (needs_effect_barrier) {
      runtime::Pipeline::Get().WaitAll();
      bound_sources.clear();
    }
    if (!ValidateFrontendOutputShapeGuards(entry)) return false;
    // A consumed promise can drop its value immediately: generated backend
    // tasks already retain their Tensor arguments. Never clear final outputs.
    for (const auto &stub : frontend_stub_release_after_[index]) {
      if (symint_retained_stubs_.count(stub.get()) == 0) stub->ClearValue();
    }
  }
  runtime::Pipeline::Get().WaitAll();
  if (!PublishFrontendStubOutputs()) return false;
  ClearMaterializedFrontendInputs();
  if (symint_enabled_) {
    ClearFrontendStubValues();
  }
  if (cached_replay_stages_.empty()) {
    BuildReplayStageCache(
      std::vector<runtime::ReplayTaskStage>(replay_queue_.size(), runtime::ReplayTaskStage::kPyBoostTask));
  }
  py::gil_scoped_acquire acquire;
  if (!PublishCapturedOutputs()) {
    return false;
  }
  last_invalid_reason_.clear();
  return true;
}

void LazySchedulerReplayHandle::ExecuteBackendReplayBatch(std::vector<std::shared_ptr<runtime::AsyncTask>> *tasks,
                                                          const std::shared_ptr<ReleaseBatchCounters> &counters) {
  std::vector<std::function<void()>> releases;
  releases.reserve(tasks->size());
  auto *previous = g_replay_release_batch;
  g_replay_release_batch = &releases;
  const auto flush_releases = [&]() {
    g_replay_release_batch = previous;
    if (!releases.empty()) {
      counters->launches.fetch_add(1, std::memory_order_relaxed);
      counters->actions.fetch_add(releases.size(), std::memory_order_relaxed);
      // Retain shared release payloads independently of the plan. The
      // launch marker follows every kernel in this microbatch; delaying
      // an earlier last use to this point cannot free data too early.
      EnqueueReplayRelease([actions = std::move(releases)]() {
        for (const auto &action : actions) {
          action();
        }
      });
    }
  };
  try {
    for (auto &task : *tasks) {
      task->Run();
      // Preserve legacy compiler-status ownership after each task.
      task.reset();
    }
  } catch (...) {
    const auto error = std::current_exception();
    try {
      flush_releases();
    } catch (...) {
      // The thread-local recorder is restored before any allocation.
      // Keep the original execution error if release enqueue also fails.
    }
    std::rethrow_exception(error);
  }
  flush_releases();
}

void LazySchedulerReplayHandle::FlushReplayBackendBatch(ReplayExecutionState *state) {
  if (state->pending_batch.empty()) {
    return;
  }
  auto batch = std::make_shared<runtime::PassthroughNoWaitDeviceTask>(
    [tasks = std::move(state->pending_batch), counters = release_batch_counters_]() mutable {
      ExecuteBackendReplayBatch(&tasks, counters);
    });
  state->pending_batch.clear();
  state->pending_batch.reserve(state->backend_batch_tasks);
  ++timing_counters_.backend_batch_submissions;
  runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(batch->task_id());
  state->executor->PushSimpleOpRunTask(batch);
  state->has_pending_backend_tasks = true;
}

void LazySchedulerReplayHandle::InitializeReplayExecution(ReplayExecutionState *state, bool batch_backend,
                                                          bool profile_phases) const {
  static const bool need_sync = runtime::OpExecutor::NeedSync();
  state->executor = &runtime::OpExecutor::GetInstance();
  state->need_sync = need_sync;
  state->batch_backend = batch_backend;
  state->profile_phases = profile_phases;
  state->inline_backend = inline_device_dispatch_requested_ && retained_no_release_actions_;
  const bool streamed_backend = batch_backend && streamed_device_dispatch_requested_ && retained_no_release_actions_;
  state->backend_batch_tasks = streamed_backend ? 8 : 64;
  state->first_streamed_entry = streamed_backend;
  if (batch_backend) state->pending_batch.reserve(state->backend_batch_tasks);
  state->use_cached_stages = cached_replay_stages_.size() == replay_queue_.size() &&
                             cached_device_region_by_entry_.size() == replay_queue_.size();
  state->collect_observed_stages = !state->use_cached_stages;
  if (state->collect_observed_stages) state->observed_stages.reserve(replay_queue_.size());
}

bool LazySchedulerReplayHandle::ValidateCachedReplayRegion(size_t entry_index, ReplayExecutionState *state) {
  const auto region_index = cached_device_region_by_entry_[entry_index];
  if (region_index != SIZE_MAX) {
    if (region_index >= cached_device_regions_.size()) {
      last_invalid_reason_ = "cached Device region table is inconsistent";
      return false;
    }
    // A stable plan is guarded once at each maximal Device region. Exact
    // boundary input shapes imply every statically inferred shape inside
    // the region; Frontend value-dependent boundaries split regions and
    // refresh these inputs before the next guard.
    const auto region_guard_start = SteadyClock::now();
    const bool region_valid = ValidateDeviceRegionGuard(cached_device_regions_[region_index], runtime_tensors_);
    const auto region_guard_ns = ElapsedNanoseconds(region_guard_start);
    timing_counters_.symbolic_guard_ns += region_guard_ns;
    ++timing_counters_.symbolic_guard_calls;
    timing_counters_.device_region_guard_ns += region_guard_ns;
    ++timing_counters_.device_region_guard_calls;
    if (!region_valid) {
      if (state->batch_backend || retained_device_buffers_active_) {
        return false;
      }
      for (auto &graph : cached_aclgraph_regions_) {
        if (!graph.arena_bindings.empty()) DisableAclGraphRegion(&graph, "Device region guard changed");
      }
      // A Frontend output can legitimately replace an ephemeral Tensor
      // wrapper while preserving the plan. Discard the cached partition
      // and resume the original per-entry selector for this invocation;
      // it will choose a legal Frontend boundary or reject the plan.
      cached_replay_stages_.clear();
      aclgraph_plan_structure_stable_ = false;
      cached_device_plan_structure_bytes_ = 0;
      cached_device_regions_.clear();
      cached_device_region_by_entry_.clear();
      state->use_cached_stages = false;
      state->collect_observed_stages = false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::ResolveReplayEntryStage(size_t entry_index, ReplayExecutionState *state,
                                                        SymbolicEvaluationCache *evaluation_cache,
                                                        runtime::ReplayTaskStage *stage) {
  const auto &entry = replay_queue_[entry_index];
  runtime::ReplayTaskStage selected_stage = runtime::ReplayTaskStage::kNone;
  bool select_dynamically = !state->use_cached_stages;
  if (state->use_cached_stages) {
    if (!ValidateCachedReplayRegion(entry_index, state)) return false;
    select_dynamically = !state->use_cached_stages;
    if (state->use_cached_stages) {
      selected_stage = cached_replay_stages_[entry_index];
      // Root/Device-region shapes alone do not guard scalar arguments read
      // from other tensors (including value-dependent Frontend outputs).
      // Recheck every SymInt expression at its actual consumer boundary.
      if (selected_stage == runtime::ReplayTaskStage::kDeviceTask && entry.symint_bindings != nullptr &&
          !entry.symint_bindings->MatchesCapturedValues(runtime_shapes_)) {
        if (state->batch_backend) return false;
        cached_replay_stages_.clear();
        aclgraph_plan_structure_stable_ = false;
        cached_device_plan_structure_bytes_ = 0;
        cached_device_regions_.clear();
        cached_device_region_by_entry_.clear();
        state->use_cached_stages = false;
        state->collect_observed_stages = false;
        select_dynamically = true;
      }
    }
  }
  if (select_dynamically) {
    // Frontend execution may publish a new Tensor wrapper or a new shape.
    // Resolve every boundary on the first successful replay, then cache the
    // resulting region partition behind exact boundary guards.
    const auto symbolic_guard_start = SteadyClock::now();
    selected_stage = SelectReplayStage(entry, runtime_shapes_, runtime_tensors_, evaluation_cache);
    const auto symbolic_guard_ns = ElapsedNanoseconds(symbolic_guard_start);
    timing_counters_.symbolic_guard_ns += symbolic_guard_ns;
    ++timing_counters_.symbolic_guard_calls;
    const bool current_entry_selected_device = selected_stage == runtime::ReplayTaskStage::kDeviceTask;
    if (current_entry_selected_device && !state->previous_entry_selected_device) {
      timing_counters_.device_region_guard_ns += symbolic_guard_ns;
      ++timing_counters_.device_region_guard_calls;
    }
    state->previous_entry_selected_device = current_entry_selected_device;
    if (state->collect_observed_stages) {
      state->observed_stages.push_back(selected_stage);
    }
  }
  *stage = selected_stage;
  return true;
}

bool LazySchedulerReplayHandle::RejectReplayEntry(const ReplayQueueEntry &entry,
                                                  SymbolicEvaluationCache *evaluation_cache) {
  const bool has_device_tasks = backend_replay_available_ && !entry.backend_tasks.empty();
  const bool inputs_match = InputDtypesMatch(entry, runtime_tensors_);
  const bool outputs_available = DeviceOutputsAvailable(entry);
  const bool shapes_match = SymbolicShapeAnalyzer::GuardMatches(entry.symbolic_output_shapes, entry.output_metadata,
                                                                runtime_shapes_, evaluation_cache);
  std::ostringstream reason;
  reason << "no replay boundary validates for operator '" << entry.op_name << "'"
         << " (device_tasks=" << has_device_tasks << ", inputs=" << inputs_match << ", outputs=" << outputs_available
         << ", shapes=" << shapes_match
         << ", frontend=" << (frontend_replay_available_ && entry.frontend_task != nullptr) << ")";
  if (!inputs_match) {
    for (const auto &metadata : entry.input_metadata) {
      const auto runtime_iter = runtime_tensors_.find(metadata.resource_id);
      if (runtime_iter == runtime_tensors_.end()) {
        reason << "; missing input resource " << metadata.resource_id;
        break;
      }
      const auto &tensor = runtime_iter->second;
      if (tensor == nullptr) {
        reason << "; null input resource " << metadata.resource_id;
        break;
      }
      const auto actual_dtype = NormalizeReplayInputDtype(tensor->Dtype());
      if (tensor->shape().size() != metadata.shape.size() || actual_dtype != metadata.dtype) {
        reason << "; input resource " << metadata.resource_id << " expected rank/dtype " << metadata.shape.size() << "/"
               << metadata.dtype << " but got " << tensor->shape().size() << "/" << actual_dtype;
        break;
      }
    }
  }
  last_invalid_reason_ = reason.str();
  return false;
}

std::optional<bool> LazySchedulerReplayHandle::TryReplayAclGraphEntry(size_t *entry_index,
                                                                      runtime::ReplayTaskStage selected_stage,
                                                                      ReplayExecutionState *state) {
  if (selected_stage == runtime::ReplayTaskStage::kDeviceTask && state->use_cached_stages &&
      cached_aclgraph_region_by_entry_.size() == replay_queue_.size()) {
    const auto graph_region_index = cached_aclgraph_region_by_entry_[*entry_index];
    if (graph_region_index != SIZE_MAX) {
      if (graph_region_index >= cached_aclgraph_regions_.size()) {
        last_invalid_reason_ = "cached ACLGraph region table is inconsistent";
        return false;
      }
      auto &graph_region = cached_aclgraph_regions_[graph_region_index];
      if (ReplayAclGraphRegion(&graph_region, &runtime_tensors_, &runtime_shapes_, &state->has_pending_backend_tasks)) {
        *entry_index = graph_region.end - 1;
        state->previous_entry_selected_device = true;
        return true;
      }
    }
  }
  return std::nullopt;
}

bool LazySchedulerReplayHandle::ReplayFrontendEntry(size_t entry_index, ReplayExecutionState *state,
                                                    const ReplayStorageProtection &protected_storage_keys) {
  const auto &entry = replay_queue_[entry_index];
  ++timing_counters_.frontend_replay_entries;
  if (!frontend_replay_available_ || !IsFrontendReplayTask(entry.frontend_task)) {
    DisableFrontendReplay("frontend replay task table is inconsistent");
    return false;
  }
  if (state->has_pending_backend_tasks) {
    runtime::Pipeline::Get().WaitAll();
    state->has_pending_backend_tasks = false;
  }
  if (!PrepareFrontendTensorBindings(entry, runtime_tensors_)) {
    DisableFrontendReplay("captured Frontend tensor bindings are no longer available");
    return false;
  }
  entry.frontend_task->set_task_id(runtime::AsyncTask::MakeId());
  if (frontend_replay_only_) {
    // The Frontend worker already owns the ordered replay loop. Execute
    // the saved closure without trying to enqueue onto its own queue.
    // Backend/launch drains still precede descriptor refresh and release.
    entry.frontend_task->Run();
  } else {
    DispatchOp(entry.frontend_task);
  }
  runtime::Pipeline::Get().WaitAll();
  if (!RefreshFrontendOutputs(entry, &runtime_tensors_, &runtime_shapes_)) {
    DisableFrontendReplay("Frontend replay outputs cannot be rebound to captured resources");
    return false;
  }
  if (!ValidatePythonShapeGuards(entry, runtime_shapes_)) {
    return false;
  }
  if (!ValidateSymIntGuards(entry_index + 1)) return false;
  (void)DispatchReleaseAction(entry_index, runtime_tensors_, false, state->executor, protected_storage_keys);
  return true;
}

bool LazySchedulerReplayHandle::PrepareReplayDeviceEntry(const ReplayQueueEntry &entry, ReplayExecutionState *state) {
  ++timing_counters_.device_replay_entries;
  {
    ReplayPhaseTimer phase_timer(state->profile_phases ? &timing_counters_.replay_binding_ns : nullptr);
    ReplayPhaseTimer op_timer(state->profile_phases ? &timing_counters_.binding_op_ns[entry.op_name] : nullptr);
    const auto output_rebind_start = state->profile_phases ? SteadyClock::now() : SteadyClock::time_point{};
    if (!RebindDeviceOutputs(entry)) {
      DisableBackendReplay("captured Device output tensors are no longer available");
      return false;
    }
    if (state->profile_phases) {
      timing_counters_.replay_output_rebind_ns += ElapsedNanoseconds(output_rebind_start);
    }
    if (!PrepareDeviceTensorBindings(entry, &runtime_tensors_, state->batch_backend || state->inline_backend)) {
      DisableBackendReplay(last_invalid_reason_.empty() ? "captured Device tensor bindings are no longer available"
                                                        : last_invalid_reason_);
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::SubmitReplayBackendTasks(const ReplayQueueEntry &entry, ReplayExecutionState *state) {
  const auto submit_start = state->profile_phases ? SteadyClock::now() : SteadyClock::time_point{};
  for (const auto &replay_task : entry.backend_tasks) {
    if (!backend_replay_available_ || !IsBackendReplayTask(replay_task)) {
      DisableBackendReplay("backend replay task table is inconsistent");
      return false;
    }
    const auto runnable_task = GetRunnableReplayTask(replay_task);
    if (runnable_task == nullptr) {
      DisableBackendReplay("backend replay task table is inconsistent");
      return false;
    }
    runnable_task->set_task_id(runtime::AsyncTask::MakeId());
    if (state->inline_backend || (state->need_sync && !state->executor->async_for_graph())) {
      if (!PrepareBackendReplayTask(runnable_task)) {
        DisableBackendReplay("backend replay task table is inconsistent");
        return false;
      }
      runnable_task->Run();
      // Inline Device work still enqueues asynchronous launch closures. Drain
      // them before returning or publishing outputs, as the queued path does.
      if (state->inline_backend) state->has_pending_backend_tasks = true;
    } else {
      if (!PrepareBackendReplayTask(runnable_task)) {
        DisableBackendReplay("backend replay task table is inconsistent");
        return false;
      }
      if (state->batch_backend) {
        state->pending_batch.push_back(runnable_task);
        if (state->pending_batch.size() >= state->backend_batch_tasks) {
          FlushReplayBackendBatch(state);
        }
      } else {
        runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(runnable_task->task_id());
        if (!PushBackendReplayTask(runnable_task, state->executor)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        state->has_pending_backend_tasks = true;
      }
    }
  }
  if (state->profile_phases) {
    timing_counters_.replay_submit_ns += ElapsedNanoseconds(submit_start);
  }
  return true;
}

bool LazySchedulerReplayHandle::RefreshReplayDeviceEntry(size_t entry_index, ReplayExecutionState *state) {
  const auto &entry = replay_queue_[entry_index];
  const auto output_check_start = state->profile_phases ? SteadyClock::now() : SteadyClock::time_point{};
  if (!RefreshDeviceOutputs(entry, &runtime_tensors_, &runtime_shapes_)) {
    DisableBackendReplay("captured Device output aliases cannot be rebound");
    return false;
  }
  if (!ValidatePythonShapeGuards(entry, runtime_shapes_)) {
    return false;
  }
  if (!ValidateSymIntGuards(entry_index + 1)) return false;
  if (state->profile_phases) {
    timing_counters_.replay_output_check_ns += ElapsedNanoseconds(output_check_start);
  }
  return true;
}

void LazySchedulerReplayHandle::CompleteReplayDeviceRelease(size_t entry_index, ReplayExecutionState *state,
                                                            const ReplayStorageProtection &protected_storage_keys,
                                                            bool release_async, bool release_dispatched) {
  if (state->first_streamed_entry && !state->pending_batch.empty()) {
    // Submit the first complete operator before binding the rest of the
    // trace. Both source-order Replay and Reorder use this same pipeline.
    FlushReplayBackendBatch(state);
    state->first_streamed_entry = false;
  }
  if (state->batch_backend && !release_dispatched && entry_index < release_after_entry_.size() &&
      !release_after_entry_[entry_index].empty()) {
    // A separate release marker must be queued after all of its consumers,
    // including tasks still waiting in the caller-side batch.
    FlushReplayBackendBatch(state);
  }
  if (!release_dispatched &&
      DispatchReleaseAction(entry_index, runtime_tensors_, release_async, state->executor, protected_storage_keys) &&
      release_async) {
    state->has_pending_backend_tasks = true;
  }
}

bool LazySchedulerReplayHandle::ReplayDeviceEntry(size_t entry_index, ReplayExecutionState *state,
                                                  const ReplayStorageProtection &protected_storage_keys) {
  const auto &entry = replay_queue_[entry_index];
  if (!PrepareReplayDeviceEntry(entry, state)) return false;
  const bool release_async = !(state->need_sync && !state->executor->async_for_graph());
  bool release_dispatched = false;
  if (release_async && !entry.backend_tasks.empty()) {
    const auto post_run_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(entry.backend_tasks.back());
    if (post_run_task != nullptr) {
      release_dispatched = DispatchReleaseAction(entry_index, runtime_tensors_, true, state->executor,
                                                 protected_storage_keys, post_run_task);
    }
  }
  if (!SubmitReplayBackendTasks(entry, state)) return false;
  if (!RefreshReplayDeviceEntry(entry_index, state)) return false;
  CompleteReplayDeviceRelease(entry_index, state, protected_storage_keys, release_async, release_dispatched);
  return true;
}

bool LazySchedulerReplayHandle::ReplayQueueEntries(ReplayExecutionState *state,
                                                   SymbolicEvaluationCache *evaluation_cache,
                                                   ReplayStorageProtection *protected_storage_keys) {
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    runtime::ReplayTaskStage selected_stage = runtime::ReplayTaskStage::kNone;
    if (!ResolveReplayEntryStage(entry_index, state, evaluation_cache, &selected_stage)) return false;
    if (selected_stage == runtime::ReplayTaskStage::kNone) {
      return RejectReplayEntry(entry, evaluation_cache);
    }
    const auto graph_result = TryReplayAclGraphEntry(&entry_index, selected_stage, state);
    if (graph_result.has_value()) {
      if (!*graph_result) return false;
      continue;
    }
    if (state->batch_backend && selected_stage != runtime::ReplayTaskStage::kDeviceTask) {
      last_invalid_reason_ = "Device batch cannot execute a Frontend boundary";
      return false;
    }
    // A graph may fall back to per-operator replay after its pointer guard
    // fails. Build on that path too, before binding or submitting the entry.
    // All subsequent asynchronous releases share the same immutable set.
    if (*protected_storage_keys == nullptr && !retained_no_release_actions_) {
      *protected_storage_keys = BuildReplayStorageProtection();
    }
    if (selected_stage == runtime::ReplayTaskStage::kPyBoostTask) {
      if (!ReplayFrontendEntry(entry_index, state, *protected_storage_keys)) return false;
      continue;
    }
    if (selected_stage != runtime::ReplayTaskStage::kDeviceTask ||
        (entry.backend_tasks.empty() && !entry.device_identity_bridge)) {
      last_invalid_reason_ = "runtime replay-level table is inconsistent";
      return false;
    }
    if (!ReplayDeviceEntry(entry_index, state, *protected_storage_keys)) return false;
  }
  return true;
}

bool LazySchedulerReplayHandle::FinishReplayExecution(ReplayExecutionState *state) {
  FlushReplayBackendBatch(state);
  if (state->collect_observed_stages && state->observed_stages.size() == replay_queue_.size()) {
    BuildReplayStageCache(state->observed_stages);
  }
  if (state->has_pending_backend_tasks) {
    ReplayPhaseTimer phase_timer(state->profile_phases ? &timing_counters_.replay_drain_ns : nullptr);
    runtime::Pipeline::Get().WaitAll();
  }
  {
    py::gil_scoped_acquire acquire;
    if (!PublishCapturedOutputs()) {
      return false;
    }
  }
  for (const auto &task : legacy_edge_cleanup_tasks_) {
    ClearDeviceOpRunTaskEdges(task);
    ++timing_counters_.legacy_edge_cleanup_entries;
  }
  if (symint_enabled_) {
    for (const auto &action : release_after_entry_) {
      for (const auto &stub : action.stubs) {
        if (symint_retained_stubs_.count(stub.get()) != 0) stub->ClearValue();
      }
    }
  }
  // BuildLifetimePlan schedules every non-protected allocation and
  // intermediate StubNode at its last use. Once the pipeline drain above has
  // completed, rescanning the entire captured graph merely rediscovers the
  // already-cleared resources and adds O(plan size) host overhead.
  CompileWholeAclGraphReplay();
  last_invalid_reason_.clear();
  return true;
}

bool LazySchedulerReplayHandle::ReplayCapturedQueue(bool batch_backend) {
  if (replay_queue_.empty()) {
    last_invalid_reason_ = "captured replay queue is empty";
    return false;
  }
  const auto whole_graph = ReplayWholeAclGraph();
  if (whole_graph.has_value()) return *whole_graph;
  if (retained_device_buffers_active_ &&
      (cached_replay_stages_.size() != replay_queue_.size() || cached_device_regions_.size() != 1)) {
    last_invalid_reason_ = "retained buffer plan lost its exact Device partition";
    return false;
  }
  const bool profile_phases = ReplayPhaseTimingEnabled();
  const auto setup_start = profile_phases ? SteadyClock::now() : SteadyClock::time_point{};
  auto &runtime_tensors = runtime_tensors_;
  auto &runtime_shapes = runtime_shapes_;
  // External/closure-owned roots may be updated in place between replays.
  // Produced shapes are plan-owned and are refreshed at the exact Frontend or
  // alias boundary that changes them.
  for (const auto &item : runtime_tensors) {
    if (item.second != nullptr && IsReplayRootResource(item.first)) {
      runtime_shapes[item.first] = item.second->shape();
    }
  }
  if (!ValidatePythonRootShapeGuards(runtime_shapes)) {
    return false;
  }
  if (!ValidateSymIntGuards(0)) return false;
  // Analyzer nodes are immutable and all Symbol leaves describe replay inputs
  // or closure-owned tensors. A guard behind an externally visible mutation
  // must be resolved before dispatch so eager replanning cannot repeat that
  // mutation. Reuse the cache for the normal replay-level selectors below.
  SymbolicEvaluationCache evaluation_cache;
  if (!ValidatePythonShapeGuardsBeforeReplay(runtime_shapes, &evaluation_cache)) {
    return false;
  }
  if (frontend_stub_replay_) {
    if (profile_phases) {
      timing_counters_.replay_setup_ns += ElapsedNanoseconds(setup_start);
    }
    return ReplayFrontendStubs();
  }
  // Resolve protection before the first per-operator dispatch, not at every
  // release. Fully lowered graph invocations do not release intermediates and
  // need no snapshot. The snapshot is never cached across invocations because
  // roots and aliases can change between cache hits.
  ReplayStorageProtection protected_storage_keys;
  // Frontend replay re-enters DispatchOp, while Device replay pushes directly
  // into the backend executor. Release the GIL so either path can make normal
  // pipeline progress.
  GilReleaseWithCheck no_gil;
  runtime::Pipeline::Get().WaitAll();
  for (const auto &task : legacy_edge_cleanup_tasks_) {
    ClearDeviceOpRunTaskEdges(task);
    ++timing_counters_.legacy_edge_cleanup_entries;
  }
  if (profile_phases) {
    timing_counters_.replay_setup_ns += ElapsedNanoseconds(setup_start);
  }
  ReplayExecutionState state;
  InitializeReplayExecution(&state, batch_backend, profile_phases);
  if (!ReplayQueueEntries(&state, &evaluation_cache, &protected_storage_keys)) return false;
  return FinishReplayExecution(&state);
}

void LazySchedulerReplayHandle::ProtectReleaseTensor(const tensor::TensorPtr &tensor, IntermediateReleaseState *state) {
  AddProtectedStorage(tensor, &state->protected_address_objects, &state->protected_device_pointers,
                      &state->protected_memory);
}

void LazySchedulerReplayHandle::ProtectCapturedStorage(IntermediateReleaseState *state) const {
  // Final outputs and user-provided static inputs outlive the replay plan.
  for (const auto &stub : captured_output_stubs_) {
    if (stub == nullptr) {
      continue;
    }
    state->final_output_stubs.insert(stub.get());
    const auto value = stub->WaitValue();
    if (value == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> output_tensors;
    tensor::FlattenOutputs(value, &output_tensors);
    for (const auto &tensor : output_tensors) {
      ProtectReleaseTensor(tensor, state);
    }
  }
  // Gradient frontends may return a Python Tensor wrapper whose resource id
  // differs from the producer stub's Tensor even though both represent the
  // same logical final output. Protect both ownership paths so releasing a
  // backend closure cannot invalidate the object returned by capture().
  for (const auto resource_id : captured_output_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      ProtectReleaseTensor(iter->second.lock(), state);
    }
  }
  for (const auto resource_id : static_input_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      ProtectReleaseTensor(iter->second.lock(), state);
    }
  }
  for (const auto resource_id : protected_lifetime_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      ProtectReleaseTensor(iter->second.lock(), state);
    }
  }
}

void LazySchedulerReplayHandle::ProtectExternalReplayInputs(IntermediateReleaseState *state) const {
  // Inputs captured from a Python closure are not present in static_args_,
  // but they are just as persistent as explicit capture arguments. Releasing
  // an intermediate view that shares one of these allocations would otherwise
  // clear the user's leaf Tensor and make every later replay consume invalid
  // data. A same-dtype identity op may later publish the same resource id, so
  // a global producer set is insufficient: a resource consumed before its
  // first producer is still an externally owned leaf. Walk the replay queue in
  // execution order and protect every such first-use input.
  std::unordered_set<uint64_t> produced_resource_ids;
  auto protect_external_resource = [this, &produced_resource_ids, state](uint64_t resource_id) {
    if (produced_resource_ids.count(resource_id) != 0) {
      return;
    }
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      ProtectReleaseTensor(iter->second.lock(), state);
    }
  };
  for (const auto &entry : replay_queue_) {
    for (const auto &metadata : entry.input_metadata) {
      protect_external_resource(metadata.resource_id);
    }
    for (const auto &binding : entry.frontend_input_bindings) {
      protect_external_resource(binding.resource_id);
    }
    for (const auto &metadata : entry.output_metadata) {
      produced_resource_ids.insert(metadata.resource_id);
    }
  }
}

void LazySchedulerReplayHandle::AppendBackendIntermediateTensors(
  const std::shared_ptr<runtime::AsyncTask> &backend_task, std::vector<tensor::TensorPtr> *intermediate_tensors) const {
  if (symint_enabled_) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
    if (pyboost_task != nullptr) {
      // Non-compact task closures can retain internal outputs (e.g. an
      // implicit cast) which are absent from the operator's final output
      // metadata. Include them in capture-end cleanup as well as replay
      // lifetime actions. Protected roots and final outputs are filtered
      // below; their storage is never cleared here.
      for (const auto &output : pyboost_task->dispatch_meta().output_tensors) {
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr) intermediate_tensors->push_back(tensor);
      }
      return;
    }
  }
  const auto device_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(backend_task);
  if (device_op_task == nullptr || device_op_task->context() == nullptr ||
      device_op_task->context()->op_run_info() == nullptr) {
    return;
  }
  const auto &outputs = device_op_task->context()->op_run_info()->base_op_run_info.output_tensors;
  intermediate_tensors->insert(intermediate_tensors->end(), outputs.begin(), outputs.end());
}

void LazySchedulerReplayHandle::CollectIntermediateTensorOwners(IntermediateReleaseState *state,
                                                                bool skip_planned_stubs) const {
  // Stub values are the principal ownership chain of Frontend replay. Clear
  // completed intermediate values after collecting their tensors; the stub and
  // its abstract descriptor remain and will be populated by the next replay.
  for (const auto &entry : replay_queue_) {
    for (const auto &stub : entry.output_stubs) {
      if (stub == nullptr || state->final_output_stubs.count(stub.get()) != 0 ||
          (skip_planned_stubs && planned_release_stubs_.count(stub.get()) != 0)) {
        continue;
      }
      const auto value = stub->WaitValue();
      if (value != nullptr) {
        tensor::FlattenOutputs(value, &state->intermediate_tensors);
      }
      // Runtime guards may choose Frontend even when a Device boundary was
      // captured. Always reset a completed intermediate promise so Frontend
      // replay can publish its fresh value. Device replay explicitly restores
      // the captured tensor with RebindDeviceOutputs before dispatch.
      stub->ClearValue();
    }
    for (const auto &metadata : entry.output_metadata) {
      const auto iter = tensor_refs_.find(metadata.resource_id);
      if (iter != tensor_refs_.end()) {
        const auto tensor = iter->second.lock();
        if (tensor != nullptr) {
          state->intermediate_tensors.push_back(tensor);
        }
      }
    }
    for (const auto &backend_task : entry.backend_tasks) {
      AppendBackendIntermediateTensors(backend_task, &state->intermediate_tensors);
    }
  }
}

std::vector<tensor::TensorPtr> LazySchedulerReplayHandle::FilterProtectedIntermediates(
  const IntermediateReleaseState &state) {
  std::vector<tensor::TensorPtr> protected_tensors;
  for (const auto &tensor : state.intermediate_tensors) {
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      continue;
    }
    const auto &address = tensor->device_address();
    const auto device_pointer = address->device_pointer() == nullptr ? nullptr : address->device_pointer().get();
    const auto device_ptr = address->GetPtr();
    if (state.protected_address_objects.count(address.get()) != 0 ||
        (device_pointer != nullptr && state.protected_device_pointers.count(device_pointer) != 0) ||
        (device_ptr != nullptr && state.protected_memory.count(device_ptr) != 0)) {
      protected_tensors.push_back(tensor);
    }
  }
  return protected_tensors;
}

void LazySchedulerReplayHandle::ReleaseIntermediateResources(bool skip_planned_stubs) {
  IntermediateReleaseState state;
  ProtectCapturedStorage(&state);
  ProtectExternalReplayInputs(&state);
  CollectIntermediateTensorOwners(&state, skip_planned_stubs);
  const auto protected_tensors = FilterProtectedIntermediates(state);
  const auto stats = ReleaseTensorStorage(state.intermediate_tensors, protected_tensors);
  if (LazySchedulerReplayVerboseEnabled() && (stats.released_count > 0 || stats.detached_alias_count > 0)) {
    MS_LOG(INFO) << "[LazySchedulerReplay] released " << stats.released_count
                 << " intermediate device allocations, detached " << stats.detached_alias_count
                 << " storage aliases, and cleared completed stub values";
  }
}

void LazySchedulerReplayHandle::DisableBackendReplay(const std::string &reason) {
  backend_replay_available_ = false;
  if (backend_unavailable_reason_.empty()) {
    backend_unavailable_reason_ = reason;
  }
  if (!AnyReplayTierAvailable()) {
    last_invalid_reason_ = reason;
    return;
  }
  RefreshLastInvalidReason();
}

void LazySchedulerReplayHandle::DisableFrontendReplay(const std::string &reason) {
  frontend_replay_available_ = false;
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] disable Frontend replay, reason=" << reason;
  }
  if (frontend_unavailable_reason_.empty()) {
    frontend_unavailable_reason_ = reason;
  }
  if (!AnyReplayTierAvailable()) {
    last_invalid_reason_ = reason;
    return;
  }
  RefreshLastInvalidReason();
}

bool LazySchedulerReplayHandle::HasFrontendReplayEntries() const {
  if (!frontend_replay_available_) {
    return false;
  }
  return std::any_of(replay_queue_.begin(), replay_queue_.end(),
                     [](const auto &entry) { return IsFrontendReplayTask(entry.frontend_task); });
}

bool LazySchedulerReplayHandle::HasBackendReplayEntries() const {
  if (!backend_replay_available_) {
    return false;
  }
  return std::any_of(replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) {
    return entry.device_identity_bridge || std::any_of(entry.backend_tasks.begin(), entry.backend_tasks.end(),
                                                       [](const auto &task) { return IsBackendReplayTask(task); });
  });
}

bool LazySchedulerReplayHandle::AnyReplayTierAvailable() const {
  if (replay_queue_.empty()) {
    return false;
  }
  const auto available_tiers =
    static_cast<uint8_t>((frontend_replay_available_ ? 1 : 0) | (backend_replay_available_ ? 2 : 0));
  // Task identities and their declared replay tiers stop changing at the end
  // of capture. A later tier disable must select a freshly checked answer.
  // This caches structural coverage only: Replay still validates inputs,
  // Python shape guards, exact Device-region boundaries, and all bindings.
  if (state_ != State::kCapturing && tier_coverage_cache_valid_ && cached_available_tiers_ == available_tiers) {
    return cached_tier_coverage_;
  }
  const bool covered = std::all_of(replay_queue_.begin(), replay_queue_.end(), [this](const auto &entry) {
    const bool has_frontend = frontend_replay_available_ && IsFrontendReplayTask(entry.frontend_task);
    const bool has_backend =
      backend_replay_available_ &&
      (entry.device_identity_bridge || std::any_of(entry.backend_tasks.begin(), entry.backend_tasks.end(),
                                                   [](const auto &task) { return IsBackendReplayTask(task); }));
    return has_frontend || has_backend;
  });
  if (state_ != State::kCapturing) {
    cached_available_tiers_ = available_tiers;
    cached_tier_coverage_ = covered;
    tier_coverage_cache_valid_ = true;
  }
  return covered;
}

void LazySchedulerReplayHandle::RefreshLastInvalidReason() {
  if (AnyReplayTierAvailable()) {
    return;
  }
  if (!backend_unavailable_reason_.empty()) {
    last_invalid_reason_ = backend_unavailable_reason_;
    return;
  }
  if (!frontend_unavailable_reason_.empty()) {
    last_invalid_reason_ = frontend_unavailable_reason_;
  }
}
}  // namespace mindspore::pynative
