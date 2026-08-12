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
#include <memory>
#include <sstream>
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
#include "include/runtime/pipeline/pipeline.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "tools/profiler/profiler.h"
#include "utils/ms_context.h"
#include "ir/tensor.h"

namespace mindspore::pynative {
namespace {
using SteadyClock = std::chrono::steady_clock;

uint64_t ElapsedNanoseconds(const SteadyClock::time_point &start) {
  return static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - start).count());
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

ReplayTensorMetadata MakeReplayTensorMetadata(uint64_t resource_id, const tensor::TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  ReplayTensorMetadata metadata;
  metadata.resource_id = resource_id;
  metadata.shape = tensor->shape();
  metadata.dtype = NormalizeReplayInputDtype(tensor->Dtype());
  metadata.strides = tensor->stride();
  metadata.storage_offset = static_cast<uint64_t>(tensor->storage_offset());
  metadata.has_storage_info = tensor->storage_info() != nullptr;
  metadata.is_contiguous = tensor->is_contiguous();
  metadata.needs_contiguous = tensor->NeedContiguous();
  return metadata;
}

bool ReplayTensorLayoutMatches(const ReplayTensorMetadata &metadata, const tensor::TensorPtr &tensor) {
  if (tensor == nullptr || (tensor->storage_info() != nullptr) != metadata.has_storage_info ||
      tensor->is_contiguous() != metadata.is_contiguous || tensor->NeedContiguous() != metadata.needs_contiguous) {
    return false;
  }
  if (tensor->shape() == metadata.shape) {
    return tensor->stride() == metadata.strides &&
           static_cast<uint64_t>(tensor->storage_offset()) == metadata.storage_offset;
  }
  // A dynamic ordinary Tensor may legitimately acquire new contiguous
  // strides. Views and non-contiguous layouts retain capture-specific storage
  // metadata and cannot safely be rebound across shape changes.
  return metadata.is_contiguous && !metadata.has_storage_info &&
         static_cast<uint64_t>(tensor->storage_offset()) == metadata.storage_offset;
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

bool AllOutputLeavesAreTensors(const py::handle &output) {
  if (tensor::IsTensorPy(output)) {
    return true;
  }
  if (py::isinstance<py::tuple>(output) || py::isinstance<py::list>(output)) {
    return std::all_of(output.begin(), output.end(), [](const auto &item) { return AllOutputLeavesAreTensors(item); });
  }
  if (py::isinstance<py::dict>(output)) {
    const auto output_dict = py::reinterpret_borrow<py::dict>(output);
    return std::all_of(output_dict.begin(), output_dict.end(),
                       [](const auto &item) { return AllOutputLeavesAreTensors(item.second); });
  }
  return false;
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
    metadata->push_back(MakeReplayTensorMetadata(resource_id, tensor));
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
    ReplayTensorMetadata replay_item;
    replay_item.resource_id = item.resource_id;
    replay_item.shape = item.shape;
    replay_item.dtype = item.dtype;
    replay_item.strides = item.strides;
    replay_item.storage_offset = item.storage_offset;
    replay_item.has_storage_info = item.has_storage_info;
    replay_item.is_contiguous = item.is_contiguous;
    replay_item.needs_contiguous = item.needs_contiguous;
    result.push_back(std::move(replay_item));
    const auto iter = tensor_refs->find(item.resource_id);
    if (overwrite_tensor_ref || iter == tensor_refs->end() || iter->second.expired()) {
      (*tensor_refs)[item.resource_id] = item.tensor;
    }
  }
  return result;
}

bool IsFrontendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  return replay_task != nullptr && replay_task->replay_stage() == runtime::ReplayTaskStage::kPyBoostTask &&
         std::dynamic_pointer_cast<CapturedPyboostReplayTask>(replay_task) != nullptr;
}

bool IsBackendReplayTask(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  if (replay_task == nullptr || replay_task->replay_stage() != runtime::ReplayTaskStage::kDeviceTask) {
    return false;
  }
  return std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(replay_task) != nullptr ||
         std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task) != nullptr;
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
      protected_storage_keys != nullptr &&
      (protected_storage_keys->count(address.get()) != 0 ||
       (device_pointer != nullptr && protected_storage_keys->count(device_pointer) != 0) ||
       (device_ptr != nullptr && protected_storage_keys->count(device_ptr) != 0));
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
  if (PyNativeExecutor::IsLazySchedulerScopeActive()) {
    MS_LOG(EXCEPTION) << "LazyScheduler explicit capture cannot run inside a lazy_scheduler context scope";
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ == State::kCapturing || capture_open_.load(std::memory_order_acquire)) {
    MS_LOG(EXCEPTION) << "LazyScheduler capture is already active for this replay handle";
  }
  capture_open_.store(false, std::memory_order_release);
  ClearCaptureData();
  owner_thread_ = std::this_thread::get_id();
  executor_generation_ = PyNativeExecutor::LazySchedulerReplayGeneration();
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
  bool deactivate_capture = false;
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    if (!EnsureOwnerThread()) {
      MS_LOG(EXCEPTION) << last_invalid_reason_;
    }
    deactivate_capture = capture_open_.load(std::memory_order_acquire);
  }
  std::exception_ptr wait_exception = nullptr;
  if (deactivate_capture) {
    try {
      PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
    } catch (...) {
      wait_exception = std::current_exception();
    }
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

void LazySchedulerReplayHandle::FinishCapture(const py::object &output) {
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] finish capture start";
  }
  {
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    // An unsupported operation marks the plan invalid while capture remains
    // open. Finish must still drain and release the global owner so the
    // Python controller can return the eager result in non-strict mode.
    if (!capture_open_.load(std::memory_order_acquire)) {
      MS_LOG(EXCEPTION) << "LazyScheduler capture is not active for this replay handle";
    }
    if (!EnsureOwnerThread()) {
      MS_LOG(EXCEPTION) << last_invalid_reason_;
    }
  }
  std::vector<stub::StubNodePtr> captured_output_stubs;
  try {
    FlattenOutputStubNodes(output, &captured_output_stubs);
  } catch (const std::exception &e) {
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
      last_invalid_reason_ = e.what();
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] finish capture failed during output flatten"
                     << ", reason=" << last_invalid_reason_;
      }
    }
    if (wait_exception != nullptr) {
      std::rethrow_exception(wait_exception);
    }
    return;
  }
  std::exception_ptr wait_exception = nullptr;
  try {
    PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
  } catch (...) {
    wait_exception = std::current_exception();
  }
  capture_open_.store(false, std::memory_order_release);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (wait_exception != nullptr) {
    state_ = State::kInvalid;
    last_invalid_reason_ = "pipeline execution failed while finishing LazyScheduler capture";
    std::rethrow_exception(wait_exception);
  }
  if (state_ == State::kInvalid) {
    return;
  }
  captured_output_stubs_ = std::move(captured_output_stubs);
  try {
    CaptureOutputResources(output);
    const bool outputs_bound = BindCapturedOutputStubs();
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] bind captured outputs"
                   << ", python_tensors=" << captured_output_tensor_objects_.size()
                   << ", resource_ids=" << captured_output_resource_order_.size()
                   << ", resolved_stubs=" << captured_output_stubs_.size() << ", bound=" << outputs_bound;
    }
    if (!outputs_bound) {
      DisableFrontendReplay("captured output tensors cannot be bound to replay producer stubs");
    } else {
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
  } catch (const std::exception &e) {
    state_ = State::kInvalid;
    last_invalid_reason_ = e.what();
    return;
  }
  if (state_ == State::kInvalid) {
    return;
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
    return;
  }
  if (!AnyReplayTierAvailable()) {
    state_ = State::kInvalid;
    RefreshLastInvalidReason();
    return;
  }
  state_ = State::kCaptured;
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
  // The captured closures are reusable descriptors, not owners of live
  // intermediate allocations. Once the capture execution completes, drop
  // intermediate stub values and device buffers until replay needs them.
  {
    GilReleaseWithCheck no_gil;
    runtime::Pipeline::Get().WaitAll();
    CaptureStorageAliases();
    BuildPythonShapeGuardPlan();
    if (!BuildDeviceBindingPlans()) {
      state_ = State::kInvalid;
    } else {
      BuildLifetimePlan();
      runtime_tensors_ = BuildRuntimeTensorBindings();
      runtime_shapes_ = BuildRuntimeShapes();
      BuildReplayRootTensorGuards();
      ReleaseIntermediateResources();
    }
  }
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
  if (PyNativeExecutor::IsLazySchedulerScopeActive()) {
    MS_LOG(EXCEPTION) << "LazyScheduler explicit replay cannot run inside a lazy_scheduler context scope";
  }
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  ++timing_counters_.replay_calls;
  replay_observable_mutation_dispatched_ = false;
  if (!EnsureOwnerThread()) {
    ++timing_counters_.replay_failures;
    return false;
  }
  if (state_ != State::kCaptured) {
    ++timing_counters_.replay_failures;
    return false;
  }
  if (!ExecutorGenerationMatches()) {
    state_ = State::kInvalid;
    last_invalid_reason_ = "PyNative executor resources were reset after capture";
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
    if (ReplayCapturedQueue()) {
      return true;
    }
    if (replay_observable_mutation_dispatched_) {
      // Do not return control while an already-observable update is still in
      // flight. The caller must see either its completion/error or the
      // side-effect-safe replay failure, and must never race a later retry.
      {
        GilReleaseWithCheck no_gil;
        runtime::Pipeline::Get().WaitAll();
      }
      RefreshLastInvalidReason();
      MS_LOG(EXCEPTION) << "LazyScheduler replay stopped after dispatching an observable mutation; automatic eager "
                           "replanning was skipped to avoid repeating the side effect. Replay failure: "
                        << (last_invalid_reason_.empty() ? "unknown" : last_invalid_reason_);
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
  return state_ == State::kCaptured && ExecutorGenerationMatches() && AnyReplayTierAvailable();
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
  if (state_ == State::kCaptured && !ExecutorGenerationMatches()) {
    return "PyNative executor resources were reset after capture";
  }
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
  result["replay_failures"] = timing_counters_.replay_failures;
  if (log_summary) {
    MS_LOG(INFO) << "[LazySchedulerReplay] timing planning_us=" << to_us(timing_counters_.planning_ns)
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

void LazySchedulerReplayHandle::ResetTimingStats() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  timing_counters_ = TimingCounters{};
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
  if (op_run_info->lazy_is_communication_op) {
    MarkUnsupported("communication operators are not replayable");
    return false;
  }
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
  entry.debug_name = GetReplayOpName(op_run_info);
  const auto &prim = op_run_info->op_prim;
  entry.has_unscoped_side_effect =
    prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
  entry.writes_mutable_resources = prim->inplace_prim() || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM);
  entry.frontend_task = std::make_shared<CapturedPyboostReplayTask>(run_func, set_exception_func, op_run_info);
  entry.frontend_task->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
  entry.input_stubs = lazy_metadata.lazy_input_stubs;
  if (op_run_info->stub_output != nullptr) {
    stub::FlattenStubNode(op_run_info->stub_output, &entry.output_stubs);
  } else {
    for (const auto &output_stub : lazy_metadata.lazy_output_stubs) {
      if (output_stub != nullptr) {
        stub::FlattenStubNode(output_stub, &entry.output_stubs);
      }
    }
  }
  for (const auto &input_ref : lazy_metadata.lazy_direct_input_tensors) {
    const auto input = input_ref.lock();
    if (input == nullptr) {
      continue;
    }
    const auto resource_id = static_cast<uint64_t>(input->id());
    entry.frontend_input_bindings.push_back(FrontendTensorBinding{resource_id, input});
    const auto iter = tensor_refs_.find(resource_id);
    if (iter == tensor_refs_.end() || iter->second.expired()) {
      tensor_refs_[resource_id] = input;
    }
  }
  replay_queue_.push_back(entry);
  lazy_metadata.lazy_replay_supported = true;
  lazy_metadata.lazy_replay_capture_id = entry.capture_id;
  lazy_metadata.lazy_replay_handle = shared_from_this();
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] capture node"
                 << ", op=" << entry.debug_name
                 << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kPyBoostTask)
                 << ", capture_id=" << entry.capture_id
                 << ", output_stub_count=" << lazy_metadata.lazy_output_stub_count
                 << ", generated_output_stubs=" << lazy_metadata.lazy_output_stubs.size()
                 << ", captured_output_stubs=" << entry.output_stubs.size()
                 << ", mandatory_backend=" << requires_backend_replay_;
  }
  return true;
}

void LazySchedulerReplayHandle::DiscardIncompletePyBoostBackendCapture(ReplayQueueEntry &entry) {
  // A PyBoost frontend operation may emit several device tasks. If any one is
  // not reusable, none of the partial task graph or its resource metadata can
  // describe the frontend fallback. Preserve the side-effect flags; an empty
  // mutation set makes guard planning conservatively treat writes as external.
  entry.backend_capture_failed = true;
  entry.backend_tasks.clear();
  entry.input_metadata.clear();
  entry.output_metadata.clear();
  entry.retained_view_outputs.clear();
  entry.mutation_resources.clear();
  entry.backend_shape_specializable = false;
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
  if (!can_upgrade_frontend) {
    // This task has no Frontend closure that could preserve the operation if
    // Device replay becomes unavailable.
    requires_backend_replay_ = true;
  }
  const auto &dispatch_meta = task->dispatch_meta();
  if (!dispatch_meta.backend_replay_supported) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] backend task has no replay dispatch meta"
                   << ", op=" << GetReplayOpName(op_run_info)
                   << ", backend_replay_supported=" << dispatch_meta.backend_replay_supported
                   << ", has_side_effect=" << dispatch_meta.has_side_effect
                   << ", has_inplace_or_view=" << dispatch_meta.has_inplace_or_view
                   << ", read_resources=" << dispatch_meta.read_resources.size()
                   << ", write_resources=" << dispatch_meta.write_resources.size();
    }
    if (can_upgrade_frontend) {
      auto &entry = replay_queue_[capture_id];
      DiscardIncompletePyBoostBackendCapture(entry);
      return false;
    }
    DisableBackendReplay("captured backend device task does not expose reusable dispatch metadata");
    return false;
  }
  if (op_run_info != nullptr) {
    if (captured_device_target_ == device::DeviceType::kUnknown) {
      captured_device_target_ = op_run_info->device_target;
    } else if (captured_device_target_ != op_run_info->device_target) {
      if (can_upgrade_frontend) {
        auto &entry = replay_queue_[capture_id];
        DiscardIncompletePyBoostBackendCapture(entry);
        return false;
      }
      DisableBackendReplay("captured backend replay queue spans multiple device targets");
      return false;
    }
  } else {
    if (captured_device_target_ == device::DeviceType::kUnknown) {
      auto ms_context = MsContext::GetInstance();
      if (ms_context != nullptr) {
        captured_device_target_ = device::GetDeviceTypeByName(ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
      }
    }
  }
  const auto persistent_task = task->ClonePersistent();
  if (persistent_task == nullptr) {
    if (can_upgrade_frontend) {
      auto &entry = replay_queue_[capture_id];
      DiscardIncompletePyBoostBackendCapture(entry);
      return false;
    }
    DisableBackendReplay("captured backend device task is not reusable");
    return false;
  }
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
  const auto &persistent_dispatch_meta = persistent_task->dispatch_meta();
  if (can_upgrade_frontend) {
    auto &entry = replay_queue_[capture_id];
    if (entry.backend_capture_failed || entry.capture_finalized) {
      return false;
    }
    const bool first_backend_task = entry.backend_tasks.empty();
    entry.has_unscoped_side_effect =
      entry.has_unscoped_side_effect || (dispatch_meta.has_side_effect && dispatch_meta.write_resources.empty());
    entry.writes_mutable_resources =
      entry.writes_mutable_resources || dispatch_meta.has_side_effect || dispatch_meta.is_inplace;
    if (dispatch_meta.has_side_effect || dispatch_meta.is_inplace) {
      if (dispatch_meta.output_tensors.empty()) {
        entry.mutation_resources.insert(dispatch_meta.write_resources.begin(), dispatch_meta.write_resources.end());
      } else {
        for (const auto &output : dispatch_meta.output_tensors) {
          entry.mutation_resources.insert(output.resource_id);
        }
      }
    }
    persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
    entry.backend_tasks.push_back(persistent_task);
    if (entry.input_metadata.empty()) {
      entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_, false);
    }
    entry.requires_exact_input_shapes =
      entry.requires_exact_input_shapes || persistent_dispatch_meta.requires_exact_input_shapes;
    if (!persistent_dispatch_meta.output_tensors.empty()) {
      entry.output_metadata = ConvertReplayTensorMetadata(persistent_dispatch_meta.output_tensors, &tensor_refs_, true);
    }
    if (persistent_dispatch_meta.is_view) {
      for (const auto &output : persistent_dispatch_meta.output_tensors) {
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr) {
          entry.retained_view_outputs.push_back(tensor);
        }
      }
    }
    entry.backend_shape_specializable = first_backend_task
                                          ? !dispatch_meta.shape_value_dependent
                                          : entry.backend_shape_specializable && !dispatch_meta.shape_value_dependent;
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] add Device boundary to replay entry"
                   << ", op=" << entry.debug_name << ", capture_id=" << capture_id
                   << ", backend_task_count=" << entry.backend_tasks.size()
                   << ", compact=" << persistent_dispatch_meta.uses_compact_replay_descriptors
                   << ", input_metadata=" << entry.input_metadata.size()
                   << ", output_metadata=" << entry.output_metadata.size()
                   << ", read_resources=" << dispatch_meta.read_resources.size()
                   << ", write_resources=" << dispatch_meta.write_resources.size();
    }
    return true;
  }
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.debug_name = GetReplayOpName(op_run_info);
  if (entry.debug_name == "Unknown" && !dispatch_meta.op_name.empty()) {
    entry.debug_name = dispatch_meta.op_name;
  }
  entry.has_unscoped_side_effect = dispatch_meta.has_side_effect && dispatch_meta.write_resources.empty();
  entry.writes_mutable_resources = dispatch_meta.has_side_effect || dispatch_meta.is_inplace;
  if (entry.writes_mutable_resources) {
    if (dispatch_meta.output_tensors.empty()) {
      entry.mutation_resources.insert(dispatch_meta.write_resources.begin(), dispatch_meta.write_resources.end());
    } else {
      for (const auto &output : dispatch_meta.output_tensors) {
        entry.mutation_resources.insert(output.resource_id);
      }
    }
  }
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_, false);
  entry.requires_exact_input_shapes = persistent_dispatch_meta.requires_exact_input_shapes;
  entry.output_metadata =
    ConvertReplayTensorMetadata(persistent_task->dispatch_meta().output_tensors, &tensor_refs_, true);
  if (persistent_dispatch_meta.is_view) {
    for (const auto &output : persistent_dispatch_meta.output_tensors) {
      const auto tensor = output.tensor.lock();
      if (tensor != nullptr) {
        entry.retained_view_outputs.push_back(tensor);
      }
    }
  }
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
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] captured backend task"
                 << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                 << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kDeviceTask)
                 << ", replay_queue_size=" << replay_queue_.size()
                 << ", read_resources=" << dispatch_meta.read_resources.size()
                 << ", write_resources=" << dispatch_meta.write_resources.size();
  }
  return true;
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
    DiscardIncompletePyBoostBackendCapture(entry);
    return;
  }

  // A replay root can retain its Tensor identity while the caller replaces
  // the underlying layout. Device replay must reject a descriptor that no
  // longer matches capture, but the Frontend closure can rebuild it without
  // invalidating the whole replay handle. Keep that closure only at direct
  // external-input boundaries; inputs produced by earlier entries already
  // have layouts controlled by the captured queue.
  const bool has_external_tensor_input =
    std::any_of(entry.frontend_input_bindings.begin(), entry.frontend_input_bindings.end(),
                [this](const FrontendTensorBinding &binding) {
                  return captured_produced_resource_ids_.count(binding.resource_id) == 0;
                });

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

  // Dynamic-shape, side-effect, and aliasing operators can require the
  // Frontend path even when a reusable Device task was captured.  In
  // particular, a value-dependent output cannot be rebound to the captured
  // Device output, while view/in-place semantics may require the Frontend
  // bridge to publish a fresh alias.  Keep the fallback for those entries.
  const auto &outer_prim = op_run_info->op_prim;
  const bool outer_mutation_requires_frontend =
    outer_prim != nullptr && (outer_prim->inplace_prim() || outer_prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM));
  bool requires_frontend_fallback = !entry.backend_shape_specializable || entry.has_unscoped_side_effect ||
                                    outer_mutation_requires_frontend || has_external_tensor_input;
  std::ostringstream frontend_fallback_detail;
  if (!entry.backend_shape_specializable) {
    frontend_fallback_detail << " shape-specialization";
  }
  if (entry.has_unscoped_side_effect) {
    frontend_fallback_detail << " unscoped-side-effect";
  }
  if (outer_mutation_requires_frontend) {
    frontend_fallback_detail << " outer-mutation";
  }
  if (has_external_tensor_input) {
    frontend_fallback_detail << " external-input";
  }
  for (const auto &task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(task);
    if (pyboost_task == nullptr) {
      requires_frontend_fallback = true;
      frontend_fallback_detail << " non-pyboost-task";
      break;
    }
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    const bool compact_view = dispatch_meta.is_view && dispatch_meta.uses_compact_replay_descriptors;
    if (dispatch_meta.shape_value_dependent) {
      frontend_fallback_detail << " value-dependent";
    }
    if (dispatch_meta.has_side_effect && !compact_view) {
      frontend_fallback_detail << " side-effect";
    }
    if (dispatch_meta.is_inplace) {
      frontend_fallback_detail << " inplace";
    }
    if (dispatch_meta.is_view && !dispatch_meta.uses_compact_replay_descriptors) {
      frontend_fallback_detail << " noncompact-view";
    }
    requires_frontend_fallback = requires_frontend_fallback || dispatch_meta.shape_value_dependent ||
                                 (dispatch_meta.has_side_effect && !compact_view) || dispatch_meta.is_inplace ||
                                 (dispatch_meta.is_view && !dispatch_meta.uses_compact_replay_descriptors);
  }
  if (requires_frontend_fallback) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] keep Frontend fallback"
                   << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                   << ", reason=" << frontend_fallback_detail.str();
    }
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
  requires_backend_replay_ = true;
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
  // Legacy DeviceOp tasks have no generated Frontend replay closure. Record
  // the requirement before any validation failure so a skipped task can
  // never leave an apparently complete Frontend-only plan.
  requires_backend_replay_ = true;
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
  // The persistent clone owns the replay-only preparation and run hooks.
  // The capture task must retain the normal eager path without re-preparing
  // graph addresses a second time immediately before its first execution.
  task->ClearReplayFunctions();
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.debug_name = GetReplayOpName(op_run_info);
  entry.requires_exact_input_shapes = !op_run_info->base_op_run_info.use_dynamic_shape_process;
  const auto &prim = op_run_info->op_prim;
  if (prim != nullptr) {
    entry.has_unscoped_side_effect =
      prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
    entry.writes_mutable_resources = prim->inplace_prim() || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM);
  }
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  for (const auto &input : op_run_info->base_op_run_info.expanded_input_values) {
    // A preceding compact PyBoost producer already owns the authoritative
    // replay descriptor for this resource. Preserve that binding instead of
    // replacing it with the legacy task's capture-time Tensor wrapper.
    AppendReplayTensorMetadata(input, &entry.input_metadata, &tensor_refs_, false);
  }
  for (const auto &output : op_run_info->base_op_run_info.output_tensors) {
    AppendReplayTensorMetadata(output, &entry.output_metadata, &tensor_refs_);
  }
  if (entry.writes_mutable_resources) {
    const auto &mutation_metadata = entry.output_metadata.empty() ? entry.input_metadata : entry.output_metadata;
    for (const auto &item : mutation_metadata) {
      entry.mutation_resources.insert(item.resource_id);
    }
  }
  for (const auto &output : entry.output_metadata) {
    captured_produced_resource_ids_.insert(output.resource_id);
  }
  entry.backend_shape_specializable =
    !op_run_info->base_op_run_info.has_dynamic_output && !op_run_info->base_op_run_info.use_dynamic_shape_process;
  replay_queue_.push_back(entry);
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] captured backend op task"
                 << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                 << ", replay_queue_size=" << replay_queue_.size() << ", is_infer=" << op_run_info->is_infer;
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
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] capture Python-visible shape guard"
                   << ", resource_id=" << resource_id << ", dim=" << dim << ", expected=" << expected;
    }
  }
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
  last_invalid_reason_ = "LazyScheduler capture and replay must run on the same thread";
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] owner-thread mismatch"
                 << ", reason=" << last_invalid_reason_;
  }
  return false;
}

bool LazySchedulerReplayHandle::ExecutorGenerationMatches() const {
  return executor_generation_ != 0 && executor_generation_ == PyNativeExecutor::LazySchedulerReplayGeneration();
}

void LazySchedulerReplayHandle::ClearCaptureData() {
  frontend_replay_available_ = false;
  backend_replay_available_ = false;
  replay_queue_.clear();
  cached_replay_stages_.clear();
  cached_device_regions_.clear();
  cached_device_region_by_entry_.clear();
  captured_output_stubs_.clear();
  captured_output_tensor_objects_.clear();
  captured_output_resource_order_.clear();
  static_args_ = py::tuple();
  static_kwargs_ = py::dict();
  static_input_shapes_.clear();
  static_input_dtypes_.clear();
  tensor_refs_.clear();
  runtime_tensors_.clear();
  runtime_shapes_.clear();
  external_input_tensors_.clear();
  produced_tensor_descriptors_.clear();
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
  replay_root_tensor_guards_.clear();
  executor_generation_ = 0;
  captured_device_target_ = device::DeviceType::kUnknown;
  gradient_capture_.store(false, std::memory_order_release);
  requires_backend_replay_ = false;
  replay_observable_mutation_dispatched_ = false;
  frontend_unavailable_reason_.clear();
  backend_unavailable_reason_.clear();
  last_invalid_reason_.clear();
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
  if (!AllOutputLeavesAreTensors(output)) {
    MS_LOG(EXCEPTION) << "LazyScheduler explicit replay only supports Tensor leaves in the captured output";
  }
  FlattenTensorObjectsFromPyObject(output, &captured_output_tensor_objects_, &captured_output_resource_order_);
  if (captured_output_tensor_objects_.empty()) {
    MS_LOG(EXCEPTION) << "LazyScheduler explicit replay requires at least one Tensor output";
  }
  const auto output_value = parse::data_converter::PyObjToValue(output, true);
  std::vector<ReplayTensorMetadata> output_metadata;
  // Preserve a compact Device replay descriptor if the producer supplied one;
  // it will adopt the real final-output allocation after producer resolution.
  AppendReplayTensorMetadata(output_value, &output_metadata, &tensor_refs_, false);
  for (const auto &metadata : output_metadata) {
    captured_output_resource_ids_.insert(metadata.resource_id);
  }
}

bool LazySchedulerReplayHandle::BindCapturedOutputStubs() {
  if (captured_output_tensor_objects_.empty() ||
      captured_output_tensor_objects_.size() != captured_output_resource_order_.size()) {
    return false;
  }
  if (captured_output_stubs_.size() == captured_output_tensor_objects_.size()) {
    return true;
  }

  std::unordered_map<uint64_t, stub::StubNodePtr> producer_stubs;
  std::unordered_set<uint64_t> direct_producer_ids;
  std::vector<tensor::TensorPtr> direct_producer_values;
  for (const auto &stub : captured_output_stubs_) {
    if (stub == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> tensors;
    tensor::FlattenOutputs(stub->WaitValue(), &tensors);
    if (tensors.size() == 1 && tensors.front() != nullptr) {
      producer_stubs[static_cast<uint64_t>(tensors.front()->id())] = stub;
    }
  }
  for (const auto &entry : replay_queue_) {
    const auto count = std::min(entry.output_metadata.size(), entry.output_stubs.size());
    for (size_t i = 0; i < count; ++i) {
      if (entry.output_stubs[i] != nullptr) {
        producer_stubs[entry.output_metadata[i].resource_id] = entry.output_stubs[i];
      }
    }
    for (const auto &output : entry.output_metadata) {
      direct_producer_ids.insert(output.resource_id);
      const auto ref_iter = tensor_refs_.find(output.resource_id);
      const auto tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
      if (tensor != nullptr) {
        direct_producer_values.push_back(tensor);
      }
    }
    for (const auto &backend_task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      for (const auto &output : pyboost_task->dispatch_meta().output_tensors) {
        direct_producer_ids.insert(output.resource_id);
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr) {
          direct_producer_values.push_back(tensor);
        }
      }
    }
  }

  std::vector<std::pair<tensor::TensorPtr, stub::StubNodePtr>> producer_values;
  for (auto entry_iter = replay_queue_.rbegin(); entry_iter != replay_queue_.rend(); ++entry_iter) {
    for (auto stub_iter = entry_iter->output_stubs.rbegin(); stub_iter != entry_iter->output_stubs.rend();
         ++stub_iter) {
      if (*stub_iter == nullptr) {
        continue;
      }
      std::vector<tensor::TensorPtr> tensors;
      tensor::FlattenOutputs((*stub_iter)->WaitValue(), &tensors);
      if (tensors.size() == 1 && tensors.front() != nullptr) {
        producer_values.emplace_back(tensors.front(), *stub_iter);
      }
    }
  }

  std::vector<stub::StubNodePtr> resolved_stubs;
  resolved_stubs.reserve(captured_output_resource_order_.size());
  for (size_t i = 0; i < captured_output_resource_order_.size(); ++i) {
    const auto resource_id = captured_output_resource_order_[i];
    const auto iter = producer_stubs.find(resource_id);
    if (iter != producer_stubs.end() && iter->second != nullptr) {
      resolved_stubs.push_back(iter->second);
      continue;
    }
    const auto captured_tensor = tensor::ConvertToTensor(captured_output_tensor_objects_[i]);
    auto producer_iter =
      std::find_if(producer_values.begin(), producer_values.end(),
                   [&captured_tensor](const auto &item) { return SharesTensorStorage(captured_tensor, item.first); });
    if (producer_iter == producer_values.end()) {
      const bool is_direct_output =
        direct_producer_ids.count(resource_id) != 0 ||
        std::any_of(direct_producer_values.begin(), direct_producer_values.end(),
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

bool LazySchedulerReplayHandle::ValidateReplayInputs() {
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
  if (!ValidateReplayRootTensorGuards()) {
    return false;
  }
  auto ms_context = MsContext::GetInstance();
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

void LazySchedulerReplayHandle::CompileFrontendIdentityBridges() {
  for (auto &entry : replay_queue_) {
    // ToDtype returns synchronously when the requested dtype already matches
    // its Tensor input, so there is no backend task to capture. Elide the
    // heavyweight Frontend closure only when capture proves that its sole
    // output has unchanged shape/dtype and aliases the sole Tensor input.
    if (entry.debug_name != "ToDtype" || !entry.backend_tasks.empty() || !IsFrontendReplayTask(entry.frontend_task) ||
        entry.output_metadata.size() != 1 || entry.output_stubs.size() != 1 || entry.output_stubs.front() == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> outputs;
    tensor::FlattenOutputs(entry.output_stubs.front()->WaitValue(), &outputs);
    if (outputs.size() != 1 || outputs.front() == nullptr) {
      continue;
    }
    const auto &output = outputs.front();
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
    tensor::TensorPtr input = nullptr;
    for (const auto &item : unique_inputs) {
      const auto &candidate = item.second;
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
    if (input == nullptr) {
      continue;
    }
    const auto input_resource_id = static_cast<uint64_t>(input->id());
    const auto output_resource_id = static_cast<uint64_t>(output->id());
    entry.input_metadata = {MakeReplayTensorMetadata(input_resource_id, input)};
    entry.output_metadata = {MakeReplayTensorMetadata(output_resource_id, output)};
    tensor_refs_[input_resource_id] = input;
    tensor_refs_[output_resource_id] = output;
    entry.identity_input_resource_id = input_resource_id;
    entry.identity_output_resource_id = output_resource_id;
    entry.device_identity_bridge = true;
    entry.backend_shape_specializable = true;
    entry.retained_view_outputs.push_back(output);
    entry.frontend_task = nullptr;
    entry.frontend_input_bindings.clear();
    requires_backend_replay_ = true;
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] compile same-dtype identity bridge"
                   << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                   << ", input_resource=" << input_resource_id << ", output_resource=" << output_resource_id;
    }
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
    entry.symbolic_output_shapes =
      analyzer.Analyze(entry.debug_name, entry.input_metadata, entry.output_metadata, allow_specialization);
    // A scalar (or outputless) entry has no output dimension on which the
    // symbolic analyzer can attach an input constraint.  Keep Device replay
    // safe by requiring its Tensor input shapes to match capture exactly.
    const bool has_unanchored_input_constraints =
      entry.output_metadata.empty() || std::any_of(entry.output_metadata.begin(), entry.output_metadata.end(),
                                                   [](const auto &output) { return output.shape.empty(); });
    if (has_unanchored_input_constraints && !entry.input_metadata.empty()) {
      entry.requires_exact_input_shapes = true;
    }
    const bool has_device_boundary = entry.device_identity_bridge || !entry.backend_tasks.empty();
    const bool device_legal = backend_replay_available_ && has_device_boundary &&
                              SymbolicShapeAnalyzer::IsPrecise(entry.symbolic_output_shapes);
    const bool frontend_legal = frontend_replay_available_ && entry.frontend_task != nullptr;
    if (!device_legal && !frontend_legal) {
      last_invalid_reason_ = "operator '" + entry.debug_name +
                             "' has no legal replay boundary (Device output shape is Any and Frontend is absent)";
      return false;
    }
    if (LazySchedulerReplayVerboseEnabled()) {
      std::ostringstream expressions;
      for (const auto &shape : entry.symbolic_output_shapes) {
        expressions << "[";
        for (const auto &dim : shape) {
          expressions << dim.ToString() << ",";
        }
        expressions << "]";
      }
      MS_LOG(INFO) << "[LazySchedulerReplay] resolve replay levels"
                   << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                   << ", frontend_available=" << frontend_legal << ", device_available=" << !entry.backend_tasks.empty()
                   << ", device_shape_legal=" << device_legal << ", symbolic_outputs=" << expressions.str();
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::BuildDeviceBindingPlans() {
  auto find_source = [this](uint64_t resource_id) -> tensor::TensorPtr {
    const auto iter = tensor_refs_.find(resource_id);
    return iter == tensor_refs_.end() ? nullptr : iter->second.lock();
  };
  for (auto &entry : replay_queue_) {
    entry.device_tensor_bindings.clear();
    entry.device_view_bindings.clear();
    entry.device_output_bindings.clear();
    entry.device_output_stub_bindings.clear();
    auto fail = [this, &entry](const std::string &detail) {
      last_invalid_reason_ = "cannot compile Device tensor bindings for operator '" + entry.debug_name + "': " + detail;
      return false;
    };
    auto append_tensor_binding = [&entry, &find_source, &fail](uint64_t resource_id, const tensor::TensorPtr &target,
                                                               bool compact, bool target_required) {
      const auto source = find_source(resource_id);
      if (source == nullptr) {
        return fail("source resource " + std::to_string(resource_id) + " is unavailable");
      }
      if (target == nullptr) {
        return target_required ? fail("target resource " + std::to_string(resource_id) + " is unavailable") : true;
      }
      DeviceTensorBinding binding;
      binding.resource_id = resource_id;
      binding.target = target;
      binding.source = source;
      binding.compact = compact;
      binding.target_required = target_required;
      entry.device_tensor_bindings.push_back(std::move(binding));
      return true;
    };

    if (entry.device_identity_bridge) {
      const auto output = find_source(entry.identity_output_resource_id);
      if (output == nullptr || !append_tensor_binding(entry.identity_input_resource_id, output, false, true)) {
        return fail("same-dtype identity bridge tensors are unavailable");
      }
    }

    std::unordered_set<uint64_t> output_resources;
    for (const auto &backend_task : entry.backend_tasks) {
      const auto device_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(backend_task);
      if (device_op_task != nullptr) {
        const auto &context = device_op_task->context();
        const auto &op_run_info = context == nullptr ? nullptr : context->op_run_info();
        if (op_run_info == nullptr) {
          return fail("legacy backend task context is unavailable");
        }
        std::vector<tensor::TensorPtr> captured_inputs;
        for (const auto &input : op_run_info->base_op_run_info.expanded_input_values) {
          AppendMaterializedTensors(input, &captured_inputs);
        }
        if (captured_inputs.size() != entry.input_metadata.size()) {
          return fail("legacy backend input tensor count changed");
        }
        for (size_t i = 0; i < captured_inputs.size(); ++i) {
          if (!append_tensor_binding(entry.input_metadata[i].resource_id, captured_inputs[i], false, true)) {
            return false;
          }
        }
        const auto &captured_outputs = op_run_info->base_op_run_info.output_tensors;
        if (captured_outputs.size() != entry.output_metadata.size()) {
          return fail("legacy backend output tensor count changed");
        }
        for (size_t i = 0; i < captured_outputs.size(); ++i) {
          if (!append_tensor_binding(entry.output_metadata[i].resource_id, captured_outputs[i], false, true)) {
            return false;
          }
        }
        continue;
      }

      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      const auto &dispatch_meta = pyboost_task->dispatch_meta();
      for (const auto &input : dispatch_meta.input_tensors) {
        if (!append_tensor_binding(input.resource_id, input.tensor.lock(),
                                   dispatch_meta.uses_compact_replay_descriptors, false)) {
          return false;
        }
      }
      if (dispatch_meta.is_inplace) {
        for (const auto &output : dispatch_meta.output_tensors) {
          if (!append_tensor_binding(output.resource_id, output.tensor.lock(), false, false)) {
            return false;
          }
        }
      }
      if (dispatch_meta.is_view && !dispatch_meta.input_tensors.empty()) {
        DeviceViewBinding binding;
        binding.input_resource_id = dispatch_meta.input_tensors.front().resource_id;
        const auto input = find_source(binding.input_resource_id);
        if (input == nullptr) {
          return fail("view input resource " + std::to_string(binding.input_resource_id) + " is unavailable");
        }
        binding.input = input;
        for (const auto &output : dispatch_meta.output_tensors) {
          const auto tensor = output.tensor.lock();
          if (tensor == nullptr) {
            return fail("view output resource " + std::to_string(output.resource_id) + " is unavailable");
          }
          binding.outputs.push_back(DeviceViewOutputBinding{output.resource_id, output.shape, tensor});
        }
        entry.device_view_bindings.push_back(std::move(binding));
      }
      for (const auto &output : dispatch_meta.output_tensors) {
        const auto tensor = output.tensor.lock();
        if (tensor != nullptr && output_resources.insert(output.resource_id).second) {
          entry.device_output_bindings.push_back(DeviceOutputBinding{output.resource_id, tensor});
        }
      }
    }
    for (const auto &output : entry.output_metadata) {
      if (output_resources.count(output.resource_id) != 0) {
        continue;
      }
      const auto tensor = find_source(output.resource_id);
      if (tensor != nullptr) {
        output_resources.insert(output.resource_id);
        entry.device_output_bindings.push_back(DeviceOutputBinding{output.resource_id, tensor});
      }
    }
    if (!entry.output_stubs.empty()) {
      if (entry.output_stubs.size() != entry.output_metadata.size()) {
        return fail("Device output stub count changed");
      }
      for (size_t i = 0; i < entry.output_stubs.size(); ++i) {
        const auto tensor = find_source(entry.output_metadata[i].resource_id);
        if (entry.output_stubs[i] == nullptr || tensor == nullptr) {
          return fail("Device output resource " + std::to_string(entry.output_metadata[i].resource_id) +
                      " is unavailable");
        }
        entry.device_output_stub_bindings.push_back(DeviceOutputStubBinding{entry.output_stubs[i], tensor});
      }
    }
  }
  return true;
}

void LazySchedulerReplayHandle::BuildReplayStageCache(const std::vector<runtime::ReplayTaskStage> &stages) {
  cached_replay_stages_.clear();
  cached_device_regions_.clear();
  cached_device_region_by_entry_.clear();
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
          auto boundary = input;
          const auto runtime_iter = runtime_tensors_.find(input.resource_id);
          if (runtime_iter != runtime_tensors_.end() && runtime_iter->second != nullptr) {
            boundary = MakeReplayTensorMetadata(input.resource_id, runtime_iter->second);
          }
          region.boundary_inputs.push_back(std::move(boundary));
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
}

void LazySchedulerReplayHandle::OptimizeDeviceBindingPlans() {
  // A compact descriptor only needs rebinding until it shares the stable
  // DeviceAddress object owned by its logical source. Clearing an allocation
  // preserves that address object, so Device-only chains continue to follow
  // later allocations without repeating the host-side copy. Resources that
  // can cross a Frontend boundary keep their actions because a fresh wrapper
  // may replace the address object on any replay.
  std::unordered_set<uint64_t> frontend_resources;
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
      if (frontend_resources.count(binding.resource_id) != 0) {
        binding.dynamic_source = true;
        binding.stable_target = nullptr;
        binding.stable_source = nullptr;
        continue;
      }
      binding.stable_target = binding.target.lock();
      binding.stable_source = binding.source.lock();
      binding.dynamic_source = false;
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
  for (const auto &input : region.boundary_inputs) {
    const auto iter = runtime_tensors.find(input.resource_id);
    if (iter == runtime_tensors.end() || iter->second == nullptr) {
      last_invalid_reason_ = "Device region input resource " + std::to_string(input.resource_id) + " is unavailable";
      return false;
    }
    const auto &tensor = iter->second;
    if (tensor->shape() != input.shape || NormalizeReplayInputDtype(tensor->Dtype()) != input.dtype ||
        !ReplayTensorLayoutMatches(input, tensor)) {
      last_invalid_reason_ =
        "Device region input shape, dtype, or layout changed for resource " + std::to_string(input.resource_id);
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

void LazySchedulerReplayHandle::CaptureStorageAliases() {
  storage_aliases_.clear();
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
  std::unordered_map<uint64_t, std::unordered_set<uint64_t>> alias_edges;
  auto link_aliases = [&alias_edges](uint64_t lhs, uint64_t rhs) {
    if (lhs == rhs) {
      return;
    }
    alias_edges[lhs].insert(rhs);
    alias_edges[rhs].insert(lhs);
  };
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
        link_aliases(base_resource_id, output.resource_id);
      }
    }
  }
  // Python indexing can create a synchronous view without a replay queue
  // entry. A later Frontend closure then captures that view directly. Group
  // every Tensor that shares the same DevicePointer owner so replaying the
  // base can reconnect such an otherwise invisible view. TensorStorageInfo
  // remains on each Tensor and preserves its individual offset and strides.
  std::unordered_map<const void *, std::vector<uint64_t>> device_pointer_groups;
  std::unordered_map<const void *, std::vector<uint64_t>> raw_pointer_groups;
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
      link_aliases(resource_ids.front(), resource_ids[i]);
    }
  }
  // A slice used only as an in-place destination may hold an equivalent raw
  // pointer through a distinct DevicePointer owner. Retain the raw-storage
  // fallback for those write targets.
  std::unordered_map<const void *, std::vector<uint64_t>> inplace_pointer_ids;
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
      link_aliases(root_id, group_iter->second[i]);
    }
    for (const auto inplace_id : item.second) {
      link_aliases(root_id, inplace_id);
    }
  }

  std::unordered_set<uint64_t> visited;
  for (const auto &item : alias_edges) {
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
      for (const auto alias_id : alias_edges[resource_id]) {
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

bool LazySchedulerReplayHandle::IsReplayRootResource(uint64_t resource_id) const {
  return static_input_resource_ids_.count(resource_id) != 0 || external_input_tensors_.count(resource_id) != 0 ||
         captured_produced_resource_ids_.count(resource_id) == 0;
}

void LazySchedulerReplayHandle::BuildReplayRootTensorGuards() {
  replay_root_tensor_guards_.clear();
  replay_root_tensor_guards_.reserve(runtime_tensors_.size());
  for (const auto &item : runtime_tensors_) {
    const auto &tensor = item.second;
    if (tensor == nullptr || !IsReplayRootResource(item.first)) {
      continue;
    }
    ReplayRootTensorGuard guard;
    guard.resource_id = item.first;
    guard.dtype = NormalizeReplayInputDtype(tensor->Dtype());
    const auto &address = tensor->device_address();
    if (address != nullptr && address->GetDeviceType() != device::DeviceType::kUnknown) {
      guard.device_type = address->GetDeviceType();
      guard.device_id = address->device_id();
      guard.has_concrete_device = true;
    }
    replay_root_tensor_guards_.push_back(std::move(guard));
  }
}

bool LazySchedulerReplayHandle::ValidateReplayRootTensorGuards() {
  for (const auto &guard : replay_root_tensor_guards_) {
    const auto tensor_iter = runtime_tensors_.find(guard.resource_id);
    const auto tensor = tensor_iter == runtime_tensors_.end() ? nullptr : tensor_iter->second;
    if (tensor == nullptr) {
      last_invalid_reason_ = "replay root tensor is no longer available";
      return false;
    }
    if (NormalizeReplayInputDtype(tensor->Dtype()) != guard.dtype) {
      last_invalid_reason_ = "replay root tensor dtype changed since capture";
      return false;
    }
    if (!guard.has_concrete_device) {
      continue;
    }
    const auto &address = tensor->device_address();
    if (address == nullptr || address->GetDeviceType() != guard.device_type ||
        address->device_id() != guard.device_id) {
      last_invalid_reason_ = "replay root tensor device changed since capture";
      return false;
    }
  }
  return true;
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

void LazySchedulerReplayHandle::BuildLifetimePlan() {
  release_after_entry_.assign(replay_queue_.size(), ReplayReleaseAction{});
  planned_release_stubs_.clear();
  protected_lifetime_resource_ids_.clear();
  if (replay_queue_.empty()) {
    return;
  }

  auto canonical_resource = [this](uint64_t resource_id) {
    const auto alias_iter = storage_aliases_.find(resource_id);
    if (alias_iter == storage_aliases_.end() || alias_iter->second.empty()) {
      return resource_id;
    }
    return *std::min_element(alias_iter->second.begin(), alias_iter->second.end());
  };
  std::unordered_map<uint64_t, std::unordered_set<uint64_t>> group_members;
  auto remember_resource = [&canonical_resource, &group_members](uint64_t resource_id) {
    group_members[canonical_resource(resource_id)].insert(resource_id);
  };
  for (const auto &item : tensor_refs_) {
    remember_resource(item.first);
  }
  for (const auto &item : storage_aliases_) {
    remember_resource(item.first);
    for (const auto alias_id : item.second) {
      remember_resource(alias_id);
    }
  }

  auto collect_stub_resources = [this, &remember_resource](const std::vector<stub::StubNodePtr> &stubs,
                                                           std::unordered_set<uint64_t> *resources) {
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
        remember_resource(resource_id);
      }
    }
  };

  std::unordered_set<uint64_t> produced_groups;
  std::unordered_set<uint64_t> protected_groups;
  std::unordered_map<uint64_t, size_t> last_use;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    std::unordered_set<uint64_t> inputs;
    std::unordered_set<uint64_t> outputs;
    for (const auto &metadata : entry.input_metadata) {
      inputs.insert(metadata.resource_id);
    }
    for (const auto &binding : entry.frontend_input_bindings) {
      inputs.insert(binding.resource_id);
    }
    collect_stub_resources(entry.input_stubs, &inputs);
    for (const auto &metadata : entry.output_metadata) {
      outputs.insert(metadata.resource_id);
    }
    collect_stub_resources(entry.output_stubs, &outputs);
    for (const auto &backend_task : entry.backend_tasks) {
      const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
      if (pyboost_task == nullptr) {
        continue;
      }
      const auto &dispatch_meta = pyboost_task->dispatch_meta();
      inputs.insert(dispatch_meta.read_resources.begin(), dispatch_meta.read_resources.end());
      outputs.insert(dispatch_meta.write_resources.begin(), dispatch_meta.write_resources.end());
    }
    for (const auto resource_id : inputs) {
      remember_resource(resource_id);
      const auto group_id = canonical_resource(resource_id);
      if (produced_groups.count(group_id) == 0) {
        protected_groups.insert(group_id);
      }
      last_use[group_id] = entry_index;
    }
    for (const auto resource_id : outputs) {
      remember_resource(resource_id);
      const auto group_id = canonical_resource(resource_id);
      produced_groups.insert(group_id);
      last_use[group_id] = entry_index;
    }
  }

  auto protect_resource = [&canonical_resource, &protected_groups, &remember_resource](uint64_t resource_id) {
    remember_resource(resource_id);
    protected_groups.insert(canonical_resource(resource_id));
  };
  for (const auto resource_id : static_input_resource_ids_) {
    protect_resource(resource_id);
  }
  for (const auto resource_id : captured_output_resource_ids_) {
    protect_resource(resource_id);
  }
  for (const auto resource_id : captured_output_resource_order_) {
    protect_resource(resource_id);
  }
  std::unordered_set<uint64_t> final_stub_resources;
  collect_stub_resources(captured_output_stubs_, &final_stub_resources);
  for (const auto resource_id : final_stub_resources) {
    protect_resource(resource_id);
  }

  for (const auto group_id : protected_groups) {
    const auto member_iter = group_members.find(group_id);
    if (member_iter == group_members.end()) {
      protected_lifetime_resource_ids_.insert(group_id);
      continue;
    }
    protected_lifetime_resource_ids_.insert(member_iter->second.begin(), member_iter->second.end());
  }
  for (const auto group_id : produced_groups) {
    if (protected_groups.count(group_id) != 0) {
      continue;
    }
    const auto use_iter = last_use.find(group_id);
    if (use_iter == last_use.end() || use_iter->second >= release_after_entry_.size()) {
      continue;
    }
    auto &resource_ids = release_after_entry_[use_iter->second].resource_ids;
    const auto member_iter = group_members.find(group_id);
    if (member_iter == group_members.end()) {
      resource_ids.push_back(group_id);
    } else {
      resource_ids.insert(resource_ids.end(), member_iter->second.begin(), member_iter->second.end());
    }
  }

  std::unordered_set<const stub::StubNode *> final_output_stubs;
  for (const auto &stub : captured_output_stubs_) {
    if (stub != nullptr) {
      final_output_stubs.insert(stub.get());
    }
  }
  std::unordered_map<const stub::StubNode *, size_t> stub_producers;
  std::unordered_map<const stub::StubNode *, stub::StubNodePtr> stub_refs;
  std::unordered_set<const stub::StubNode *> ambiguous_stubs;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    for (const auto &stub : replay_queue_[entry_index].output_stubs) {
      if (stub == nullptr) {
        continue;
      }
      const auto inserted = stub_producers.emplace(stub.get(), entry_index);
      if (!inserted.second && inserted.first->second != entry_index) {
        ambiguous_stubs.insert(stub.get());
      }
      stub_refs[stub.get()] = stub;
    }
  }
  auto stub_last_use = stub_producers;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    for (const auto &stub : replay_queue_[entry_index].input_stubs) {
      if (stub == nullptr) {
        continue;
      }
      const auto producer_iter = stub_producers.find(stub.get());
      if (producer_iter != stub_producers.end() && producer_iter->second <= entry_index) {
        stub_last_use[stub.get()] = std::max(stub_last_use[stub.get()], entry_index);
      }
    }
  }
  for (const auto &item : stub_producers) {
    const auto *stub_ptr = item.first;
    if (final_output_stubs.count(stub_ptr) != 0 || ambiguous_stubs.count(stub_ptr) != 0) {
      continue;
    }
    const auto use_iter = stub_last_use.find(stub_ptr);
    const auto ref_iter = stub_refs.find(stub_ptr);
    if (use_iter == stub_last_use.end() || use_iter->second >= release_after_entry_.size() ||
        ref_iter == stub_refs.end()) {
      continue;
    }
    release_after_entry_[use_iter->second].stubs.push_back(ref_iter->second);
    planned_release_stubs_.insert(stub_ptr);
  }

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
                   << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                   << ", outputs=" << outputs.size() << ", metadata=" << entry.output_metadata.size();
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
                     << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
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
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] rebind Frontend input stub"
                   << ", op=" << entry.debug_name << ", resource_id=" << resource_id;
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

bool LazySchedulerReplayHandle::PrepareDeviceTensorBindings(const ReplayQueueEntry &entry,
                                                            ReplayTensorBindings *runtime_tensors) {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  auto fail = [this, &entry](const std::string &detail) {
    last_invalid_reason_ = "cannot prepare Device tensor bindings for operator '" + entry.debug_name + "': " + detail;
    return false;
  };
  for (const auto &binding : entry.device_tensor_bindings) {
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
      return fail("source resource " + std::to_string(binding.resource_id) + " is unavailable");
    }
    if (target == nullptr) {
      if (binding.target_required) {
        return fail("target resource " + std::to_string(binding.resource_id) + " is unavailable");
      }
      continue;
    }
    if (target == source) {
      continue;
    }
    if (binding.compact) {
      const auto &runtime_address = source->device_address();
      if (runtime_address == nullptr) {
        return fail("runtime input address " + std::to_string(binding.resource_id) + " is unavailable");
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
        return fail("runtime input address " + std::to_string(binding.resource_id) + " is unavailable");
      }
      if (target->device_address() != runtime_address || target->shape() != source->shape() ||
          NormalizeReplayInputDtype(target->Dtype()) != NormalizeReplayInputDtype(source->Dtype()) ||
          target->need_pipeline_sync() != source->need_pipeline_sync()) {
        target->shallow_copy_from(*source);
      }
    }
  }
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
      return fail("view input resource " + std::to_string(binding.input_resource_id) + " has no runtime address");
    }
    const auto &input_address = input->device_address();
    for (const auto &output : binding.outputs) {
      const auto tensor = output.stable_tensor == nullptr ? output.tensor.lock() : output.stable_tensor;
      if (tensor == nullptr || tensor->device_address() == nullptr || tensor->shape() != output.shape) {
        return fail("view output descriptor " + std::to_string(output.resource_id) + " is unavailable or incompatible");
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

bool LazySchedulerReplayHandle::InputMetadataMatches(const ReplayQueueEntry &entry,
                                                     const ReplayTensorBindings &runtime_tensors) const {
  for (const auto &metadata : entry.input_metadata) {
    const auto iter = runtime_tensors.find(metadata.resource_id);
    if (iter == runtime_tensors.end()) {
      return false;
    }
    const auto &tensor = iter->second;
    if (tensor == nullptr || (entry.requires_exact_input_shapes && tensor->shape() != metadata.shape) ||
        tensor->shape().size() != metadata.shape.size() ||
        NormalizeReplayInputDtype(tensor->Dtype()) != metadata.dtype || !ReplayTensorLayoutMatches(metadata, tensor)) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::DeviceOutputsAvailable(const ReplayQueueEntry &entry) const {
  if (entry.output_stubs.empty()) {
    return true;
  }
  if (entry.device_output_stub_bindings.size() != entry.output_stubs.size()) {
    return false;
  }
  for (const auto &binding : entry.device_output_stub_bindings) {
    if (binding.stub == nullptr || binding.tensor.expired()) {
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
  // A preceding Frontend replay may publish a fresh Tensor handle. Device
  // bindings are refreshed from runtime_tensors before dispatch, so legality
  // remains a per-operator decision instead of permanently forcing every
  // downstream operator back to Frontend.
  const bool has_device_boundary = entry.device_identity_bridge || !entry.backend_tasks.empty();
  if (backend_replay_available_ && has_device_boundary && InputMetadataMatches(entry, runtime_tensors) &&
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

bool LazySchedulerReplayHandle::DispatchReleaseAction(
  size_t entry_index, const ReplayTensorBindings &runtime_tensors, bool async, runtime::OpExecutor *executor,
  const std::shared_ptr<const std::unordered_set<const void *>> &protected_storage_keys,
  const std::shared_ptr<runtime::PyBoostDeviceTask> &post_run_task) const {
  if (entry_index >= release_after_entry_.size() || release_after_entry_[entry_index].empty()) {
    return false;
  }
  const auto &action = release_after_entry_[entry_index];
  std::vector<tensor::TensorPtr> tensors;
  std::unordered_set<const tensor::Tensor *> seen_tensors;
  for (const auto resource_id : action.resource_ids) {
    const auto iter = runtime_tensors.find(resource_id);
    if (iter != runtime_tensors.end() && iter->second != nullptr && seen_tensors.insert(iter->second.get()).second) {
      tensors.push_back(iter->second);
    }
    const auto ref_iter = tensor_refs_.find(resource_id);
    const auto tensor = ref_iter == tensor_refs_.end() ? nullptr : ref_iter->second.lock();
    if (tensor != nullptr && seen_tensors.insert(tensor.get()).second) {
      tensors.push_back(tensor);
    }
  }
  auto release_func = [tensors = std::move(tensors), protected_storage_keys, stubs = action.stubs]() {
    const auto stats = ReleaseTensorStorage(tensors, {}, protected_storage_keys);
    for (const auto &stub : stubs) {
      if (stub != nullptr) {
        stub->ClearValue();
      }
    }
    if (LazySchedulerReplayVerboseEnabled() &&
        (stats.released_count > 0 || stats.detached_alias_count > 0 || !stubs.empty())) {
      MS_LOG(INFO) << "[LazySchedulerReplay] last-use release"
                   << ", allocations=" << stats.released_count << ", detached_aliases=" << stats.detached_alias_count
                   << ", stubs=" << stubs.size();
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
      auto release_task = std::make_shared<runtime::DeviceLaunchTask>(std::move(release_func));
      release_task->set_task_id(runtime::AsyncTask::MakeId());
      runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(release_task->task_id());
      runtime::Pipeline::Get().launch_stage()->Push(release_task);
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

bool LazySchedulerReplayHandle::ReplayCapturedQueue() {
  if (replay_queue_.empty()) {
    last_invalid_reason_ = "captured replay queue is empty";
    return false;
  }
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
  // Analyzer nodes are immutable and all Symbol leaves describe replay inputs
  // or closure-owned tensors. A guard behind an externally visible mutation
  // must be resolved before dispatch so eager replanning cannot repeat that
  // mutation. Reuse the cache for the normal replay-level selectors below.
  SymbolicEvaluationCache evaluation_cache;
  if (!ValidatePythonShapeGuardsBeforeReplay(runtime_shapes, &evaluation_cache)) {
    return false;
  }
  auto protected_storage_keys = std::make_shared<std::unordered_set<const void *>>();
  for (const auto resource_id : protected_lifetime_resource_ids_) {
    const auto runtime_iter = runtime_tensors.find(resource_id);
    if (runtime_iter != runtime_tensors.end()) {
      AddProtectedStorageKeys(runtime_iter->second, protected_storage_keys.get());
    }
    const auto ref_iter = tensor_refs_.find(resource_id);
    if (ref_iter != tensor_refs_.end()) {
      AddProtectedStorageKeys(ref_iter->second.lock(), protected_storage_keys.get());
    }
  }
  // Frontend replay re-enters DispatchOp, while Device replay pushes directly
  // into the backend executor. Release the GIL so either path can make normal
  // pipeline progress.
  GilReleaseWithCheck no_gil;
  runtime::Pipeline::Get().WaitAll();
  static const bool need_sync = runtime::OpExecutor::NeedSync();
  auto &executor = runtime::OpExecutor::GetInstance();
  bool has_pending_backend_tasks = false;
  // Cache each symbolic node once for this invocation. A fresh cache is built
  // on the next replay so changed input shapes are always validated again.
  bool use_cached_stages = cached_replay_stages_.size() == replay_queue_.size() &&
                           cached_device_region_by_entry_.size() == replay_queue_.size();
  bool collect_observed_stages = !use_cached_stages;
  std::vector<runtime::ReplayTaskStage> observed_stages;
  if (collect_observed_stages) {
    observed_stages.reserve(replay_queue_.size());
  }
  bool previous_entry_selected_device = false;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    runtime::ReplayTaskStage selected_stage = runtime::ReplayTaskStage::kNone;
    bool select_dynamically = !use_cached_stages;
    if (use_cached_stages) {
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
        const bool region_valid = ValidateDeviceRegionGuard(cached_device_regions_[region_index], runtime_tensors);
        const auto region_guard_ns = ElapsedNanoseconds(region_guard_start);
        timing_counters_.symbolic_guard_ns += region_guard_ns;
        ++timing_counters_.symbolic_guard_calls;
        timing_counters_.device_region_guard_ns += region_guard_ns;
        ++timing_counters_.device_region_guard_calls;
        if (!region_valid) {
          // A Frontend output can legitimately replace an ephemeral Tensor
          // wrapper while preserving the plan. Discard the cached partition
          // and resume the original per-entry selector for this invocation;
          // it will choose a legal Frontend boundary or reject the plan.
          cached_replay_stages_.clear();
          cached_device_regions_.clear();
          cached_device_region_by_entry_.clear();
          use_cached_stages = false;
          collect_observed_stages = false;
          select_dynamically = true;
        }
      }
      if (use_cached_stages) {
        selected_stage = cached_replay_stages_[entry_index];
        // A cached Frontend fallback may have been selected only because a
        // transient shape/layout guard rejected Device replay. Re-evaluate
        // such entries so returning to a compatible signature recovers the
        // allocation-free Device path instead of pinning the plan to
        // Frontend execution permanently.
        if (selected_stage == runtime::ReplayTaskStage::kPyBoostTask && backend_replay_available_ &&
            (entry.device_identity_bridge || !entry.backend_tasks.empty()) && DeviceOutputsAvailable(entry)) {
          select_dynamically = true;
        }
      }
    }
    if (select_dynamically) {
      // Frontend execution may publish a new Tensor wrapper or a new shape.
      // Resolve every boundary on the first successful replay, then cache the
      // resulting region partition behind exact boundary guards.
      const auto symbolic_guard_start = SteadyClock::now();
      selected_stage = SelectReplayStage(entry, runtime_shapes, runtime_tensors, &evaluation_cache);
      const auto symbolic_guard_ns = ElapsedNanoseconds(symbolic_guard_start);
      timing_counters_.symbolic_guard_ns += symbolic_guard_ns;
      ++timing_counters_.symbolic_guard_calls;
      const bool current_entry_selected_device = selected_stage == runtime::ReplayTaskStage::kDeviceTask;
      if (current_entry_selected_device && !previous_entry_selected_device) {
        timing_counters_.device_region_guard_ns += symbolic_guard_ns;
        ++timing_counters_.device_region_guard_calls;
      }
      previous_entry_selected_device = current_entry_selected_device;
      if (collect_observed_stages) {
        observed_stages.push_back(selected_stage);
      }
    }
    if (!select_dynamically) {
      previous_entry_selected_device = selected_stage == runtime::ReplayTaskStage::kDeviceTask;
    }
    if (selected_stage == runtime::ReplayTaskStage::kNone) {
      const bool has_device_tasks = backend_replay_available_ && !entry.backend_tasks.empty();
      const bool inputs_match = InputMetadataMatches(entry, runtime_tensors);
      const bool outputs_available = DeviceOutputsAvailable(entry);
      const bool shapes_match = SymbolicShapeAnalyzer::GuardMatches(entry.symbolic_output_shapes, entry.output_metadata,
                                                                    runtime_shapes, &evaluation_cache);
      std::ostringstream reason;
      reason << "no replay boundary validates for operator '" << entry.debug_name << "'"
             << " (device_tasks=" << has_device_tasks << ", inputs=" << inputs_match
             << ", outputs=" << outputs_available << ", shapes=" << shapes_match
             << ", frontend=" << (frontend_replay_available_ && entry.frontend_task != nullptr) << ")";
      if (!inputs_match) {
        for (const auto &metadata : entry.input_metadata) {
          const auto runtime_iter = runtime_tensors.find(metadata.resource_id);
          if (runtime_iter == runtime_tensors.end()) {
            reason << "; missing input resource " << metadata.resource_id;
            break;
          }
          const auto &tensor = runtime_iter->second;
          if (tensor == nullptr) {
            reason << "; null input resource " << metadata.resource_id;
            break;
          }
          const auto actual_dtype = NormalizeReplayInputDtype(tensor->Dtype());
          if (tensor->shape().size() != metadata.shape.size() || actual_dtype != metadata.dtype ||
              !ReplayTensorLayoutMatches(metadata, tensor)) {
            reason << "; input resource " << metadata.resource_id << " expected rank/dtype/layout "
                   << metadata.shape.size() << "/" << metadata.dtype << "/" << metadata.strides << "+"
                   << metadata.storage_offset << " but got " << tensor->shape().size() << "/" << actual_dtype << "/"
                   << tensor->stride() << "+" << tensor->storage_offset();
            break;
          }
        }
      }
      last_invalid_reason_ = reason.str();
      return false;
    }
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] runtime replay-level decision"
                   << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                   << ", selected_stage=" << static_cast<int>(selected_stage);
    }
    if (selected_stage == runtime::ReplayTaskStage::kPyBoostTask) {
      if (!frontend_replay_available_ || !IsFrontendReplayTask(entry.frontend_task)) {
        DisableFrontendReplay("frontend replay task table is inconsistent");
        return false;
      }
      if (has_pending_backend_tasks) {
        runtime::Pipeline::Get().WaitAll();
        has_pending_backend_tasks = false;
      }
      if (!PrepareFrontendTensorBindings(entry, runtime_tensors)) {
        DisableFrontendReplay("captured Frontend tensor bindings are no longer available");
        return false;
      }
      entry.frontend_task->set_task_id(runtime::AsyncTask::MakeId());
      DispatchOp(entry.frontend_task);
      replay_observable_mutation_dispatched_ = replay_observable_mutation_dispatched_ || entry.mutates_external_state;
      runtime::Pipeline::Get().WaitAll();
      if (!RefreshFrontendOutputs(entry, &runtime_tensors, &runtime_shapes)) {
        DisableFrontendReplay("Frontend replay outputs cannot be rebound to captured resources");
        return false;
      }
      if (!ValidatePythonShapeGuards(entry, runtime_shapes)) {
        return false;
      }
      (void)DispatchReleaseAction(entry_index, runtime_tensors, false, &executor, protected_storage_keys);
      continue;
    }
    if (selected_stage != runtime::ReplayTaskStage::kDeviceTask ||
        (entry.backend_tasks.empty() && !entry.device_identity_bridge)) {
      last_invalid_reason_ = "runtime replay-level table is inconsistent";
      return false;
    }
    if (!RebindDeviceOutputs(entry)) {
      DisableBackendReplay("captured Device output tensors are no longer available");
      return false;
    }
    if (!PrepareDeviceTensorBindings(entry, &runtime_tensors)) {
      DisableBackendReplay(last_invalid_reason_.empty() ? "captured Device tensor bindings are no longer available"
                                                        : last_invalid_reason_);
      return false;
    }
    const bool release_async = !(need_sync && !executor.async_for_graph());
    bool release_dispatched = false;
    if (release_async && !entry.backend_tasks.empty()) {
      const auto post_run_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(entry.backend_tasks.back());
      if (post_run_task != nullptr) {
        release_dispatched =
          DispatchReleaseAction(entry_index, runtime_tensors, true, &executor, protected_storage_keys, post_run_task);
      }
    }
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
      if (need_sync && !executor.async_for_graph()) {
        if (!PrepareBackendReplayTask(runnable_task)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        runnable_task->Run();
        replay_observable_mutation_dispatched_ = replay_observable_mutation_dispatched_ || entry.mutates_external_state;
      } else {
        if (!PrepareBackendReplayTask(runnable_task)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(runnable_task->task_id());
        if (!PushBackendReplayTask(runnable_task, &executor)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        replay_observable_mutation_dispatched_ = replay_observable_mutation_dispatched_ || entry.mutates_external_state;
        has_pending_backend_tasks = true;
      }
    }
    if (!RefreshDeviceOutputs(entry, &runtime_tensors, &runtime_shapes)) {
      DisableBackendReplay("captured Device output aliases cannot be rebound");
      return false;
    }
    if (!ValidatePythonShapeGuards(entry, runtime_shapes)) {
      return false;
    }
    if (!release_dispatched &&
        DispatchReleaseAction(entry_index, runtime_tensors, release_async, &executor, protected_storage_keys) &&
        release_async) {
      has_pending_backend_tasks = true;
    }
  }
  if (collect_observed_stages && observed_stages.size() == replay_queue_.size()) {
    BuildReplayStageCache(observed_stages);
  }
  if (has_pending_backend_tasks) {
    runtime::Pipeline::Get().WaitAll();
  }
  {
    py::gil_scoped_acquire acquire;
    if (!PublishCapturedOutputs()) {
      return false;
    }
  }
  // BuildLifetimePlan schedules every non-protected allocation and
  // intermediate StubNode at its last use. Once the pipeline drain above has
  // completed, rescanning the entire captured graph merely rediscovers the
  // already-cleared resources and adds O(plan size) host overhead.
  last_invalid_reason_.clear();
  return true;
}

void LazySchedulerReplayHandle::ReleaseIntermediateResources(bool skip_planned_stubs) {
  std::unordered_set<const stub::StubNode *> final_output_stubs;
  std::unordered_set<const void *> protected_address_objects;
  std::unordered_set<const void *> protected_device_pointers;
  std::unordered_set<const void *> protected_memory;
  std::vector<tensor::TensorPtr> intermediate_tensors;

  auto protect_tensor = [&protected_address_objects, &protected_device_pointers,
                         &protected_memory](const tensor::TensorPtr &tensor) {
    AddProtectedStorage(tensor, &protected_address_objects, &protected_device_pointers, &protected_memory);
  };

  // Final outputs and user-provided static inputs outlive the replay plan.
  for (const auto &stub : captured_output_stubs_) {
    if (stub == nullptr) {
      continue;
    }
    final_output_stubs.insert(stub.get());
    const auto value = stub->WaitValue();
    if (value == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> output_tensors;
    tensor::FlattenOutputs(value, &output_tensors);
    for (const auto &tensor : output_tensors) {
      protect_tensor(tensor);
    }
  }
  // Gradient frontends may return a Python Tensor wrapper whose resource id
  // differs from the producer stub's Tensor even though both represent the
  // same logical final output. Protect both ownership paths so releasing a
  // backend closure cannot invalidate the object returned by capture().
  for (const auto resource_id : captured_output_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      protect_tensor(iter->second.lock());
    }
  }
  for (const auto resource_id : static_input_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      protect_tensor(iter->second.lock());
    }
  }
  for (const auto resource_id : protected_lifetime_resource_ids_) {
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      protect_tensor(iter->second.lock());
    }
  }
  // Inputs captured from a Python closure are not present in static_args_,
  // but they are just as persistent as explicit capture arguments. Releasing
  // an intermediate view that shares one of these allocations would otherwise
  // clear the user's leaf Tensor and make every later replay consume invalid
  // data. A same-dtype identity op may later publish the same resource id, so
  // a global producer set is insufficient: a resource consumed before its
  // first producer is still an externally owned leaf. Walk the replay queue in
  // execution order and protect every such first-use input.
  std::unordered_set<uint64_t> produced_resource_ids;
  auto protect_external_resource = [this, &produced_resource_ids, &protect_tensor](uint64_t resource_id) {
    if (produced_resource_ids.count(resource_id) != 0) {
      return;
    }
    const auto iter = tensor_refs_.find(resource_id);
    if (iter != tensor_refs_.end()) {
      protect_tensor(iter->second.lock());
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
  // Stub values are the principal ownership chain of Frontend replay. Clear
  // completed intermediate values after collecting their tensors; the stub and
  // its abstract descriptor remain and will be populated by the next replay.
  for (const auto &entry : replay_queue_) {
    for (const auto &stub : entry.output_stubs) {
      if (stub == nullptr || final_output_stubs.count(stub.get()) != 0 ||
          (skip_planned_stubs && planned_release_stubs_.count(stub.get()) != 0)) {
        continue;
      }
      const auto value = stub->WaitValue();
      if (value != nullptr) {
        tensor::FlattenOutputs(value, &intermediate_tensors);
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
          intermediate_tensors.push_back(tensor);
        }
      }
    }
    for (const auto &backend_task : entry.backend_tasks) {
      const auto device_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(backend_task);
      if (device_op_task == nullptr || device_op_task->context() == nullptr ||
          device_op_task->context()->op_run_info() == nullptr) {
        continue;
      }
      const auto &outputs = device_op_task->context()->op_run_info()->base_op_run_info.output_tensors;
      intermediate_tensors.insert(intermediate_tensors.end(), outputs.begin(), outputs.end());
    }
  }
  std::vector<tensor::TensorPtr> protected_tensors;
  for (const auto &tensor : intermediate_tensors) {
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      continue;
    }
    const auto &address = tensor->device_address();
    const auto device_pointer = address->device_pointer() == nullptr ? nullptr : address->device_pointer().get();
    const auto device_ptr = address->GetPtr();
    if (protected_address_objects.count(address.get()) != 0 ||
        (device_pointer != nullptr && protected_device_pointers.count(device_pointer) != 0) ||
        (device_ptr != nullptr && protected_memory.count(device_ptr) != 0)) {
      protected_tensors.push_back(tensor);
    }
  }
  const auto stats = ReleaseTensorStorage(intermediate_tensors, protected_tensors);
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
  return std::all_of(replay_queue_.begin(), replay_queue_.end(), [this](const auto &entry) {
    const bool has_frontend = frontend_replay_available_ && IsFrontendReplayTask(entry.frontend_task);
    const bool has_backend =
      backend_replay_available_ &&
      (entry.device_identity_bridge || std::any_of(entry.backend_tasks.begin(), entry.backend_tasks.end(),
                                                   [](const auto &task) { return IsBackendReplayTask(task); }));
    return has_frontend || has_backend;
  });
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
