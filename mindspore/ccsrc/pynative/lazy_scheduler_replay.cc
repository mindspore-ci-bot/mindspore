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

bool IsReplayCapturable(const PyboostOpRunInfoPtr &op_run_info) {
  if (op_run_info == nullptr || op_run_info->op_prim == nullptr || op_run_info->requires_grad) {
    return false;
  }
  return op_run_info->lazy_output_stub_count != 0;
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

bool HasCompatibleTensorMetadata(const tensor::TensorPtr &lhs, const tensor::TensorPtr &rhs) {
  if (lhs == nullptr || rhs == nullptr || lhs->shape() != rhs->shape() ||
      NormalizeReplayInputDtype(lhs->Dtype()) != NormalizeReplayInputDtype(rhs->Dtype())) {
    return false;
  }
  const auto &lhs_address = lhs->device_address();
  const auto &rhs_address = rhs->device_address();
  return lhs_address == nullptr || rhs_address == nullptr ||
         lhs_address->GetDeviceType() == rhs_address->GetDeviceType();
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
                                std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> *tensor_refs) {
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
    (*tensor_refs)[resource_id] = tensor;
    return;
  }
  if (materialized->isa<ValueSequence>()) {
    const auto &sequence = materialized->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(sequence);
    for (const auto &item : sequence->value()) {
      AppendReplayTensorMetadata(item, metadata, tensor_refs);
    }
    return;
  }
  if (materialized->isa<ValueDictionary>()) {
    const auto &dictionary = materialized->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dictionary);
    for (const auto &item : dictionary->value()) {
      AppendReplayTensorMetadata(item.second, metadata, tensor_refs);
    }
  }
}

std::vector<ReplayTensorMetadata> ConvertReplayTensorMetadata(
  const std::vector<runtime::PyBoostDeviceTask::TensorMetadata> &metadata,
  std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> *tensor_refs) {
  MS_EXCEPTION_IF_NULL(tensor_refs);
  std::vector<ReplayTensorMetadata> result;
  result.reserve(metadata.size());
  for (const auto &item : metadata) {
    result.push_back(ReplayTensorMetadata{item.resource_id, item.shape, item.dtype});
    (*tensor_refs)[item.resource_id] = item.tensor;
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
  backend_op_task->PrepareForReplay();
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

void ClearDeviceOpRunTaskEdges(const std::shared_ptr<runtime::AsyncTask> &replay_task) {
  const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(replay_task);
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
    return;
  }
  capture_open_.store(true, std::memory_order_release);
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] begin capture"
                 << ", args=" << static_args_.size() << ", kwargs=" << static_kwargs_.size()
                 << ", input_tensor_count=" << static_input_shapes_.size();
  }
  PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(shared_from_this());
}

void LazySchedulerReplayHandle::CancelCapture() {
  PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
  capture_open_.store(false, std::memory_order_release);
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  ClearCaptureData();
  state_ = State::kInvalid;
  last_invalid_reason_ = "capture cancelled";
}

void LazySchedulerReplayHandle::FinishCapture(const py::object &output) {
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] finish capture start";
  }
  std::vector<stub::StubNodePtr> captured_output_stubs;
  try {
    FlattenOutputStubNodes(output, &captured_output_stubs);
  } catch (const std::exception &e) {
    PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
    capture_open_.store(false, std::memory_order_release);
    std::lock_guard<std::recursive_mutex> lock(mutex_);
    state_ = State::kInvalid;
    last_invalid_reason_ = e.what();
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] finish capture failed during output flatten"
                   << ", reason=" << last_invalid_reason_;
    }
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
  if (!ResolveReplayLevels()) {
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
    ReleaseIntermediateResources();
  }
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] finish capture done"
                 << ", state=" << static_cast<int>(state_) << ", replay_queue_entries=" << replay_queue_.size()
                 << ", frontend_entries=" << HasFrontendReplayEntries()
                 << ", backend_entries=" << HasBackendReplayEntries()
                 << ", output_stubs=" << captured_output_stubs_.size()
                 << ", frontend_replay_available=" << frontend_replay_available_
                 << ", backend_replay_available=" << backend_replay_available_
                 << ", requires_backend_replay=" << requires_backend_replay_ << ", reason=" << last_invalid_reason_;
  }
}

bool LazySchedulerReplayHandle::Replay() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!EnsureOwnerThread()) {
    return false;
  }
  if (state_ != State::kCaptured) {
    return false;
  }
  if (!ValidateReplayInputs()) {
    state_ = State::kInvalid;
    return false;
  }
  if (ReplayCapturedQueue()) {
    return true;
  }
  if (!AnyReplayTierAvailable()) {
    state_ = State::kInvalid;
  }
  RefreshLastInvalidReason();
  return false;
}

bool LazySchedulerReplayHandle::UpdateFallbackOutput(const py::object &output) {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (!EnsureOwnerThread() || captured_output_stubs_.empty()) {
    return false;
  }
  return SetFallbackOutput(output) && PublishCapturedOutputs();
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

std::string LazySchedulerReplayHandle::LastInvalidReason() const {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  return last_invalid_reason_;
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
  op_run_info->lazy_replay_supported = false;
  op_run_info->lazy_replay_capture_id = SIZE_MAX;
  op_run_info->lazy_replay_handle.reset();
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
                   << ", output_stub_count=" << op_run_info->lazy_output_stub_count;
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
  entry.frontend_task = std::make_shared<CapturedPyboostReplayTask>(run_func, set_exception_func, op_run_info);
  entry.frontend_task->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
  if (op_run_info->stub_output != nullptr) {
    stub::FlattenStubNode(op_run_info->stub_output, &entry.output_stubs);
  } else {
    for (const auto &output_stub : op_run_info->lazy_output_stubs) {
      if (output_stub != nullptr) {
        stub::FlattenStubNode(output_stub, &entry.output_stubs);
      }
    }
  }
  for (const auto &input_ref : op_run_info->lazy_direct_input_tensors) {
    const auto input = input_ref.lock();
    if (input == nullptr) {
      continue;
    }
    const auto resource_id = static_cast<uint64_t>(input->id());
    entry.frontend_input_bindings.push_back(FrontendTensorBinding{resource_id, input});
    tensor_refs_[resource_id] = input;
  }
  replay_queue_.push_back(entry);
  op_run_info->lazy_replay_supported = true;
  op_run_info->lazy_replay_capture_id = entry.capture_id;
  op_run_info->lazy_replay_handle = shared_from_this();
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] capture node"
                 << ", op=" << entry.debug_name
                 << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kPyBoostTask)
                 << ", capture_id=" << entry.capture_id << ", output_stub_count=" << op_run_info->lazy_output_stub_count
                 << ", generated_output_stubs=" << op_run_info->lazy_output_stubs.size()
                 << ", captured_output_stubs=" << entry.output_stubs.size()
                 << ", mandatory_backend=" << requires_backend_replay_;
  }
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
  const size_t capture_id = op_run_info == nullptr ? SIZE_MAX : op_run_info->lazy_replay_capture_id;
  const bool can_upgrade_frontend =
    op_run_info != nullptr && op_run_info->lazy_replay_supported && capture_id < replay_queue_.size();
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
    if (can_upgrade_frontend) {
      return false;
    }
  }
  if (op_run_info != nullptr) {
    if (captured_device_target_ == device::DeviceType::kUnknown) {
      captured_device_target_ = op_run_info->device_target;
    } else if (captured_device_target_ != op_run_info->device_target) {
      if (can_upgrade_frontend) {
        return false;
      }
      DisableBackendReplay("captured backend replay queue spans multiple device targets");
      return false;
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
  const auto persistent_task = task->ClonePersistent();
  if (persistent_task == nullptr) {
    if (can_upgrade_frontend) {
      return false;
    }
    DisableBackendReplay("captured backend device task is not reusable");
    return false;
  }
  if (can_upgrade_frontend) {
    auto &entry = replay_queue_[capture_id];
    const bool first_backend_task = entry.backend_tasks.empty();
    persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
    entry.backend_tasks.push_back(persistent_task);
    if (entry.input_metadata.empty()) {
      entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_);
    }
    if (!dispatch_meta.output_tensors.empty()) {
      entry.output_metadata = ConvertReplayTensorMetadata(dispatch_meta.output_tensors, &tensor_refs_);
    }
    if (dispatch_meta.is_view) {
      for (const auto &output : dispatch_meta.output_tensors) {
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
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  entry.input_metadata = ConvertReplayTensorMetadata(dispatch_meta.input_tensors, &tensor_refs_);
  entry.output_metadata = ConvertReplayTensorMetadata(dispatch_meta.output_tensors, &tensor_refs_);
  if (dispatch_meta.is_view) {
    for (const auto &output : dispatch_meta.output_tensors) {
      const auto tensor = output.tensor.lock();
      if (tensor != nullptr) {
        entry.retained_view_outputs.push_back(tensor);
      }
    }
  }
  entry.backend_shape_specializable = !dispatch_meta.shape_value_dependent;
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
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.debug_name = GetReplayOpName(op_run_info);
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.backend_tasks.push_back(persistent_task);
  for (const auto &input : op_run_info->base_op_run_info.expanded_input_values) {
    AppendReplayTensorMetadata(input, &entry.input_metadata, &tensor_refs_);
  }
  for (const auto &output : op_run_info->base_op_run_info.output_tensors) {
    AppendReplayTensorMetadata(output, &entry.output_metadata, &tensor_refs_);
  }
  entry.backend_shape_specializable =
    !op_run_info->base_op_run_info.has_dynamic_output && !op_run_info->base_op_run_info.use_dynamic_shape_process;
  replay_queue_.push_back(entry);
  requires_backend_replay_ = true;
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] captured backend op task"
                 << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                 << ", replay_queue_size=" << replay_queue_.size() << ", is_infer=" << op_run_info->is_infer;
  }
  return true;
}

void LazySchedulerReplayHandle::RecordDispatch(const std::shared_ptr<runtime::AsyncTask> &task) {
  if (!LazySchedulerReplayVerboseEnabled() || task == nullptr) {
    return;
  }
  auto pyboost_task = std::dynamic_pointer_cast<PyboostTask>(task);
  if (pyboost_task == nullptr || pyboost_task->op_run_info() == nullptr) {
    return;
  }
  MS_LOG(INFO) << "[LazySchedulerReplay] observe frontend dispatch"
               << ", op=" << GetReplayOpName(pyboost_task->op_run_info())
               << ", capture_id=" << pyboost_task->op_run_info()->lazy_replay_capture_id;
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

void LazySchedulerReplayHandle::ClearCaptureData() {
  frontend_replay_available_ = false;
  backend_replay_available_ = false;
  replay_queue_.clear();
  captured_output_stubs_.clear();
  captured_output_tensor_objects_.clear();
  captured_output_resource_order_.clear();
  static_args_ = py::tuple();
  static_kwargs_ = py::dict();
  static_input_shapes_.clear();
  static_input_dtypes_.clear();
  tensor_refs_.clear();
  storage_aliases_.clear();
  static_input_resource_ids_.clear();
  captured_output_resource_ids_.clear();
  captured_device_target_ = device::DeviceType::kUnknown;
  requires_backend_replay_ = false;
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
  FlattenTensorObjectsFromPyObject(output, &captured_output_tensor_objects_, &captured_output_resource_order_);
  const auto output_value = parse::data_converter::PyObjToValue(output, true);
  std::vector<ReplayTensorMetadata> output_metadata;
  AppendReplayTensorMetadata(output_value, &output_metadata, &tensor_refs_);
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
    // Some eager frontends materialize a fresh Tensor wrapper for the result,
    // so neither the resource id nor the device address survives. The producer
    // list is in reverse topological order; the most recent metadata-compatible
    // value is the only sound fallback for such a freshly materialized result.
    if (producer_iter == producer_values.end()) {
      producer_iter = std::find_if(
        producer_values.begin(), producer_values.end(),
        [&captured_tensor](const auto &item) { return HasCompatibleTensorMetadata(captured_tensor, item.first); });
    }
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

bool LazySchedulerReplayHandle::SetFallbackOutput(const py::object &output) {
  auto output_value = parse::data_converter::PyObjToValue(output, true);
  output_value = PyNativeAlgo::Common::StubNodeToValue(output_value);
  std::vector<tensor::TensorPtr> outputs;
  tensor::FlattenOutputs(output_value, &outputs);
  if (outputs.size() != captured_output_stubs_.size()) {
    state_ = State::kInvalid;
    last_invalid_reason_ = "fallback output does not match captured output structure";
    return false;
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (captured_output_stubs_[i] != nullptr) {
      captured_output_stubs_[i]->SetValue(outputs[i]);
    } else {
      tensor::SetTensorValue(captured_output_tensor_objects_[i], outputs[i]);
    }
  }
  return true;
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
    const bool device_legal = backend_replay_available_ && !entry.backend_tasks.empty() &&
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
  std::unordered_map<uint64_t, std::unordered_set<uint64_t>> alias_edges;
  auto link_aliases = [&alias_edges](uint64_t lhs, uint64_t rhs) {
    if (lhs == rhs) {
      return;
    }
    alias_edges[lhs].insert(rhs);
    alias_edges[rhs].insert(lhs);
  };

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
    alias_address->set_device_pointer(source_address->device_pointer());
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
                                                            ReplayTensorBindings *runtime_tensors) const {
  MS_EXCEPTION_IF_NULL(runtime_tensors);
  for (const auto &backend_task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
    if (pyboost_task == nullptr) {
      continue;
    }
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    for (const auto &input : dispatch_meta.input_tensors) {
      const auto binding_iter = runtime_tensors->find(input.resource_id);
      const auto captured_tensor = input.tensor.lock();
      if (binding_iter == runtime_tensors->end() || binding_iter->second == nullptr) {
        return false;
      }
      // View dispatch can observe a temporary materialized input wrapper that
      // is not retained by its reusable closure. The view address is rebound
      // from the logical runtime input below, so the expired wrapper itself is
      // not required.
      if (captured_tensor == nullptr && dispatch_meta.is_view) {
        continue;
      }
      if (captured_tensor == nullptr) {
        return false;
      }
      if (captured_tensor != binding_iter->second) {
        captured_tensor->shallow_copy_from(*binding_iter->second);
      }
    }

    // Inplace closures must write into the current logical target rather than
    // the Tensor wrapper that happened to exist during capture.
    if (dispatch_meta.is_inplace) {
      for (const auto &output : dispatch_meta.output_tensors) {
        const auto binding_iter = runtime_tensors->find(output.resource_id);
        const auto captured_tensor = output.tensor.lock();
        if (binding_iter != runtime_tensors->end() && binding_iter->second != nullptr && captured_tensor != nullptr &&
            captured_tensor != binding_iter->second) {
          captured_tensor->shallow_copy_from(*binding_iter->second);
        }
      }
    }

    // A view task creates its output wrapper synchronously and its queued
    // Device closure only prepares the input allocation. Reconnect the saved
    // view address to the rebound input address before that closure runs.
    if (dispatch_meta.is_view && !dispatch_meta.input_tensors.empty()) {
      const auto input_iter = runtime_tensors->find(dispatch_meta.input_tensors.front().resource_id);
      const auto input_tensor = input_iter == runtime_tensors->end() ? nullptr : input_iter->second;
      if (input_tensor == nullptr || input_tensor->device_address() == nullptr) {
        return false;
      }
      const auto &input_address = input_tensor->device_address();
      for (const auto &output : dispatch_meta.output_tensors) {
        const auto output_tensor = output.tensor.lock();
        if (output_tensor == nullptr || output_tensor->device_address() == nullptr ||
            output_tensor->shape() != output.shape) {
          return false;
        }
        auto output_address = output_tensor->device_address();
        output_address->SetSize(input_address->GetSize());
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
  for (const auto &backend_task : entry.backend_tasks) {
    const auto pyboost_task = std::dynamic_pointer_cast<runtime::PyBoostDeviceTask>(backend_task);
    if (pyboost_task == nullptr) {
      continue;
    }
    for (const auto &output : pyboost_task->dispatch_meta().output_tensors) {
      const auto tensor = output.tensor.lock();
      if (tensor != nullptr) {
        if (!RefreshStorageAliases(output.resource_id, tensor, runtime_tensors, runtime_shapes)) {
          return false;
        }
      }
    }
  }
  for (const auto &output : entry.output_metadata) {
    if (runtime_tensors->count(output.resource_id) != 0) {
      continue;
    }
    const auto iter = tensor_refs_.find(output.resource_id);
    const auto tensor = iter == tensor_refs_.end() ? nullptr : iter->second.lock();
    if (tensor != nullptr) {
      if (!RefreshStorageAliases(output.resource_id, tensor, runtime_tensors, runtime_shapes)) {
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
  if (entry.output_stubs.size() != entry.output_metadata.size()) {
    return false;
  }
  for (size_t i = 0; i < entry.output_stubs.size(); ++i) {
    const auto iter = tensor_refs_.find(entry.output_metadata[i].resource_id);
    if (entry.output_stubs[i] == nullptr || iter == tensor_refs_.end() || iter->second.expired()) {
      return false;
    }
  }
  return true;
}

bool LazySchedulerReplayHandle::RebindDeviceOutputs(const ReplayQueueEntry &entry) const {
  if (!DeviceOutputsAvailable(entry)) {
    return false;
  }
  for (size_t i = 0; i < entry.output_stubs.size(); ++i) {
    const auto iter = tensor_refs_.find(entry.output_metadata[i].resource_id);
    if (iter == tensor_refs_.end()) {
      return false;
    }
    const auto tensor = iter->second.lock();
    if (tensor == nullptr) {
      return false;
    }
    entry.output_stubs[i]->SetValue(tensor);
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
  if (backend_replay_available_ && !entry.backend_tasks.empty() && InputDtypesMatch(entry, runtime_tensors) &&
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

bool LazySchedulerReplayHandle::ReplayCapturedQueue() {
  if (replay_queue_.empty()) {
    last_invalid_reason_ = "captured replay queue is empty";
    return false;
  }
  auto runtime_shapes = BuildRuntimeShapes();
  auto runtime_tensors = BuildRuntimeTensorBindings();

  // Frontend replay re-enters DispatchOp, while Device replay pushes directly
  // into the backend executor. Release the GIL so either path can make normal
  // pipeline progress.
  GilReleaseWithCheck no_gil;
  runtime::Pipeline::Get().WaitAll();
  for (const auto &entry : replay_queue_) {
    for (const auto &backend_task : entry.backend_tasks) {
      ClearDeviceOpRunTaskEdges(backend_task);
    }
  }
  static const bool need_sync = runtime::OpExecutor::NeedSync();
  auto &executor = runtime::OpExecutor::GetInstance();
  bool has_pending_backend_tasks = false;
  // Track which OpCompilerInfo instances have pending (not-yet-executed) tasks.
  // PrepareForReplay mutates shared edge data in OpCompilerInfo, so we must
  // flush all pending tasks before preparing a new task that uses the same
  // OpCompilerInfo, otherwise the earlier task reads corrupted edge pointers.
  std::unordered_set<void *> pending_op_compiler_infos;
  // Analyzer nodes are immutable and all Symbol leaves describe replay inputs
  // or closure-owned tensors. Cache each node once for this replay invocation;
  // a new cache is built on the next replay so changed input shapes are always
  // validated again.
  SymbolicEvaluationCache evaluation_cache;
  for (size_t entry_index = 0; entry_index < replay_queue_.size(); ++entry_index) {
    const auto &entry = replay_queue_[entry_index];
    // Frontend execution may publish a new Tensor wrapper or a new shape. Make
    // the boundary decision only when the preceding runtime state is known.
    const auto selected_stage = SelectReplayStage(entry, runtime_shapes, runtime_tensors, &evaluation_cache);
    if (selected_stage == runtime::ReplayTaskStage::kNone) {
      last_invalid_reason_ = "no replay boundary validates for operator '" + entry.debug_name + "'";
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
        pending_op_compiler_infos.clear();
      }
      if (!PrepareFrontendTensorBindings(entry, runtime_tensors)) {
        DisableFrontendReplay("captured Frontend tensor bindings are no longer available");
        return false;
      }
      entry.frontend_task->set_task_id(runtime::AsyncTask::MakeId());
      DispatchOp(entry.frontend_task);
      runtime::Pipeline::Get().WaitAll();
      if (!RefreshFrontendOutputs(entry, &runtime_tensors, &runtime_shapes)) {
        DisableFrontendReplay("Frontend replay outputs cannot be rebound to captured resources");
        return false;
      }
      continue;
    }
    if (selected_stage != runtime::ReplayTaskStage::kDeviceTask || entry.backend_tasks.empty()) {
      last_invalid_reason_ = "runtime replay-level table is inconsistent";
      return false;
    }
    if (!RebindDeviceOutputs(entry)) {
      DisableBackendReplay("captured Device output tensors are no longer available");
      return false;
    }
    if (!PrepareDeviceTensorBindings(entry, &runtime_tensors)) {
      DisableBackendReplay("captured Device tensor bindings are no longer available");
      return false;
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
      } else {
        // Check if this task's OpCompilerInfo has a pending async task.
        // If so, flush before PrepareForReplay to avoid edge data corruption.
        const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(runnable_task);
        void *oci_ptr = nullptr;
        if (backend_op_task != nullptr && backend_op_task->context() != nullptr &&
            backend_op_task->context()->op_compiler_info() != nullptr) {
          oci_ptr = backend_op_task->context()->op_compiler_info().get();
        }
        if (oci_ptr != nullptr && pending_op_compiler_infos.count(oci_ptr) > 0) {
          runtime::Pipeline::Get().WaitAll();
          has_pending_backend_tasks = false;
          pending_op_compiler_infos.clear();
        }
        if (!PrepareBackendReplayTask(runnable_task)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(runnable_task->task_id());
        if (!PushBackendReplayTask(runnable_task, &executor)) {
          DisableBackendReplay("backend replay task table is inconsistent");
          return false;
        }
        has_pending_backend_tasks = true;
        if (oci_ptr != nullptr) {
          pending_op_compiler_infos.insert(oci_ptr);
        }
      }
    }
    if (!RefreshDeviceOutputs(entry, &runtime_tensors, &runtime_shapes)) {
      DisableBackendReplay("captured Device output aliases cannot be rebound");
      return false;
    }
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
  for (const auto &entry : replay_queue_) {
    for (const auto &backend_task : entry.backend_tasks) {
      ClearDeviceOpRunTaskEdges(backend_task);
    }
  }
  ReleaseIntermediateResources();
  last_invalid_reason_.clear();
  return true;
}

void LazySchedulerReplayHandle::ReleaseIntermediateResources() {
  std::unordered_set<const stub::StubNode *> final_output_stubs;
  std::unordered_set<const void *> protected_address_objects;
  std::unordered_set<const void *> protected_device_pointers;
  std::unordered_set<const void *> protected_memory;
  std::vector<tensor::TensorPtr> intermediate_tensors;

  auto protect_tensor = [&protected_address_objects, &protected_device_pointers,
                         &protected_memory](const tensor::TensorPtr &tensor) {
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      return;
    }
    const auto &address = tensor->device_address();
    protected_address_objects.insert(address.get());
    if (address->device_pointer() != nullptr) {
      protected_device_pointers.insert(address->device_pointer().get());
    }
    if (address->GetPtr() != nullptr) {
      protected_memory.insert(address->GetPtr());
    }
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
      if (stub == nullptr || final_output_stubs.count(stub.get()) != 0) {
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
  std::unordered_set<const void *> released_addresses;
  std::unordered_set<const void *> released_device_pointers;
  std::unordered_set<const void *> released_memory;
  size_t released_count = 0;
  size_t detached_alias_count = 0;
  for (const auto &tensor : intermediate_tensors) {
    if (tensor == nullptr || tensor->device_address() == nullptr) {
      continue;
    }
    const auto &address = tensor->device_address();
    const auto device_pointer = address->device_pointer() == nullptr ? nullptr : address->device_pointer().get();
    const auto device_ptr = address->GetPtr();
    if (device_ptr == nullptr || protected_address_objects.count(address.get()) != 0 ||
        (device_pointer != nullptr && protected_device_pointers.count(device_pointer) != 0) ||
        protected_memory.count(device_ptr) != 0) {
      continue;
    }
    // Distinct DevicePointer objects can alias the same allocation (for
    // example a full slice used by Tensor.__setitem__). Free the allocation
    // once, but invalidate every alias. Leaving a later alias with the old
    // non-null pointer makes the next replay skip allocation and use freed
    // memory.
    if (released_memory.count(device_ptr) != 0) {
      address->SetDevicePtr(nullptr);
      ++detached_alias_count;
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
    ++released_count;
  }
  if (LazySchedulerReplayVerboseEnabled() && (released_count > 0 || detached_alias_count > 0)) {
    MS_LOG(INFO) << "[LazySchedulerReplay] released " << released_count << " intermediate device allocations, detached "
                 << detached_alias_count << " storage aliases, and cleared completed stub values";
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
    return std::any_of(entry.backend_tasks.begin(), entry.backend_tasks.end(),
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
      backend_replay_available_ && std::any_of(entry.backend_tasks.begin(), entry.backend_tasks.end(),
                                               [](const auto &task) { return IsBackendReplayTask(task); });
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
