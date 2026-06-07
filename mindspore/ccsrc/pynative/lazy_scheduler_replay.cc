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
#include <set>
#include <utility>
#include "frontend/jit/ps/parse/data_converter.h"
#include "include/utils/tensor_utils.h"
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
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] begin capture"
                 << ", args=" << static_args_.size() << ", kwargs=" << static_kwargs_.size()
                 << ", input_tensor_count=" << static_input_shapes_.size();
  }
  PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(shared_from_this());
}

void LazySchedulerReplayHandle::CancelCapture() {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  PyNativeExecutor::GetInstance()->SetLazySchedulerReplayHandle(nullptr);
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
  RefreshLastInvalidReason();
  // Flush the async pipeline and release device memory held by intermediate
  // output tensors. This ensures memory usage stays close to eager mode
  // between capture() and the first replay().
  {
    GilReleaseWithCheck no_gil;
    runtime::Pipeline::Get().WaitAll();
    ReleaseIntermediateDeviceMemory();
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
  return SetFallbackOutput(output);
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
                   << ", op=" << GetReplayOpName(op_run_info)
                   << ", requires_grad=" << op_run_info->requires_grad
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
  entry.replay_task = std::make_shared<CapturedPyboostReplayTask>(run_func, set_exception_func, op_run_info);
  entry.replay_task->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
  replay_queue_.push_back(entry);
  op_run_info->lazy_replay_supported = true;
  op_run_info->lazy_replay_capture_id = entry.capture_id;
  op_run_info->lazy_replay_handle = shared_from_this();
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] capture node"
                 << ", op=" << entry.debug_name
                 << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kPyBoostTask)
                 << ", capture_id=" << entry.capture_id
                 << ", output_stub_count=" << op_run_info->lazy_output_stub_count
                 << ", mandatory_backend=" << requires_backend_replay_;
  }
  return true;
}

bool LazySchedulerReplayHandle::CaptureBackendTask(const PyboostOpRunInfoPtr &op_run_info,
                                                   const std::shared_ptr<runtime::PyBoostDeviceTask> &task) {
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
        captured_device_target_ =
          device::GetDeviceTypeByName(ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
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
    persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
    if (entry.replay_task != nullptr &&
        entry.replay_task->replay_stage() == runtime::ReplayTaskStage::kDeviceTask) {
      ReplayQueueEntry new_entry;
      new_entry.capture_id = replay_queue_.size();
      new_entry.debug_name = entry.debug_name;
      new_entry.replay_task = persistent_task;
      replay_queue_.push_back(new_entry);
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] append additional backend task for op"
                     << ", op=" << new_entry.debug_name << ", original_capture_id=" << capture_id
                     << ", new_capture_id=" << new_entry.capture_id
                     << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kDeviceTask)
                     << ", read_resources=" << dispatch_meta.read_resources.size()
                     << ", write_resources=" << dispatch_meta.write_resources.size();
      }
    } else {
      entry.replay_task = persistent_task;
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] upgrade replay entry to backend task"
                     << ", op=" << entry.debug_name << ", capture_id=" << capture_id
                     << ", replay_stage=" << static_cast<int>(runtime::ReplayTaskStage::kDeviceTask)
                     << ", read_resources=" << dispatch_meta.read_resources.size()
                     << ", write_resources=" << dispatch_meta.write_resources.size();
      }
    }
    return true;
  }
  ReplayQueueEntry entry;
  entry.capture_id = replay_queue_.size();
  entry.debug_name = GetReplayOpName(op_run_info);
  persistent_task->set_replay_stage(runtime::ReplayTaskStage::kDeviceTask);
  entry.replay_task = persistent_task;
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
  entry.replay_task = persistent_task;
  replay_queue_.push_back(entry);
  requires_backend_replay_ = true;
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] captured backend op task"
                 << ", op=" << entry.debug_name << ", capture_id=" << entry.capture_id
                 << ", replay_queue_size=" << replay_queue_.size()
                 << ", is_infer=" << op_run_info->is_infer;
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
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (state_ != State::kCapturing) {
    return;
  }
  DisableBackendReplay(reason);
}

void LazySchedulerReplayHandle::MarkUnsupported(const std::string &reason) {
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
  static_args_ = py::tuple();
  static_kwargs_ = py::dict();
  static_input_shapes_.clear();
  static_input_dtypes_.clear();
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
    AppendTensorSignatures(parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(arg), false),
                           &static_input_shapes_, &static_input_dtypes_);
  }
  for (const auto &item : static_kwargs_) {
    AppendTensorSignatures(parse::data_converter::PyObjToValue(py::reinterpret_borrow<py::object>(item.second), false),
                           &static_input_shapes_, &static_input_dtypes_);
  }
}

void LazySchedulerReplayHandle::FlattenOutputStubNodes(const py::object &output,
                                                       std::vector<stub::StubNodePtr> *captured_output_stubs) {
  MS_EXCEPTION_IF_NULL(captured_output_stubs);
  const auto output_value = parse::data_converter::PyObjToValue(output, true);
  FlattenStubNodesFromValue(output_value, captured_output_stubs);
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
  if (current_shapes != static_input_shapes_ || current_dtypes != static_input_dtypes_) {
    last_invalid_reason_ = "static input shape or dtype changed since capture";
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
    captured_output_stubs_[i]->SetValue(outputs[i]);
  }
  return true;
}

bool LazySchedulerReplayHandle::ReplayCapturedQueue() {
  if (replay_queue_.empty()) {
    last_invalid_reason_ = "captured replay queue is empty";
    return false;
  }
  // Frontend replay re-enters DispatchOp, while backend replay pushes directly
  // into the backend executor. Release the GIL across the replay loop so the
  // replayed tasks can reacquire it if needed.
  GilReleaseWithCheck no_gil;
  runtime::Pipeline::Get().WaitAll();
  for (const auto &entry : replay_queue_) {
    ClearDeviceOpRunTaskEdges(entry.replay_task);
  }
  // Release device memory of intermediate tensors from the previous execution
  // (capture or prior replay). This ensures replay does not hold onto memory
  // that eager mode would have freed, keeping peak usage close to eager.
  ReleaseIntermediateDeviceMemory();
  // Trace: count unique OpCompilerInfo pointers vs total DeviceOpRunTask count
  if (LazySchedulerReplayVerboseEnabled()) {
    std::set<void *> unique_oci;
    size_t device_op_count = 0;
    for (const auto &entry : replay_queue_) {
      const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(entry.replay_task);
      if (backend_op_task != nullptr && backend_op_task->context() != nullptr) {
        device_op_count++;
        unique_oci.insert(backend_op_task->context()->op_compiler_info().get());
      }
    }
    MS_LOG(INFO) << "[LazySchedulerReplay] ReplayCapturedQueue: device_op_tasks=" << device_op_count
                 << " unique_op_compiler_infos=" << unique_oci.size()
                 << " sharing_ratio=" << (unique_oci.empty() ? 0.0 : (double)device_op_count / unique_oci.size());
  }
  static const bool need_sync = runtime::OpExecutor::NeedSync();
  auto &executor = runtime::OpExecutor::GetInstance();
  bool has_pending_backend_tasks = false;
  // Track which OpCompilerInfo instances have pending (not-yet-executed) tasks.
  // PrepareForReplay mutates shared edge data in OpCompilerInfo, so we must
  // flush all pending tasks before preparing a new task that uses the same
  // OpCompilerInfo, otherwise the earlier task reads corrupted edge pointers.
  std::unordered_set<void *> pending_op_compiler_infos;
  for (const auto &entry : replay_queue_) {
    const auto &replay_task = entry.replay_task;
    if (replay_task == nullptr) {
      DisableBackendReplay("backend replay task table is inconsistent");
      return false;
    }
    switch (replay_task->replay_stage()) {
      case runtime::ReplayTaskStage::kPyBoostTask: {
        if (requires_backend_replay_) {
          break;
        }
        if (!frontend_replay_available_ || !IsFrontendReplayTask(replay_task)) {
          DisableFrontendReplay("frontend replay task table is inconsistent");
          return false;
        }
        replay_task->set_task_id(runtime::AsyncTask::MakeId());
        DispatchOp(replay_task);
        runtime::Pipeline::Get().WaitAll();
        break;
      }
      case runtime::ReplayTaskStage::kDeviceTask: {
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
        break;
      }
      default:
        DisableBackendReplay("backend replay task table is inconsistent");
        return false;
    }
  }
  if (has_pending_backend_tasks) {
    runtime::Pipeline::Get().WaitAll();
  }
  for (const auto &entry : replay_queue_) {
    ClearDeviceOpRunTaskEdges(entry.replay_task);
  }
  // Release device memory of intermediate tensors allocated during this replay.
  // This keeps memory usage close to eager mode between replays.
  ReleaseIntermediateDeviceMemory();
  last_invalid_reason_.clear();
  return true;
}

void LazySchedulerReplayHandle::ReleaseIntermediateDeviceMemory() {
  // Collect device addresses that belong to the final user-visible output.
  // These must NOT be freed because the user may read them directly.
  std::unordered_set<const void *> final_output_addresses;
  for (const auto &stub : captured_output_stubs_) {
    if (stub == nullptr) {
      continue;
    }
    auto value = stub->WaitValue();
    if (value == nullptr) {
      continue;
    }
    std::vector<tensor::TensorPtr> output_tensors;
    tensor::FlattenOutputs(value, &output_tensors);
    for (const auto &t : output_tensors) {
      if (t == nullptr) {
        continue;
      }
      auto addr = t->device_address();
      if (addr != nullptr) {
        final_output_addresses.insert(addr.get());
      }
    }
  }

  // Also protect user-provided static input tensors from being freed.
  // These are referenced via expanded_input_values in the first tasks,
  // but since we only clear output_tensors, inputs are safe by default.

  // Release device memory of intermediate output tensors in DeviceOpRunTasks.
  size_t released_count = 0;
  for (const auto &entry : replay_queue_) {
    if (entry.replay_task == nullptr) {
      continue;
    }
    const auto backend_op_task = std::dynamic_pointer_cast<runtime::DeviceOpRunTask>(entry.replay_task);
    if (backend_op_task == nullptr || backend_op_task->context() == nullptr) {
      continue;
    }
    const auto &op_run_info = backend_op_task->context()->op_run_info();
    if (op_run_info == nullptr) {
      continue;
    }
    auto &output_tensors = op_run_info->base_op_run_info.output_tensors;
    for (const auto &tensor : output_tensors) {
      if (tensor == nullptr) {
        continue;
      }
      auto device_address = tensor->device_address();
      if (device_address == nullptr || device_address->GetPtr() == nullptr) {
        continue;
      }
      // Skip final output tensors that the user holds references to.
      if (final_output_addresses.count(device_address.get()) > 0) {
        continue;
      }
      device_address->ClearDeviceMemory();
      ++released_count;
    }
  }
  if (LazySchedulerReplayVerboseEnabled() && released_count > 0) {
    MS_LOG(INFO) << "[LazySchedulerReplay] Released device memory for " << released_count
                 << " intermediate output tensors";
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
  return std::any_of(replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) {
    return IsFrontendReplayTask(entry.replay_task);
  });
}

bool LazySchedulerReplayHandle::HasBackendReplayEntries() const {
  if (!backend_replay_available_) {
    return false;
  }
  return std::any_of(replay_queue_.begin(), replay_queue_.end(), [](const auto &entry) {
    return IsBackendReplayTask(entry.replay_task);
  });
}

bool LazySchedulerReplayHandle::AnyReplayTierAvailable() const {
  if (requires_backend_replay_) {
    return HasBackendReplayEntries();
  }
  return HasFrontendReplayEntries() || HasBackendReplayEntries();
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
