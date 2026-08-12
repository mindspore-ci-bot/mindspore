/**
 * Copyright 2019-2025 Huawei Technologies Co., Ltd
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

#include "include/pynative/utils/pynative_execute.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "pynative/lazy_scheduler_replay.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/runtime/pipeline/task/run_graph_task.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#endif
#include "include/pynative/utils/pynative_utils.h"
#include "pynative/backward/hook/function_py.h"
#include "pynative/forward/pyboost/auto_grad_register.h"
#include "include/utils/tensor_py.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "pynative/backward/hook/hook_py.h"
#include "pynative/backward/hook/saved_tensor_hook.h"
#include "utils/config_manager.h"
#include "include/frontend/optimizer/ad/grad_interface.h"
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/pynative/utils/runtime/op_compiler.h"
#include "include/pynative/utils/runtime/op_runner.h"
#include "include/pynative/utils/runtime/lazy_fusion.h"
#include "tools/profiler/profiler.h"
#include "tools/profiler/profiling.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "include/pynative/utils/runtime/lazy_scheduler_cost_registry.h"
#endif
#include "ir/cell.h"
#include "include/utils/python_utils.h"
#include "include/pynative/utils/pyboost/kernel_mod_cache.h"
#include "include/frontend/jit/ps/pass_interface.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/utils/pynative/adapter.h"
#include "include/utils/pynative/variable.h"
#include "include/pynative/forward/pyboost/fallback.h"
#include "pybind_api/pynative/pynative_api.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "pynative/mint_lazy_scheduler.h"
#endif

namespace mindspore::pynative {
std::shared_ptr<PyNativeExecutor> PyNativeExecutor::executor_ = nullptr;
ForwardExecutorPtr PyNativeExecutor::forward_executor_ = nullptr;
GradExecutorPtr PyNativeExecutor::grad_executor_ = nullptr;
#ifdef ENABLE_LAZY_SCHEDULER
std::shared_ptr<MintLazyScheduler> PyNativeExecutor::lazy_scheduler_ = nullptr;
#endif
std::mutex PyNativeExecutor::instance_lock_;
#ifdef ENABLE_LAZY_SCHEDULER
std::recursive_mutex PyNativeExecutor::lazy_scheduler_lock_;
#endif
namespace {
#ifdef ENABLE_LAZY_SCHEDULER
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

void MarkLazySchedulerGraphCaptureUnsupported(void *context) {
  auto *replay_handle = static_cast<LazySchedulerReplayHandle *>(context);
  if (replay_handle != nullptr) {
    replay_handle->MarkUnsupported("compiled graph execution is not represented in LazyScheduler replay");
  }
}

std::pair<runtime::RunGraphTask::LazySchedulerCaptureObserver, void *> MakeLazySchedulerGraphCaptureObserver(
  const std::shared_ptr<LazySchedulerReplayHandle> &handle) {
  if (handle == nullptr) {
    return {nullptr, nullptr};
  }
  return {&MarkLazySchedulerGraphCaptureUnsupported, static_cast<void *>(handle.get())};
}
#endif

template <typename T, typename... Args>
T PyNativeExecutorTry(const std::function<T(const Args &...)> &method, const Args &...args) {
  const auto &inst = PyNativeExecutor::GetInstance();
  MS_EXCEPTION_IF_NULL(inst);
  MS_EXCEPTION_IF_NULL(method);
  auto already_set_error_handler = [&inst]() { inst->ClearRes(); };

  if constexpr (std::is_same_v<T, void>) {
    HandleExceptionRethrow([&method, &args...]() { method(args...); }, already_set_error_handler,
                           [&inst]() { inst->ClearRes(); }, [&inst]() { inst->ClearRes(); });
  } else {
    T res;
    HandleExceptionRethrow([&res, &method, &args...]() { res = method(args...); }, already_set_error_handler,
                           [&inst]() { inst->ClearRes(); }, [&inst]() { inst->ClearRes(); });
    return res;
  }
}

// Tensor may be used before the execution of the asynchronous task.
void SetCallbackForInputTensor(const std::vector<ValuePtr> &input_values) {
  for (auto &input : input_values) {
    MS_EXCEPTION_IF_NULL(input);
    if (input->isa<tensor::Tensor>()) {
      auto tensor = input->cast<tensor::TensorPtr>();
      MS_EXCEPTION_IF_NULL(tensor);
      tensor->set_need_pipeline_sync(true);
    }
  }
}
}  // namespace

void PyNativeExecutor::StoreAsyncStatus(const PyboostOpRunInfoPtr &op_run_info) const {
  // Pure function running or cell not set mix precision
  op_run_info->async_status.disable_mix_precision = forward_executor()->CellNotSetMixedPrecision(op_run_info);
}

void PyNativeExecutor::StoreAsyncStatus(const FrontendOpRunInfoPtr &op_run_info) const {
  // Pure function running or cell not set mix precision
  op_run_info->async_status.disable_mix_precision = forward_executor()->CellNotSetMixedPrecision(op_run_info);
}

bool CheckHasFallback(const FrontendOpRunInfoPtr &op_run_info) {
  if (!fallback_enabled()) {
    return false;
  }
  const auto &values = op_run_info->op_grad_info->input_value;
  return std::any_of(values.begin(), values.end(), [](const ValuePtr &value) {
    MS_EXCEPTION_IF_NULL(value);
    return value->isa<Tensor>() && value->cast<TensorPtr>()->has_fallback();
  });
}

py::object PyNativeExecutor::RunOpStub(const py::args &args) const {
  FrontendOpRunInfoPtr op_run_info = forward_executor()->GenerateOpRunInfo(args, true);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kRunOp,
                                     op_run_info->base_op_run_info.op_name, false, true);

  if (CheckHasFallback(op_run_info)) {
    auto op_call =
      std::make_shared<OpCall>(op_run_info->base_op_run_info.op_name,
                               [this](const py::args &args, const py::kwargs &kwargs) { return RunOpStub(args); });
    return pynative::HandleFallback(args, py::kwargs(), py::cast(op_call));
  }

  SetCallbackForInputTensor(op_run_info->op_grad_info->input_value);

  StoreAsyncStatus(op_run_info);
#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  forward_executor()->WaitForwardTask();
  // RunOp sync
  PyNativeExecutorTry(forward_executor()->RunOpS, op_run_info);
  return py::reinterpret_steal<py::object>(tensor::Wrap(op_run_info->real_out));
}

py::object PyNativeExecutor::RunSliceOpStub(const std::vector<ValuePtr> &input_values,
                                            const std::vector<SliceOpInfoPtr> &slice_op_infos) const {
  runtime::ProfilerStageRecorder recorder(runtime::ProfilerStage::kRunOp);

#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  forward_executor()->Init();
  auto stream_id = CurrentStream::id();
  SetCallbackForInputTensor(input_values);
  auto requires_grad = GradState::Get().RequiresGrad();
  forward_executor()->WaitForwardTask();
  auto ret = forward_executor()->RunSliceOpFrontend(input_values, slice_op_infos, requires_grad, nullptr, stream_id);
  return py::reinterpret_steal<py::object>(tensor::Wrap(ret));
}

void PyNativeExecutor::SetCreationType(const py::object &obj, autograd::CreationType creation_type) {
  forward_executor()->WaitForwardTask();
  if (!tensor::IsTensorPy(obj)) {
    MS_LOG(EXCEPTION) << "Input obj is not a Tensor";
  }
  auto tensor = tensor::ConvertToTensor(obj);
  auto view_autograd_meta_data = autograd::impl::GetViewAutogradMetaImpl(tensor);
  if (!view_autograd_meta_data) {
    MS_LOG(EXCEPTION) << "Tensor has no ViewAutogradMeta";
  }
  view_autograd_meta_data->set_creation_type(creation_type);
}

py::object PyNativeExecutor::RealRunOp(const py::args &args) const {
#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  FrontendOpRunInfoPtr op_run_info = forward_executor()->GenerateOpRunInfo(args);
  StoreAsyncStatus(op_run_info);
  PyNativeExecutorTry(forward_executor()->RunOpS, op_run_info);
  if (PyGILState_Check() == 0) {
    py::gil_scoped_acquire acquire;
    return py::reinterpret_steal<py::object>(tensor::Wrap(op_run_info->real_out));
  }
  return py::reinterpret_steal<py::object>(tensor::Wrap(op_run_info->real_out));
}

#ifdef ENABLE_LAZY_SCHEDULER
bool PyNativeExecutor::RegisterLazySchedulerOpCost(const std::string &op_name,
                                                   const std::vector<ShapeVector> &input_shapes,
                                                   const std::vector<std::string> &input_dtypes, double cpu_us,
                                                   double npu_us) const {
  return runtime::LazySchedulerCostRegistry::GetInstance().Register(op_name, input_shapes, input_dtypes, cpu_us,
                                                                    npu_us);
}

void PyNativeExecutor::ClearLazySchedulerOpCosts() const { runtime::LazySchedulerCostRegistry::GetInstance().Clear(); }

void PyNativeExecutor::MintApiScopeEnter() const { ++mint_api_scope_depth_; }

void PyNativeExecutor::MintApiScopeExit() const {
  if (mint_api_scope_depth_ == 0) {
    return;
  }
  --mint_api_scope_depth_;
}

bool PyNativeExecutor::IsInMintApiScope() { return mint_api_scope_depth_ > 0; }

bool PyNativeExecutor::IsLazySchedulerInScope() const { return lazy_scheduler_scope_depth_ > 0; }

bool PyNativeExecutor::NeedPrepareLazySchedulerNode() const { return IsLazySchedulerInScope(); }

void PyNativeExecutor::PrepareLazySchedulerNode(const PyboostOpRunInfoPtr &op_run_info) const {
  if (!NeedPrepareLazySchedulerNode() || op_run_info == nullptr) {
    return;
  }
  std::shared_ptr<MintLazyScheduler> scheduler;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
    scheduler = lazy_scheduler_;
  }
  if (scheduler != nullptr) {
    scheduler->PrepareNode(op_run_info);
  }
}

std::shared_ptr<LazySchedulerReplayHandle> PyNativeExecutor::CreateLazySchedulerReplayHandle() const {
  return std::make_shared<LazySchedulerReplayHandle>();
}

bool PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing() {
  const bool has_capture_provenance =
    lazy_scheduler_replay_handle_ != nullptr || (!lazy_scheduler_replay_op_scope_stack_.empty() &&
                                                 lazy_scheduler_replay_op_scope_stack_.back().replay_handle != nullptr);
  // Keep the process-global check behind the thread-local provenance gate.
  // Ordinary feature-enabled eager tasks avoid an atomic load, while a
  // ClearRes/fork invalidation still prevents stale thread-local state from
  // being treated as an active capture.
  return has_capture_provenance && IsLazySchedulerReplayCaptureActive();
}

std::shared_ptr<LazySchedulerReplayHandle> PyNativeExecutor::GetCurrentLazySchedulerReplayHandle() {
  if (!IsCurrentThreadLazySchedulerReplayCapturing()) {
    return nullptr;
  }
  if (lazy_scheduler_replay_handle_ != nullptr) {
    return lazy_scheduler_replay_handle_;
  }
  if (!lazy_scheduler_replay_op_scope_stack_.empty()) {
    return lazy_scheduler_replay_op_scope_stack_.back().replay_handle;
  }
  return nullptr;
}

LazySchedulerReplayThreadContextGuard::LazySchedulerReplayThreadContextGuard(
  const std::shared_ptr<LazySchedulerReplayHandle> &handle) {
  if (handle == nullptr || !PyNativeExecutor::IsLazySchedulerReplayCaptureActive()) {
    return;
  }
  previous_handle_ = PyNativeExecutor::lazy_scheduler_replay_handle_;
  PyNativeExecutor::lazy_scheduler_replay_handle_ = handle;
  const auto observer = MakeLazySchedulerGraphCaptureObserver(handle);
  const auto previous_observer =
    runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(observer.first, observer.second);
  previous_graph_capture_observer_ = previous_observer.first;
  previous_graph_capture_context_ = previous_observer.second;
  active_ = true;
}

LazySchedulerReplayThreadContextGuard::~LazySchedulerReplayThreadContextGuard() {
  if (active_) {
    (void)runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(previous_graph_capture_observer_,
                                                                      previous_graph_capture_context_);
    PyNativeExecutor::lazy_scheduler_replay_handle_ = previous_handle_;
  }
}

void PyNativeExecutor::SetLazySchedulerReplayHandle(const std::shared_ptr<LazySchedulerReplayHandle> &handle) const {
  const auto previous_handle = lazy_scheduler_replay_handle_;
  std::exception_ptr wait_exception = nullptr;
  if (handle == nullptr && previous_handle != nullptr) {
    try {
      runtime::Pipeline::Get().WaitAll();
    } catch (...) {
      wait_exception = std::current_exception();
    }
  }
  {
    std::lock_guard<std::mutex> lock(global_capture_handle_mutex_);
    if (handle != nullptr && global_capture_handle_ != nullptr && global_capture_handle_ != handle) {
      MS_LOG(EXCEPTION) << "Concurrent LazyScheduler captures are not supported.";
    }
    // A stale cancellation must not clear a capture installed by another
    // owner. New captures are serialized by the check above.
    if (handle != nullptr || global_capture_handle_ == previous_handle) {
      global_capture_handle_ = handle;
    }
    lazy_scheduler_replay_capture_active_.store(global_capture_handle_ != nullptr, std::memory_order_release);
  }
  lazy_scheduler_replay_handle_ = handle;
  const auto observer = MakeLazySchedulerGraphCaptureObserver(handle);
  (void)runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(observer.first, observer.second);
  if (handle == nullptr) {
    lazy_scheduler_replay_op_scope_stack_.clear();
  }
  if (wait_exception != nullptr) {
    std::rethrow_exception(wait_exception);
  }
}

bool PyNativeExecutor::IsLazySchedulerReplayCapturing() const { return IsCurrentThreadLazySchedulerReplayCapturing(); }

bool PyNativeExecutor::IsLazySchedulerReplayGradientCapture() const {
  const auto capture_handle = GetCurrentLazySchedulerReplayHandle();
  return capture_handle != nullptr && capture_handle->IsGradientCapture();
}

void PyNativeExecutor::RecordLazySchedulerPythonShapeGuard(const tensor::TensorPtr &tensor, int64_t dim,
                                                           int64_t expected) const {
  if (lazy_scheduler_replay_handle_ == nullptr || tensor == nullptr || dim < -1) {
    return;
  }
  lazy_scheduler_replay_handle_->RecordPythonShapeGuard(tensor, dim, expected);
}

void PyNativeExecutor::MaybeCaptureLazySchedulerReplayNode(
  const PyboostOpRunInfoPtr &op_run_info, const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
  const std::function<void()> &set_exception_func) const {
  if (lazy_scheduler_replay_handle_ == nullptr) {
    return;
  }
  (void)lazy_scheduler_replay_handle_->CapturePyBoostTask(op_run_info, run_func, set_exception_func);
}

void PyNativeExecutor::EnterLazySchedulerReplayOp(const PyboostOpRunInfoPtr &op_run_info) const {
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr || !lazy_metadata->lazy_replay_supported) {
    return;
  }
  auto replay_handle = lazy_scheduler_replay_handle_;
  if (replay_handle == nullptr) {
    replay_handle = lazy_metadata->lazy_replay_handle.lock();
  }
  if (replay_handle == nullptr) {
    return;
  }
  lazy_scheduler_replay_op_scope_stack_.push_back({op_run_info, replay_handle});
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] enter op scope"
                 << ", op=" << GetReplayOpName(op_run_info) << ", capture_id=" << lazy_metadata->lazy_replay_capture_id
                 << ", stack_depth=" << lazy_scheduler_replay_op_scope_stack_.size();
  }
}

void PyNativeExecutor::ExitLazySchedulerReplayOp() const noexcept {
  if (lazy_scheduler_replay_op_scope_stack_.empty()) {
    return;
  }
  const auto state = lazy_scheduler_replay_op_scope_stack_.back();
  lazy_scheduler_replay_op_scope_stack_.pop_back();
  try {
    if (state.replay_handle != nullptr && state.op_run_info != nullptr) {
      state.replay_handle->FinalizePyBoostCapture(state.op_run_info);
    }
    if (LazySchedulerReplayVerboseEnabled() && state.op_run_info != nullptr) {
      MS_LOG(INFO) << "[LazySchedulerReplay] exit op scope"
                   << ", op=" << GetReplayOpName(state.op_run_info)
                   << ", remaining_stack_depth=" << lazy_scheduler_replay_op_scope_stack_.size();
    }
  } catch (...) {
    // This function is called by a scope-guard destructor. Never let capture
    // bookkeeping terminate the frontend worker during stack unwinding; make
    // the partial plan unusable and let FinishCapture report a normal failure.
    if (state.replay_handle != nullptr) {
      try {
        state.replay_handle->MarkUnsupported("failed to finalize a captured PyBoost operator");
      } catch (...) {
        // The original finalization failure already makes this capture unusable.
      }
    }
  }
}

void PyNativeExecutor::MaybeCaptureLazySchedulerReplayBackendTask(
  const std::shared_ptr<runtime::PyBoostDeviceTask> &task) const {
  if (!IsCurrentThreadLazySchedulerReplayCapturing() || task == nullptr) {
    return;
  }
  if (!lazy_scheduler_replay_op_scope_stack_.empty()) {
    const auto &state = lazy_scheduler_replay_op_scope_stack_.back();
    if (state.replay_handle == nullptr || state.op_run_info == nullptr) {
      return;
    }
    const bool captured = state.replay_handle->CaptureBackendTask(state.op_run_info, task);
    if (LazySchedulerReplayVerboseEnabled()) {
      const auto &dispatch_meta = task->dispatch_meta();
      MS_LOG(INFO) << "[LazySchedulerReplay] backend task observed (scoped)"
                   << ", op=" << GetReplayOpName(state.op_run_info) << ", captured=" << captured
                   << ", backend_replay_supported=" << dispatch_meta.backend_replay_supported
                   << ", has_side_effect=" << dispatch_meta.has_side_effect
                   << ", has_inplace_or_view=" << dispatch_meta.has_inplace_or_view
                   << ", read_resources=" << dispatch_meta.read_resources.size()
                   << ", write_resources=" << dispatch_meta.write_resources.size();
    }
    return;
  }
  const auto capture_handle = GetCurrentLazySchedulerReplayHandle();
  if (capture_handle == nullptr) {
    return;
  }
  const bool captured = capture_handle->CaptureBackendTask(nullptr, task);
  if (LazySchedulerReplayVerboseEnabled()) {
    const auto &dispatch_meta = task->dispatch_meta();
    MS_LOG(INFO) << "[LazySchedulerReplay] backend task observed (direct)"
                 << ", captured=" << captured << ", backend_replay_supported=" << dispatch_meta.backend_replay_supported
                 << ", has_side_effect=" << dispatch_meta.has_side_effect
                 << ", has_inplace_or_view=" << dispatch_meta.has_inplace_or_view
                 << ", read_resources=" << dispatch_meta.read_resources.size()
                 << ", write_resources=" << dispatch_meta.write_resources.size();
  }
}

void PyNativeExecutor::MaybeCaptureLazySchedulerReplayBackendTask(
  const std::shared_ptr<runtime::DeviceOpRunTask> &task) const {
  if (!IsCurrentThreadLazySchedulerReplayCapturing() || task == nullptr || task->context() == nullptr ||
      task->context()->op_run_info() == nullptr) {
    return;
  }
  const auto capture_handle = GetCurrentLazySchedulerReplayHandle();
  if (capture_handle == nullptr) {
    return;
  }
  const auto &op_run_info = task->context()->op_run_info();
  const bool captured = capture_handle->CaptureBackendTask(task);
  if (LazySchedulerReplayVerboseEnabled()) {
    MS_LOG(INFO) << "[LazySchedulerReplay] backend op task observed (direct)"
                 << ", op=" << GetReplayOpName(op_run_info) << ", captured=" << captured
                 << ", is_infer=" << op_run_info->is_infer;
  }
}

void PyNativeExecutor::MarkLazySchedulerReplayUnsupported(const std::string &reason) const {
  auto replay_handle = lazy_scheduler_replay_handle_;
  if (replay_handle == nullptr && !lazy_scheduler_replay_op_scope_stack_.empty()) {
    replay_handle = lazy_scheduler_replay_op_scope_stack_.back().replay_handle;
  }
  if (replay_handle == nullptr) {
    return;
  }
  replay_handle->MarkUnsupported(reason);
}

void PyNativeExecutor::LazySchedulerScopeEnter(const std::string &scope_key) const {
  std::shared_ptr<MintLazyScheduler> scheduler;
  bool outermost_scope = false;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
    if (lazy_scheduler_scope_depth_ == 0) {
      scheduler = lazy_scheduler_;
      outermost_scope = true;
    }
    ++lazy_scheduler_scope_depth_;
  }
  if (!outermost_scope) {
    return;
  }
  stub::StubNode::SetPreWaitFlushCallbackEnabled(true);
  try {
    if (scheduler != nullptr) {
      scheduler->EnterScope(scope_key);
    }
  } catch (...) {
    {
      std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
      if (lazy_scheduler_scope_depth_ > 0) {
        --lazy_scheduler_scope_depth_;
      }
    }
    stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
    throw;
  }
}

void PyNativeExecutor::LazySchedulerScopeExit(const std::string &scope_key) const {
  std::shared_ptr<MintLazyScheduler> scheduler;
  bool outermost_scope = false;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
    if (lazy_scheduler_scope_depth_ == 0) {
      return;
    }
    --lazy_scheduler_scope_depth_;
    if (lazy_scheduler_scope_depth_ == 0) {
      scheduler = lazy_scheduler_;
      outermost_scope = true;
    }
  }
  if (!outermost_scope) {
    return;
  }
  if (scheduler != nullptr) {
    try {
      scheduler->ExitScope(scope_key);
    } catch (...) {
      stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
      throw;
    }
  }
  stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
}

bool PyNativeExecutor::TryEnqueueLazyTask(const std::shared_ptr<runtime::AsyncTask> &task) const {
  if (!IsLazySchedulerInScope() || task == nullptr) {
    return false;
  }
  static const bool need_sync = runtime::OpExecutor::NeedSync();
  if (need_sync && !runtime::OpExecutor::GetInstance().async_for_graph()) {
    return false;
  }
  std::shared_ptr<MintLazyScheduler> scheduler;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
    scheduler = lazy_scheduler_;
  }
  if (scheduler == nullptr) {
    return false;
  }
  return scheduler->HandleTask(task);
}

void PyNativeExecutor::FlushLazyPendingAll() const {
  if (!IsLazySchedulerInScope()) {
    return;
  }
  std::shared_ptr<MintLazyScheduler> scheduler;
  {
    std::lock_guard<std::recursive_mutex> lock(lazy_scheduler_lock_);
    scheduler = lazy_scheduler_;
  }
  if (scheduler == nullptr || scheduler->Empty()) {
    return;
  }
  scheduler->FlushAll();
}
#endif

py::object PyNativeExecutor::CallConstantFolding(const py::args &args) const {
  return forward_executor()->infer_operation()->CallConstantFolding(args);
}

void PyNativeExecutor::set_py_exe_path(const py::object &py_exe_path) const {
  if (!py::isinstance<py::str>(py_exe_path)) {
    MS_LOG(EXCEPTION) << "Failed, py_exe_path input is not a str";
  }
  const auto &py_exe_path_s = py_exe_path.cast<std::string>();
  auto ms_context = MsContext::GetInstance();
  ms_context->set_param<std::string>(MS_CTX_PYTHON_EXE_PATH, py_exe_path_s);
}

void PyNativeExecutor::set_kernel_build_server_dir(const py::object &kernel_build_server_dir) const {
  if (!py::isinstance<py::str>(kernel_build_server_dir)) {
    MS_LOG(EXCEPTION) << "Failed, kernel_build_server_dir input is not a str";
  }
  const auto &kernel_build_server_dir_s = kernel_build_server_dir.cast<std::string>();
  auto ms_context = MsContext::GetInstance();
  ms_context->set_param<std::string>(MS_CTX_KERNEL_BUILD_SERVER_DIR, kernel_build_server_dir_s);
}

void PyNativeExecutor::ClearRes() const {
#ifdef ENABLE_LAZY_SCHEDULER
  lazy_scheduler_replay_generation_.fetch_add(1, std::memory_order_acq_rel);
  try {
    FlushLazyPendingAll();
  } catch (...) {
    if (lazy_scheduler_ != nullptr) {
      lazy_scheduler_->Reset(std::current_exception());
    }
  }
#endif
  runtime::Pipeline::Get().WaitAll();
#ifdef ENABLE_LAZY_SCHEDULER
  kernel::pyboost::PyBoostUtils::ClearMintInferCache();
#endif
  // Clear forward tasks before clear op graphs cache.
  pynative::OpCompiler::GetInstance().ClearAllCache();
  kernel::KernelModCache::GetInstance().ClearAllCache();
  grad_executor()->jit()->ClearAutoGradCache();
  PyNativeAlgo::Common::ClearRes();
  autograd::RegisterHook::ClearHookMap();

  // Maybe exit in runop step
  auto ms_context = MsContext::GetInstance();
  if (ms_context != nullptr) {
    ms_context->set_param<bool>(MS_CTX_ENABLE_PYNATIVE_INFER, false);
  }
  ConfigManager::GetInstance().ResetIterNum();
  if (forward_executor_ != nullptr) {
    forward_executor_->ClearRes();
  }
  if (grad_executor_ != nullptr) {
    grad_executor_->ClearRes();
  }
#ifdef ENABLE_LAZY_SCHEDULER
  if (lazy_scheduler_ != nullptr) {
    lazy_scheduler_->Reset();
  }
  (void)runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(nullptr, nullptr);
  lazy_scheduler_replay_handle_ = nullptr;
  {
    std::lock_guard<std::mutex> lock(global_capture_handle_mutex_);
    global_capture_handle_ = nullptr;
    lazy_scheduler_replay_capture_active_.store(false, std::memory_order_release);
  }
  lazy_scheduler_replay_op_scope_stack_.clear();
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
#endif
  ad::ClearDFunctor();
  pipeline::ReclaimOptimizer();
  MS_LOG(DEBUG) << "Clear all res";
}

void PyNativeExecutor::Init() {
  MS_LOG(DEBUG) << "Init PyNativeExecutor";
  forward_executor_ = std::make_shared<ForwardExecutor>();
  forward_executor_->Init();
  grad_executor_ = std::make_shared<GradExecutor>(forward_executor_);
  grad_executor_->Init();
  forward_executor_->set_grad_executor(grad_executor_);
  forward_executor_->RefreshForwardCallback();
#ifdef ENABLE_LAZY_SCHEDULER
  lazy_scheduler_ = std::make_shared<MintLazyScheduler>();
  (void)runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(nullptr, nullptr);
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  lazy_scheduler_replay_capture_active_.store(false, std::memory_order_release);
  stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
  lazy_scheduler_replay_op_scope_stack_.clear();
  stub::StubNode::SetPreWaitFlushCallback([]() { PyNativeExecutor::GetInstance()->FlushLazyPendingAll(); });
#endif
  runtime::ProfilerAnalyzer::GetInstance().SetThreadIdToName(std::this_thread::get_id(), "Python");
  LazyFusionInit();
  OpsAutoGradImplRegister();
}

void PyNativeExecutor::Sync() const {
#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  PyNativeExecutorTry(forward_executor()->SyncData, true);
}

bool PyNativeExecutor::grad_flag() const { return GradState::Get().grad_flag(); }

void PyNativeExecutor::set_grad_flag(bool flag) const { GradState::Get().set_grad_flag(flag); }

bool PyNativeExecutor::enable_grad() const { return GradState::Get().enable_grad(); }

void PyNativeExecutor::set_enable_grad(bool enable_grad) const { GradState::Get().set_enable_grad(enable_grad); }

bool PyNativeExecutor::RequiresGrad() const { return GradState::Get().RequiresGrad(); }

bool PyNativeExecutor::IsHighOrder() const { return grad_executor()->IsHighOrderTopCell(); }

py::object PyNativeExecutor::CheckAlreadyRun(const prim::GradOperationPtr &grad, const py::object &obj,
                                             const py::object &weights, const py::object &grad_hash_id,
                                             const py::args &args, const py::kwargs &kwargs) const {
  return grad_executor()->CheckAlreadyRun(grad, obj, weights, grad_hash_id, args, kwargs);
}

void PyNativeExecutor::NewGraph(const py::object &obj, const py::args &args) const {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeNewGraph,
                                     runtime::ProfilerRecorder::kNoName, false);
#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  PyNativeExecutorTry(grad_executor()->InitGraph, obj, args);
}

void PyNativeExecutor::EndGraph(const py::object &obj, const py::object &out, const py::args &args) const {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeEndGraph,
                                     runtime::ProfilerRecorder::kNoName, false);
#ifdef ENABLE_LAZY_SCHEDULER
  FlushLazyPendingAll();
#endif
  PyNativeExecutorTry(grad_executor()->LinkGraph, obj, out, args);
}

py::object PyNativeExecutor::RunGrad(const prim::GradOperationPtr &grad, const py::object &cell,
                                     const py::object &weights, const py::object &grad_position,
                                     const py::object &has_aux, const py::args &args) const {
  runtime::ProfilerStageRecorder recorder(runtime::ProfilerStage::kRunGrad);
  return PyNativeExecutorTry(grad_executor()->Run, grad, cell, weights, grad_position, has_aux, args);
}

py::object PyNativeExecutor::GradJit(const py::args &args) const {
  return PyNativeExecutorTry(grad_executor()->GradJit, args);
}

py::object PyNativeExecutor::CallCustomBprop(const py::object &cell_obj, const py::object &out,
                                             const py::args &args) const {
  MS_EXCEPTION_IF_NULL(grad_executor()->top_cell());
  return PyNativeExecutorTry(grad_executor()->CallCustomBpropFunc, cell_obj, out, args);
}

void PyNativeExecutor::SetMixedPrecisionType(const MixedPrecisionType mix_type, bool is_push) const {
  return forward_executor()->set_mix_precision_type(mix_type, is_push);
}

void PyNativeExecutor::WorkerJoin() {
#ifdef ENABLE_LAZY_SCHEDULER
  try {
    FlushLazyPendingAll();
  } catch (...) {
    if (lazy_scheduler_ != nullptr) {
      lazy_scheduler_->Reset(std::current_exception());
    }
  }
#endif
  GilReleaseWithCheck release_gil;
  runtime::Pipeline::Get().frontend_stage()->WorkerJoin();
  runtime::Pipeline::Get().stress_detect()->WorkerJoin();
}

void PyNativeExecutor::SetJitCompilePhase(const std::string &phase) const {
  grad_executor()->jit()->set_graph_phase(phase);
}

void PyNativeExecutor::SetIsRunRecompute(bool is_runing_recompute) const {
  grad_executor()->set_is_run_recompute(is_runing_recompute);
}

void PyNativeExecutor::set_forward_use_dynamic_shape_process(bool flag) const {
  grad_executor()->set_forward_use_dynamic_shape_process(flag);
  if (flag) {
    profiler::ProfilerManager::GetInstance()->SetNetDynamicShapeStatus();
  }
}

void PyNativeExecutor::SetDynamicInput(const py::object &obj, const py::args &args) const {
  grad_executor()->SaveDynamicInputsCells(obj, args);
}

py::object PyNativeExecutor::GetDynamicInput(const py::object &actual_input) const { return actual_input; }

void PyNativeExecutor::ParentBeforeFork() {
  MS_LOG(DEBUG) << "PyNativeExecutor prepare before fork.";
#ifdef ENABLE_LAZY_SCHEDULER
  try {
    FlushLazyPendingAll();
  } catch (...) {
    if (lazy_scheduler_ != nullptr) {
      lazy_scheduler_->Reset(std::current_exception());
    }
  }
#endif
  runtime::Pipeline::Get().ParentBeforeFork();
  MS_LOG(DEBUG) << "PyNativeExecutor prepare before fork done.";
}

void PyNativeExecutor::ChildAfterFork() {
  MS_LOG(DEBUG) << "PyNativeExecutor reinitialize after fork.";
#ifdef ENABLE_LAZY_SCHEDULER
  lazy_scheduler_replay_generation_.fetch_add(1, std::memory_order_acq_rel);
  if (lazy_scheduler_ != nullptr) {
    lazy_scheduler_->Reset();
  }
  (void)runtime::RunGraphTask::ExchangeLazySchedulerCaptureObserver(nullptr, nullptr);
  lazy_scheduler_replay_handle_ = nullptr;
  {
    std::lock_guard<std::mutex> lock(global_capture_handle_mutex_);
    global_capture_handle_ = nullptr;
    lazy_scheduler_replay_capture_active_.store(false, std::memory_order_release);
  }
  lazy_scheduler_replay_op_scope_stack_.clear();
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
#endif
  MS_LOG(DEBUG) << "Clear OpCompiler Cache.";
  runtime::Pipeline::Get().ChildAfterFork();
#ifdef ENABLE_LAZY_SCHEDULER
  kernel::pyboost::PyBoostUtils::ClearMintInferCache();
#endif
  pynative::OpCompiler::GetInstance().ClearAllCache();
  if (forward_executor_ != nullptr) {
    MS_LOG(DEBUG) << "Clear forward_executor_ resources.";
    forward_executor_->ClearRes();
    // Call ForwardExecutor::ReInit() to update device_target_
    forward_executor_->ReInit();
    MS_LOG(DEBUG) << "Reinitialize forward_executor_.";
    forward_executor_->ChildAfterFork();
  }
  // Reset PyNativeExecutor resources
  if (grad_executor_ != nullptr) {
    MS_LOG(DEBUG) << "Clear grad_executor_ resources.";
    grad_executor_->ClearRes();
    MS_LOG(DEBUG) << "Reinitialize grad_executor_.";
    grad_executor_->ChildAfterFork();
  }
  runtime::OpRunner::ChildAfterFork();
  OpsAutoGradImplRegister();
#ifdef ENABLE_LAZY_SCHEDULER
  stub::StubNode::SetPreWaitFlushCallback([]() { PyNativeExecutor::GetInstance()->FlushLazyPendingAll(); });
#endif
  MS_LOG(DEBUG) << "PyNativeExecutor reinitialize after fork done.";
}

void PyNativeExecutor::SetAsyncForGraph(bool flag) const {
  if (MsContext::GetInstance()->get_param<int>(MS_CTX_EXECUTION_MODE) == kPynativeMode) {
    MS_LOG(INFO) << "Skip set async flag " << flag;
    return;
  }
  if (!flag) {
    // Need to wait all tasks finish before disable async.
    runtime::Pipeline::Get().WaitAll();
  }
  MS_LOG(INFO) << "Set async " << flag << " for GRAPH_MODE";
  runtime::Pipeline::Get().SetSpin(flag);
  runtime::OpExecutor::GetInstance().set_async_for_graph(flag);
}

void PyNativeExecutor::QueueBackwardFinalCallback(const py::object &callback) const {
  MS_LOG(DEBUG) << "Begin queue backward final callback";
  grad_executor()->QueueFinalCallback([inner_callback = callback]() mutable {
    pybind11::gil_scoped_acquire gil_acquire;
    (void)inner_callback();
    inner_callback = py::object();
  });
}

void PyNativeExecutor::PushSavedTensorHook(const py::function &pack_hook, const py::function &unpack_hook) {
  autograd::DefaultSavedTensorHookUtil::PushHook(pack_hook, unpack_hook);
}

void PyNativeExecutor::PopSavedTensorHook() { autograd::DefaultSavedTensorHookUtil::PopHook(); }

std::optional<std::string> PyNativeExecutor::DisableSavedTensorHook(const string &error_msg,
                                                                    bool is_error_on_outer_hook = true) {
  auto pre_disable_error_msg = autograd::DefaultSavedTensorHookUtil::Disable(error_msg, is_error_on_outer_hook);
  return pre_disable_error_msg;
}

void PyNativeExecutor::SetSavedTensorHookDisableErrorMessage(std::optional<std::string> error_msg) {
  autograd::DefaultSavedTensorHookUtil::SetDisableErrorMessage(std::move(error_msg));
}

bool PyNativeExecutor::DisableFrontendAndBpropPipeline() {
  auto &pipeline = runtime::Pipeline::Get();
  bool pre_disable =
    pipeline.frontend_stage()->IsMultiThreadDisabled() || pipeline.bprop_stage()->IsMultiThreadDisabled();

  pipeline.WaitFrontendAndBprop();
  pipeline.frontend_stage()->SetMultiThreadDisabled(true);
  pipeline.bprop_stage()->SetMultiThreadDisabled(true);
  return pre_disable;
}

void PyNativeExecutor::EnableFrontendAndBpropPipeline() {
  runtime::Pipeline::Get().frontend_stage()->SetMultiThreadDisabled(false);
  runtime::Pipeline::Get().bprop_stage()->SetMultiThreadDisabled(false);
}

bool PyNativeExecutor::IsSavedTensorHookActive() { return autograd::DefaultSavedTensorHookUtil::IsActive(); }

int64_t PyNativeExecutor::CurrentAutoDiffEngineId() {
  return autograd::impl::CurrentAutoDiffEngine() ? autograd::impl::CurrentAutoDiffEngine()->CurrentAutoDiffEngineId()
                                                 : -1;
}

void RegPyNativeExecutor(const py::module *m) {
  using autograd::CreationType;
  py::enum_<CreationType>(*m, "CreationType")
    .value("DEFAULT", CreationType::kDefault)
    .value("NO_GRAD_MODE", CreationType::kNoGradMode)
    .value("MULTI_OUTPUT", CreationType::kMultiOutput)
    .value("CUSTOM_BPROP", CreationType::kCustomBprop);

#ifdef ENABLE_LAZY_SCHEDULER
  (void)py::class_<LazySchedulerReplayHandle, std::shared_ptr<LazySchedulerReplayHandle>>(*m,
                                                                                          "LazySchedulerReplayHandle_")
    .def("begin_capture", &LazySchedulerReplayHandle::BeginCapture, py::arg("static_args") = py::tuple(),
         py::arg("static_kwargs") = py::dict(), "begin explicit lazy-scheduler capture")
    .def("cancel_capture", &LazySchedulerReplayHandle::CancelCapture, "cancel explicit lazy-scheduler capture")
    .def("finish_capture", &LazySchedulerReplayHandle::FinishCapture, py::arg("output"),
         "finish explicit lazy-scheduler capture")
    .def("replay", &LazySchedulerReplayHandle::Replay, "replay a captured lazy-scheduler queue")
    .def("is_replayable", &LazySchedulerReplayHandle::IsReplayable, "check whether replay is available")
    .def("is_captured", &LazySchedulerReplayHandle::IsCaptured, "check whether capture has been completed")
    .def("requires_backend_replay", &LazySchedulerReplayHandle::RequiresBackendReplay,
         "check whether explicit replay requires a backend-only queue")
    .def("last_invalid_reason", &LazySchedulerReplayHandle::LastInvalidReason, "get the last replay invalid reason")
    .def("timing_stats", &LazySchedulerReplayHandle::TimingStats, py::arg("log_summary") = false,
         "return accumulated LazyScheduler planning and guard-validation timings")
    .def("reset_timing_stats", &LazySchedulerReplayHandle::ResetTimingStats,
         "reset accumulated LazyScheduler planning and guard-validation timings");
#endif

  (void)py::class_<PyNativeExecutor, std::shared_ptr<PyNativeExecutor>>(*m, "PyNativeExecutor_")
    .def_static("get_instance", &PyNativeExecutor::GetInstance, "PyNativeExecutor get_instance.")
    .def("set_mixed_precision_type", &PyNativeExecutor::SetMixedPrecisionType, "set cell mixed precision type.")
    .def("new_graph", &PyNativeExecutor::NewGraph, "pynative new a graph.")
    .def("end_graph", &PyNativeExecutor::EndGraph, "pynative end a graph.")
    .def("check_run", &PyNativeExecutor::CheckAlreadyRun, "pynative check graph run before.")
    .def("grad_jit", &PyNativeExecutor::GradJit, "pynative grad for jit.")
    .def("call_custom_bprop", &PyNativeExecutor::CallCustomBprop, "pynative custom bprop")
    .def("clear_res", &PyNativeExecutor::ClearRes, "pynative clear exception res.")
    .def("sync", &PyNativeExecutor::Sync, "pynative sync stream.")
    .def("grad", &PyNativeExecutor::RunGrad, "pynative executor run grad.")
    .def("grad_flag", &PyNativeExecutor::grad_flag, "pynative grad flag")
    .def("enable_grad", &PyNativeExecutor::enable_grad, "pynative enable grad, used for with no_grad")
    .def("requires_grad", &PyNativeExecutor::RequiresGrad, "Is current need grad")
    .def("set_grad_flag", &PyNativeExecutor::set_grad_flag, py::arg("flag") = py::bool_(false),
         "Executor set grad flag.")
    .def("set_enable_grad", &PyNativeExecutor::set_enable_grad, py::arg("enable_grad") = py::bool_(true),
         "pynative set enable grad")
    .def("high_order", &PyNativeExecutor::IsHighOrder, "pynative high order")
    .def("set_cell_use_dynamic_shape_process", &PyNativeExecutor::set_forward_use_dynamic_shape_process,
         "set eval use dynamic shape process.")
    .def("set_dynamic_input", &PyNativeExecutor::SetDynamicInput, "set dynamic input")
    .def("get_dynamic_input", &PyNativeExecutor::GetDynamicInput, "get dynamic input")
    .def("set_py_exe_path", &PyNativeExecutor::set_py_exe_path, py::arg("py_exe_path") = py::str(""),
         "set python executable path.")
    .def("set_kernel_build_server_dir", &PyNativeExecutor::set_kernel_build_server_dir,
         py::arg("kernel_build_server_dir") = py::str(""), "set kernel build server directory path.")
    .def("set_jit_compile_phase", &PyNativeExecutor::SetJitCompilePhase, "set jit compile status.")
    .def("set_is_run_recompute", &PyNativeExecutor::SetIsRunRecompute, "set grad is in recompile status.")
    .def("real_run_op", &PyNativeExecutor::RealRunOp, "run op synchronously")
    .def("run_op_async", &PyNativeExecutor::RunOpStub, "run op asynchronously")
#ifdef ENABLE_LAZY_SCHEDULER
    .def("create_lazy_scheduler_replay_handle", &PyNativeExecutor::CreateLazySchedulerReplayHandle,
         "create an explicit lazy-scheduler replay handle")
    .def("record_lazy_scheduler_python_shape_guard", &PyNativeExecutor::RecordLazySchedulerPythonShapeGuard,
         py::arg("tensor"), py::arg("dim"), py::arg("expected"),
         "record a Python-observed tensor extent while capturing a replay plan")
    .def("mark_lazy_scheduler_replay_unsupported", &PyNativeExecutor::MarkLazySchedulerReplayUnsupported,
         py::arg("reason"), "mark the current explicit lazy-scheduler capture as unsupported")
    .def("register_lazy_scheduler_op_cost", &PyNativeExecutor::RegisterLazySchedulerOpCost,
         "register lazy scheduler op cost by op_name + input_shape + input_dtype")
    .def("clear_lazy_scheduler_op_costs", &PyNativeExecutor::ClearLazySchedulerOpCosts,
         "clear all lazy scheduler op costs")
    .def("mint_api_scope_enter", &PyNativeExecutor::MintApiScopeEnter, "enter mint api scope")
    .def("mint_api_scope_exit", &PyNativeExecutor::MintApiScopeExit, "exit mint api scope")
    .def("lazy_scheduler_scope_enter", &PyNativeExecutor::LazySchedulerScopeEnter, py::arg("scope_key") = py::str(""),
         "enter lazy scheduler scope")
    .def("lazy_scheduler_scope_exit", &PyNativeExecutor::LazySchedulerScopeExit, py::arg("scope_key") = py::str(""),
         "exit lazy scheduler scope")
#endif
    .def("set_async_for_graph", &PyNativeExecutor::SetAsyncForGraph, py::arg("flag") = py::bool_(false),
         "Executor set async flag.")
    .def("constant_folding", &PyNativeExecutor::CallConstantFolding, "Call Constant Folding Primitive")
    .def("set_creation_type", &PyNativeExecutor::SetCreationType, "Set tensor's view creation type")
    .def("queue_backward_final_callback", &PyNativeExecutor::QueueBackwardFinalCallback,
         "Queue Backward Final Callback")
    .def("push_saved_tensor_hook", &PyNativeExecutor::PushSavedTensorHook, "push saved tensor hook")
    .def("pop_saved_tensor_hook", &PyNativeExecutor::PopSavedTensorHook, "pop saved tensor hook")
    .def("disable_saved_tensor_hook", &PyNativeExecutor::DisableSavedTensorHook, "disable saved tensors hook")
    .def("set_saved_tensor_hook_disable_error_message", &PyNativeExecutor::SetSavedTensorHookDisableErrorMessage,
         "set saved tensor hook disable error message")
    .def("disable_frontend_and_bprop_pipeline", &PyNativeExecutor::DisableFrontendAndBpropPipeline,
         "disable frontend and bprop pipeline")
    .def("enable_frontend_and_bprop_pipeline", &PyNativeExecutor::EnableFrontendAndBpropPipeline,
         "enable frontend and bprop pipeline,")
    .def("is_saved_tensor_hook_active", &PyNativeExecutor::IsSavedTensorHookActive,
         "is current context saved tensor hook active")
    .def("get_current_autodiff_engine_id", &PyNativeExecutor::CurrentAutoDiffEngineId,
         "get current auto diff engine ids");
}

struct PyNativeExecutorRegister {
  PyNativeExecutorRegister() {
    PyNativeAdapter::SetGradJitHandler(
      [](const py::args &args) -> py::object { return PyNativeExecutor::GetInstance()->GradJit(args); });
    PyNativeAdapter::SetSetGraphPhaseHandler([](const std::string &graph_phase) -> void {
      PyNativeExecutor::GetInstance()->grad_executor()->jit()->set_graph_phase(graph_phase);
    });
  }
} pynative_executor_register;
}  // namespace mindspore::pynative
