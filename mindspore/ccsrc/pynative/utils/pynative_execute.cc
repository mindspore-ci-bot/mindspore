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

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef ENABLE_DYGE
#include "include/runtime/pipeline/task/run_graph_task.h"
#include "pynative/lazy_scheduler_replay.h"
#include "pynative/lazy_scheduler_specialization.h"
#include "pynative/lazy_scheduler_symint.h"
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
#ifdef ENABLE_DYGE
#include "pynative/utils/runtime/lazy_scheduler_cost_registry.h"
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
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#ifdef ENABLE_DYGE
#include "pynative/lazy_scheduler.h"
#endif

namespace mindspore::pynative {
std::shared_ptr<PyNativeExecutor> PyNativeExecutor::executor_ = nullptr;
ForwardExecutorPtr PyNativeExecutor::forward_executor_ = nullptr;
GradExecutorPtr PyNativeExecutor::grad_executor_ = nullptr;
#ifdef ENABLE_DYGE
std::shared_ptr<LazyScheduler> PyNativeExecutor::lazy_scheduler_ = nullptr;
#endif
std::mutex PyNativeExecutor::instance_lock_;
#ifdef ENABLE_DYGE
std::recursive_mutex PyNativeExecutor::lazy_scheduler_lock_;
#endif
namespace {
#ifdef ENABLE_DYGE
void RejectCompiledGraphCapture() {
  const auto handle = PyNativeExecutor::GetCurrentLazySchedulerReplayHandle();
  if (handle != nullptr) {
    handle->MarkUnsupported("compiled graph execution is not represented in LazyScheduler replay");
  }
}

void SetThreadCaptureHandle(std::shared_ptr<LazySchedulerReplayHandle> *current,
                            const std::shared_ptr<LazySchedulerReplayHandle> &handle) {
  *current = handle;
  runtime::RunGraphTask::SetCaptureObserver(handle != nullptr ? &RejectCompiledGraphCapture : nullptr);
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

py::object WrapOutput(const ValuePtr &value) {
  if (PyGILState_Check() == 0) {
    py::gil_scoped_acquire acquire;
    return py::reinterpret_steal<py::object>(tensor::Wrap(value));
  }
  return py::reinterpret_steal<py::object>(tensor::Wrap(value));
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
#ifdef ENABLE_DYGE
  FlushLazyPendingAll();
#endif
  forward_executor()->WaitForwardTask();
#ifdef ENABLE_DYGE
  const auto capture = GetCurrentLazySchedulerReplayHandle();
  if (capture != nullptr && capture->IsSymIntEnabled() && !op_run_info->requires_grad) {
    const auto definition = ops::GetOpDef(op_run_info->base_op_run_info.op_name);
    const auto &inputs = op_run_info->op_grad_info->input_value;
    const bool vm_tensor = PyNativeAlgo::Common::IsVmOp(op_run_info->base_op_run_info.op_name) && inputs.size() == 1 &&
                           (inputs[0]->isa<tensor::Tensor>() || inputs[0]->isa<stub::TensorNode>());
    // A Tensor promise preserves the normal materialized return while giving
    // replay consumers a fresh producer value. Unknown/variable-arity outputs
    // retain the existing conservative backend-only behavior.
    if (vm_tensor || (definition != nullptr && definition->returns_.size() == 1 &&
                      definition->returns_[0].arg_dtype_ == ops::OP_DTYPE::DT_TENSOR)) {
      if (vm_tensor) {
        // The generic no-schema Python converter materializes TensorPy even
        // with stub=true. Preserve its producer for this opt-in capture;
        // RunOpFrontend still resolves the promise normally before VM work.
        constexpr size_t kRunOpInputsArg = 2;  // GenerateOpRunInfo has validated (primitive, name, inputs).
        const auto raw_inputs = args[kRunOpInputsArg].cast<py::list>();
        if (tensor::IsTensorPy(raw_inputs[0])) {
          op_run_info->op_grad_info->input_value[0] = tensor::ConvertToValue(raw_inputs[0]);
        }
      }
      op_run_info->stub_output = std::make_shared<stub::TensorNode>();
      if (!capture->CaptureLegacyFrontendTask(op_run_info, forward_executor()->RunOpS)) {
        op_run_info->stub_output = nullptr;
      }
    }
  }
#endif
  PyNativeExecutorTry(forward_executor()->RunOpS, op_run_info);
#ifdef ENABLE_DYGE
  if (op_run_info->base_op_run_info.lazy_replay_capture_id != SIZE_MAX) {
    op_run_info->stub_output->SetValue(op_run_info->real_out);
    capture->CaptureLegacyFrontendTask(op_run_info, forward_executor()->RunOpS);
    // Retain the producer promise through downstream argument parsing. A
    // materialized wrapper would require rebinding (and a pipeline barrier)
    // on every replay even though the consumer can use the fresh value directly.
    return py::reinterpret_steal<py::object>(tensor::PackStubTensor(op_run_info->stub_output));
  }
#endif
  return WrapOutput(op_run_info->real_out);
}

py::object PyNativeExecutor::RunSliceOpStub(const std::vector<ValuePtr> &input_values,
                                            const std::vector<SliceOpInfoPtr> &slice_op_infos) const {
  runtime::ProfilerStageRecorder recorder(runtime::ProfilerStage::kRunOp);
#ifdef ENABLE_DYGE
  FlushLazyPendingAll();
#endif
  forward_executor()->Init();
  auto stream_id = CurrentStream::id();
  SetCallbackForInputTensor(input_values);
  auto requires_grad = GradState::Get().RequiresGrad();
  forward_executor()->WaitForwardTask();
  auto ret = forward_executor()->RunSliceOpFrontend(input_values, slice_op_infos, requires_grad, nullptr, stream_id);
  return WrapOutput(ret);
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
#ifdef ENABLE_DYGE
  FlushLazyPendingAll();
#endif
  FrontendOpRunInfoPtr op_run_info = forward_executor()->GenerateOpRunInfo(args);
  StoreAsyncStatus(op_run_info);
  PyNativeExecutorTry(forward_executor()->RunOpS, op_run_info);
  return WrapOutput(op_run_info->real_out);
}

#ifdef ENABLE_DYGE
bool PyNativeExecutor::RegisterLazySchedulerOpCost(const std::string &op_name,
                                                   const std::vector<ShapeVector> &input_shapes,
                                                   const std::vector<std::string> &input_dtypes, double cpu_us,
                                                   double npu_us) const {
  return runtime::LazySchedulerCostRegistry::GetInstance().Register(op_name, input_shapes, input_dtypes, cpu_us,
                                                                    npu_us);
}

void PyNativeExecutor::ClearLazySchedulerOpCosts() const { runtime::LazySchedulerCostRegistry::GetInstance().Clear(); }

bool PyNativeExecutor::RegisterLazySchedulerAclGraphCost(double launch_us, double prepare_us_per_op, size_t min_ops,
                                                         double min_savings_us) const {
  return runtime::LazySchedulerCostRegistry::GetInstance().RegisterAclGraphCost(launch_us, prepare_us_per_op, min_ops,
                                                                                min_savings_us);
}

void PyNativeExecutor::ClearLazySchedulerAclGraphCost() const {
  runtime::LazySchedulerCostRegistry::GetInstance().ClearAclGraphCost();
}

void PyNativeExecutor::MintApiScopeEnter() const { ++mint_api_scope_depth_; }

void PyNativeExecutor::MintApiScopeExit() const {
  if (mint_api_scope_depth_ == 0) {
    return;
  }
  --mint_api_scope_depth_;
}

bool PyNativeExecutor::IsInMintApiScope() const { return mint_api_scope_depth_ > 0; }

bool PyNativeExecutor::IsLazySchedulerInScope() const { return lazy_scheduler_scope_depth_ > 0; }

bool PyNativeExecutor::NeedPrepareLazySchedulerNode() const { return IsLazySchedulerInScope(); }

void PyNativeExecutor::PrepareLazySchedulerNode(const PyboostOpRunInfoPtr &op_run_info) const {
  if (!NeedPrepareLazySchedulerNode() || op_run_info == nullptr) {
    return;
  }
  std::shared_ptr<LazyScheduler> scheduler;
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
  if (!IsLazySchedulerReplayCaptureActive()) {
    return false;
  }
  return lazy_scheduler_replay_handle_ != nullptr ||
         (!lazy_scheduler_replay_op_scope_stack_.empty() &&
          lazy_scheduler_replay_op_scope_stack_.back().replay_handle != nullptr);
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
  SetThreadCaptureHandle(&PyNativeExecutor::lazy_scheduler_replay_handle_, handle);
  active_ = true;
}

LazySchedulerReplayThreadContextGuard::~LazySchedulerReplayThreadContextGuard() {
  if (active_) {
    SetThreadCaptureHandle(&PyNativeExecutor::lazy_scheduler_replay_handle_, previous_handle_);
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
  SetThreadCaptureHandle(&lazy_scheduler_replay_handle_, handle);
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
}

void PyNativeExecutor::MarkCurrentLazySchedulerReplayIdentity(const PrimitivePtr &prim,
                                                              const tensor::TensorPtr &input) const {
  if (prim == nullptr || input == nullptr || lazy_scheduler_replay_op_scope_stack_.empty()) return;
  const auto &state = lazy_scheduler_replay_op_scope_stack_.back();
  if (state.replay_handle != nullptr && state.op_run_info != nullptr && state.op_run_info->op_prim != nullptr &&
      state.op_run_info->op_prim->name() == prim->name()) {
    state.replay_handle->MarkFrontendIdentity(state.op_run_info, static_cast<uint64_t>(input->id()));
  }
}

void PyNativeExecutor::ExitLazySchedulerReplayOp() const {
  if (lazy_scheduler_replay_op_scope_stack_.empty()) {
    return;
  }
  const auto state = lazy_scheduler_replay_op_scope_stack_.back();
  lazy_scheduler_replay_op_scope_stack_.pop_back();
  if (state.replay_handle != nullptr && state.op_run_info != nullptr) {
    state.replay_handle->FinalizePyBoostCapture(state.op_run_info);
  }
}

void PyNativeExecutor::MaybeCaptureLazySchedulerReplayBackendTask(
  const std::shared_ptr<runtime::PyBoostDeviceTask> &task) const {
  if (!IsLazySchedulerReplayCaptureActive() || task == nullptr) {
    return;
  }
  if (!lazy_scheduler_replay_op_scope_stack_.empty()) {
    const auto &state = lazy_scheduler_replay_op_scope_stack_.back();
    if (state.replay_handle == nullptr || state.op_run_info == nullptr) {
      return;
    }
    (void)state.replay_handle->CaptureBackendTask(state.op_run_info, task);
    return;
  }
  const auto capture_handle = GetCurrentLazySchedulerReplayHandle();
  if (capture_handle == nullptr) {
    return;
  }
  (void)capture_handle->CaptureBackendTask(nullptr, task);
}

void PyNativeExecutor::MaybeCaptureLazySchedulerReplayBackendTask(
  const std::shared_ptr<runtime::DeviceOpRunTask> &task) const {
  if (!IsLazySchedulerReplayCaptureActive() || task == nullptr || task->context() == nullptr ||
      task->context()->op_run_info() == nullptr) {
    return;
  }
  const auto capture_handle = GetCurrentLazySchedulerReplayHandle();
  if (capture_handle == nullptr) {
    return;
  }
  (void)capture_handle->CaptureBackendTask(task);
}

void PyNativeExecutor::MarkLazySchedulerBackendReplayUnsupported(const std::string &reason) const {
  auto replay_handle = lazy_scheduler_replay_handle_;
  if (replay_handle == nullptr && !lazy_scheduler_replay_op_scope_stack_.empty()) {
    replay_handle = lazy_scheduler_replay_op_scope_stack_.back().replay_handle;
  }
  if (replay_handle == nullptr) {
    return;
  }
  replay_handle->MarkBackendUnsupported(reason);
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
  std::shared_ptr<LazyScheduler> scheduler;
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
  std::shared_ptr<LazyScheduler> scheduler;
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
  std::shared_ptr<LazyScheduler> scheduler;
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
  std::shared_ptr<LazyScheduler> scheduler;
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
#ifdef ENABLE_DYGE
  try {
    FlushLazyPendingAll();
  } catch (...) {
    if (lazy_scheduler_ != nullptr) {
      lazy_scheduler_->Reset(std::current_exception());
    }
  }
#endif
  runtime::Pipeline::Get().WaitAll();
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
#ifdef ENABLE_DYGE
  if (lazy_scheduler_ != nullptr) {
    lazy_scheduler_->Reset();
  }
  SetThreadCaptureHandle(&lazy_scheduler_replay_handle_, nullptr);
  {
    std::lock_guard<std::mutex> lock(global_capture_handle_mutex_);
    global_capture_handle_ = nullptr;
    lazy_scheduler_replay_capture_active_.store(false, std::memory_order_release);
  }
  lazy_scheduler_replay_op_scope_stack_.clear();
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  current_pyboost_mint_api_ = false;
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
#ifdef ENABLE_DYGE
  lazy_scheduler_ = std::make_shared<LazyScheduler>();
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  current_pyboost_mint_api_ = false;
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
#ifdef ENABLE_DYGE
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
#ifdef ENABLE_DYGE
  FlushLazyPendingAll();
#endif
  PyNativeExecutorTry(grad_executor()->InitGraph, obj, args);
}

void PyNativeExecutor::EndGraph(const py::object &obj, const py::object &out, const py::args &args) const {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeEndGraph,
                                     runtime::ProfilerRecorder::kNoName, false);
#ifdef ENABLE_DYGE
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
#ifdef ENABLE_DYGE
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
#ifdef ENABLE_DYGE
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
#ifdef ENABLE_DYGE
  if (lazy_scheduler_ != nullptr) {
    lazy_scheduler_->Reset();
  }
  SetThreadCaptureHandle(&lazy_scheduler_replay_handle_, nullptr);
  {
    std::lock_guard<std::mutex> lock(global_capture_handle_mutex_);
    global_capture_handle_ = nullptr;
    lazy_scheduler_replay_capture_active_.store(false, std::memory_order_release);
  }
  lazy_scheduler_replay_op_scope_stack_.clear();
  lazy_scheduler_scope_depth_ = 0;
  mint_api_scope_depth_ = 0;
  current_pyboost_mint_api_ = false;
  stub::StubNode::SetPreWaitFlushCallbackEnabled(false);
#endif
  MS_LOG(DEBUG) << "Clear OpCompiler Cache.";
  runtime::Pipeline::Get().ChildAfterFork();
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
#ifdef ENABLE_DYGE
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

#ifdef ENABLE_DYGE
namespace {
void RegisterLazySchedulerShapeBindings(const py::module *m) {
  auto module = *m;
  RegisterDetachedSpecialization(module);
  module.def("register_replay_symint_type", &RegisterReplaySymIntType);
  (void)py::class_<ReplaySymIntExpr>(*m, "ReplaySymIntExpr_")
    .def(py::init<const py::tuple &>())
    .def("evaluate",
         [](const ReplaySymIntExpr &expr, const std::unordered_map<uint64_t, ShapeVector> &shapes) {
           int64_t value;
           {
             py::gil_scoped_release release;
             value = expr.Evaluate(shapes);
           }
           return expr.is_bool() ? py::object(py::bool_(value != 0)) : py::object(py::int_(value));
         })
    .def_property_readonly("is_bool", &ReplaySymIntExpr::is_bool)
    .def_property_readonly("node_count", &ReplaySymIntExpr::size);
}

void RegisterLazySchedulerReplayBindings(const py::module *m) {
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
    .def("set_aclgraph_lowering_enabled", &LazySchedulerReplayHandle::SetAclGraphLoweringEnabled, py::arg("enabled"),
         "enable profile-guided ACLGraph regional lowering")
    .def("set_replay_reorder_enabled", &LazySchedulerReplayHandle::SetReplayReorderEnabled, py::arg("enabled"),
         py::arg("window_size"), "compile a guarded dependency-safe replay order")
    .def("set_replay_order_override", &LazySchedulerReplayHandle::SetReplayOrderOverride, py::arg("order"),
         "validate and cache an explicit dependency-safe operator permutation")
    .def("set_retain_device_buffers", &LazySchedulerReplayHandle::SetRetainDeviceBuffers, py::arg("enabled"),
         "retain eligible static Device buffers within the plan-cache budget")
    .def("set_inline_device_dispatch", &LazySchedulerReplayHandle::SetInlineDeviceDispatch, py::arg("enabled"),
         "run eligible retained Device closures on the caller, preserving async launch order")
    .def("set_streamed_device_dispatch", &LazySchedulerReplayHandle::SetStreamedDeviceDispatch, py::arg("enabled"),
         "submit retained Device work early and continue in small ordered batches")
    .def("is_aclgraph_lowering_enabled", &LazySchedulerReplayHandle::IsAclGraphLoweringEnabled,
         "check whether profile-guided ACLGraph regional lowering is enabled")
    .def("set_plan_cache_budget", &LazySchedulerReplayHandle::SetPlanCacheBudget, py::arg("budget_bytes"),
         py::arg("captured_output_bytes"), "bound retained ACLGraph resources by the public plan-cache budget")
    .def("set_compatible_frontend_replay_enabled", &LazySchedulerReplayHandle::SetCompatibleFrontendReplayEnabled,
         py::arg("enabled"), "preserve Frontend fallbacks for compatible dynamic-shape replay")
    .def("is_compatible_frontend_replay_enabled", &LazySchedulerReplayHandle::IsCompatibleFrontendReplayEnabled,
         "check whether compatible dynamic-shape Frontend fallbacks are preserved")
    .def("set_frontend_replay_only", &LazySchedulerReplayHandle::SetFrontendReplayOnly, py::arg("enabled"),
         "require Frontend inference for every captured operator")
    .def("set_symint_enabled", &LazySchedulerReplayHandle::SetSymIntEnabled)
    .def("register_symint_tensor", &LazySchedulerReplayHandle::RegisterSymIntTensor)
    .def("record_symint_guard", &LazySchedulerReplayHandle::RecordSymIntGuard)
    .def("aclgraph_stats", &LazySchedulerReplayHandle::AclGraphStats,
         "return ACLGraph planning decisions and runtime guard outcomes")
    .def("plan_stats", &LazySchedulerReplayHandle::PlanStats,
         "return replay boundary, operator, region, and dispatch counts")
    .def("estimated_plan_bytes", &LazySchedulerReplayHandle::EstimatedPlanBytes,
         "return a deterministic host-side replay-plan footprint estimate")
    .def("has_stable_replay_footprint", &LazySchedulerReplayHandle::HasStableReplayFootprint,
         "whether successful static retained Device replay preserves the estimated plan footprint")
    .def("has_stable_aclgraph_footprint", &LazySchedulerReplayHandle::HasStableAclGraphFootprint,
         "whether recorded exact-shape graph regions preserve their estimated plan footprint")
    .def("estimated_pinned_device_bytes", &LazySchedulerReplayHandle::EstimatedPinnedDeviceBytes,
         "return the retained Device footprint without constructing diagnostic reports")
    .def("timing_stats", &LazySchedulerReplayHandle::TimingStats, py::arg("log_summary") = false,
         "return accumulated DyGE planning and guard-validation timings")
    .def("reset_timing_stats", &LazySchedulerReplayHandle::ResetTimingStats,
         "reset accumulated DyGE planning and guard-validation timings");
}
}  // namespace
#endif

void RegPyNativeExecutor(const py::module *m) {
#ifdef ENABLE_DYGE
  RegisterLazySchedulerShapeBindings(m);
#endif
  using autograd::CreationType;
  py::enum_<CreationType>(*m, "CreationType")
    .value("DEFAULT", CreationType::kDefault)
    .value("NO_GRAD_MODE", CreationType::kNoGradMode)
    .value("MULTI_OUTPUT", CreationType::kMultiOutput)
    .value("CUSTOM_BPROP", CreationType::kCustomBprop);

#ifdef ENABLE_DYGE
  RegisterLazySchedulerReplayBindings(m);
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
#ifdef ENABLE_DYGE
    .def("create_lazy_scheduler_replay_handle", &PyNativeExecutor::CreateLazySchedulerReplayHandle,
         "create an explicit lazy-scheduler replay handle")
    .def("record_lazy_scheduler_python_shape_guard", &PyNativeExecutor::RecordLazySchedulerPythonShapeGuard,
         py::arg("tensor"), py::arg("dim"), py::arg("expected"),
         "record a Python-observed tensor extent while capturing a replay plan")
    .def("register_lazy_scheduler_op_cost", &PyNativeExecutor::RegisterLazySchedulerOpCost,
         "register lazy scheduler op cost by op_name + input_shape + input_dtype")
    .def("clear_lazy_scheduler_op_costs", &PyNativeExecutor::ClearLazySchedulerOpCosts,
         "clear all lazy scheduler op costs")
    .def("register_lazy_scheduler_aclgraph_cost", &PyNativeExecutor::RegisterLazySchedulerAclGraphCost,
         py::arg("launch_us"), py::arg("prepare_us_per_op"), py::arg("min_ops"), py::arg("min_savings_us"),
         "register the profiled ACLGraph regional replay cost model")
    .def("clear_lazy_scheduler_aclgraph_cost", &PyNativeExecutor::ClearLazySchedulerAclGraphCost,
         "clear the profiled ACLGraph regional replay cost model")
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
