/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_EXECUTE_H_
#define MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_EXECUTE_H_

#ifdef ENABLE_LAZY_SCHEDULER
#include <atomic>
#include <cstdint>
#include <functional>
#endif
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "pynative/forward/op_graph/forward.h"
#include "pynative/backward/grad.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "mindapi/base/shape_vector.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#endif

#include "pybind11/pybind11.h"
#include "include/frontend/operator/composite/grad_operation.h"
#include "ir/anf.h"
#include "include/fork_utils.h"
#include "include/utils/visible.h"

namespace mindspore::pynative {
namespace py = pybind11;

#ifdef ENABLE_LAZY_SCHEDULER
class LazySchedulerReplayThreadContextGuard;
#endif

class PYNATIVE_EXPORT PyNativeExecutor : public std::enable_shared_from_this<PyNativeExecutor> {
 public:
  static const std::shared_ptr<PyNativeExecutor> &GetInstance() {
    std::lock_guard<std::mutex> i_lock(instance_lock_);
    if (executor_ == nullptr) {
      executor_ = std::shared_ptr<PyNativeExecutor>(new (std::nothrow) PyNativeExecutor());
      MS_EXCEPTION_IF_NULL(executor_);
      Init();
    }
    return executor_;
  }
  ~PyNativeExecutor() = default;
  static void Init();
  PyNativeExecutor(const PyNativeExecutor &) = delete;
  PyNativeExecutor &operator=(const PyNativeExecutor &) = delete;
  static inline const GradExecutorPtr &grad_executor() {
    MS_EXCEPTION_IF_NULL(grad_executor_);
    return grad_executor_;
  }
  static inline const ForwardExecutorPtr &forward_executor() {
    MS_EXCEPTION_IF_NULL(forward_executor_);
    return forward_executor_;
  }
  void StoreAsyncStatus(const PyboostOpRunInfoPtr &op_run_info) const;
  void StoreAsyncStatus(const FrontendOpRunInfoPtr &op_run_info) const;
  // Generate stub tensor and dispatch async task.
  py::object RunOpStub(const py::args &args) const;
  py::object RealRunOp(const py::args &args) const;
#ifdef ENABLE_LAZY_SCHEDULER
  bool RegisterLazySchedulerOpCost(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
                                   const std::vector<std::string> &input_dtypes, double cpu_us, double npu_us) const;
  void ClearLazySchedulerOpCosts() const;
  void MintApiScopeEnter() const;
  void MintApiScopeExit() const;
  static bool IsInMintApiScope();
  bool NeedPrepareLazySchedulerNode() const;
  void PrepareLazySchedulerNode(const PyboostOpRunInfoPtr &op_run_info) const;
  std::shared_ptr<class LazySchedulerReplayHandle> CreateLazySchedulerReplayHandle() const;
  void SetLazySchedulerReplayHandle(const std::shared_ptr<class LazySchedulerReplayHandle> &handle) const;
  static bool IsLazySchedulerReplayCaptureActive() {
    return lazy_scheduler_replay_capture_active_.load(std::memory_order_acquire);
  }
  static uint64_t LazySchedulerReplayGeneration() {
    return lazy_scheduler_replay_generation_.load(std::memory_order_acquire);
  }
  static bool IsCurrentThreadLazySchedulerReplayCapturing();
  static std::shared_ptr<class LazySchedulerReplayHandle> GetCurrentLazySchedulerReplayHandle();
  bool IsLazySchedulerReplayCapturing() const;
  bool IsLazySchedulerReplayGradientCapture() const;
  void RecordLazySchedulerPythonShapeGuard(const tensor::TensorPtr &tensor, int64_t dim, int64_t expected) const;
  void MaybeCaptureLazySchedulerReplayNode(const PyboostOpRunInfoPtr &op_run_info,
                                           const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
                                           const std::function<void()> &set_exception_func) const;
  void EnterLazySchedulerReplayOp(const PyboostOpRunInfoPtr &op_run_info) const;
  void ExitLazySchedulerReplayOp() const noexcept;
  void MaybeCaptureLazySchedulerReplayBackendTask(const std::shared_ptr<runtime::PyBoostDeviceTask> &task) const;
  void MaybeCaptureLazySchedulerReplayBackendTask(const std::shared_ptr<runtime::DeviceOpRunTask> &task) const;
  void MarkLazySchedulerReplayUnsupported(const std::string &reason) const;
  void LazySchedulerScopeEnter(const std::string &scope_key = "") const;
  void LazySchedulerScopeExit(const std::string &scope_key = "") const;
  static bool IsLazySchedulerScopeActive() { return lazy_scheduler_scope_depth_ > 0; }
  bool TryEnqueueLazyTask(const std::shared_ptr<runtime::AsyncTask> &task) const;
#endif
  void SetAsyncForGraph(bool flag) const;
  py::object CallConstantFolding(const py::args &args) const;
  bool grad_flag() const;
  void set_grad_flag(bool flag) const;
  bool enable_grad() const;
  void set_enable_grad(bool enable_grad) const;
  bool RequiresGrad() const;
  void set_py_exe_path(const py::object &py_exe_path) const;
  void set_kernel_build_server_dir(const py::object &kernel_build_server_dir) const;
  void SetHookCellId(const py::object &cell) const;
  void NewGraph(const py::object &obj, const py::args &args) const;
  void EndGraph(const py::object &obj, const py::object &out, const py::args &args) const;
  py::object RunGrad(const prim::GradOperationPtr &grad, const py::object &cell, const py::object &weights,
                     const py::object &grad_position, const py::object &has_aux, const py::args &args) const;
  py::object GradJit(const py::args &args) const;
  py::object CallCustomBprop(const py::object &cell_obj, const py::object &out, const py::args &args) const;
  void set_forward_use_dynamic_shape_process(bool flag) const;
  void SetDynamicInput(const py::object &obj, const py::args &args) const;
  py::object GetDynamicInput(const py::object &actual_input) const;
  bool IsHighOrder() const;
  py::object CheckAlreadyRun(const prim::GradOperationPtr &grad, const py::object &obj, const py::object &weights,
                             const py::object &grad_hash_id, const py::args &args, const py::kwargs &kwargs) const;
  void ClearRes() const;
  // Sync stream
  void Sync() const;
  void SetMixedPrecisionType(const MixedPrecisionType mix_type, bool is_push) const;
  void WorkerJoin();
  void SetJitCompilePhase(const std::string &phase) const;
  void SetIsRunRecompute(bool is_runing_recompute) const;
  void ParentBeforeFork();
  void ChildAfterFork();
  py::object RunSliceOpStub(const std::vector<ValuePtr> &input_v,
                            const std::vector<SliceOpInfoPtr> &slice_op_infos) const;
  void SetCreationType(const py::object &obj, autograd::CreationType creation_type);
  void QueueBackwardFinalCallback(const py::object &callback) const;
#ifdef ENABLE_LAZY_SCHEDULER
  void FlushLazyPendingAll() const;
#endif
  void PushSavedTensorHook(const py::function &pack_hook, const py::function &unpack_hook);
  void PopSavedTensorHook();
  std::optional<std::string> DisableSavedTensorHook(const string &error_msg, bool is_error_on_outer_hook);
  void SetSavedTensorHookDisableErrorMessage(std::optional<std::string> error_msg);
  bool DisableFrontendAndBpropPipeline();
  void EnableFrontendAndBpropPipeline();
  bool IsSavedTensorHookActive();
  int64_t CurrentAutoDiffEngineId();

 private:
#ifdef ENABLE_LAZY_SCHEDULER
  friend class LazySchedulerReplayThreadContextGuard;
#endif
  PyNativeExecutor() = default;
#ifdef ENABLE_LAZY_SCHEDULER
  bool IsLazySchedulerInScope() const;
#endif
  static std::shared_ptr<PyNativeExecutor> executor_;
  static std::mutex instance_lock_;
#ifdef ENABLE_LAZY_SCHEDULER
  static std::recursive_mutex lazy_scheduler_lock_;
  inline static thread_local size_t lazy_scheduler_scope_depth_{0};
  inline static thread_local size_t mint_api_scope_depth_{0};
  inline static thread_local std::shared_ptr<class LazySchedulerReplayHandle> lazy_scheduler_replay_handle_{nullptr};
  // Process-global ownership marker used only to serialize captures and provide
  // a cheap active-capture gate. Worker access to the handle itself is
  // provenance-based through LazySchedulerReplayThreadContextGuard.
  inline static std::shared_ptr<class LazySchedulerReplayHandle> global_capture_handle_{nullptr};
  inline static std::mutex global_capture_handle_mutex_;
  inline static std::atomic<bool> lazy_scheduler_replay_capture_active_{false};
  // ClearRes and fork reinitialization invalidate closures that retain
  // compiler-cache entries, device contexts, or executor-owned descriptors.
  inline static std::atomic<uint64_t> lazy_scheduler_replay_generation_{1};
  struct LazySchedulerReplayOpScopeState {
    PyboostOpRunInfoPtr op_run_info{nullptr};
    std::shared_ptr<class LazySchedulerReplayHandle> replay_handle{nullptr};
  };
  inline static thread_local std::vector<LazySchedulerReplayOpScopeState> lazy_scheduler_replay_op_scope_stack_{};
#endif
  static ForwardExecutorPtr forward_executor_;
  static GradExecutorPtr grad_executor_;
#ifdef ENABLE_LAZY_SCHEDULER
  static std::shared_ptr<class MintLazyScheduler> lazy_scheduler_;
#endif
};

#ifdef ENABLE_LAZY_SCHEDULER
// Propagates capture provenance across the existing asynchronous PyNative
// pipeline without exposing a process-global capture handle to unrelated
// threads. A task stores the current handle when it is dispatched and
// installs it only while that task runs.
class PYNATIVE_EXPORT LazySchedulerReplayThreadContextGuard {
 public:
  explicit LazySchedulerReplayThreadContextGuard(const std::shared_ptr<class LazySchedulerReplayHandle> &handle);
  ~LazySchedulerReplayThreadContextGuard();
  LazySchedulerReplayThreadContextGuard(const LazySchedulerReplayThreadContextGuard &) = delete;
  LazySchedulerReplayThreadContextGuard &operator=(const LazySchedulerReplayThreadContextGuard &) = delete;

 private:
  std::shared_ptr<class LazySchedulerReplayHandle> previous_handle_{nullptr};
  void (*previous_graph_capture_observer_)(void *){nullptr};
  void *previous_graph_capture_context_{nullptr};
  bool active_{false};
};
#endif
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_PYNATIVE_EXECUTE_H_
