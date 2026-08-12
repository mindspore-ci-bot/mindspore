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

#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "pybind11/pybind11.h"
#include "include/utils/visible.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "pynative/lazy_scheduler_symbolic_shape.h"
#include "runtime/pipeline/task/task.h"

namespace mindspore::runtime {
class OpExecutor;
}

namespace mindspore::pynative {
namespace py = pybind11;

class PYNATIVE_EXPORT LazySchedulerReplayHandle : public std::enable_shared_from_this<LazySchedulerReplayHandle> {
 public:
  LazySchedulerReplayHandle() = default;
  ~LazySchedulerReplayHandle() = default;
  LazySchedulerReplayHandle(const LazySchedulerReplayHandle &) = delete;
  LazySchedulerReplayHandle &operator=(const LazySchedulerReplayHandle &) = delete;

  void BeginCapture(const py::tuple &static_args = py::tuple(), const py::dict &static_kwargs = py::dict());
  void CancelCapture();
  void FinishCapture(const py::object &output);
  bool Replay();
  bool IsReplayable() const;
  bool IsCaptured() const;
  bool RequiresBackendReplay() const;
  bool IsGradientCapture() const;
  std::string LastInvalidReason() const;
  py::dict TimingStats(bool log_summary = false) const;
  void ResetTimingStats();

  bool CapturePyBoostTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
                          const std::function<void()> &set_exception_func);
  bool CaptureBackendTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
  bool CaptureBackendTask(const std::shared_ptr<runtime::DeviceOpRunTask> &task);
  void FinalizePyBoostCapture(const PyboostOpRunInfoPtr &op_run_info);
  void RecordPythonShapeGuard(const tensor::TensorPtr &tensor, int64_t dim, int64_t expected);
  void MarkUnsupported(const std::string &reason);

 private:
  enum class State : uint8_t { kIdle = 0, kCapturing, kCaptured, kInvalid };

  struct FrontendTensorBinding {
    uint64_t resource_id{0};
    std::weak_ptr<tensor::Tensor> tensor{};
  };

  struct DeviceTensorBinding {
    uint64_t resource_id{0};
    std::weak_ptr<tensor::Tensor> target{};
    std::weak_ptr<tensor::Tensor> source{};
    tensor::TensorPtr stable_target{nullptr};
    tensor::TensorPtr stable_source{nullptr};
    bool compact{false};
    bool target_required{false};
    bool dynamic_source{true};
  };

  struct DeviceViewOutputBinding {
    uint64_t resource_id{0};
    ShapeVector shape{};
    std::weak_ptr<tensor::Tensor> tensor{};
    tensor::TensorPtr stable_tensor{nullptr};
  };

  struct DeviceViewBinding {
    uint64_t input_resource_id{0};
    std::weak_ptr<tensor::Tensor> input{};
    tensor::TensorPtr stable_input{nullptr};
    std::vector<DeviceViewOutputBinding> outputs{};
    bool dynamic_input{true};
  };

  struct DeviceOutputBinding {
    uint64_t resource_id{0};
    std::weak_ptr<tensor::Tensor> tensor{};
  };

  struct DeviceOutputStubBinding {
    stub::StubNodePtr stub{nullptr};
    std::weak_ptr<tensor::Tensor> tensor{};
  };

  struct ReplayQueueEntry {
    size_t capture_id{SIZE_MAX};
    std::string debug_name{};
    std::shared_ptr<runtime::AsyncTask> frontend_task{nullptr};
    std::vector<std::shared_ptr<runtime::AsyncTask>> backend_tasks{};
    std::vector<ReplayTensorMetadata> input_metadata{};
    std::vector<ReplayTensorMetadata> output_metadata{};
    std::vector<FrontendTensorBinding> frontend_input_bindings{};
    std::vector<stub::StubNodePtr> input_stubs{};
    SymbolicShapeList symbolic_output_shapes{};
    std::vector<stub::StubNodePtr> output_stubs{};
    // Capture-time compiled binding actions. Replay only follows these direct
    // weak references instead of rebuilding tensor lists and resource-map
    // lookups for every backend task on every invocation.
    std::vector<DeviceTensorBinding> device_tensor_bindings{};
    std::vector<DeviceViewBinding> device_view_bindings{};
    std::vector<DeviceOutputBinding> device_output_bindings{};
    std::vector<DeviceOutputStubBinding> device_output_stub_bindings{};
    // A Device view creates its output Tensor wrapper synchronously. Keep the
    // wrapper as a replay descriptor while ReleaseIntermediateResources drops
    // its allocation between executions.
    std::vector<tensor::TensorPtr> retained_view_outputs{};
    // A same-dtype ToDtype fast path can return an alias without submitting a
    // backend task. Capture proves the input/output storage relationship once;
    // replay then treats it as a guarded Device-region identity bridge.
    uint64_t identity_input_resource_id{0};
    uint64_t identity_output_resource_id{0};
    bool device_identity_bridge{false};
    bool backend_shape_specializable{false};
    bool requires_exact_input_shapes{false};
    bool backend_capture_failed{false};
    bool capture_finalized{false};
    // A failed Python shape guard triggers eager replanning. If a replay
    // prefix can mutate caller-visible state, guards behind that prefix must
    // be resolved before any task is dispatched or the mutation runs twice.
    bool has_unscoped_side_effect{false};
    bool writes_mutable_resources{false};
    bool mutates_external_state{false};
    std::unordered_set<uint64_t> mutation_resources{};
  };

  struct ReplayReleaseAction {
    std::vector<uint64_t> resource_ids{};
    std::vector<stub::StubNodePtr> stubs{};

    bool empty() const { return resource_ids.empty() && stubs.empty(); }
  };

  struct DeviceRegionGuard {
    size_t begin{0};
    size_t end{0};
    std::vector<ReplayTensorMetadata> boundary_inputs{};
  };

  struct TimingCounters {
    uint64_t planning_ns{0};
    uint64_t planning_calls{0};
    uint64_t static_guard_ns{0};
    uint64_t static_guard_calls{0};
    uint64_t symbolic_guard_ns{0};
    uint64_t symbolic_guard_calls{0};
    // One guard at the beginning of each maximal contiguous run of entries
    // selected for Device-stage replay.
    uint64_t device_region_guard_ns{0};
    uint64_t device_region_guard_calls{0};
    uint64_t replay_calls{0};
    uint64_t replay_failures{0};
  };

  struct PythonShapeGuard {
    uint64_t resource_id{0};
    // -1 guards rank; non-negative values guard an individual extent.
    int64_t dim{-1};
    int64_t expected{0};
  };

  struct PythonShapePrecheck {
    PythonShapeGuard guard{};
    size_t producer_index{SIZE_MAX};
    size_t output_index{SIZE_MAX};
  };

  struct ReplayRootTensorGuard {
    uint64_t resource_id{0};
    std::string dtype{};
    device::DeviceType device_type{device::DeviceType::kUnknown};
    uint32_t device_id{0};
    bool has_concrete_device{false};
  };

  using ReplayTensorBindings = std::unordered_map<uint64_t, tensor::TensorPtr>;

  bool EnsureOwnerThread();
  void ClearCaptureData();
  void CaptureStaticInputSignature(const py::tuple &static_args, const py::dict &static_kwargs);
  void FlattenOutputStubNodes(const py::object &output, std::vector<stub::StubNodePtr> *captured_output_stubs);
  void CaptureOutputResources(const py::object &output);
  bool BindCapturedOutputStubs();
  bool PublishCapturedOutputs();
  bool ValidateReplayInputs();
  void CompileFrontendIdentityBridges();
  bool ResolveReplayLevels();
  bool BuildDeviceBindingPlans();
  void BuildReplayStageCache(const std::vector<runtime::ReplayTaskStage> &stages);
  void OptimizeDeviceBindingPlans();
  bool ValidateDeviceRegionGuard(const DeviceRegionGuard &region, const ReplayTensorBindings &runtime_tensors);
  bool ReplayCapturedQueue();
  void CaptureStorageAliases();
  bool IsReplayRootResource(uint64_t resource_id) const;
  void BuildReplayRootTensorGuards();
  bool ValidateReplayRootTensorGuards();
  void BuildPythonShapeGuardPlan();
  void BuildLifetimePlan();
  ReplayRuntimeShapes BuildRuntimeShapes() const;
  ReplayTensorBindings BuildRuntimeTensorBindings() const;
  bool RefreshStorageAliases(uint64_t resource_id, const tensor::TensorPtr &tensor,
                             ReplayTensorBindings *runtime_tensors, ReplayRuntimeShapes *runtime_shapes) const;
  bool RefreshFrontendOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                              ReplayRuntimeShapes *runtime_shapes) const;
  bool PrepareFrontendTensorBindings(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool PrepareDeviceTensorBindings(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors);
  bool RefreshDeviceOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                            ReplayRuntimeShapes *runtime_shapes) const;
  bool ValidatePythonShapeGuard(const PythonShapeGuard &guard, const ReplayRuntimeShapes &runtime_shapes);
  bool ValidatePythonRootShapeGuards(const ReplayRuntimeShapes &runtime_shapes);
  bool ValidatePythonShapeGuardsBeforeReplay(const ReplayRuntimeShapes &runtime_shapes,
                                             SymbolicEvaluationCache *evaluation_cache);
  bool ValidatePythonShapeGuards(const ReplayQueueEntry &entry, const ReplayRuntimeShapes &runtime_shapes);
  bool InputMetadataMatches(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool DeviceOutputsAvailable(const ReplayQueueEntry &entry) const;
  bool RebindDeviceOutputs(const ReplayQueueEntry &entry) const;
  runtime::ReplayTaskStage SelectReplayStage(const ReplayQueueEntry &entry, const ReplayRuntimeShapes &runtime_shapes,
                                             const ReplayTensorBindings &runtime_tensors,
                                             SymbolicEvaluationCache *evaluation_cache) const;
  bool DispatchReleaseAction(size_t entry_index, const ReplayTensorBindings &runtime_tensors, bool async,
                             runtime::OpExecutor *executor,
                             const std::shared_ptr<const std::unordered_set<const void *>> &protected_storage_keys,
                             const std::shared_ptr<runtime::PyBoostDeviceTask> &post_run_task = nullptr) const;
  void ReleaseIntermediateResources(bool skip_planned_stubs = false);
  void DisableBackendReplay(const std::string &reason);
  void DisableFrontendReplay(const std::string &reason);
  bool HasFrontendReplayEntries() const;
  bool HasBackendReplayEntries() const;
  bool AnyReplayTierAvailable() const;
  bool ExecutorGenerationMatches() const;
  void DiscardIncompletePyBoostBackendCapture(ReplayQueueEntry &entry);
  void RefreshLastInvalidReason();

  State state_{State::kIdle};
  // Backend tasks may arrive on a pipeline worker after the frontend capture
  // call returns.  Keep a lock-free gate so replay-generated tasks can avoid
  // re-entering the capture mutex while the owner thread waits for them.
  std::atomic<bool> capture_open_{false};
  // Customized PyBoost implementations cannot be speculatively re-entered
  // while a pynative gradient tape is being built. This flag is published
  // before their asynchronous device dispatch runs.
  std::atomic<bool> gradient_capture_{false};
  bool frontend_replay_available_{false};
  bool backend_replay_available_{false};
  std::vector<ReplayQueueEntry> replay_queue_{};
  std::vector<runtime::ReplayTaskStage> cached_replay_stages_{};
  std::vector<DeviceRegionGuard> cached_device_regions_{};
  std::vector<size_t> cached_device_region_by_entry_{};
  std::vector<stub::StubNodePtr> captured_output_stubs_{};
  std::vector<py::object> captured_output_tensor_objects_{};
  std::vector<uint64_t> captured_output_resource_order_{};
  py::tuple static_args_{};
  py::dict static_kwargs_{};
  std::vector<ShapeVector> static_input_shapes_{};
  std::vector<std::string> static_input_dtypes_{};
  std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> tensor_refs_{};
  // Replay mutates these bindings only when a Frontend boundary or alias
  // publishes a different descriptor. Keeping the hash tables plan-owned
  // avoids rebuilding them from every weak Tensor reference per invocation.
  ReplayTensorBindings runtime_tensors_{};
  ReplayRuntimeShapes runtime_shapes_{};
  // Inputs with no producer in the captured queue are replay roots (explicit
  // arguments, parameters, or implicit scalar tensors). Compact task
  // descriptors must not be their only owner.
  std::unordered_map<uint64_t, tensor::TensorPtr> external_input_tensors_{};
  std::unordered_map<uint64_t, tensor::TensorPtr> produced_tensor_descriptors_{};
  std::unordered_set<uint64_t> captured_produced_resource_ids_{};
  std::unordered_map<uint64_t, std::vector<uint64_t>> storage_aliases_{};
  std::vector<ReplayReleaseAction> release_after_entry_{};
  std::unordered_set<const stub::StubNode *> planned_release_stubs_{};
  std::unordered_set<uint64_t> protected_lifetime_resource_ids_{};
  std::unordered_set<uint64_t> static_input_resource_ids_{};
  std::unordered_set<uint64_t> captured_output_resource_ids_{};
  std::vector<PythonShapeGuard> python_shape_guards_{};
  std::unordered_map<uint64_t, std::vector<PythonShapeGuard>> python_shape_guards_by_resource_{};
  std::vector<PythonShapeGuard> python_root_shape_guards_{};
  std::vector<PythonShapePrecheck> python_shape_prechecks_{};
  std::vector<ReplayRootTensorGuard> replay_root_tensor_guards_{};
  uint64_t executor_generation_{0};
  device::DeviceType captured_device_target_{device::DeviceType::kUnknown};
  std::thread::id owner_thread_{};
  bool requires_backend_replay_{false};
  bool replay_observable_mutation_dispatched_{false};
  std::string frontend_unavailable_reason_{};
  std::string backend_unavailable_reason_{};
  std::string last_invalid_reason_{};
  TimingCounters timing_counters_{};
  mutable std::recursive_mutex mutex_{};
};
}  // namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_
