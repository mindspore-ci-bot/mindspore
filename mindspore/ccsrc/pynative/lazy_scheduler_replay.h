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
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "pybind11/pybind11.h"
#include "include/utils/visible.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "pynative/lazy_scheduler_aclgraph_strategy.h"
#include "pynative/lazy_scheduler_symbolic_shape.h"
#include "pynative/lazy_scheduler_symint.h"
#include "pynative/lazy_scheduler_reorder_strategy.h"
#include "pynative/replay_task.h"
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
  py::dict AclGraphStats() const;
  py::dict PlanStats() const;
  size_t EstimatedPlanBytes() const;
  size_t EstimatedPinnedDeviceBytes() const;
  bool HasStableReplayFootprint() const;
  bool HasStableAclGraphFootprint() const;
  void ResetTimingStats();
  void SetAclGraphLoweringEnabled(bool enabled) { enable_aclgraph_lowering_ = enabled; }
  bool IsAclGraphLoweringEnabled() const { return enable_aclgraph_lowering_; }
  void SetReplayOrderOverride(const std::vector<size_t> &order);
  void SetRetainDeviceBuffers(bool enabled);
  void SetInlineDeviceDispatch(bool enabled);
  void SetStreamedDeviceDispatch(bool enabled);
  void SetReplayReorderEnabled(bool enabled, size_t window_size) {
    replay_reorder_enabled_ = enabled;
    replay_reorder_window_ = window_size;
  }
  void SetPlanCacheBudget(size_t budget_bytes, size_t captured_output_bytes) {
    plan_cache_budget_bytes_ = budget_bytes;
    captured_output_bytes_ = captured_output_bytes;
  }
  void SetCompatibleFrontendReplayEnabled(bool enabled) { enable_compatible_frontend_replay_ = enabled; }
  bool IsCompatibleFrontendReplayEnabled() const { return enable_compatible_frontend_replay_; }
  void SetFrontendReplayOnly(bool enabled) { frontend_replay_only_ = enabled; }
  void SetSymIntEnabled(bool enabled) { symint_enabled_ = enabled; }
  bool IsSymIntEnabled() const { return symint_enabled_; }
  uint64_t RegisterSymIntTensor(const py::object &tensor);
  void RecordSymIntGuard(const py::tuple &records, int64_t expected);
  const ReplaySymIntBindings::Sources &symint_sources() const { return symint_sources_; }

  bool CapturePyBoostTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
                          const std::function<void()> &set_exception_func);
  bool CaptureLegacyFrontendTask(const FrontendOpRunInfoPtr &op_run_info,
                                 const std::function<void(const FrontendOpRunInfoPtr &)> &run_func);
  bool CaptureBackendTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
  bool CaptureBackendTask(const std::shared_ptr<runtime::DeviceOpRunTask> &task);
  void FinalizePyBoostCapture(const PyboostOpRunInfoPtr &op_run_info);
  void MarkFrontendIdentity(const PyboostOpRunInfoPtr &op_run_info, uint64_t input_resource);
  void RecordPythonShapeGuard(const tensor::TensorPtr &tensor, int64_t dim, int64_t expected);
  void MarkBackendUnsupported(const std::string &reason);
  void MarkUnsupported(const std::string &reason);

 private:
  friend class DetachedFrontendTemplate;
  friend class DetachedSpecialization;
  friend void RecordDetachedFrontendFactory(const PyboostOpRunInfoPtr &, DetachedFrontendFactory);
  void AppendReorderPlanStats(const py::dict &result) const;
  py::list LargeExternalTensorStats() const;
  void AppendReplayStateStats(const py::dict &result) const;
  void AbortOutputCapture(const std::exception &error);
  void AdoptCapturedOutputStorage();
  void ResolveCapturedOutputMetadata(const py::object &output);
  bool FinalizeReplayAvailability();
  void BindSymIntBackendSources();
  using BackendDispatchMetadata = runtime::PyBoostDeviceTask::PyBoostDispatchMeta;
  void RememberCaptureAddresses(const BackendDispatchMetadata &original, const BackendDispatchMetadata &persistent);
  void AdoptLiveCaptureAddresses();
  bool BuildCapturedReplayPlans();
  void CompileReplaySchedule();
  void CompileDeviceBufferRetention();
  bool retain_device_buffers_requested_{false};
  bool retained_device_buffers_active_{false};
  bool retained_no_release_actions_{false};
  bool inline_device_dispatch_requested_{false};
  bool streamed_device_dispatch_requested_{false};
  size_t retained_device_buffer_bytes_{0};
  std::vector<uint64_t> retained_device_resources_{};
  std::string retained_device_buffer_reason_{};
  bool replay_reorder_enabled_{false};
  size_t replay_reorder_window_{64};
  std::vector<size_t> replay_order_override_{};
  ReplayScheduleResult replay_schedule_{};
  std::vector<ReplayScheduleNode> replay_schedule_nodes_{};
  std::string replay_reorder_reason_{};
  bool ValidateSymIntGuards(size_t boundary);
  struct SymIntGuard {
    ReplaySymIntExpr expression;
    int64_t expected;
  };
  bool symint_enabled_{false};
  ReplaySymIntBindings::Sources symint_sources_;
  std::unordered_map<size_t, std::vector<SymIntGuard>> symint_guards_;
  std::unordered_set<const stub::StubNode *> symint_retained_stubs_;
  std::unordered_set<size_t> symint_frontend_entries_;
  enum class State : uint8_t { kIdle = 0, kCapturing, kCaptured, kInvalid };

  struct FrontendTensorBinding {
    uint64_t resource_id{0};
    std::weak_ptr<tensor::Tensor> tensor{};
    stub::StubNodePtr replay_source{nullptr};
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
    bool async_rebind_safe{false};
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
    TypeId exact_dtype{kTypeUnknown};
  };

  struct ReplayQueueEntry {
    bool HasSideEffects() const {
      return has_unscoped_side_effect || writes_mutable_resources || mutates_external_state;
    }

    size_t capture_id{SIZE_MAX};
    std::string op_name{};
    std::shared_ptr<runtime::AsyncTask> frontend_task{nullptr};
    std::vector<std::shared_ptr<runtime::AsyncTask>> backend_tasks{};
    std::vector<ReplayTensorMetadata> input_metadata{};
    std::vector<ReplayTensorMetadata> output_metadata{};
    std::vector<FrontendTensorBinding> frontend_input_bindings{};
    std::vector<stub::StubNodePtr> input_stubs{};
    std::shared_ptr<ReplaySymIntBindings> symint_bindings{nullptr};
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
    bool shape_invariant_identity{false};
    bool backend_shape_specializable{false};
    bool backend_capture_failed{false};
    bool capture_finalized{false};
    // A failed Python shape guard triggers eager replanning. If a replay
    // prefix can mutate caller-visible state, guards behind that prefix must
    // be resolved before any task is dispatched or the mutation runs twice.
    bool has_unscoped_side_effect{false};
    bool writes_mutable_resources{false};
    bool mutates_external_state{false};
    std::unordered_set<uint64_t> mutation_resources{};
    // Representative host/device costs captured from the same signature used
    // by the gap-guided scheduler. ACLGraph planning is conservative when a
    // profile is absent.
    bool profile_known{false};
    bool profile_is_representative{false};
    bool profile_is_view_only{false};
    bool profile_is_transparent_bridge{false};
    bool profile_is_conservative_connector{false};
    double device_replay_host_us{0.0};
    double device_us{0.0};
  };

  static bool IsReadOnlyEmbeddingEntry(const ReplayQueueEntry &entry);
  void PublishCapturedBackendOutputs(const ReplayQueueEntry &entry);
  void ReleaseIntraOpCapturedInputs(const ReplayQueueEntry &entry);
  static bool RequiresFrontendFallback(const ReplayQueueEntry &entry);
  void BindLegacyFrontendInput(const ValuePtr &value, ReplayQueueEntry *entry);
  static bool IsLegacyFrontendReplayPrimitive(const PrimitivePtr &prim);
  void CaptureLegacyBackendMetadata(const session::BackendOpRunInfoPtr &op_run_info,
                                    const std::shared_ptr<runtime::DeviceOpRunTask> &persistent_task,
                                    ReplayQueueEntry *entry);
  void CaptureFrontendBindings(const PyboostOpRunInfoPtr &op_run_info, ReplayQueueEntry *entry);
  bool RejectBackendCapture(size_t capture_id, bool can_upgrade_frontend, const std::string &reason);
  bool CaptureBackendDeviceTarget(const PyboostOpRunInfoPtr &op_run_info, size_t capture_id, bool can_upgrade_frontend);
  void RetainExternalBackendInputs(const BackendDispatchMetadata &dispatch_meta);
  static void CaptureBackendEffects(const BackendDispatchMetadata &dispatch_meta, ReplayQueueEntry *entry);
  static void RetainBackendViewOutputs(const BackendDispatchMetadata &persistent_dispatch_meta,
                                       ReplayQueueEntry *entry);
  bool AttachBackendTaskToFrontendEntry(size_t capture_id, const BackendDispatchMetadata &dispatch_meta,
                                        const std::shared_ptr<runtime::PyBoostDeviceTask> &persistent_task);
  bool CaptureStandaloneBackendEntry(const PyboostOpRunInfoPtr &op_run_info,
                                     const PyboostLazySchedulerMetadata *lazy_metadata,
                                     const BackendDispatchMetadata &dispatch_meta,
                                     const std::shared_ptr<runtime::PyBoostDeviceTask> &persistent_task);

  bool CollectRetainedOutput(const ReplayTensorMetadata &output, std::unordered_map<uint64_t, size_t> *group_bytes,
                             std::unordered_set<uint64_t> *resources);
  static bool SupportsBufferRetention(const BackendDispatchMetadata &meta);
  struct ReplayEntryResources {
    std::unordered_set<uint64_t> inputs;
    std::unordered_set<uint64_t> outputs;
  };
  struct ReplayDependencyState {
    std::unordered_map<uint64_t, size_t> logical_producers;
    std::unordered_map<uint64_t, size_t> last_writer;
    std::unordered_map<uint64_t, std::unordered_set<size_t>> readers;
  };
  uint64_t StorageAliasGroup(uint64_t resource) const;
  ReplayScheduleNode BuildReplayScheduleNode(const ReplayQueueEntry &entry) const;
  static ReplayEntryResources CollectReplayEntryResources(const ReplayQueueEntry &entry, ReplayScheduleNode *node);
  void AppendReplayDependencies(const ReplayQueueEntry &entry, const ReplayEntryResources &resources, size_t index,
                                ReplayDependencyState *dependencies, ReplayScheduleNode node);

  void ApplyDeviceBufferRetention(const std::unordered_set<uint64_t> &resources, size_t candidate_bytes);
  using OutputProducerList = std::vector<std::pair<tensor::TensorPtr, stub::StubNodePtr>>;
  struct CapturedOutputProducers {
    std::unordered_map<uint64_t, stub::StubNodePtr> stubs;
    std::unordered_set<uint64_t> direct_ids;
    std::vector<tensor::TensorPtr> direct_values;
    OutputProducerList aliased_values;
  };
  CapturedOutputProducers CollectCapturedOutputProducers() const;
  static std::unordered_map<uint64_t, tensor::TensorPtr> CollectFrontendInputTensors(const ReplayQueueEntry &entry);
  static tensor::TensorPtr FindIdentityInput(const ReplayQueueEntry &entry,
                                             const std::unordered_map<uint64_t, tensor::TensorPtr> &unique_inputs,
                                             const tensor::TensorPtr &output);

  OutputProducerList CollectProducerStubValues() const;
  tensor::TensorPtr FindCapturedTensor(uint64_t resource_id) const;
  bool RejectDeviceBinding(const ReplayQueueEntry &entry, const std::string &detail);
  bool AppendDeviceTensorBinding(ReplayQueueEntry *entry, uint64_t resource_id, const tensor::TensorPtr &target,
                                 bool compact, bool target_required);
  bool BuildLegacyTaskBindings(ReplayQueueEntry *entry,
                               const std::shared_ptr<runtime::DeviceOpRunTask> &device_op_task);
  bool BuildPyBoostTaskBindings(ReplayQueueEntry *entry, const BackendDispatchMetadata &dispatch_meta,
                                std::unordered_set<uint64_t> *output_resources);
  bool BuildEntryOutputBindings(ReplayQueueEntry *entry, std::unordered_set<uint64_t> *output_resources);

  void OptimizeDeviceTensorBinding(DeviceTensorBinding *binding, const std::unordered_set<uint64_t> &frontend_resources,
                                   const std::unordered_set<const tensor::Tensor *> &ambiguous_targets);
  using StorageAliasEdges = std::unordered_map<uint64_t, std::unordered_set<uint64_t>>;
  using StoragePointerGroups = std::unordered_map<const void *, std::vector<uint64_t>>;
  void RegisterFrontendInputTensors();
  static void LinkStorageAlias(StorageAliasEdges *alias_edges, uint64_t lhs, uint64_t rhs);
  void AddViewStorageAliases(StorageAliasEdges *alias_edges) const;
  StoragePointerGroups CollectInplaceStoragePointers() const;
  void BuildStorageAliasComponents(StorageAliasEdges *alias_edges);

  struct LifetimeResourceState {
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> group_members;
    std::unordered_set<uint64_t> produced_groups;
    std::unordered_set<uint64_t> protected_groups;
    std::unordered_map<uint64_t, size_t> last_use;
  };
  struct StubLifetimeState {
    std::unordered_set<const stub::StubNode *> final_outputs;
    std::unordered_map<const stub::StubNode *, size_t> producers;
    std::unordered_map<const stub::StubNode *, stub::StubNodePtr> references;
    std::unordered_set<const stub::StubNode *> ambiguous;
    std::unordered_map<const stub::StubNode *, size_t> last_use;
  };
  void RememberLifetimeResource(LifetimeResourceState *state, uint64_t resource_id) const;
  void SeedLifetimeResourceGroups(LifetimeResourceState *state) const;
  void CollectStubLifetimeResources(const std::vector<stub::StubNodePtr> &stubs,
                                    std::unordered_set<uint64_t> *resources, LifetimeResourceState *state);
  ReplayEntryResources CollectEntryLifetimeResources(const ReplayQueueEntry &entry, LifetimeResourceState *state);
  void RecordEntryLastUses(const ReplayEntryResources &entry_resources, size_t entry_index,
                           LifetimeResourceState *state) const;
  void ProtectLifetimeRoots(LifetimeResourceState *state);
  void CompileStorageReleaseActions(const LifetimeResourceState &state);
  StubLifetimeState CollectStubLifetimeState() const;
  void CompileStubReleaseActions(const StubLifetimeState &state);

  struct IntermediateReleaseState {
    std::unordered_set<const stub::StubNode *> final_output_stubs;
    std::unordered_set<const void *> protected_address_objects;
    std::unordered_set<const void *> protected_device_pointers;
    std::unordered_set<const void *> protected_memory;
    std::vector<tensor::TensorPtr> intermediate_tensors;
  };
  static void ProtectReleaseTensor(const tensor::TensorPtr &tensor, IntermediateReleaseState *state);
  void ProtectCapturedStorage(IntermediateReleaseState *state) const;
  void ProtectExternalReplayInputs(IntermediateReleaseState *state) const;
  void AppendBackendIntermediateTensors(const std::shared_ptr<runtime::AsyncTask> &backend_task,
                                        std::vector<tensor::TensorPtr> *intermediate_tensors) const;
  void CollectIntermediateTensorOwners(IntermediateReleaseState *state, bool skip_planned_stubs) const;
  static std::vector<tensor::TensorPtr> FilterProtectedIntermediates(const IntermediateReleaseState &state);

  struct FrontendStubPlanState {
    std::unordered_set<const stub::StubNode *> all_outputs;
    std::unordered_set<const stub::StubNode *> produced_stubs;
    std::unordered_set<uint64_t> produced_resources;
    std::unordered_set<uint64_t> roots;
    std::unordered_map<uint64_t, stub::StubNodePtr> source_stubs;
    std::unordered_map<const stub::StubNode *, size_t> last_use;
    std::unordered_map<const stub::StubNode *, stub::StubNodePtr> stub_refs;
  };
  bool CollectFrontendOutputStubs(FrontendStubPlanState *state);
  bool RecordFrontendStubInputs(ReplayQueueEntry *entry, size_t entry_index, FrontendStubPlanState *state);
  bool RecordFrontendStubOutputs(const ReplayQueueEntry &entry, size_t entry_index, FrontendStubPlanState *state);
  bool BindFrontendStubFinalOutputs(const FrontendStubPlanState &state);
  void CompileFrontendStubReleases(const FrontendStubPlanState &state);

  using FrontendSourceBindings = std::unordered_map<const tensor::Tensor *, std::weak_ptr<tensor::Tensor>>;
  using PendingFrontendBindings = std::vector<std::pair<tensor::TensorPtr, tensor::TensorPtr>>;
  void ClearMaterializedFrontendInputs() const;
  bool CollectFrontendRebindings(const ReplayQueueEntry &entry, FrontendSourceBindings *bound_sources,
                                 PendingFrontendBindings *pending_bindings);
  void ClearFrontendStubValues() const;
  bool ValidateFrontendOutputShapeGuards(const ReplayQueueEntry &entry);
  bool PublishFrontendStubOutputs();

  struct ReplayReleasePayload {
    std::vector<tensor::TensorPtr> tensors{};
    std::vector<stub::StubNodePtr> stubs{};
  };

  struct ReleaseBatchCounters {
    std::atomic<uint64_t> launches{0};
    std::atomic<uint64_t> actions{0};
  };

  struct ReplayReleaseAction {
    std::vector<uint64_t> resource_ids{};
    std::vector<stub::StubNodePtr> stubs{};
    std::shared_ptr<const ReplayReleasePayload> compiled_payload{nullptr};

    bool empty() const { return resource_ids.empty() && stubs.empty(); }
  };

  struct DeviceRegionGuard {
    size_t begin{0};
    size_t end{0};
    std::vector<ReplayTensorMetadata> boundary_inputs{};
    std::vector<TypeId> exact_dtypes{};
  };

  struct AclGraphBoundaryPointer {
    uint64_t resource_id{0};
    const void *address_object{nullptr};
    const void *device_pointer{nullptr};
    const void *memory{nullptr};
  };

  // Immutable descriptors after a pure whole-graph capture has materialized.
  // Guard direct Tensor references, including private composite/view outputs,
  // instead of rebuilding bindings and alias maps for every operator.
  struct AclGraphTensorGuard {
    tensor::TensorPtr tensor{nullptr};
    ShapeVector shape{};
    TypeId dtype{kTypeUnknown};
    const void *address{nullptr};
    const void *device_pointer{nullptr};
    const void *memory{nullptr};
    size_t bytes{0};
    device::DeviceType device_type{device::DeviceType::kUnknown};
    std::optional<TensorStorageInfo> storage{};
  };

  using AclGraphTensorGuards = std::vector<AclGraphTensorGuard>;

  struct AclGraphRegion {
    AclGraphRegion() = default;
    AclGraphRegion(AclGraphRegion &&) noexcept = default;
    AclGraphRegion &operator=(AclGraphRegion &&) noexcept = default;
    AclGraphRegion(const AclGraphRegion &) = delete;
    AclGraphRegion &operator=(const AclGraphRegion &) = delete;
    // Destroy/synchronize the recorded graph before its arena owners.
    ~AclGraphRegion() { task.reset(); }
    size_t begin{0};
    size_t end{0};
    std::shared_ptr<AclGraphReplayTask> task{nullptr};
    AclGraphRegionDecision decision{};
    std::vector<uint64_t> boundary_resource_ids{};
    std::vector<AclGraphBoundaryPointer> recorded_boundary_pointers{};
    std::vector<AclGraphTensorGuard> tensor_guards{};
    bool fast_replay_ready{false};
    bool fast_replay_compile_attempted{false};
    std::vector<uint64_t> reuse_resources{};
    std::vector<AclGraphBufferLifetime> reuse_lifetimes{};
    std::vector<device::DeviceAddressPtr> arena_owners{};
    std::vector<std::pair<device::DeviceAddressPtr, DevicePointerPtr>> arena_bindings{};
    size_t arena_original_bytes{0};
    size_t arena_bytes{0};
    bool arena_attempted{false};
    std::string arena_reason{};
    bool active{true};
  };

  struct TimingCounters {
    uint64_t inline_device_replay_calls{0};
    uint64_t retained_buffer_replay_calls{0};
    uint64_t aclgraph_binding_ns{0};
    uint64_t aclgraph_pointer_guard_ns{0};
    uint64_t aclgraph_output_refresh_ns{0};
    uint64_t aclgraph_fast_replay_calls{0};
    uint64_t aclgraph_fast_guard_misses{0};
    uint64_t reordered_replay_calls{0};
    uint64_t planning_ns{0};
    uint64_t planning_calls{0};
    uint64_t static_guard_ns{0};
    uint64_t static_guard_calls{0};
    uint64_t symbolic_guard_ns{0};
    uint64_t symbolic_guard_calls{0};
    // Paper-aligned proxy: one guard at the beginning of each maximal
    // contiguous run of entries selected for Device-stage replay.
    uint64_t device_region_guard_ns{0};
    uint64_t device_region_guard_calls{0};
    uint64_t replay_calls{0};
    uint64_t backend_batch_replay_calls{0};
    uint64_t backend_batch_submissions{0};
    uint64_t compiled_release_hits{0};
    uint64_t async_binding_copies{0};
    uint64_t legacy_edge_cleanup_entries{0};
    uint64_t replay_setup_ns{0};
    uint64_t storage_protection_builds{0};
    uint64_t storage_protection_resources{0};
    uint64_t storage_protection_ns{0};
    uint64_t replay_binding_ns{0};
    uint64_t replay_output_rebind_ns{0};
    uint64_t replay_tensor_bind_ns{0};
    uint64_t replay_view_bind_ns{0};
    std::unordered_map<std::string, uint64_t> binding_op_ns{};
    uint64_t replay_release_setup_ns{0};
    uint64_t replay_submit_ns{0};
    uint64_t replay_output_check_ns{0};
    uint64_t replay_drain_ns{0};
    uint64_t replay_failures{0};
    uint64_t frontend_replay_entries{0};
    uint64_t device_replay_entries{0};
    uint64_t aclgraph_planning_ns{0};
    uint64_t aclgraph_planning_calls{0};
    uint64_t aclgraph_execute_ns{0};
    uint64_t aclgraph_execute_calls{0};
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

  using ReplayTensorBindings = std::unordered_map<uint64_t, tensor::TensorPtr>;

  struct RootDeviceGuard {
    tensor::TensorPtr tensor{nullptr};
    device::DeviceType device_type{device::DeviceType::kUnknown};
    uint32_t device_id{0};
  };

  bool EnsureOwnerThread();
  void ClearCaptureData();
  void CaptureStaticInputSignature(const py::tuple &static_args, const py::dict &static_kwargs);
  void FlattenOutputStubNodes(const py::object &output, std::vector<stub::StubNodePtr> *captured_output_stubs);
  void CaptureOutputResources(const py::object &output);
  bool BindCapturedOutputStubs();
  bool PublishCapturedOutputs();
  bool ValidateReplayInputs();
  void CompileRootDeviceGuards();
  void CompileFrontendIdentityBridges();
  bool ResolveReplayLevels();
  bool BuildDeviceBindingPlans();
  void BuildReplayStageCache(const std::vector<runtime::ReplayTaskStage> &stages);
  void PrecompileDeviceReplayStages();
  void CompileDeviceReleasePayloads();
  void CompileDeviceRegionDtypeGuards();
  void BuildAclGraphRegionCache();
  bool PrepareAclGraphBindings(AclGraphRegion *region, ReplayTensorBindings *runtime_tensors);
  bool CollectAclGraphReusableBuffers(const AclGraphRegion *region, std::vector<device::DeviceAddressPtr> *addresses,
                                      std::vector<AclGraphBufferLifetime> *buffers) const;
  void InstallAclGraphArena(AclGraphRegion *region, const AclGraphBufferReusePlan &plan,
                            const std::vector<device::DeviceAddressPtr> &addresses);
  bool CanCompileWholeAclGraphReplay() const;
  bool HasDirectAclGraphTasks() const;
  static void AppendAclGraphTensorGuard(const tensor::TensorPtr &tensor, std::vector<AclGraphTensorGuard> *guards,
                                        std::unordered_set<const tensor::Tensor *> *seen);
  AclGraphTensorGuards CollectAclGraphTensorGuards() const;
  static bool ValidateAclGraphTensorGuard(const AclGraphTensorGuard &guard);
  static bool HasConsistentIdentityBridge(const ReplayQueueEntry &entry);
  static std::string LegacyTaskAclGraphRejectReason(const std::shared_ptr<runtime::DeviceOpRunTask> &device_op_task,
                                                    const std::string &op_name);
  static std::string PyBoostTaskAclGraphRejectReason(const BackendDispatchMetadata &meta, const std::string &op_name);
  void PopulateAclGraphProfileCosts();
  void CaptureAclGraphRegionPointers(AclGraphRegion *region) const;
  bool CanReuseAclGraphMemory(size_t begin, size_t end, size_t candidate_pinned_device_bytes) const;
  void CaptureAclGraphReuseLifetimes(AclGraphRegion *region, size_t candidate_pinned_device_bytes) const;
  void ConsiderAclGraphRegion(size_t begin, size_t end, const AclGraphCostModel &cost_model,
                              std::unordered_set<uint64_t> *pinned_resources, size_t *pinned_device_bytes);
  std::string AclGraphRejectReason(const ReplayQueueEntry &entry) const;
  bool ValidateAclGraphBoundaryPointers(AclGraphRegion *region, const ReplayTensorBindings &runtime_tensors);
  void ProtectAclGraphRegionResources(const AclGraphRegion &region);
  void PrepareAclGraphMemoryReuse(AclGraphRegion *region);
  void DisableAclGraphRegion(AclGraphRegion *region, const std::string &reason);
  void CompileWholeAclGraphReplay();
  std::optional<bool> ReplayWholeAclGraph();
  bool ReplayAclGraphRegion(AclGraphRegion *region, ReplayTensorBindings *runtime_tensors,
                            ReplayRuntimeShapes *runtime_shapes, bool *has_pending_backend_tasks);
  void OptimizeDeviceBindingPlans();
  bool ValidateDeviceRegionGuard(const DeviceRegionGuard &region, const ReplayTensorBindings &runtime_tensors);
  using ReplayStorageProtection = std::shared_ptr<const std::unordered_set<const void *>>;
  struct ReplayExecutionState {
    runtime::OpExecutor *executor{nullptr};
    bool profile_phases{false};
    bool batch_backend{false};
    bool need_sync{false};
    bool inline_backend{false};
    bool has_pending_backend_tasks{false};
    size_t backend_batch_tasks{64};
    bool first_streamed_entry{false};
    std::vector<std::shared_ptr<runtime::AsyncTask>> pending_batch;
    bool use_cached_stages{false};
    bool collect_observed_stages{false};
    std::vector<runtime::ReplayTaskStage> observed_stages;
    bool previous_entry_selected_device{false};
  };
  static void ExecuteBackendReplayBatch(std::vector<std::shared_ptr<runtime::AsyncTask>> *tasks,
                                        const std::shared_ptr<ReleaseBatchCounters> &counters);
  void FlushReplayBackendBatch(ReplayExecutionState *state);
  void InitializeReplayExecution(ReplayExecutionState *state, bool batch_backend, bool profile_phases) const;
  bool ValidateCachedReplayRegion(size_t entry_index, ReplayExecutionState *state);
  bool ResolveReplayEntryStage(size_t entry_index, ReplayExecutionState *state,
                               SymbolicEvaluationCache *evaluation_cache, runtime::ReplayTaskStage *stage);
  bool RejectReplayEntry(const ReplayQueueEntry &entry, SymbolicEvaluationCache *evaluation_cache);
  std::optional<bool> TryReplayAclGraphEntry(size_t *entry_index, runtime::ReplayTaskStage selected_stage,
                                             ReplayExecutionState *state);
  bool ReplayFrontendEntry(size_t entry_index, ReplayExecutionState *state,
                           const ReplayStorageProtection &protected_storage_keys);
  bool PrepareReplayDeviceEntry(const ReplayQueueEntry &entry, ReplayExecutionState *state);
  bool SubmitReplayBackendTasks(const ReplayQueueEntry &entry, ReplayExecutionState *state);
  bool RefreshReplayDeviceEntry(size_t entry_index, ReplayExecutionState *state);
  void CompleteReplayDeviceRelease(size_t entry_index, ReplayExecutionState *state,
                                   const ReplayStorageProtection &protected_storage_keys, bool release_async,
                                   bool release_dispatched);
  bool ReplayDeviceEntry(size_t entry_index, ReplayExecutionState *state,
                         const ReplayStorageProtection &protected_storage_keys);
  bool ReplayQueueEntries(ReplayExecutionState *state, SymbolicEvaluationCache *evaluation_cache,
                          ReplayStorageProtection *protected_storage_keys);
  bool FinishReplayExecution(ReplayExecutionState *state);
  bool ReplayCapturedQueue(bool batch_backend = false);
  void CaptureStorageAliases();
  bool IsReplayRootResource(uint64_t resource_id) const;
  void BuildPythonShapeGuardPlan();
  void BuildLifetimePlan();
  void CompileFrontendStubReplay();
  bool ReplayFrontendStubs();
  ReplayRuntimeShapes BuildRuntimeShapes() const;
  ReplayTensorBindings BuildRuntimeTensorBindings() const;
  bool RefreshStorageAliases(uint64_t resource_id, const tensor::TensorPtr &tensor,
                             ReplayTensorBindings *runtime_tensors, ReplayRuntimeShapes *runtime_shapes) const;
  bool RefreshFrontendOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                              ReplayRuntimeShapes *runtime_shapes) const;
  bool PrepareFrontendTensorBindings(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool RejectRuntimeBinding(const ReplayQueueEntry &entry, const std::string &detail);
  bool NeedsDeviceTensorCopy(const tensor::TensorPtr &target, const tensor::TensorPtr &source) const;
  void CopyDeviceTensor(const tensor::TensorPtr &target, const tensor::TensorPtr &source, bool allow_async_rebind);
  bool PrepareTensorBinding(const ReplayQueueEntry &entry, const DeviceTensorBinding &binding,
                            ReplayTensorBindings *runtime_tensors, bool allow_async_rebind);
  bool PrepareViewBindings(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors);
  bool PrepareDeviceTensorBindings(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                                   bool allow_async_rebind = false);
  std::shared_ptr<const std::unordered_set<const void *>> BuildReplayStorageProtection();
  bool RefreshDeviceOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                            ReplayRuntimeShapes *runtime_shapes) const;
  bool ValidatePythonShapeGuard(const PythonShapeGuard &guard, const ReplayRuntimeShapes &runtime_shapes);
  bool ValidatePythonRootShapeGuards(const ReplayRuntimeShapes &runtime_shapes);
  bool ValidatePythonShapeGuardsBeforeReplay(const ReplayRuntimeShapes &runtime_shapes,
                                             SymbolicEvaluationCache *evaluation_cache);
  bool ValidatePythonShapeGuards(const ReplayQueueEntry &entry, const ReplayRuntimeShapes &runtime_shapes);
  bool InputDtypesMatch(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool DeviceOutputsAvailable(const ReplayQueueEntry &entry) const;
  bool RebindDeviceOutputs(const ReplayQueueEntry &entry) const;
  runtime::ReplayTaskStage SelectReplayStage(const ReplayQueueEntry &entry, const ReplayRuntimeShapes &runtime_shapes,
                                             const ReplayTensorBindings &runtime_tensors,
                                             SymbolicEvaluationCache *evaluation_cache) const;
  bool DispatchReleaseAction(size_t entry_index, const ReplayTensorBindings &runtime_tensors, bool async,
                             runtime::OpExecutor *executor,
                             const std::shared_ptr<const std::unordered_set<const void *>> &protected_storage_keys,
                             const std::shared_ptr<runtime::PyBoostDeviceTask> &post_run_task = nullptr);
  void ReleaseIntermediateResources(bool skip_planned_stubs = false);
  void DisableBackendReplay(const std::string &reason);
  void DisableFrontendReplay(const std::string &reason);
  bool HasFrontendReplayEntries() const;
  bool HasBackendReplayEntries() const;
  bool AnyReplayTierAvailable() const;
  size_t EstimatePlanStructureBytes() const;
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
  std::vector<std::shared_ptr<runtime::DeviceOpRunTask>> legacy_edge_cleanup_tasks_{};
  std::vector<runtime::ReplayTaskStage> cached_replay_stages_{};
  std::vector<DeviceRegionGuard> cached_device_regions_{};
  std::vector<size_t> cached_device_region_by_entry_{};
  std::vector<AclGraphRegion> cached_aclgraph_regions_{};
  std::vector<size_t> cached_aclgraph_region_by_entry_{};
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
  // Capture must not pin activations. A saved gradient input or a raw backend
  // closure may nevertheless keep its address alive through finalization.
  std::vector<std::pair<std::weak_ptr<tensor::Tensor>, std::weak_ptr<device::DeviceAddress>>> capture_addresses_{};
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
  device::DeviceType captured_device_target_{device::DeviceType::kUnknown};
  std::vector<RootDeviceGuard> root_device_guards_{};
  std::thread::id owner_thread_{};
  bool requires_backend_replay_{false};
  // Preserve otherwise-optional Frontend closures when the public controller
  // permits same-rank input extents to probe this plan. They are the safe
  // fallback when an exact Device-region shape guard rejects a new extent.
  bool enable_compatible_frontend_replay_{false};
  bool frontend_replay_only_{false};
  bool frontend_stub_replay_{false};
  bool capture_precompiled_device_stages_{false};
  bool device_batch_eligible_{false};
  mutable bool tier_coverage_cache_valid_{false};
  mutable bool cached_tier_coverage_{false};
  mutable uint8_t cached_available_tiers_{0};
  mutable size_t cached_device_plan_structure_bytes_{0};
  mutable std::optional<size_t> cached_aclgraph_pinned_device_bytes_{};
  bool aclgraph_plan_structure_stable_{false};
  std::string frontend_stub_replay_reject_reason_{};
  std::vector<tensor::TensorPtr> frontend_stub_output_targets_{};
  std::vector<std::vector<stub::StubNodePtr>> frontend_stub_release_after_{};
  std::string frontend_unavailable_reason_{};
  std::string backend_unavailable_reason_{};
  std::string last_invalid_reason_{};
  bool enable_aclgraph_lowering_{false};
  size_t aclgraph_candidate_region_count_{0};
  size_t aclgraph_lowered_region_count_{0};
  size_t aclgraph_lowered_op_count_{0};
  size_t aclgraph_runtime_fallback_count_{0};
  double aclgraph_predicted_device_host_us_{0.0};
  double aclgraph_predicted_graph_host_us_{0.0};
  std::string aclgraph_last_reject_reason_{};
  size_t plan_cache_budget_bytes_{SIZE_MAX};
  size_t captured_output_bytes_{0};
  size_t aclgraph_budget_rejected_region_count_{0};
  size_t aclgraph_budget_rejected_device_bytes_{0};
  TimingCounters timing_counters_{};
  std::shared_ptr<ReleaseBatchCounters> release_batch_counters_{std::make_shared<ReleaseBatchCounters>()};
  mutable std::recursive_mutex mutex_{};
};
}  // namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_
