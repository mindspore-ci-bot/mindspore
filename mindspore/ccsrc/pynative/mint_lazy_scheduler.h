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

#ifndef MINDSPORE_CCSRC_PYNATIVE_MINT_LAZY_SCHEDULER_H_
#define MINDSPORE_CCSRC_PYNATIVE_MINT_LAZY_SCHEDULER_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "pynative/utils/base.h"
#include "runtime/pipeline/task/task.h"

namespace mindspore {
namespace pynative {
class MintLazyScheduler {
 public:
  MintLazyScheduler() = default;
  ~MintLazyScheduler() = default;
  MintLazyScheduler(const MintLazyScheduler &) = delete;
  MintLazyScheduler &operator=(const MintLazyScheduler &) = delete;

  void EnterScope(const std::string &scope_key);
  void ExitScope(const std::string &scope_key);
  void PrepareNode(const PyboostOpRunInfoPtr &op_run_info);
  bool HandleTask(const std::shared_ptr<runtime::AsyncTask> &task);
  void FlushAll();
  void Reset(const std::exception_ptr &e_ptr = nullptr);
  bool Empty() const;

 private:
  using StubId = uint64_t;
  static constexpr size_t kInvalidPlanId = SIZE_MAX;
  static constexpr size_t kPlanCacheKeyLimit = 64;

  enum class NodeKind : uint8_t { kCandidate = 0, kBarrier };
  enum class SessionMode : uint8_t { kDisabled = 0, kCapture, kReplay, kRecapture };

  struct TensorSignature {
    ShapeVector shape{};
    std::string dtype{};
  };

  struct PlanNode {
    size_t source_index{0};
    std::string op_name{};
    std::string primitive_attr_signature{};
    NodeKind node_kind{NodeKind::kBarrier};
    std::vector<TensorSignature> external_tensor_signatures{};
    size_t output_stub_count{0};
    double cpu_us{0.0};
    double npu_us{0.0};
    bool cost_known{false};
    bool dispatch_fence_after{false};
    std::vector<size_t> producer_node_indices{};
    size_t segment_id{kInvalidPlanId};
  };

  struct PlanSegment {
    size_t segment_id{0};
    std::vector<size_t> node_indices{};
    std::vector<size_t> dispatch_order{};
  };

  struct LazySchedulerPlan {
    device::DeviceType device_target{device::DeviceType::kUnknown};
    size_t window_size{0};
    uint64_t cost_registry_epoch{0};
    std::vector<PlanNode> nodes{};
    std::vector<PlanSegment> segments{};
  };

  struct PendingTaskState {
    std::shared_ptr<runtime::AsyncTask> task;
    PyboostOpRunInfoPtr op_run_info;
    double cpu_us{0.0};
    double npu_us{0.0};
    bool cost_known{false};
    size_t submit_index{0};
    size_t source_index{kInvalidPlanId};
  };
  using PendingTaskStatePtr = std::shared_ptr<PendingTaskState>;

  struct ReplaySession {
    SessionMode mode{SessionMode::kDisabled};
    size_t window_size{64};
    bool verbose{false};
    std::string scope_key{};
    std::string cache_key{};
    std::shared_ptr<LazySchedulerPlan> selected_plan{nullptr};
    std::vector<PlanNode> new_capture_nodes{};
    std::unordered_map<StubId, size_t> current_stub_producers{};
    std::unordered_map<size_t, PendingTaskStatePtr> arrived_tasks{};
    std::deque<PendingTaskStatePtr> pending_capture_tasks{};
    std::string mismatch_reason{};
    size_t next_source_index{0};
    size_t next_segment_index{0};
    size_t next_dispatch_index{0};
    size_t submit_index{0};
    double host_backlog_us{0.0};
    double device_busy_until_us{0.0};
  };

  bool Verbose() const;
  size_t WindowSize() const;
  device::DeviceType CurrentScopeDeviceTarget() const;
  std::string BuildCacheKey(const std::string &scope_key) const;
  bool IsSafetyCandidate(const PyboostOpRunInfoPtr &op_run_info) const;
  bool ClassifyNode(const PyboostOpRunInfoPtr &op_run_info, double *cpu_us, double *npu_us, bool *cost_known) const;
  bool TensorSignaturesEqual(const std::vector<TensorSignature> &lhs, const std::vector<TensorSignature> &rhs) const;
  bool ValidateReplayNode(const PyboostOpRunInfoPtr &op_run_info, bool is_candidate, bool cost_known, double cpu_us,
                          double npu_us) const;
  void RegisterOutputProducer(const PyboostOpRunInfoPtr &op_run_info, size_t source_index) const;
  std::vector<size_t> BuildProducerNodeIndices(const PyboostOpRunInfoPtr &op_run_info) const;
  PlanNode BuildPlanNode(const PyboostOpRunInfoPtr &op_run_info, bool is_candidate, bool cost_known, double cpu_us,
                         double npu_us) const;
  void SwitchToRecapture(const std::string &reason) const;
  void FinalizeScope() const;
  std::shared_ptr<LazySchedulerPlan> CompilePlan(const std::vector<PlanNode> &nodes) const;
  std::vector<size_t> BuildDispatchOrder(const std::vector<PlanNode> &nodes, size_t begin, size_t end) const;
  std::vector<double> BuildCaptureResidualHostPressure(const std::deque<PendingTaskStatePtr> &queue) const;
  std::vector<double> BuildPlanResidualHostPressure(const std::vector<PlanNode> &nodes, size_t begin, size_t end) const;
  bool IsBlockedByDependency(const PendingTaskStatePtr &state, const std::deque<PendingTaskStatePtr> &queue,
                             size_t state_index) const;
  bool IsPlanNodeBlocked(const std::deque<size_t> &queue, const std::vector<PlanNode> &nodes, size_t state_index) const;
  size_t SelectDispatchIndex(const std::deque<PendingTaskStatePtr> &queue, size_t window_size, double host_backlog_us,
                             double device_busy_until_us) const;
  size_t SelectPlanDispatchIndex(const std::deque<size_t> &queue, const std::vector<PlanNode> &nodes,
                                 const std::vector<double> &residual_host_pressure, size_t window_size,
                                 double host_backlog_us, double device_busy_until_us) const;
  static void AdvancePipelineModel(bool cost_known, double cpu_us, double npu_us, double *host_backlog_us,
                                   double *device_busy_until_us);
  void VerboseLog(const std::string &tag, const PendingTaskStatePtr &state) const;
  void SetExceptionForTasks(const std::vector<PendingTaskStatePtr> &states, const std::exception_ptr &e_ptr) const;
  void DispatchStates(const std::vector<PendingTaskStatePtr> &states) const;
  PendingTaskStatePtr PopOneForDispatchLocked(std::deque<PendingTaskStatePtr> *queue) const;
  void DispatchReplayReady() const;
  void DispatchReplayAll() const;
  size_t DispatchArrivedTasksInSourceOrder() const;
  void DispatchCaptureReady(std::vector<PendingTaskStatePtr> *dispatch_tasks) const;
  std::shared_ptr<LazySchedulerPlan> LookupPlan(const std::string &cache_key) const;
  void StorePlan(const std::string &cache_key, const std::shared_ptr<LazySchedulerPlan> &plan) const;
  void ErasePlanIfMatch(const std::string &cache_key, const std::shared_ptr<LazySchedulerPlan> &plan) const;
  ReplaySession &Session() const;
  static std::string BuildPrimitiveAttrSignature(const PrimitivePtr &prim);

  mutable std::mutex cache_mutex_;
  mutable std::unordered_map<std::string, std::shared_ptr<LazySchedulerPlan>> plan_cache_;
  mutable std::deque<std::string> plan_cache_order_;
};
}  // namespace pynative
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PYNATIVE_MINT_LAZY_SCHEDULER_H_
