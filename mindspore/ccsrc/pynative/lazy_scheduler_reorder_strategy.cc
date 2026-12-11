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

#include "pynative/lazy_scheduler_reorder_strategy.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "pynative/lazy_scheduler.h"
#include "pynative/utils/runtime/lazy_scheduler_cost_registry.h"
#include "utils/flags.h"
#include "utils/ms_context.h"

namespace mindspore::pynative {
bool PreferLeftReorderCandidate(const ReorderCandidateMetrics &lhs, const ReorderCandidateMetrics &rhs) {
  if (lhs.cost_known != rhs.cost_known) {
    return lhs.cost_known;
  }
  if (!lhs.cost_known) {
    if (lhs.source_index != rhs.source_index) {
      return lhs.source_index < rhs.source_index;
    }
    return lhs.stable_index < rhs.stable_index;
  }
  if (lhs.predicted_gap_us != rhs.predicted_gap_us) {
    return lhs.predicted_gap_us < rhs.predicted_gap_us;
  }
  if (lhs.residual_host_pressure_us != rhs.residual_host_pressure_us) {
    return lhs.residual_host_pressure_us > rhs.residual_host_pressure_us;
  }
  if (lhs.device_us != rhs.device_us) {
    return lhs.device_us > rhs.device_us;
  }
  if (lhs.source_index != rhs.source_index) {
    return lhs.source_index < rhs.source_index;
  }
  return lhs.stable_index < rhs.stable_index;
}

size_t SelectBestReorderCandidateIndex(const std::vector<ReorderCandidateMetrics> &candidates) {
  if (candidates.empty()) {
    return 0;
  }
  size_t best_index = 0;
  for (size_t i = 1; i < candidates.size(); ++i) {
    if (PreferLeftReorderCandidate(candidates[i], candidates[best_index])) {
      best_index = i;
    }
  }
  return best_index;
}

namespace {
bool HasValidCost(const ReplayScheduleNode &node) {
  return node.cost_known && std::isfinite(node.device_us) && node.device_us >= 0.0 &&
         std::all_of(node.host_us.begin(), node.host_us.end(),
                     [](double value) { return std::isfinite(value) && value >= 0.0; });
}

struct ScheduleClock {
  std::array<double, 3> host{};
  double device{0.0};
  double idle{0.0};

  double LaunchTime(const ReplayScheduleNode &node) const {
    double completion = 0.0;
    for (size_t lane = 0; lane < host.size(); ++lane) {
      completion = std::max(completion, host[lane]) + node.host_us[lane];
    }
    return completion;
  }

  void Advance(const ReplayScheduleNode &node) {
    if (!HasValidCost(node)) {
      // Unknown service times invalidate the numerical backlog, not legality.
      host.fill(0.0);
      device = 0.0;
      return;
    }
    double completion = 0.0;
    for (size_t lane = 0; lane < host.size(); ++lane) {
      completion = std::max(completion, host[lane]) + node.host_us[lane];
      host[lane] = completion;
    }
    idle += std::max(0.0, completion - device);
    device = std::max(device, completion) + node.device_us;
  }
};

std::vector<size_t> ReplayRegions(const std::vector<ReplayScheduleNode> &nodes) {
  std::vector<size_t> regions;
  regions.reserve(nodes.size());
  size_t region = 0;
  for (const auto &node : nodes) {
    if (node.fence) ++region;
    regions.push_back(region);
    if (node.fence) ++region;
  }
  return regions;
}

ScheduleClock SimulateReplayOrder(const std::vector<ReplayScheduleNode> &nodes, const std::vector<size_t> &order) {
  ScheduleClock clock;
  for (const auto index : order) clock.Advance(nodes[index]);
  return clock;
}
std::vector<double> BuildResidualHostPressure(const std::vector<ReplayScheduleNode> &nodes,
                                              const std::vector<size_t> &regions, ReplayScheduleResult *result) {
  std::vector<std::vector<size_t>> successors(nodes.size());
  for (size_t node = 0; node < nodes.size(); ++node) {
    result->dependency_edges += nodes[node].predecessors.size();
    result->fence_nodes += nodes[node].fence ? 1 : 0;
    for (const auto predecessor : nodes[node].predecessors) successors[predecessor].push_back(node);
  }
  std::vector<double> pressure(nodes.size(), 0.0);
  for (size_t node = nodes.size(); node-- > 0;) {
    if (!HasValidCost(nodes[node])) continue;
    double child_pressure = 0.0;
    for (const auto child : successors[node]) {
      if (regions[node] == regions[child]) child_pressure = std::max(child_pressure, pressure[child]);
    }
    pressure[node] = std::accumulate(nodes[node].host_us.begin(), nodes[node].host_us.end(), child_pressure);
  }
  return pressure;
}

std::vector<ReorderCandidateMetrics> BuildReadyCandidates(const std::vector<ReplayScheduleNode> &nodes,
                                                          const std::vector<size_t> &regions,
                                                          const std::vector<bool> &issued,
                                                          const std::vector<double> &pressure,
                                                          const ScheduleClock &clock, size_t begin, size_t end) {
  std::vector<ReorderCandidateMetrics> candidates;
  for (size_t node = begin; node < end && regions[node] == regions[begin]; ++node) {
    if (issued[node] || std::any_of(nodes[node].predecessors.begin(), nodes[node].predecessors.end(),
                                    [&issued](size_t predecessor) { return !issued[predecessor]; })) {
      continue;
    }
    const bool known = HasValidCost(nodes[node]);
    const double gap = known ? std::max(0.0, clock.LaunchTime(nodes[node]) - clock.device) : 0.0;
    candidates.push_back(ReorderCandidateMetrics{node, gap, pressure[node], nodes[node].device_us, known, node});
  }
  return candidates;
}

}  // namespace

bool IsLegalReplayOrder(const std::vector<ReplayScheduleNode> &nodes, const std::vector<size_t> &order) {
  if (nodes.size() != order.size()) return false;
  std::vector<size_t> position(nodes.size(), nodes.size());
  const auto regions = ReplayRegions(nodes);
  size_t previous_region = 0;
  for (size_t index = 0; index < order.size(); ++index) {
    const auto node = order[index];
    if (node >= nodes.size() || position[node] != nodes.size() || regions[node] < previous_region) return false;
    previous_region = regions[node];
    position[node] = index;
  }
  for (size_t node = 0; node < nodes.size(); ++node) {
    for (const auto predecessor : nodes[node].predecessors) {
      if (predecessor >= nodes.size() || position[predecessor] >= position[node]) return false;
    }
  }
  return true;
}

ReplayScheduleResult BuildReplaySchedule(const std::vector<ReplayScheduleNode> &nodes, size_t window_size,
                                         const std::vector<size_t> &explicit_order) {
  if (window_size == 0) throw std::invalid_argument("Replay reorder window must be positive");
  ReplayScheduleResult result;
  std::vector<size_t> original(nodes.size());
  std::iota(original.begin(), original.end(), 0);
  if (!IsLegalReplayOrder(nodes, original)) {
    throw std::invalid_argument("Captured source order is not a legal dependency DAG");
  }
  result.all_costs_known = std::all_of(nodes.begin(), nodes.end(), HasValidCost);
  if (!explicit_order.empty() && !IsLegalReplayOrder(nodes, explicit_order)) {
    throw std::invalid_argument("Explicit replay order violates the captured dependency DAG or an effect fence");
  }
  const auto regions = ReplayRegions(nodes);
  const auto pressure = BuildResidualHostPressure(nodes, regions, &result);
  ScheduleClock clock;
  std::vector<bool> issued(nodes.size(), false);
  size_t first_pending = 0;
  while (result.order.size() < nodes.size()) {
    while (first_pending < nodes.size() && issued[first_pending]) ++first_pending;
    const size_t end =
      explicit_order.empty() ? first_pending + std::min(window_size, nodes.size() - first_pending) : nodes.size();
    const auto candidates = BuildReadyCandidates(nodes, regions, issued, pressure, clock, first_pending, end);
    if (candidates.empty()) throw std::logic_error("A legal captured DAG has no ready replay node");
    result.maximum_frontier = std::max(result.maximum_frontier, candidates.size());
    const auto selected = explicit_order.empty() ? candidates[SelectBestReorderCandidateIndex(candidates)].source_index
                                                 : explicit_order[result.order.size()];
    result.order.push_back(selected);
    issued[selected] = true;
    clock.Advance(nodes[selected]);
  }
  if (!IsLegalReplayOrder(nodes, result.order)) {
    throw std::logic_error("Replay scheduler violated a dependency or fence");
  }
  // A greedy ranking is not a global optimality proof. With fully known costs,
  // retain the original schedule whenever the completed prediction is worse.
  if (result.all_costs_known) {
    const auto baseline = SimulateReplayOrder(nodes, original);
    result.original_makespan_us = baseline.device;
    result.original_idle_us = baseline.idle;
    // An explicit legal candidate is measured by an external search. Preserve
    // it even if this approximate model predicts a loss; never override the
    // candidate being benchmarked with a different execution order.
    if (explicit_order.empty() && clock.device > baseline.device) {
      result.order = original;
      clock = baseline;
    }
    result.scheduled_makespan_us = clock.device;
    result.scheduled_idle_us = clock.idle;
  }
  for (size_t index = 0; index < result.order.size(); ++index) {
    result.moved_nodes += result.order[index] != index ? 1 : 0;
  }
  return result;
}

namespace {
std::string NormalizeText(const std::string &text) {
  std::string normalized;
  normalized.reserve(text.size());
  for (const auto c : text) {
    if (std::isspace(static_cast<unsigned char>(c)) != 0) {
      continue;
    }
    normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return normalized;
}

bool HasStaticOutputStructure(const AbstractBasePtr &output_abs) {
  if (output_abs == nullptr) {
    return false;
  }
  if (!output_abs->isa<abstract::AbstractSequence>()) {
    return true;
  }
  const auto &sequence_abs = output_abs->cast<abstract::AbstractSequencePtr>();
  if (sequence_abs == nullptr || sequence_abs->dynamic_len()) {
    return false;
  }
  return std::all_of(sequence_abs->elements().begin(), sequence_abs->elements().end(),
                     [](const auto &element_abs) { return HasStaticOutputStructure(element_abs); });
}

}  // namespace

LazyScheduler::ReplaySession &LazyScheduler::Session() const {
  static thread_local ReplaySession session;
  return session;
}

bool LazyScheduler::Verbose() const { return Session().verbose; }

size_t LazyScheduler::WindowSize() const { return std::max<size_t>(1, Session().window_size); }

device::DeviceType LazyScheduler::CurrentScopeDeviceTarget() const {
  auto ms_context = MsContext::GetInstance();
  if (ms_context == nullptr) {
    return device::DeviceType::kUnknown;
  }
  return device::GetDeviceTypeByName(ms_context->get_param<std::string>(MS_CTX_DEVICE_TARGET));
}

std::string LazyScheduler::BuildPrimitiveAttrSignature(const PrimitivePtr &prim) {
  std::ostringstream oss;
  if (prim == nullptr) {
    oss << "null_prim";
    return oss.str();
  }
  oss << prim->name() << "|hash=" << prim->Hash() << "|attrs=[";
  const auto &attrs = prim->attrs();
  std::vector<std::string> attr_names;
  attr_names.reserve(attrs.size());
  for (const auto &item : attrs) {
    attr_names.push_back(item.first);
  }
  std::sort(attr_names.begin(), attr_names.end());
  for (const auto &attr_name : attr_names) {
    const auto &attr_value = attrs.at(attr_name);
    oss << attr_name << "=" << (attr_value == nullptr ? "null" : attr_value->ToString()) << ";";
  }
  oss << "]";
  return oss.str();
}

std::string LazyScheduler::BuildCacheKey(const std::string &scope_key) const {
  std::ostringstream oss;
  oss << (scope_key.empty() ? "<anonymous>" : scope_key) << "|device=" << static_cast<int>(CurrentScopeDeviceTarget())
      << "|window=" << WindowSize() << "|epoch=" << runtime::LazySchedulerCostRegistry::GetInstance().GetEpoch();
  return oss.str();
}

void LazyScheduler::EnterScope(const std::string &scope_key) {
  auto &session = Session();
  session = ReplaySession{};
  const auto runtime_conf = runtime::RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf);
  session.window_size = std::max<size_t>(1, runtime_conf->pynative_lazy_scheduler_window_size());
  session.verbose = runtime_conf->pynative_lazy_scheduler_verbose();
  session.scope_key = scope_key.empty() ? "<anonymous>" : scope_key;
  session.cache_key = BuildCacheKey(session.scope_key);
  session.selected_plan = LookupPlan(session.cache_key);
  session.mode = session.selected_plan == nullptr ? SessionMode::kCapture : SessionMode::kReplay;
  if (Verbose()) {
    if (session.mode == SessionMode::kReplay) {
      MS_LOG(INFO) << "[LazyScheduler] enter scope with replay plan, scope_key=" << session.scope_key
                   << ", cache_key=" << session.cache_key << ", nodes=" << session.selected_plan->nodes.size()
                   << ", segments=" << session.selected_plan->segments.size();
    } else {
      MS_LOG(INFO) << "[LazyScheduler] enter scope in capture mode, scope_key=" << session.scope_key
                   << ", cache_key=" << session.cache_key;
    }
  }
}

void LazyScheduler::ExitScope(const std::string &scope_key) {
  (void)scope_key;
  FlushAll();
  const auto &session = Session();
  if (Verbose()) {
    MS_LOG(INFO) << "[LazyScheduler] exit scope, scope_key=" << session.scope_key
                 << ", mode=" << static_cast<int>(session.mode)
                 << ", captured_nodes=" << session.new_capture_nodes.size();
    if (!session.mismatch_reason.empty()) {
      MS_LOG(INFO) << "[LazyScheduler] exit scope mismatch detail, scope_key=" << session.scope_key
                   << ", reason=" << session.mismatch_reason;
    }
  }
  FinalizeScope();
  Session() = ReplaySession{};
}

bool LazyScheduler::IsSafetyCandidate(const PyboostOpRunInfoPtr &op_run_info) const {
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr || op_run_info->op_prim == nullptr) {
    return false;
  }
  const auto &prim = op_run_info->op_prim;
  if (prim->inplace_prim() || prim->graph_view_prim()) {
    return false;
  }
  if (prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) ||
      prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN)) {
    return false;
  }
  if (lazy_metadata->lazy_input_shapes.empty() ||
      lazy_metadata->lazy_input_shapes.size() != lazy_metadata->lazy_input_dtypes.size() ||
      lazy_metadata->lazy_external_input_shapes.size() != lazy_metadata->lazy_external_input_dtypes.size()) {
    return false;
  }
  if (lazy_metadata->lazy_output_stub_count == 0 ||
      lazy_metadata->lazy_output_stubs.size() != lazy_metadata->lazy_output_stub_count ||
      lazy_metadata->lazy_output_stub_ids.size() != lazy_metadata->lazy_output_stub_count) {
    return false;
  }
  for (const auto &output_stub : lazy_metadata->lazy_output_stubs) {
    if (output_stub == nullptr || !HasStaticOutputStructure(output_stub->TryGetAbstract())) {
      return false;
    }
  }
  return true;
}

bool LazyScheduler::ClassifyNode(const PyboostOpRunInfoPtr &op_run_info, double *cpu_us, double *npu_us,
                                 bool *cost_known) const {
  if (op_run_info == nullptr || op_run_info->op_prim == nullptr || cpu_us == nullptr || npu_us == nullptr ||
      cost_known == nullptr) {
    return false;
  }
  *cpu_us = 0.0;
  *npu_us = 0.0;
  *cost_known = false;
  if (!IsSafetyCandidate(op_run_info)) {
    return false;
  }
  const auto &lazy_metadata = *op_run_info->lazy_scheduler_metadata;
  runtime::LazySchedulerCostRegistry::OpCost cost;
  if (!runtime::LazySchedulerCostRegistry::GetInstance().Lookup(
        op_run_info->op_prim->name(), lazy_metadata.lazy_input_shapes, lazy_metadata.lazy_input_dtypes, &cost)) {
    return true;
  }
  *cpu_us = cost.cpu_us;
  *npu_us = cost.npu_us;
  *cost_known = true;
  return true;
}

bool LazyScheduler::TensorSignaturesEqual(const std::vector<TensorSignature> &lhs,
                                          const std::vector<TensorSignature> &rhs) const {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (lhs[i].shape != rhs[i].shape || lhs[i].dtype != rhs[i].dtype) {
      return false;
    }
  }
  return true;
}

bool LazyScheduler::ValidateReplayNode(const PyboostOpRunInfoPtr &op_run_info, bool is_candidate,
                                       bool cost_known) const {
  auto &session = Session();
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr) {
    session.mismatch_reason = "missing lazy scheduler metadata";
    return false;
  }
  if (session.selected_plan == nullptr) {
    session.mismatch_reason = "missing cached plan";
    return false;
  }
  if (CurrentScopeDeviceTarget() != session.selected_plan->device_target) {
    session.mismatch_reason = "device target mismatch";
    return false;
  }
  if (WindowSize() != session.selected_plan->window_size) {
    session.mismatch_reason = "window size mismatch";
    return false;
  }
  if (runtime::LazySchedulerCostRegistry::GetInstance().GetEpoch() != session.selected_plan->cost_registry_epoch) {
    session.mismatch_reason = "cost registry epoch mismatch";
    return false;
  }
  if (session.next_source_index >= session.selected_plan->nodes.size()) {
    session.mismatch_reason = "source order length mismatch";
    return false;
  }

  const auto &plan_node = session.selected_plan->nodes[session.next_source_index];
  const auto current_kind = is_candidate ? NodeKind::kCandidate : NodeKind::kBarrier;
  if (op_run_info->op_prim == nullptr || plan_node.op_name != op_run_info->op_prim->name()) {
    session.mismatch_reason = "op name mismatch";
    return false;
  }
  if (plan_node.primitive_attr_signature != lazy_metadata->lazy_primitive_attr_signature) {
    session.mismatch_reason = "primitive attr signature mismatch";
    return false;
  }
  if (plan_node.node_kind != current_kind) {
    session.mismatch_reason = "candidate or barrier mismatch";
    return false;
  }
  if (plan_node.cost_known != cost_known) {
    session.mismatch_reason = "cost availability mismatch";
    return false;
  }
  if (plan_node.output_stub_count != lazy_metadata->lazy_output_stub_count) {
    session.mismatch_reason = "output arity mismatch";
    return false;
  }
  if (plan_node.producer_node_indices != BuildProducerNodeIndices(op_run_info)) {
    session.mismatch_reason = "tensor dependency topology mismatch";
    return false;
  }

  std::vector<TensorSignature> current_external_signatures;
  current_external_signatures.reserve(lazy_metadata->lazy_external_input_shapes.size());
  for (size_t i = 0; i < lazy_metadata->lazy_external_input_shapes.size(); ++i) {
    current_external_signatures.push_back(TensorSignature{lazy_metadata->lazy_external_input_shapes[i],
                                                          NormalizeText(lazy_metadata->lazy_external_input_dtypes[i])});
  }
  if (!TensorSignaturesEqual(plan_node.external_tensor_signatures, current_external_signatures)) {
    session.mismatch_reason = "external tensor signature mismatch";
    return false;
  }

  return true;
}

void LazyScheduler::RegisterOutputProducer(const PyboostOpRunInfoPtr &op_run_info, size_t source_index) const {
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr) {
    return;
  }
  auto &session = Session();
  for (const auto &stub_id : lazy_metadata->lazy_output_stub_ids) {
    session.current_stub_producers[stub_id] = source_index;
  }
}

std::vector<size_t> LazyScheduler::BuildProducerNodeIndices(const PyboostOpRunInfoPtr &op_run_info) const {
  std::vector<size_t> producer_node_indices;
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr) {
    return producer_node_indices;
  }
  auto &session = Session();
  std::unordered_set<size_t> unique_producers;
  for (const auto &stub_id : lazy_metadata->lazy_input_stub_ids) {
    auto iter = session.current_stub_producers.find(stub_id);
    if (iter != session.current_stub_producers.end()) {
      (void)unique_producers.insert(iter->second);
    }
  }
  producer_node_indices.assign(unique_producers.begin(), unique_producers.end());
  std::sort(producer_node_indices.begin(), producer_node_indices.end());
  return producer_node_indices;
}

LazyScheduler::PlanNode LazyScheduler::BuildPlanNode(const PyboostOpRunInfoPtr &op_run_info, bool is_candidate,
                                                     bool cost_known, double cpu_us, double npu_us) const {
  auto &session = Session();
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  PlanNode node;
  node.source_index = session.next_source_index;
  node.op_name = (op_run_info == nullptr || op_run_info->op_prim == nullptr) ? "" : op_run_info->op_prim->name();
  node.primitive_attr_signature = lazy_metadata == nullptr ? "" : lazy_metadata->lazy_primitive_attr_signature;
  node.node_kind = is_candidate ? NodeKind::kCandidate : NodeKind::kBarrier;
  node.output_stub_count = lazy_metadata == nullptr ? 0 : lazy_metadata->lazy_output_stub_count;
  node.cpu_us = cpu_us;
  node.npu_us = npu_us;
  node.cost_known = cost_known;
  node.producer_node_indices = BuildProducerNodeIndices(op_run_info);
  if (lazy_metadata != nullptr) {
    node.external_tensor_signatures.reserve(lazy_metadata->lazy_external_input_shapes.size());
    for (size_t i = 0; i < lazy_metadata->lazy_external_input_shapes.size(); ++i) {
      node.external_tensor_signatures.push_back(TensorSignature{
        lazy_metadata->lazy_external_input_shapes[i], NormalizeText(lazy_metadata->lazy_external_input_dtypes[i])});
    }
  }
  return node;
}

void LazyScheduler::SwitchToRecapture(const std::string &reason) const {
  auto &session = Session();
  if (session.mode != SessionMode::kReplay) {
    return;
  }
  session.mismatch_reason = reason;
  if (Verbose()) {
    MS_LOG(INFO) << "[LazyScheduler] replay mismatch, switch to recapture, scope_key=" << session.scope_key
                 << ", cache_key=" << session.cache_key << ", matched_prefix=" << session.next_source_index
                 << ", reason=" << reason;
  }
  DispatchReplayAll();
  const auto source_order_fallback_count = DispatchArrivedTasksInSourceOrder();
  if (session.selected_plan != nullptr && session.new_capture_nodes.empty()) {
    const auto matched_node_count = std::min(session.next_source_index, session.selected_plan->nodes.size());
    session.new_capture_nodes.assign(
      session.selected_plan->nodes.begin(),
      session.selected_plan->nodes.begin() + static_cast<std::ptrdiff_t>(matched_node_count));
  }
  if (!session.new_capture_nodes.empty()) {
    // A replay mismatch is a semantic fence.  Prefix tasks may have needed a
    // source-order fallback because the cached order referenced a task that
    // will never arrive under the new trace.
    session.new_capture_nodes.back().dispatch_fence_after = true;
  }
  if (Verbose() && source_order_fallback_count != 0) {
    MS_LOG(INFO) << "[LazyScheduler] replay mismatch dispatched buffered prefix in source order, scope_key="
                 << session.scope_key << ", task_count=" << source_order_fallback_count;
  }
  session.arrived_tasks.clear();
  session.next_segment_index = 0;
  session.next_dispatch_index = 0;
  session.host_backlog_us = 0.0;
  session.device_busy_until_us = 0.0;
  session.selected_plan = nullptr;
  session.mode = SessionMode::kRecapture;
}

void LazyScheduler::PrepareNode(const PyboostOpRunInfoPtr &op_run_info) {
  if (op_run_info == nullptr) {
    return;
  }

  auto &session = Session();
  if (session.mode == SessionMode::kDisabled) {
    return;
  }

  auto &lazy_metadata = *op_run_info->EnsureLazySchedulerMetadata();
  lazy_metadata.lazy_plan_node_id = kInvalidPlanId;
  lazy_metadata.lazy_plan_segment_id = kInvalidPlanId;
  lazy_metadata.lazy_replay_enabled = false;
  lazy_metadata.lazy_is_candidate = false;
  lazy_metadata.lazy_cost_known = false;
  lazy_metadata.lazy_primitive_attr_signature = BuildPrimitiveAttrSignature(op_run_info->op_prim);

  double cpu_us = 0.0;
  double npu_us = 0.0;
  bool cost_known = false;
  const bool is_candidate = ClassifyNode(op_run_info, &cpu_us, &npu_us, &cost_known);
  lazy_metadata.lazy_is_candidate = is_candidate;
  lazy_metadata.lazy_cost_known = cost_known;
  lazy_metadata.lazy_cpu_us = cpu_us;
  lazy_metadata.lazy_npu_us = npu_us;

  if (session.mode == SessionMode::kReplay && !ValidateReplayNode(op_run_info, is_candidate, cost_known)) {
    SwitchToRecapture(session.mismatch_reason);
  }

  if (session.mode == SessionMode::kReplay && session.selected_plan != nullptr) {
    const auto source_index = session.next_source_index;
    const auto &plan_node = session.selected_plan->nodes[source_index];
    lazy_metadata.lazy_plan_node_id = source_index;
    lazy_metadata.lazy_plan_segment_id = plan_node.segment_id;
    lazy_metadata.lazy_replay_enabled = is_candidate;
    RegisterOutputProducer(op_run_info, source_index);
    ++session.next_source_index;
    return;
  }

  if (session.mode == SessionMode::kCapture || session.mode == SessionMode::kRecapture) {
    auto plan_node = BuildPlanNode(op_run_info, is_candidate, cost_known, cpu_us, npu_us);
    lazy_metadata.lazy_plan_node_id = plan_node.source_index;
    session.new_capture_nodes.push_back(plan_node);
    RegisterOutputProducer(op_run_info, plan_node.source_index);
    ++session.next_source_index;
  }
}

bool LazyScheduler::IsBlockedByDependency(const PendingTaskStatePtr &state,
                                          const std::deque<PendingTaskStatePtr> &queue, size_t state_index) const {
  const auto *lazy_metadata =
    state == nullptr || state->op_run_info == nullptr ? nullptr : state->op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr || lazy_metadata->lazy_input_stub_ids.empty()) {
    return false;
  }
  const auto &input_stub_ids = lazy_metadata->lazy_input_stub_ids;
  for (size_t i = 0; i < state_index; ++i) {
    const auto &producer = queue[i];
    if (producer == nullptr || producer->op_run_info == nullptr) {
      continue;
    }
    const auto *producer_metadata = producer->op_run_info->lazy_scheduler_metadata.get();
    if (producer_metadata == nullptr) {
      continue;
    }
    const auto &output_stub_ids = producer_metadata->lazy_output_stub_ids;
    if (output_stub_ids.empty()) {
      continue;
    }
    for (const auto &stub_id : input_stub_ids) {
      if (output_stub_ids.count(stub_id) != 0) {
        return true;
      }
    }
  }
  return false;
}

bool LazyScheduler::IsPlanNodeBlocked(const std::deque<size_t> &queue, const std::vector<PlanNode> &nodes,
                                      size_t state_index) const {
  const auto &state = nodes[queue[state_index]];
  if (state.producer_node_indices.empty()) {
    return false;
  }
  for (size_t i = 0; i < state_index; ++i) {
    const auto &producer_state = nodes[queue[i]];
    if (std::find(state.producer_node_indices.begin(), state.producer_node_indices.end(),
                  producer_state.source_index) != state.producer_node_indices.end()) {
      return true;
    }
  }
  return false;
}

const PyboostLazySchedulerMetadata *LazyScheduler::GetTaskMetadata(const PendingTaskStatePtr &state) {
  if (state == nullptr || state->op_run_info == nullptr) {
    return nullptr;
  }
  return state->op_run_info->lazy_scheduler_metadata.get();
}

std::vector<double> LazyScheduler::BuildCaptureResidualHostPressure(
  const std::deque<PendingTaskStatePtr> &queue) const {
  std::vector<double> residual_host_pressure(queue.size(), 0.0);
  std::vector<std::vector<size_t>> consumers(queue.size());
  std::unordered_map<StubId, size_t> stub_producers;
  for (size_t i = 0; i < queue.size(); ++i) {
    const auto *lazy_metadata = GetTaskMetadata(queue[i]);
    if (lazy_metadata == nullptr) {
      continue;
    }
    for (const auto stub_id : lazy_metadata->lazy_output_stub_ids) {
      stub_producers[stub_id] = i;
    }
  }
  for (size_t i = 0; i < queue.size(); ++i) {
    const auto *lazy_metadata = GetTaskMetadata(queue[i]);
    if (lazy_metadata == nullptr) {
      continue;
    }
    std::unordered_set<size_t> unique_producers;
    for (const auto stub_id : lazy_metadata->lazy_input_stub_ids) {
      const auto iter = stub_producers.find(stub_id);
      if (iter != stub_producers.end() && iter->second < i) {
        (void)unique_producers.insert(iter->second);
      }
    }
    for (const auto producer_index : unique_producers) {
      consumers[producer_index].push_back(i);
    }
  }
  for (size_t i = queue.size(); i-- > 0;) {
    const auto &state = queue[i];
    if (state == nullptr || !state->cost_known) {
      continue;
    }
    double longest_child_pressure = 0.0;
    for (const auto consumer_index : consumers[i]) {
      const auto &consumer = queue[consumer_index];
      if (consumer != nullptr && consumer->cost_known) {
        longest_child_pressure = std::max(longest_child_pressure, residual_host_pressure[consumer_index]);
      }
    }
    residual_host_pressure[i] = state->cpu_us + longest_child_pressure;
  }
  return residual_host_pressure;
}

std::vector<double> LazyScheduler::BuildPlanResidualHostPressure(const std::vector<PlanNode> &nodes, size_t begin,
                                                                 size_t end) const {
  std::vector<double> residual_host_pressure(nodes.size(), 0.0);
  if (begin >= end || end > nodes.size()) {
    return residual_host_pressure;
  }
  std::vector<std::vector<size_t>> consumers(nodes.size());
  std::unordered_map<size_t, size_t> source_to_node;
  for (size_t i = begin; i < end; ++i) {
    source_to_node[nodes[i].source_index] = i;
  }
  for (size_t i = begin; i < end; ++i) {
    for (const auto producer_source_index : nodes[i].producer_node_indices) {
      const auto iter = source_to_node.find(producer_source_index);
      if (iter != source_to_node.end() && iter->second < i) {
        consumers[iter->second].push_back(i);
      }
    }
  }
  for (size_t i = end; i-- > begin;) {
    if (!nodes[i].cost_known) {
      continue;
    }
    double longest_child_pressure = 0.0;
    for (const auto consumer_index : consumers[i]) {
      if (nodes[consumer_index].cost_known) {
        longest_child_pressure = std::max(longest_child_pressure, residual_host_pressure[consumer_index]);
      }
    }
    residual_host_pressure[i] = nodes[i].cpu_us + longest_child_pressure;
  }
  return residual_host_pressure;
}

size_t LazyScheduler::SelectDispatchIndex(const std::deque<PendingTaskStatePtr> &queue, size_t window_size,
                                          double host_backlog_us, double device_busy_until_us) const {
  if (queue.empty()) {
    return 0;
  }
  const size_t effective_window = std::min(window_size, queue.size());
  std::vector<size_t> ready_indices;
  ready_indices.reserve(effective_window);
  for (size_t i = 0; i < effective_window; ++i) {
    if (!IsBlockedByDependency(queue[i], queue, i)) {
      ready_indices.push_back(i);
    }
  }
  if (ready_indices.empty()) {
    return 0;
  }
  if (window_size <= 1 || ready_indices.size() == 1) {
    return ready_indices.front();
  }

  const auto residual_host_pressure = BuildCaptureResidualHostPressure(queue);
  std::vector<ReorderCandidateMetrics> candidates;
  std::vector<size_t> candidate_ready_indices;
  candidates.reserve(ready_indices.size());
  candidate_ready_indices.reserve(ready_indices.size());
  for (const auto ready_index : ready_indices) {
    const auto &state = queue[ready_index];
    if (state == nullptr) {
      continue;
    }
    const auto launch_time_us = host_backlog_us + state->cpu_us;
    const auto predicted_gap_us = state->cost_known ? std::max(0.0, launch_time_us - device_busy_until_us) : 0.0;
    candidates.push_back(ReorderCandidateMetrics{state->source_index, predicted_gap_us,
                                                 residual_host_pressure[ready_index], state->npu_us, state->cost_known,
                                                 state->submit_index});
    candidate_ready_indices.push_back(ready_index);
  }
  if (candidates.empty()) {
    return ready_indices.front();
  }
  return candidate_ready_indices[SelectBestReorderCandidateIndex(candidates)];
}

size_t LazyScheduler::SelectPlanDispatchIndex(const std::deque<size_t> &queue, const std::vector<PlanNode> &nodes,
                                              const std::vector<double> &residual_host_pressure, size_t window_size,
                                              double host_backlog_us, double device_busy_until_us) const {
  if (queue.empty()) {
    return 0;
  }
  const size_t effective_window = std::min(window_size, queue.size());
  std::vector<size_t> ready_indices;
  ready_indices.reserve(effective_window);
  for (size_t i = 0; i < effective_window; ++i) {
    if (!IsPlanNodeBlocked(queue, nodes, i)) {
      ready_indices.push_back(i);
    }
  }
  if (ready_indices.empty()) {
    return 0;
  }
  if (window_size <= 1 || ready_indices.size() == 1) {
    return ready_indices.front();
  }

  std::vector<ReorderCandidateMetrics> candidates;
  candidates.reserve(ready_indices.size());
  for (const auto ready_index : ready_indices) {
    const auto node_index = queue[ready_index];
    const auto &state = nodes[node_index];
    const auto launch_time_us = host_backlog_us + state.cpu_us;
    const auto predicted_gap_us = state.cost_known ? std::max(0.0, launch_time_us - device_busy_until_us) : 0.0;
    const auto pressure = node_index < residual_host_pressure.size() ? residual_host_pressure[node_index] : 0.0;
    candidates.push_back(ReorderCandidateMetrics{state.source_index, predicted_gap_us, pressure, state.npu_us,
                                                 state.cost_known, ready_index});
  }
  if (candidates.empty()) {
    return ready_indices.front();
  }
  return ready_indices[SelectBestReorderCandidateIndex(candidates)];
}

void LazyScheduler::AdvancePipelineModel(bool cost_known, double cpu_us, double npu_us, double *host_backlog_us,
                                         double *device_busy_until_us) {
  MS_EXCEPTION_IF_NULL(host_backlog_us);
  MS_EXCEPTION_IF_NULL(device_busy_until_us);
  if (!cost_known) {
    // An unknown task invalidates the numerical backlog estimate. Subsequent
    // known tasks start a fresh conservative epoch while dependency ordering
    // remains exact.
    *host_backlog_us = 0.0;
    *device_busy_until_us = 0.0;
    return;
  }
  const auto launch_time_us = *host_backlog_us + cpu_us;
  *host_backlog_us = launch_time_us;
  *device_busy_until_us = std::max(*device_busy_until_us, launch_time_us) + npu_us;
}

LazyScheduler::PendingTaskStatePtr LazyScheduler::PopNextCaptureTask(std::deque<PendingTaskStatePtr> *queue) const {
  MS_EXCEPTION_IF_NULL(queue);
  if (queue->empty()) {
    return nullptr;
  }
  auto &session = Session();
  const auto selected_index =
    SelectDispatchIndex(*queue, WindowSize(), session.host_backlog_us, session.device_busy_until_us);
  auto selected_state = queue->at(selected_index);
  (void)queue->erase(queue->begin() + static_cast<std::ptrdiff_t>(selected_index));
  if (selected_state != nullptr) {
    AdvancePipelineModel(selected_state->cost_known, selected_state->cpu_us, selected_state->npu_us,
                         &session.host_backlog_us, &session.device_busy_until_us);
  }
  return selected_state;
}

void LazyScheduler::SetExceptionForTasks(const std::vector<PendingTaskStatePtr> &states,
                                         const std::exception_ptr &e_ptr) const {
  for (const auto &state : states) {
    if (state == nullptr || state->task == nullptr) {
      continue;
    }
    state->task->SetException(e_ptr);
  }
}

void LazyScheduler::DispatchStates(const std::vector<PendingTaskStatePtr> &states) const {
  for (size_t i = 0; i < states.size(); ++i) {
    const auto &state = states[i];
    if (state == nullptr || state->task == nullptr) {
      continue;
    }
    try {
      runtime::Pipeline::Get().frontend_stage()->Push(state->task);
    } catch (...) {
      const auto e_ptr = std::current_exception();
      std::vector<PendingTaskStatePtr> remaining_tasks;
      remaining_tasks.reserve(states.size() - i - 1);
      for (size_t j = i + 1; j < states.size(); ++j) {
        remaining_tasks.push_back(states[j]);
      }
      SetExceptionForTasks(remaining_tasks, e_ptr);
      throw;
    }
  }
}

void LazyScheduler::DispatchCaptureReady(std::vector<PendingTaskStatePtr> *dispatch_tasks) const {
  MS_EXCEPTION_IF_NULL(dispatch_tasks);
  auto &session = Session();
  const auto window_size = WindowSize();
  while (session.pending_capture_tasks.size() > window_size) {
    auto selected_state = PopNextCaptureTask(&session.pending_capture_tasks);
    if (selected_state != nullptr) {
      dispatch_tasks->push_back(selected_state);
    }
  }
}

void LazyScheduler::DispatchReplayReady() const {
  auto &session = Session();
  if (session.selected_plan == nullptr) {
    return;
  }
  std::vector<PendingTaskStatePtr> dispatch_tasks;
  while (session.next_segment_index < session.selected_plan->segments.size()) {
    const auto &segment = session.selected_plan->segments[session.next_segment_index];
    while (session.next_dispatch_index < segment.dispatch_order.size()) {
      const auto source_index = segment.dispatch_order[session.next_dispatch_index];
      auto iter = session.arrived_tasks.find(source_index);
      if (iter == session.arrived_tasks.end()) {
        goto dispatch_ready;
      }
      dispatch_tasks.push_back(iter->second);
      session.arrived_tasks.erase(iter);
      ++session.next_dispatch_index;
    }
    ++session.next_segment_index;
    session.next_dispatch_index = 0;
  }
dispatch_ready:
  if (!dispatch_tasks.empty()) {
    DispatchStates(dispatch_tasks);
  }
}

void LazyScheduler::DispatchReplayAll() const {
  auto &session = Session();
  if (session.selected_plan == nullptr) {
    return;
  }
  std::vector<PendingTaskStatePtr> dispatch_tasks;
  while (session.next_segment_index < session.selected_plan->segments.size()) {
    const auto &segment = session.selected_plan->segments[session.next_segment_index];
    while (session.next_dispatch_index < segment.dispatch_order.size()) {
      const auto source_index = segment.dispatch_order[session.next_dispatch_index];
      auto iter = session.arrived_tasks.find(source_index);
      if (iter == session.arrived_tasks.end()) {
        break;
      }
      dispatch_tasks.push_back(iter->second);
      session.arrived_tasks.erase(iter);
      ++session.next_dispatch_index;
    }
    if (session.next_dispatch_index != segment.dispatch_order.size()) {
      break;
    }
    ++session.next_segment_index;
    session.next_dispatch_index = 0;
  }
  if (!dispatch_tasks.empty()) {
    DispatchStates(dispatch_tasks);
  }
}

size_t LazyScheduler::DispatchArrivedTasksInSourceOrder() const {
  auto &session = Session();
  if (session.arrived_tasks.empty()) {
    return 0;
  }
  std::vector<std::pair<size_t, PendingTaskStatePtr>> ordered_tasks(session.arrived_tasks.begin(),
                                                                    session.arrived_tasks.end());
  std::sort(ordered_tasks.begin(), ordered_tasks.end(),
            [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
  std::vector<PendingTaskStatePtr> dispatch_tasks;
  dispatch_tasks.reserve(ordered_tasks.size());
  for (const auto &item : ordered_tasks) {
    dispatch_tasks.push_back(item.second);
  }
  session.arrived_tasks.clear();
  DispatchStates(dispatch_tasks);
  return dispatch_tasks.size();
}

bool LazyScheduler::HandleTask(const std::shared_ptr<runtime::AsyncTask> &task) {
  auto pyboost_task = std::dynamic_pointer_cast<PyboostTask>(task);
  if (pyboost_task == nullptr) {
    return false;
  }
  const auto &op_run_info = pyboost_task->op_run_info();
  const auto *lazy_metadata = op_run_info == nullptr ? nullptr : op_run_info->lazy_scheduler_metadata.get();
  if (lazy_metadata == nullptr || !lazy_metadata->lazy_is_candidate) {
    return false;
  }

  auto &session = Session();
  auto state = std::make_shared<PendingTaskState>();
  state->task = task;
  state->op_run_info = op_run_info;
  state->cpu_us = lazy_metadata->lazy_cpu_us;
  state->npu_us = lazy_metadata->lazy_npu_us;
  state->cost_known = lazy_metadata->lazy_cost_known;
  state->submit_index = session.submit_index++;
  state->source_index = lazy_metadata->lazy_plan_node_id;

  try {
    if (session.mode == SessionMode::kReplay && lazy_metadata->lazy_replay_enabled) {
      session.arrived_tasks[state->source_index] = state;
      DispatchReplayReady();
      return true;
    }
    if (session.mode == SessionMode::kCapture || session.mode == SessionMode::kRecapture) {
      session.pending_capture_tasks.push_back(state);
      std::vector<PendingTaskStatePtr> dispatch_tasks;
      DispatchCaptureReady(&dispatch_tasks);
      if (!dispatch_tasks.empty()) {
        DispatchStates(dispatch_tasks);
      }
      return true;
    }
  } catch (...) {
    Reset(std::current_exception());
    throw;
  }
  return false;
}

void LazyScheduler::FlushAll() {
  auto &session = Session();
  try {
    if (session.mode == SessionMode::kReplay) {
      DispatchReplayAll();
      if (!session.arrived_tasks.empty()) {
        SwitchToRecapture("forced flush reached a cached dispatch dependency that has not arrived");
      }
      return;
    }

    if (!session.new_capture_nodes.empty()) {
      // Stub waits and other forced flushes are observable frontend ordering
      // points.  Persist them so a replay plan never waits for a future task
      // while Python is waiting for an earlier result.
      session.new_capture_nodes.back().dispatch_fence_after = true;
    }

    std::vector<PendingTaskStatePtr> dispatch_tasks;
    while (!session.pending_capture_tasks.empty()) {
      auto selected_state = PopNextCaptureTask(&session.pending_capture_tasks);
      if (selected_state != nullptr) {
        dispatch_tasks.push_back(selected_state);
      }
    }
    if (!dispatch_tasks.empty()) {
      DispatchStates(dispatch_tasks);
    }
    session.host_backlog_us = 0.0;
    session.device_busy_until_us = 0.0;
  } catch (...) {
    Reset(std::current_exception());
    throw;
  }
}

std::vector<size_t> LazyScheduler::BuildDispatchOrder(const std::vector<PlanNode> &nodes, size_t begin,
                                                      size_t end) const {
  std::deque<size_t> queue;
  for (size_t i = begin; i < end; ++i) {
    queue.push_back(i);
  }
  std::vector<size_t> dispatch_order;
  dispatch_order.reserve(queue.size());
  const auto residual_host_pressure = BuildPlanResidualHostPressure(nodes, begin, end);
  double host_backlog_us = 0.0;
  double device_busy_until_us = 0.0;
  while (!queue.empty()) {
    const auto selected_index = SelectPlanDispatchIndex(queue, nodes, residual_host_pressure, WindowSize(),
                                                        host_backlog_us, device_busy_until_us);
    const auto selected_node_index = queue[selected_index];
    dispatch_order.push_back(selected_node_index);
    const auto &selected_node = nodes[selected_node_index];
    AdvancePipelineModel(selected_node.cost_known, selected_node.cpu_us, selected_node.npu_us, &host_backlog_us,
                         &device_busy_until_us);
    (void)queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(selected_index));
  }
  return dispatch_order;
}

std::shared_ptr<LazyScheduler::LazySchedulePlan> LazyScheduler::CompilePlan(const std::vector<PlanNode> &nodes) const {
  auto plan = std::make_shared<LazySchedulePlan>();
  plan->device_target = CurrentScopeDeviceTarget();
  plan->window_size = WindowSize();
  plan->cost_registry_epoch = runtime::LazySchedulerCostRegistry::GetInstance().GetEpoch();
  plan->nodes = nodes;
  for (auto &node : plan->nodes) {
    node.segment_id = kInvalidPlanId;
  }

  size_t segment_id = 0;
  size_t segment_begin = 0;
  while (segment_begin < plan->nodes.size()) {
    if (plan->nodes[segment_begin].node_kind != NodeKind::kCandidate) {
      ++segment_begin;
      continue;
    }
    size_t segment_end = segment_begin;
    while (segment_end < plan->nodes.size() && plan->nodes[segment_end].node_kind == NodeKind::kCandidate) {
      const bool ends_at_dispatch_fence = plan->nodes[segment_end].dispatch_fence_after;
      ++segment_end;
      if (ends_at_dispatch_fence) {
        break;
      }
    }
    PlanSegment segment;
    segment.segment_id = segment_id;
    segment.dispatch_order = BuildDispatchOrder(plan->nodes, segment_begin, segment_end);
    for (size_t i = segment_begin; i < segment_end; ++i) {
      plan->nodes[i].segment_id = segment_id;
      segment.node_indices.push_back(plan->nodes[i].source_index);
    }
    plan->segments.push_back(segment);
    ++segment_id;
    segment_begin = segment_end;
  }
  return plan;
}

std::shared_ptr<LazyScheduler::LazySchedulePlan> LazyScheduler::LookupPlan(const std::string &cache_key) const {
  std::lock_guard<std::mutex> lock(cache_mutex_);
  auto iter = plan_cache_.find(cache_key);
  if (iter == plan_cache_.end() || iter->second == nullptr) {
    return nullptr;
  }
  auto order_iter = std::find(plan_cache_order_.begin(), plan_cache_order_.end(), cache_key);
  if (order_iter != plan_cache_order_.end()) {
    plan_cache_order_.erase(order_iter);
  }
  plan_cache_order_.push_front(cache_key);
  return iter->second;
}

void LazyScheduler::StorePlan(const std::string &cache_key, const std::shared_ptr<LazySchedulePlan> &plan) const {
  if (plan == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(cache_mutex_);
  plan_cache_[cache_key] = plan;

  auto order_iter = std::find(plan_cache_order_.begin(), plan_cache_order_.end(), cache_key);
  if (order_iter != plan_cache_order_.end()) {
    plan_cache_order_.erase(order_iter);
  }
  plan_cache_order_.push_front(cache_key);
  while (plan_cache_order_.size() > kPlanCacheKeyLimit) {
    const auto expired_key = plan_cache_order_.back();
    plan_cache_order_.pop_back();
    (void)plan_cache_.erase(expired_key);
  }
}

void LazyScheduler::FinalizeScope() const {
  auto &session = Session();
  if (session.mode == SessionMode::kDisabled) {
    return;
  }
  if (session.mode == SessionMode::kReplay && session.selected_plan != nullptr &&
      session.next_source_index != session.selected_plan->nodes.size()) {
    session.mismatch_reason = "source order length mismatch";
    session.new_capture_nodes.assign(
      session.selected_plan->nodes.begin(),
      session.selected_plan->nodes.begin() +
        static_cast<std::ptrdiff_t>(std::min(session.next_source_index, session.selected_plan->nodes.size())));
    if (!session.new_capture_nodes.empty()) {
      session.new_capture_nodes.back().dispatch_fence_after = true;
    }
    session.selected_plan = nullptr;
    session.mode = SessionMode::kRecapture;
  }

  if (session.mode == SessionMode::kReplay && session.selected_plan != nullptr) {
    StorePlan(session.cache_key, session.selected_plan);
    return;
  }

  if (session.new_capture_nodes.empty()) {
    if (Verbose()) {
      MS_LOG(INFO) << "[LazyScheduler] skip plan store because no nodes were captured, scope_key=" << session.scope_key;
    }
    return;
  }
  auto plan = CompilePlan(session.new_capture_nodes);
  if (plan == nullptr) {
    if (Verbose()) {
      MS_LOG(INFO) << "[LazyScheduler] skip plan store because plan compilation failed, scope_key="
                   << session.scope_key;
    }
    return;
  }
  const bool has_parallel_segment = std::any_of(plan->segments.begin(), plan->segments.end(),
                                                [](const auto &segment) { return segment.node_indices.size() > 1; });
  if (has_parallel_segment) {
    if (Verbose()) {
      MS_LOG(INFO) << "[LazyScheduler] capture scope compiled replay plan, scope_key=" << session.scope_key
                   << ", nodes=" << plan->nodes.size() << ", segments=" << plan->segments.size();
    }
    StorePlan(session.cache_key, plan);
  } else if (Verbose()) {
    MS_LOG(INFO) << "[LazyScheduler] skip plan store because no parallel segment was found, scope_key="
                 << session.scope_key << ", nodes=" << plan->nodes.size();
  }
}

void LazyScheduler::Reset(const std::exception_ptr &e_ptr) {
  auto &session = Session();
  std::vector<PendingTaskStatePtr> pending_states;
  pending_states.reserve(session.pending_capture_tasks.size() + session.arrived_tasks.size());
  pending_states.insert(pending_states.end(), session.pending_capture_tasks.begin(),
                        session.pending_capture_tasks.end());
  for (const auto &item : session.arrived_tasks) {
    pending_states.push_back(item.second);
  }
  if (e_ptr != nullptr) {
    SetExceptionForTasks(pending_states, e_ptr);
  }
  if (Verbose()) {
    MS_LOG(INFO) << "[LazyScheduler] reset scheduler session, scope_key=" << session.scope_key
                 << ", pending_capture=" << session.pending_capture_tasks.size()
                 << ", pending_replay=" << session.arrived_tasks.size();
  }
  session = ReplaySession{};
}

bool LazyScheduler::Empty() const {
  const auto &session = Session();
  return session.pending_capture_tasks.empty() && session.arrived_tasks.empty();
}
}  // namespace mindspore::pynative
