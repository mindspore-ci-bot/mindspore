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

#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REORDER_STRATEGY_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REORDER_STRATEGY_H_

#include <cstddef>
#include <array>
#include <limits>
#include <string>
#include <vector>
#include "include/utils/visible.h"

namespace mindspore::pynative {
// Metrics for one dependency-ready, semantically safe dispatch candidate.
// Known-cost candidates use the lexicographic rank from DyGE Algorithm 1:
// (-predicted_gap, residual_host_pressure, device_time, -source_index).
// Unknown-cost candidates fall back to source order.
struct ReorderCandidateMetrics {
  size_t source_index{std::numeric_limits<size_t>::max()};
  double predicted_gap_us{0.0};
  double residual_host_pressure_us{0.0};
  double device_us{0.0};
  bool cost_known{false};
  size_t stable_index{0};
};

PYNATIVE_EXPORT bool PreferLeftReorderCandidate(const ReorderCandidateMetrics &lhs, const ReorderCandidateMetrics &rhs);
PYNATIVE_EXPORT size_t SelectBestReorderCandidateIndex(const std::vector<ReorderCandidateMetrics> &candidates);

// Offline scheduling of captured replay suffixes. Lane costs are exclusive
// service times for Frontend/Device/Launch (zero for skipped stages), not
// inclusive task durations that double count child work or queue waits.
struct ReplayScheduleNode {
  std::vector<size_t> predecessors{};
  std::array<double, 3> host_us{};
  double device_us{0.0};
  bool cost_known{false};
  bool fence{false};
  std::string name{};
};

struct ReplayScheduleResult {
  std::vector<size_t> order{};
  size_t moved_nodes{0};
  size_t maximum_frontier{0};
  size_t dependency_edges{0};
  size_t fence_nodes{0};
  bool all_costs_known{false};
  double original_makespan_us{0.0};
  double scheduled_makespan_us{0.0};
  double original_idle_us{0.0};
  double scheduled_idle_us{0.0};
};

PYNATIVE_EXPORT bool IsLegalReplayOrder(const std::vector<ReplayScheduleNode> &nodes, const std::vector<size_t> &order);
PYNATIVE_EXPORT ReplayScheduleResult BuildReplaySchedule(const std::vector<ReplayScheduleNode> &nodes,
                                                         size_t window_size,
                                                         const std::vector<size_t> &explicit_order = {});
}  // namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REORDER_STRATEGY_H_
