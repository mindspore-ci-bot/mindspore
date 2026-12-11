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

#include <vector>
#include <random>
#include <stdexcept>
#include "gtest/gtest.h"
#include "pynative/lazy_scheduler_reorder_strategy.h"

namespace mindspore::pynative {
namespace {
ReorderCandidateMetrics Known(size_t source_index, double gap, double pressure, double device,
                              size_t stable_index = 0) {
  return ReorderCandidateMetrics{source_index, gap, pressure, device, true, stable_index};
}

ReorderCandidateMetrics Unknown(size_t source_index, size_t stable_index = 0) {
  return ReorderCandidateMetrics{source_index, 0.0, 0.0, 0.0, false, stable_index};
}
}  // namespace

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: Ready nodes have different predicted device idle gaps.
/// Expectation: The smallest predicted gap is selected first.
TEST(LazySchedulerReorderStrategy, MinimizesPredictedGapFirst) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 7.0, 100.0, 100.0), Known(1, 2.0, 1.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: Ready nodes have equal gaps but different remaining host paths.
/// Expectation: The longer residual host pressure wins the tie.
TEST(LazySchedulerReorderStrategy, FavorsResidualHostPressure) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 2.0, 10.0, 100.0), Known(1, 2.0, 20.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: Ready nodes have equal gaps and host pressure.
/// Expectation: The larger device duration wins the tie.
TEST(LazySchedulerReorderStrategy, FavorsDeviceDuration) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 2.0, 10.0, 5.0), Known(1, 2.0, 10.0, 8.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: All profiled ranking metrics are equal.
/// Expectation: Source order provides deterministic stability.
TEST(LazySchedulerReorderStrategy, UsesSourceOrderAsFinalTieBreak) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(5, 2.0, 10.0, 8.0, 0), Known(3, 2.0, 10.0, 8.0, 1)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler missing-profile fallback.
/// Description: A frontier contains both known-cost and unknown-cost candidates.
/// Expectation: A known-cost candidate ranks ahead of Algorithm 1's negative-infinity fallback key.
TEST(LazySchedulerReorderStrategy, KnownCostRanksAheadOfUnknownCost) {
  const std::vector<ReorderCandidateMetrics> candidates = {Unknown(0), Known(1, 100.0, 0.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler missing-profile fallback.
/// Description: Every dependency-ready candidate has unknown cost.
/// Expectation: Dispatch falls back to source order.
TEST(LazySchedulerReorderStrategy, UnknownCostsUseSourceOrder) {
  const std::vector<ReorderCandidateMetrics> candidates = {Unknown(9, 0), Unknown(4, 1), Unknown(7, 2)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: Compile a real dependency-safe replay order.
/// Description: Two slow host-only slices are independent of an early long device multiply.
/// Expectation: Mul moves before the slices and hides their preparation, without moving the join early.
TEST(LazySchedulerReplaySchedule, MovesIndependentDeviceWorkBeforeSlowHostPreparation) {
  const std::vector<ReplayScheduleNode> nodes = {{{}, {10.0, 0.0, 0.0}, 0.0, true, false},
                                                 {{}, {10.0, 0.0, 0.0}, 0.0, true, false},
                                                 {{}, {1.0, 0.0, 0.0}, 20.0, true, false},
                                                 {{0, 1, 2}, {1.0, 0.0, 0.0}, 1.0, true, false}};
  const auto result = BuildReplaySchedule(nodes, 4);
  EXPECT_EQ(result.order, (std::vector<size_t>{2, 0, 1, 3}));
  EXPECT_EQ(result.moved_nodes, 3);
  EXPECT_EQ(result.maximum_frontier, 3);
  EXPECT_DOUBLE_EQ(result.original_makespan_us, 42.0);
  EXPECT_DOUBLE_EQ(result.scheduled_makespan_us, 23.0);
  EXPECT_TRUE(IsLegalReplayOrder(nodes, result.order));
  EXPECT_FALSE(IsLegalReplayOrder(nodes, {3, 0, 1, 2}));
  EXPECT_EQ(BuildReplaySchedule(nodes, 1).order, (std::vector<size_t>{0, 1, 2, 3}));
}

/// Feature: Ordered host lanes can overlap instead of being added as one serial cost.
/// Description: Three identical suffixes each occupy three independent host workers.
/// Expectation: The max-plus model predicts 24 us, not the serialized-host 34 us.
TEST(LazySchedulerReplaySchedule, ModelsIndependentHostLanes) {
  const std::vector<ReplayScheduleNode> nodes(3, {{}, {2.0, 3.0, 5.0}, 4.0, true, false});
  const auto result = BuildReplaySchedule(nodes, 3);
  EXPECT_DOUBLE_EQ(result.original_makespan_us, 24.0);
  EXPECT_DOUBLE_EQ(result.original_idle_us, 12.0);
}

/// Feature: Unmodeled effects are hard scheduling fences.
/// Description: A long independent device node lies after an opaque task.
/// Expectation: Neither automatic nor explicit order validation may move it across the fence.
TEST(LazySchedulerReplaySchedule, RejectsCrossFenceMovement) {
  const std::vector<ReplayScheduleNode> nodes = {{{}, {10.0, 0.0, 0.0}, 0.0, true, false},
                                                 {{}, {1.0, 0.0, 0.0}, 1.0, true, true},
                                                 {{}, {1.0, 0.0, 0.0}, 20.0, true, false}};
  EXPECT_EQ(BuildReplaySchedule(nodes, 3).order, (std::vector<size_t>{0, 1, 2}));
  EXPECT_FALSE(IsLegalReplayOrder(nodes, {2, 1, 0}));
  EXPECT_FALSE(IsLegalReplayOrder(nodes, {0, 0, 2}));
  EXPECT_FALSE(IsLegalReplayOrder(nodes, {0, 1}));
  EXPECT_FALSE(IsLegalReplayOrder(nodes, {0, 1, 9}));
}

/// Feature: Missing profiles cannot invalidate ordering or manufacture cost estimates.
/// Description: All nodes have unknown costs but a real producer-consumer edge.
/// Expectation: Source order is retained and no whole-plan prediction is claimed.
TEST(LazySchedulerReplaySchedule, UnknownCostsRemainSourceOrdered) {
  std::vector<ReplayScheduleNode> nodes(4);
  nodes[3].predecessors = {0, 2};
  const auto result = BuildReplaySchedule(nodes, 4);
  EXPECT_EQ(result.order, (std::vector<size_t>{0, 1, 2, 3}));
  EXPECT_FALSE(result.all_costs_known);
  EXPECT_EQ(result.dependency_edges, 2);
  EXPECT_DOUBLE_EQ(result.scheduled_makespan_us, 0.0);
}

/// Feature: Invalid source graphs are not silently rescheduled.
/// Description: An input depends on an as-yet-uncreated value, or a zero window is requested.
/// Expectation: Planning fails closed.
TEST(LazySchedulerReplaySchedule, RejectsInvalidSourceGraph) {
  std::vector<ReplayScheduleNode> nodes(2);
  nodes[0].predecessors = {1};
  EXPECT_THROW(BuildReplaySchedule(nodes, 2), std::invalid_argument);
  EXPECT_THROW(BuildReplaySchedule({}, 0), std::invalid_argument);
  EXPECT_TRUE(BuildReplaySchedule({}, 1).order.empty());
}

TEST(LazySchedulerReplaySchedule, ExplicitSearchOrderIsValidatedAndNotSilentlyReplaced) {
  std::vector<ReplayScheduleNode> nodes(3);
  for (auto &node : nodes) node.cost_known = true;
  nodes[0].host_us = {0., 1., 0.};
  nodes[0].device_us = 10.;
  nodes[1].host_us = {0., 10., 0.};
  nodes[1].device_us = 1.;
  nodes[2].predecessors = {0, 1};
  nodes[2].host_us = {0., 2., 0.};
  nodes[2].device_us = 1.;
  const auto candidate = BuildReplaySchedule(nodes, 1, {1, 0, 2});
  EXPECT_EQ(candidate.order, (std::vector<size_t>{1, 0, 2}));
  EXPECT_GT(candidate.scheduled_makespan_us, candidate.original_makespan_us);
  EXPECT_THROW(BuildReplaySchedule(nodes, 1, {0, 2, 1}), std::invalid_argument);
  EXPECT_THROW(BuildReplaySchedule(nodes, 1, {0, 1}), std::invalid_argument);
  nodes[1].fence = true;
  EXPECT_THROW(BuildReplaySchedule(nodes, 1, {1, 0, 2}), std::invalid_argument);
}

/// Feature: Greedy predictions are checked against the original order.
/// Description: Random acyclic graphs exercise joins, fences, windows and stage heterogeneity.
/// Expectation: Plans remain legal permutations and never choose a worse complete known-cost prediction.
TEST(LazySchedulerReplaySchedule, PreservesLegalityAndNonworseningPrediction) {
  std::mt19937 random(20260916);
  for (size_t sample = 0; sample < 100; ++sample) {
    std::vector<ReplayScheduleNode> nodes(20);
    for (size_t index = 0; index < nodes.size(); ++index) {
      auto &node = nodes[index];
      node.cost_known = true;
      node.fence = index == 5 || index == 15;
      for (auto &lane : node.host_us) lane = static_cast<double>(random() % 6);
      node.device_us = static_cast<double>(random() % 21);
      for (size_t predecessor = 0; predecessor < index; ++predecessor) {
        if (random() % 8 == 0) node.predecessors.push_back(predecessor);
      }
    }
    const auto result = BuildReplaySchedule(nodes, 8);
    EXPECT_TRUE(IsLegalReplayOrder(nodes, result.order));
    EXPECT_LE(result.scheduled_makespan_us, result.original_makespan_us);
  }
}
}  // namespace mindspore::pynative
