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
#include "gtest/gtest.h"
#include "pynative/mint_lazy_scheduler_reorder_strategy.h"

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
TEST(MintLazySchedulerReorderStrategy, MinimizesPredictedGapFirst) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 7.0, 100.0, 100.0), Known(1, 2.0, 1.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: Ready nodes have equal gaps but different remaining host paths.
/// Expectation: The longer residual host pressure wins the tie.
TEST(MintLazySchedulerReorderStrategy, FavorsResidualHostPressure) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 2.0, 10.0, 100.0), Known(1, 2.0, 20.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: Ready nodes have equal gaps and host pressure.
/// Expectation: The larger device duration wins the tie.
TEST(MintLazySchedulerReorderStrategy, FavorsDeviceDuration) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(0, 2.0, 10.0, 5.0), Known(1, 2.0, 10.0, 8.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler gap-guided reorder strategy.
/// Description: All profiled ranking metrics are equal.
/// Expectation: Source order provides deterministic stability.
TEST(MintLazySchedulerReorderStrategy, UsesSourceOrderAsFinalTieBreak) {
  const std::vector<ReorderCandidateMetrics> candidates = {Known(5, 2.0, 10.0, 8.0, 0), Known(3, 2.0, 10.0, 8.0, 1)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler missing-profile fallback.
/// Description: A frontier contains both known-cost and unknown-cost candidates.
/// Expectation: A known-cost candidate ranks ahead of Algorithm 1's negative-infinity fallback key.
TEST(MintLazySchedulerReorderStrategy, KnownCostRanksAheadOfUnknownCost) {
  const std::vector<ReorderCandidateMetrics> candidates = {Unknown(0), Known(1, 100.0, 0.0, 1.0)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}

/// Feature: LazyScheduler missing-profile fallback.
/// Description: Every dependency-ready candidate has unknown cost.
/// Expectation: Dispatch falls back to source order.
TEST(MintLazySchedulerReorderStrategy, UnknownCostsUseSourceOrder) {
  const std::vector<ReorderCandidateMetrics> candidates = {Unknown(9, 0), Unknown(4, 1), Unknown(7, 2)};
  EXPECT_EQ(SelectBestReorderCandidateIndex(candidates), static_cast<size_t>(1));
}
}  // namespace mindspore::pynative
