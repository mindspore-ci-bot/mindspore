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

#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "pynative/lazy_scheduler_aclgraph_strategy.h"
#include "pynative/utils/runtime/lazy_scheduler_cost_registry.h"

namespace mindspore::pynative {
namespace {
AclGraphCandidateCost Known(size_t index, double device_host_us, size_t backend_tasks = 1) {
  return AclGraphCandidateCost{index, backend_tasks, device_host_us, true};
}
}  // namespace

TEST(LazySchedulerAclGraphStrategy, BufferReuseNeverAliasesSameOperatorInputsAndOutputs) {
  const auto plan = PlanAclGraphBufferReuse({{0, 2, 4096}, {2, 4, 4096}, {3, 3, 2048}});
  ASSERT_TRUE(plan.valid);
  EXPECT_EQ(plan.assignments[0], plan.assignments[2]);
  EXPECT_NE(plan.assignments[0], plan.assignments[1]);
  EXPECT_EQ(plan.original_bytes, 10240);
  EXPECT_EQ(plan.arena_bytes, 8192);
}

TEST(LazySchedulerAclGraphStrategy, BufferReuseKeepsLongLivedBranchValues) {
  const auto plan = PlanAclGraphBufferReuse({{0, 8, 64}, {1, 2, 64}, {3, 4, 64}, {5, 7, 64}, {8, 9, 64}});
  ASSERT_TRUE(plan.valid);
  EXPECT_EQ(plan.assignments[1], plan.assignments[2]);
  EXPECT_EQ(plan.assignments[2], plan.assignments[3]);
  EXPECT_NE(plan.assignments[0], plan.assignments[4]);
  EXPECT_EQ(plan.arena_bytes, 128);
}

TEST(LazySchedulerAclGraphStrategy, BufferReuseHandlesUnsortedSizesAndRejectsOverflow) {
  const std::vector<AclGraphBufferLifetime> buffers{{8, 9, 32}, {0, 1, 128}, {2, 3, 64}, {4, 5, 256}};
  const auto plan = PlanAclGraphBufferReuse(buffers);
  ASSERT_TRUE(plan.valid);
  for (size_t i = 0; i < buffers.size(); ++i) {
    EXPECT_GE(plan.slot_bytes[plan.assignments[i]], buffers[i].bytes);
    for (size_t j = 0; j < i; ++j) {
      if (plan.assignments[i] == plan.assignments[j]) {
        EXPECT_TRUE(buffers[i].end < buffers[j].begin || buffers[j].end < buffers[i].begin);
      }
    }
  }
  EXPECT_FALSE(PlanAclGraphBufferReuse({{2, 1, 64}}).valid);
  EXPECT_FALSE(PlanAclGraphBufferReuse({{0, 1, 0}}).valid);
  EXPECT_FALSE(PlanAclGraphBufferReuse({{0, 1, SIZE_MAX}, {2, 3, 1}}).valid);
}

TEST(LazySchedulerAclGraphStrategy, BufferReuseGrowsReleasedSlotsBeforeAllocation) {
  const auto plan = PlanAclGraphBufferReuse({{0, 1, 64}, {0, 4, 32}, {2, 3, 256}, {5, 6, 512}});
  ASSERT_TRUE(plan.valid);
  EXPECT_EQ(plan.slot_bytes.size(), 2);
  EXPECT_EQ(plan.assignments[0], plan.assignments[2]);
  EXPECT_EQ(plan.assignments[2], plan.assignments[3]);
  EXPECT_NE(plan.assignments[0], plan.assignments[1]);
  EXPECT_EQ(plan.arena_bytes, 544);
  EXPECT_EQ(plan.slot_bytes[plan.assignments[0]], 512);
}

/// Feature: Profile-guided ACLGraph lowering.
/// Description: A legal region saves more residual host time than its graph launch and preparation costs.
/// Expectation: The region is selected and its predicted costs are exported exactly.
TEST(LazySchedulerAclGraphStrategy, LowersOnlyWhenProfilePredictsSavings) {
  const AclGraphCostModel model{4.0, 0.5, 1.0, 2, true};
  const auto decision = DecideAclGraphRegion({Known(0, 4.0), Known(1, 5.0)}, model);
  EXPECT_TRUE(decision.lower);
  EXPECT_DOUBLE_EQ(decision.device_replay_host_us, 9.0);
  EXPECT_DOUBLE_EQ(decision.aclgraph_host_us, 5.0);
  EXPECT_DOUBLE_EQ(decision.predicted_savings_us, 4.0);
}

/// Feature: Profile-guided ACLGraph lowering.
/// Description: Graph replay would cost more host time than individual Device closures.
/// Expectation: The planner preserves per-operator Device replay.
TEST(LazySchedulerAclGraphStrategy, RejectsUnprofitableRegion) {
  const AclGraphCostModel model{8.0, 1.0, 0.0, 2, true};
  const auto decision = DecideAclGraphRegion({Known(0, 2.0), Known(1, 3.0)}, model);
  EXPECT_FALSE(decision.lower);
  EXPECT_EQ(decision.reason, "profile predicts per-operator Device replay is cheaper");
}

/// Feature: Profile-guided ACLGraph lowering.
/// Description: One otherwise legal operator lacks a representative Device profile.
/// Expectation: Unknown cost is conservative and prevents regional graph lowering.
TEST(LazySchedulerAclGraphStrategy, RejectsUnknownOperatorProfile) {
  const AclGraphCostModel model{2.0, 0.0, 0.0, 2, true};
  auto unknown = Known(1, 0.0);
  unknown.profile_known = false;
  const auto decision = DecideAclGraphRegion({Known(0, 5.0), unknown}, model);
  EXPECT_FALSE(decision.lower);
  EXPECT_EQ(decision.reason, "per-operator Device replay profile is unavailable");
}

/// Feature: Profile-guided ACLGraph lowering.
/// Description: A single operator is cheaper in isolation but below the calibrated regional minimum.
/// Expectation: The planner rejects the fragment to avoid graph-launch fragmentation.
TEST(LazySchedulerAclGraphStrategy, EnforcesMinimumRegionSize) {
  const AclGraphCostModel model{1.0, 0.0, 0.0, 2, true};
  const auto decision = DecideAclGraphRegion({Known(0, 10.0)}, model);
  EXPECT_FALSE(decision.lower);
  EXPECT_EQ(decision.reason, "region is smaller than the profiled ACLGraph minimum");
}

TEST(LazySchedulerAclGraphStrategy, UnknownConnectorUsesOnlyZeroSavingsFloor) {
  const AclGraphCostModel model{8.0, 1.0, 1.0, 2, true};
  AclGraphCandidateCost connector{1, 2, 0.0, false, true};
  const auto joined = DecideAclGraphRegion({Known(0, 7.0), connector, Known(2, 7.0)}, model);
  EXPECT_TRUE(joined.lower);
  EXPECT_DOUBLE_EQ(joined.device_replay_host_us, 14.0);
  EXPECT_DOUBLE_EQ(joined.aclgraph_host_us, 12.0);
  EXPECT_FALSE(DecideAclGraphRegion({connector, connector}, model).lower);
  connector.device_replay_host_us = 100.0;
  EXPECT_FALSE(DecideAclGraphRegion({Known(0, 7.0), connector}, model).lower);
}

/// Feature: ACLGraph plan-cache footprint budget.
/// Description: A profitable region would push the retained plan beyond its configured memory budget.
/// Expectation: Exact-boundary plans fit, oversized plans and arithmetic overflow are rejected conservatively.
TEST(LazySchedulerAclGraphStrategy, EnforcesPlanFootprintBudget) {
  EXPECT_TRUE(FitsAclGraphPlanBudget(100, 200, 300, 400, 1000));
  EXPECT_FALSE(FitsAclGraphPlanBudget(100, 200, 301, 400, 1000));
  EXPECT_FALSE(
    FitsAclGraphPlanBudget(std::numeric_limits<size_t>::max() - 4, 2, 2, 2, std::numeric_limits<size_t>::max() - 1));
  EXPECT_TRUE(FitsAclGraphPlanBudget(std::numeric_limits<size_t>::max(), 1, 1, 1, std::numeric_limits<size_t>::max()));
}

/// Feature: Cost-key normalization for legacy DeviceOp profiles.
/// Description: Profiler exports legacy Tensor dtypes as Tensor[Float32], while replay metadata stores Float32.
/// Expectation: Both spellings resolve to the same registry key.
TEST(LazySchedulerAclGraphStrategy, NormalizesLegacyTensorDtypeWrapper) {
  runtime::LazySchedulerCostRegistry registry;
  EXPECT_TRUE(registry.Register("LayerNorm", {{2, 128, 256}, {256}, {256}},
                                {"Tensor[Float32]", "Tensor[Float32]", "Tensor[Float32]"}, 18.0, 6.0));
  runtime::LazySchedulerCostRegistry::OpCost cost;
  EXPECT_TRUE(registry.Lookup("LayerNorm", {{2, 128, 256}, {256}, {256}}, {"Float32", "Float32", "Float32"}, &cost));
  EXPECT_DOUBLE_EQ(cost.cpu_us, 18.0);
  EXPECT_DOUBLE_EQ(cost.npu_us, 6.0);
}

/// Feature: Conservative operator-level fallback for profiler signature drift.
/// Description: Exact runtime metadata can differ from an offline profiler signature for the same operator.
/// Expectation: The fallback uses the minimum observed host cost and is cleared with the exact registry.
TEST(LazySchedulerAclGraphStrategy, UsesConservativeProfileFloor) {
  auto &registry = runtime::LazySchedulerCostRegistry::GetInstance();
  registry.Clear();
  EXPECT_TRUE(registry.Register("Reshape", {{2, 128, 256}}, {"Tensor[Float32]"}, 18.0, 6.0));
  EXPECT_TRUE(registry.Register("Reshape", {{4, 128, 256}}, {"Tensor[Float32]"}, 11.0, 7.0));
  runtime::LazySchedulerCostRegistry::OpCost cost;
  EXPECT_TRUE(registry.LookupConservativeOpCost("reshape", &cost));
  EXPECT_DOUBLE_EQ(cost.cpu_us, 11.0);
  EXPECT_DOUBLE_EQ(cost.npu_us, 7.0);
  registry.Clear();
  EXPECT_FALSE(registry.LookupConservativeOpCost("Reshape", &cost));
}

}  // namespace mindspore::pynative
