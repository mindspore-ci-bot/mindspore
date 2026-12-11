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

#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_ACLGRAPH_STRATEGY_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_ACLGRAPH_STRATEGY_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "include/utils/visible.h"

namespace mindspore::pynative {

// Profile values used by DyGE Equation 1. Device replay and ACLGraph execute
// the same kernels, so the comparison intentionally includes only residual
// host work that differs between the two alternatives.
struct PYNATIVE_EXPORT AclGraphCostModel {
  double launch_us{0.0};
  double prepare_us_per_op{0.0};
  double min_savings_us{0.0};
  size_t min_ops{2};
  bool valid{false};
};

struct PYNATIVE_EXPORT AclGraphCandidateCost {
  size_t entry_index{0};
  size_t backend_task_count{0};
  double device_replay_host_us{0.0};
  bool profile_known{false};
  bool zero_cost_lower_bound{false};
};

struct PYNATIVE_EXPORT AclGraphRegionDecision {
  bool lower{false};
  double device_replay_host_us{0.0};
  double aclgraph_host_us{0.0};
  double predicted_savings_us{0.0};
  size_t op_count{0};
  size_t backend_task_count{0};
  std::string reason{};
};

struct AclGraphBufferLifetime {
  size_t begin{0};
  size_t end{0};
  size_t bytes{0};
};

struct AclGraphBufferReusePlan {
  bool valid{false};
  std::vector<size_t> assignments{};
  std::vector<size_t> slot_bytes{};
  size_t original_bytes{0};
  size_t arena_bytes{0};
};

// End is the last consuming operator, not its launch-start boundary. An
// output cannot overwrite an input consumed by that SAME operator.
PYNATIVE_EXPORT AclGraphBufferReusePlan PlanAclGraphBufferReuse(const std::vector<AclGraphBufferLifetime> &buffers);

// This function is deliberately independent of Ascend runtime objects. It is
// used by both the replay planner and focused unit tests. Unknown connectors
// need an explicit zero-savings lower bound; unprofitable regions retain
// per-operator Device replay.
PYNATIVE_EXPORT AclGraphRegionDecision DecideAclGraphRegion(const std::vector<AclGraphCandidateCost> &candidates,
                                                            const AclGraphCostModel &model);

// Use saturating arithmetic so an overflow can never turn an oversized plan
// into an apparently legal one. A SIZE_MAX budget disables this optional
// constraint for native-only callers that do not own a public plan cache.
PYNATIVE_EXPORT bool FitsAclGraphPlanBudget(size_t plan_host_bytes, size_t pinned_device_bytes,
                                            size_t candidate_device_bytes, size_t captured_output_bytes,
                                            size_t budget_bytes);

}  // namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_ACLGRAPH_STRATEGY_H_
