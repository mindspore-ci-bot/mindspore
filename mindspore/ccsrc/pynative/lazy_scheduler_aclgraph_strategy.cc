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

#include "pynative/lazy_scheduler_aclgraph_strategy.h"

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace mindspore::pynative {

AclGraphBufferReusePlan PlanAclGraphBufferReuse(const std::vector<AclGraphBufferLifetime> &buffers) {
  AclGraphBufferReusePlan plan;
  std::vector<size_t> order(buffers.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&buffers](size_t a, size_t b) { return buffers[a].begin < buffers[b].begin; });
  std::vector<size_t> ends;
  plan.assignments.resize(buffers.size());
  for (const auto index : order) {
    const auto &buffer = buffers[index];
    if (buffer.begin > buffer.end || buffer.bytes == 0 ||
        buffer.bytes > std::numeric_limits<size_t>::max() - plan.original_bytes) {
      return {};
    }
    plan.original_bytes += buffer.bytes;
    size_t selected = SIZE_MAX;
    for (size_t slot = 0; slot < ends.size(); ++slot) {
      if (ends[slot] < buffer.begin && plan.slot_bytes[slot] >= buffer.bytes &&
          (selected == SIZE_MAX || plan.slot_bytes[slot] < plan.slot_bytes[selected])) {
        selected = slot;
      }
    }
    if (selected == SIZE_MAX) {
      // This is an offline plan: slots have not been allocated yet. Grow a
      // free slot instead of leaving it unused and creating another buffer.
      // Choose the largest free slot to minimize the capacity increase.
      for (size_t slot = 0; slot < ends.size(); ++slot) {
        if (ends[slot] < buffer.begin && (selected == SIZE_MAX || plan.slot_bytes[slot] > plan.slot_bytes[selected])) {
          selected = slot;
        }
      }
    }
    if (selected == SIZE_MAX) {
      selected = ends.size();
      ends.push_back(buffer.end);
      plan.slot_bytes.push_back(buffer.bytes);
      plan.arena_bytes += buffer.bytes;  // Bounded by the checked original-byte sum.
    } else {
      ends[selected] = buffer.end;
      if (buffer.bytes > plan.slot_bytes[selected]) {
        plan.arena_bytes += buffer.bytes - plan.slot_bytes[selected];
        plan.slot_bytes[selected] = buffer.bytes;
      }
    }
    plan.assignments[index] = selected;
  }
  plan.valid = !buffers.empty();
  return plan;
}

AclGraphRegionDecision DecideAclGraphRegion(const std::vector<AclGraphCandidateCost> &candidates,
                                            const AclGraphCostModel &model) {
  AclGraphRegionDecision decision;
  decision.op_count = candidates.size();
  if (!model.valid || !std::isfinite(model.launch_us) || !std::isfinite(model.prepare_us_per_op) ||
      !std::isfinite(model.min_savings_us) || model.launch_us < 0.0 || model.prepare_us_per_op < 0.0 ||
      model.min_savings_us < 0.0 || model.min_ops == 0) {
    decision.reason = "ACLGraph cost profile is unavailable or invalid";
    return decision;
  }
  if (candidates.size() < model.min_ops) {
    decision.reason = "region is smaller than the profiled ACLGraph minimum";
    return decision;
  }
  for (const auto &candidate : candidates) {
    decision.backend_task_count += candidate.backend_task_count;
    const bool valid_lower_bound = candidate.zero_cost_lower_bound && candidate.device_replay_host_us == 0.0;
    if ((!candidate.profile_known && !valid_lower_bound) || !std::isfinite(candidate.device_replay_host_us) ||
        candidate.device_replay_host_us < 0.0) {
      decision.reason = "per-operator Device replay profile is unavailable";
      return decision;
    }
    decision.device_replay_host_us += candidate.device_replay_host_us;
  }
  decision.aclgraph_host_us =
    model.launch_us + model.prepare_us_per_op * static_cast<double>(decision.backend_task_count);
  decision.predicted_savings_us = decision.device_replay_host_us - decision.aclgraph_host_us;
  decision.lower = decision.predicted_savings_us >= model.min_savings_us;
  if (!decision.lower) {
    decision.reason = "profile predicts per-operator Device replay is cheaper";
  }
  return decision;
}

bool FitsAclGraphPlanBudget(size_t plan_host_bytes, size_t pinned_device_bytes, size_t candidate_device_bytes,
                            size_t captured_output_bytes, size_t budget_bytes) {
  if (budget_bytes == std::numeric_limits<size_t>::max()) {
    return true;
  }
  size_t total = 0;
  const auto add = [&total](size_t value) {
    if (value > std::numeric_limits<size_t>::max() - total) {
      total = std::numeric_limits<size_t>::max();
      return;
    }
    total += value;
  };
  add(plan_host_bytes);
  add(pinned_device_bytes);
  add(candidate_device_bytes);
  add(captured_output_bytes);
  return total <= budget_bytes;
}

}  // namespace mindspore::pynative
