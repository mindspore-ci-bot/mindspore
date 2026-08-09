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

#include "pynative/mint_lazy_scheduler_reorder_strategy.h"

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
}  // namespace mindspore::pynative
