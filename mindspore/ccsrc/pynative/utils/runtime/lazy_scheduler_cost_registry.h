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

#ifndef MINDSPORE_CCSRC_PYNATIVE_UTILS_RUNTIME_LAZY_SCHEDULER_COST_REGISTRY_H_
#define MINDSPORE_CCSRC_PYNATIVE_UTILS_RUNTIME_LAZY_SCHEDULER_COST_REGISTRY_H_

#include <atomic>
#include <cstddef>
#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "mindapi/base/shape_vector.h"
#include "include/backend/visible.h"

namespace mindspore {
namespace runtime {
class BACKEND_EXPORT LazySchedulerCostRegistry {
 public:
  struct OpCost {
    double cpu_us{0.0};
    double npu_us{0.0};
  };

  struct AclGraphCost {
    double launch_us{0.0};
    double prepare_us_per_op{0.0};
    double min_savings_us{0.0};
    size_t min_ops{2};
  };

  LazySchedulerCostRegistry() = default;
  ~LazySchedulerCostRegistry() = default;
  LazySchedulerCostRegistry(const LazySchedulerCostRegistry &) = delete;
  LazySchedulerCostRegistry &operator=(const LazySchedulerCostRegistry &) = delete;

  static LazySchedulerCostRegistry &GetInstance();

  bool Register(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
                const std::vector<std::string> &input_dtypes, double cpu_us, double npu_us);
  bool Lookup(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
              const std::vector<std::string> &input_dtypes, OpCost *cost) const;
  bool LookupConservativeOpCost(const std::string &op_name, OpCost *cost) const;
  bool RegisterAclGraphCost(double launch_us, double prepare_us_per_op, size_t min_ops, double min_savings_us);
  bool LookupAclGraphCost(AclGraphCost *cost) const;
  void ClearAclGraphCost();
  void Clear();
  uint64_t GetEpoch() const;

 private:
  static std::string BuildKey(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
                              const std::vector<std::string> &input_dtypes);
  static ShapeVector NormalizeShape(const ShapeVector &shape);
  static std::string NormalizeDtype(const std::string &dtype);

  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, OpCost> cost_table_;
  std::unordered_map<std::string, OpCost> conservative_op_costs_;
  AclGraphCost aclgraph_cost_{};
  bool has_aclgraph_cost_{false};
  std::atomic<uint64_t> epoch_{1};
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_PYNATIVE_UTILS_RUNTIME_LAZY_SCHEDULER_COST_REGISTRY_H_
