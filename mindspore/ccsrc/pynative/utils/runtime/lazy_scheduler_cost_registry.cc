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

#include "pynative/utils/runtime/lazy_scheduler_cost_registry.h"

#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <mutex>
#include <sstream>

namespace mindspore {
namespace runtime {
namespace {
constexpr int64_t kDynamicDim = -1;

std::string NormalizeText(std::string text) {
  std::string normalized;
  normalized.reserve(text.size());
  for (char c : text) {
    if (std::isspace(static_cast<unsigned char>(c)) == 0) {
      normalized.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
  }
  return normalized;
}
}  // namespace

LazySchedulerCostRegistry &LazySchedulerCostRegistry::GetInstance() {
  static LazySchedulerCostRegistry instance;
  return instance;
}

bool LazySchedulerCostRegistry::Register(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
                                         const std::vector<std::string> &input_dtypes, double cpu_us, double npu_us) {
  if (op_name.empty() || input_shapes.size() != input_dtypes.size() || !std::isfinite(cpu_us) ||
      !std::isfinite(npu_us) || cpu_us < 0.0 || npu_us < 0.0) {
    return false;
  }
  const auto key = BuildKey(op_name, input_shapes, input_dtypes);
  const auto normalized_op_name = NormalizeText(op_name);
  std::unique_lock<std::shared_mutex> lock(mutex_);
  cost_table_[key] = OpCost{cpu_us, npu_us};
  const auto representative = conservative_op_costs_.find(normalized_op_name);
  if (representative == conservative_op_costs_.end() || cpu_us < representative->second.cpu_us) {
    conservative_op_costs_[normalized_op_name] = OpCost{cpu_us, npu_us};
  }
  (void)epoch_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool LazySchedulerCostRegistry::Lookup(const std::string &op_name, const std::vector<ShapeVector> &input_shapes,
                                       const std::vector<std::string> &input_dtypes, OpCost *cost) const {
  if (cost == nullptr || op_name.empty() || input_shapes.size() != input_dtypes.size()) {
    return false;
  }
  const auto key = BuildKey(op_name, input_shapes, input_dtypes);
  std::shared_lock<std::shared_mutex> lock(mutex_);
  auto iter = cost_table_.find(key);
  if (iter == cost_table_.end()) {
    return false;
  }
  *cost = iter->second;
  return true;
}

bool LazySchedulerCostRegistry::LookupConservativeOpCost(const std::string &op_name, OpCost *cost) const {
  if (cost == nullptr || op_name.empty()) {
    return false;
  }
  const auto normalized_op_name = NormalizeText(op_name);
  std::shared_lock<std::shared_mutex> lock(mutex_);
  const auto iter = conservative_op_costs_.find(normalized_op_name);
  if (iter == conservative_op_costs_.end()) {
    return false;
  }
  *cost = iter->second;
  return true;
}

bool LazySchedulerCostRegistry::RegisterAclGraphCost(double launch_us, double prepare_us_per_op, size_t min_ops,
                                                     double min_savings_us) {
  if (!std::isfinite(launch_us) || !std::isfinite(prepare_us_per_op) || !std::isfinite(min_savings_us) ||
      launch_us < 0.0 || prepare_us_per_op < 0.0 || min_savings_us < 0.0 || min_ops == 0) {
    return false;
  }
  std::unique_lock<std::shared_mutex> lock(mutex_);
  aclgraph_cost_ = AclGraphCost{launch_us, prepare_us_per_op, min_savings_us, min_ops};
  has_aclgraph_cost_ = true;
  (void)epoch_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool LazySchedulerCostRegistry::LookupAclGraphCost(AclGraphCost *cost) const {
  if (cost == nullptr) {
    return false;
  }
  std::shared_lock<std::shared_mutex> lock(mutex_);
  if (!has_aclgraph_cost_) {
    return false;
  }
  *cost = aclgraph_cost_;
  return true;
}

void LazySchedulerCostRegistry::ClearAclGraphCost() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  aclgraph_cost_ = AclGraphCost{};
  has_aclgraph_cost_ = false;
  (void)epoch_.fetch_add(1, std::memory_order_relaxed);
}

void LazySchedulerCostRegistry::Clear() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  cost_table_.clear();
  conservative_op_costs_.clear();
  (void)epoch_.fetch_add(1, std::memory_order_relaxed);
}

uint64_t LazySchedulerCostRegistry::GetEpoch() const { return epoch_.load(std::memory_order_relaxed); }

ShapeVector LazySchedulerCostRegistry::NormalizeShape(const ShapeVector &shape) {
  ShapeVector normalized_shape;
  normalized_shape.reserve(shape.size());
  for (const auto dim : shape) {
    normalized_shape.emplace_back(dim < 0 ? kDynamicDim : dim);
  }
  return normalized_shape;
}

std::string LazySchedulerCostRegistry::NormalizeDtype(const std::string &dtype) {
  if (dtype.empty()) {
    return "unknown";
  }
  auto normalized_dtype = NormalizeText(dtype);
  constexpr auto kTensorPrefix = "tensor[";
  if (normalized_dtype.rfind(kTensorPrefix, 0) == 0 && normalized_dtype.back() == ']') {
    normalized_dtype =
      normalized_dtype.substr(std::char_traits<char>::length(kTensorPrefix),
                              normalized_dtype.size() - std::char_traits<char>::length(kTensorPrefix) - 1);
  }
  auto dot_pos = normalized_dtype.rfind('.');
  if (dot_pos != std::string::npos && dot_pos + 1 < normalized_dtype.size()) {
    normalized_dtype = normalized_dtype.substr(dot_pos + 1);
  }
  return normalized_dtype.empty() ? "unknown" : normalized_dtype;
}

std::string LazySchedulerCostRegistry::BuildKey(const std::string &op_name,
                                                const std::vector<ShapeVector> &input_shapes,
                                                const std::vector<std::string> &input_dtypes) {
  std::ostringstream oss;
  oss << NormalizeText(op_name) << "#n=" << input_shapes.size() << "#";
  for (size_t i = 0; i < input_shapes.size(); ++i) {
    const auto normalized_shape = NormalizeShape(input_shapes[i]);
    const auto normalized_dtype = NormalizeDtype(input_dtypes[i]);
    oss << "[" << normalized_dtype << ":";
    for (size_t j = 0; j < normalized_shape.size(); ++j) {
      if (j != 0) {
        oss << ",";
      }
      oss << normalized_shape[j];
    }
    oss << "]";
  }
  return oss.str();
}
}  // namespace runtime
}  // namespace mindspore
