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

#ifdef ENABLE_LAZY_SCHEDULER
#include "include/pynative/utils/runtime/lazy_scheduler_cost_registry.h"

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
  if (NormalizeText(op_name).empty() || input_shapes.size() != input_dtypes.size() ||
      std::any_of(input_dtypes.begin(), input_dtypes.end(),
                  [](const auto &dtype) { return NormalizeText(dtype).empty(); }) ||
      !std::isfinite(cpu_us) || !std::isfinite(npu_us) || cpu_us <= 0.0 || npu_us <= 0.0) {
    return false;
  }
  const auto key = BuildKey(op_name, input_shapes, input_dtypes);
  std::unique_lock<std::shared_mutex> lock(mutex_);
  cost_table_[key] = OpCost{cpu_us, npu_us};
  (void)epoch_.fetch_add(1, std::memory_order_acq_rel);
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

void LazySchedulerCostRegistry::Clear() {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  cost_table_.clear();
  (void)epoch_.fetch_add(1, std::memory_order_acq_rel);
}

uint64_t LazySchedulerCostRegistry::GetEpoch() const { return epoch_.load(std::memory_order_acquire); }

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
#endif
