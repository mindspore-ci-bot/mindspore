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

#include "pynative/lazy_scheduler_symbolic_shape.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mindspore::pynative {
namespace {
using Kind = SymbolicDim::Kind;

std::string NormalizeOpName(const std::string &op_name) {
  std::string result;
  result.reserve(op_name.size());
  std::transform(op_name.begin(), op_name.end(), std::back_inserter(result),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return result;
}

bool ContainsAny(const std::string &name, const std::vector<std::string> &tokens) {
  return std::any_of(tokens.begin(), tokens.end(),
                     [&name](const auto &token) { return name.find(token) != std::string::npos; });
}

bool IsMatMul(const std::string &name) { return name.find("matmul") != std::string::npos || name == "mmext"; }

bool IsConcat(const std::string &name) {
  return name.find("concat") != std::string::npos || name == "cat" || name == "catext";
}

bool IsReduction(const std::string &name) {
  return ContainsAny(name, {"reduce", "sumext", "meanext", "prodext", "argmax", "argmin", "nansum"});
}

bool IsPermutation(const std::string &name) {
  return ContainsAny(name, {"transpose", "permute", "swapaxes", "movedim"});
}

bool IsReshape(const std::string &name) {
  return ContainsAny(name, {"reshape", "flatten", "squeeze", "unsqueeze", "expanddims"}) || name == "view" ||
         name == "viewext" || name == "view_as" || name == "viewas";
}

bool IsSliceOrSplit(const std::string &name) {
  return ContainsAny(name, {"slice", "split", "chunk", "unstack", "narrow"});
}

bool IsElementwise(const std::string &name) {
  return ContainsAny(name,
                     {"add",        "sub",     "mul",     "div",      "pow",      "maximum",  "minimum",    "equal",
                      "greater",    "less",    "logical", "bitwise",  "where",    "lerp",     "maskedfill", "relu",
                      "silu",       "sigmoid", "tanh",    "gelu",     "softplus", "softsign", "hardswish",  "exp",
                      "log",        "sqrt",    "rsqrt",   "neg",      "abs",      "round",    "floor",      "ceil",
                      "reciprocal", "cast",    "clone",   "identity", "dropout",  "isfinite", "isinf",      "isnan"});
}

SymbolicShape AnyShape(size_t rank) { return SymbolicShape(rank, SymbolicDim::Any()); }

SymbolicShapeList AnyOutputs(const std::vector<ReplayTensorMetadata> &outputs) {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    result.push_back(AnyShape(output.shape.size()));
  }
  return result;
}

bool ConcreteBroadcastDim(int64_t lhs, int64_t rhs, int64_t *result) {
  if (result == nullptr) {
    return false;
  }
  if (lhs == rhs) {
    *result = lhs;
    return true;
  }
  if (lhs == 1) {
    *result = rhs;
    return true;
  }
  if (rhs == 1) {
    *result = lhs;
    return true;
  }
  return false;
}

std::optional<size_t> UniqueMatchingDimension(const ShapeVector &shape, int64_t value,
                                              const std::unordered_set<size_t> &excluded = {}) {
  size_t match = 0;
  size_t count = 0;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == value && excluded.count(i) == 0) {
      match = i;
      ++count;
    }
  }
  return count == 1 ? std::optional<size_t>(match) : std::nullopt;
}

std::optional<int64_t> ShapeElementCount(const ShapeVector &shape) {
  int64_t element_count = 1;
  for (const auto dimension : shape) {
    int64_t next_element_count = 0;
    if (dimension < 0 || __builtin_mul_overflow(element_count, dimension, &next_element_count)) {
      return std::nullopt;
    }
    element_count = next_element_count;
  }
  return element_count;
}
}  // namespace

struct SymbolicDim::Node {
  Kind kind{Kind::kAny};
  int64_t value{0};
  uint64_t resource_id{0};
  size_t dimension{0};
  std::shared_ptr<const Node> lhs{nullptr};
  std::shared_ptr<const Node> rhs{nullptr};
};

SymbolicDim SymbolicDim::Any() { return SymbolicDim(std::make_shared<Node>()); }

SymbolicDim SymbolicDim::Constant(int64_t value) {
  auto node = std::make_shared<Node>();
  node->kind = Kind::kConstant;
  node->value = value;
  return SymbolicDim(std::move(node));
}

SymbolicDim SymbolicDim::Symbol(uint64_t resource_id, size_t dimension) {
  auto node = std::make_shared<Node>();
  node->kind = Kind::kSymbol;
  node->resource_id = resource_id;
  node->dimension = dimension;
  return SymbolicDim(std::move(node));
}

SymbolicDim SymbolicDim::Guard(const SymbolicDim &value, const SymbolicDim &symbol, int64_t expected) {
  if (!value.IsPrecise() || !symbol.IsPrecise()) {
    return Any();
  }
  auto node = std::make_shared<Node>();
  node->kind = Kind::kGuard;
  node->value = expected;
  node->lhs = value.node_;
  node->rhs = symbol.node_;
  return SymbolicDim(std::move(node));
}

SymbolicDim SymbolicDim::Binary(Kind kind, const SymbolicDim &lhs, const SymbolicDim &rhs) {
  if (!lhs.IsPrecise() || !rhs.IsPrecise()) {
    return Any();
  }
  const bool lhs_constant = lhs.node_->kind == Kind::kConstant;
  const bool rhs_constant = rhs.node_->kind == Kind::kConstant;
  if (kind == Kind::kAdd) {
    if (lhs_constant && lhs.node_->value == 0) {
      return rhs;
    }
    if (rhs_constant && rhs.node_->value == 0) {
      return lhs;
    }
  } else if (kind == Kind::kMultiply) {
    if (lhs_constant && lhs.node_->value == 1) {
      return rhs;
    }
    if (rhs_constant && rhs.node_->value == 1) {
      return lhs;
    }
  } else if (kind == Kind::kFloorDiv && rhs_constant && rhs.node_->value == 1) {
    return lhs;
  } else if (kind == Kind::kBroadcast) {
    if (lhs_constant && lhs.node_->value == 1) {
      return rhs;
    }
    if (rhs_constant && rhs.node_->value == 1) {
      return lhs;
    }
  }
  auto node = std::make_shared<Node>();
  node->kind = kind;
  node->lhs = lhs.node_;
  node->rhs = rhs.node_;
  return SymbolicDim(std::move(node));
}

SymbolicDim SymbolicDim::Add(const SymbolicDim &lhs, const SymbolicDim &rhs) { return Binary(Kind::kAdd, lhs, rhs); }

SymbolicDim SymbolicDim::Multiply(const SymbolicDim &lhs, const SymbolicDim &rhs) {
  return Binary(Kind::kMultiply, lhs, rhs);
}

SymbolicDim SymbolicDim::FloorDiv(const SymbolicDim &lhs, const SymbolicDim &rhs) {
  return Binary(Kind::kFloorDiv, lhs, rhs);
}

SymbolicDim SymbolicDim::Broadcast(const SymbolicDim &lhs, const SymbolicDim &rhs) {
  return Binary(Kind::kBroadcast, lhs, rhs);
}

bool SymbolicDim::IsPrecise() const { return node_ != nullptr && node_->kind != Kind::kAny; }

std::optional<int64_t> SymbolicDim::Evaluate(const ReplayRuntimeShapes &runtime_shapes) const {
  SymbolicEvaluationCache cache;
  return EvaluateNode(node_, runtime_shapes, &cache);
}

std::optional<int64_t> SymbolicDim::Evaluate(const ReplayRuntimeShapes &runtime_shapes,
                                             SymbolicEvaluationCache *cache) const {
  if (cache == nullptr) {
    return Evaluate(runtime_shapes);
  }
  return EvaluateNode(node_, runtime_shapes, cache);
}

std::optional<int64_t> SymbolicDim::EvaluateNode(const std::shared_ptr<const Node> &node,
                                                 const ReplayRuntimeShapes &runtime_shapes,
                                                 SymbolicEvaluationCache *cache) {
  // Symbolic dimensions form a shared DAG. Residual connections can feed the
  // same subexpression into both sides of many later broadcast nodes, so a
  // tree walk becomes exponential on transformer backward graphs.
  if (node == nullptr || node->kind == Kind::kAny) {
    return std::nullopt;
  }
  const auto cached = cache->find(node.get());
  if (cached != cache->end()) {
    return cached->second;
  }
  std::optional<int64_t> result;
  if (node->kind == Kind::kConstant) {
    result = node->value;
  } else if (node->kind == Kind::kSymbol) {
    const auto iter = runtime_shapes.find(node->resource_id);
    if (iter != runtime_shapes.end() && node->dimension < iter->second.size()) {
      result = iter->second[node->dimension];
    }
  } else {
    const auto lhs_value = EvaluateNode(node->lhs, runtime_shapes, cache);
    const auto rhs_value = EvaluateNode(node->rhs, runtime_shapes, cache);
    if (lhs_value.has_value() && rhs_value.has_value()) {
      switch (node->kind) {
        case Kind::kAdd: {
          int64_t value = 0;
          if (!__builtin_add_overflow(*lhs_value, *rhs_value, &value)) {
            result = value;
          }
          break;
        }
        case Kind::kMultiply: {
          int64_t value = 0;
          if (!__builtin_mul_overflow(*lhs_value, *rhs_value, &value)) {
            result = value;
          }
          break;
        }
        case Kind::kFloorDiv:
          if (*rhs_value != 0 && !(*lhs_value == std::numeric_limits<int64_t>::min() && *rhs_value == -1)) {
            result = *lhs_value / *rhs_value;
          }
          break;
        case Kind::kBroadcast: {
          int64_t value = 0;
          if (ConcreteBroadcastDim(*lhs_value, *rhs_value, &value)) {
            result = value;
          }
          break;
        }
        case Kind::kGuard:
          if (*rhs_value == node->value) {
            result = lhs_value;
          }
          break;
        default:
          break;
      }
    }
  }
  // A preceding Frontend replay may populate a runtime Tensor that was not
  // available when an earlier boundary was checked. Do not retain failed
  // evaluations across operator boundaries within the same replay.
  if (result.has_value()) {
    cache->emplace(node.get(), result);
  }
  return result;
}

std::string SymbolicDim::ToString() const {
  constexpr size_t kMaxExpressionLength = 256;
  std::unordered_map<const Node *, std::string> cache;
  std::function<std::string(const std::shared_ptr<const Node> &)> format =
    [&](const std::shared_ptr<const Node> &node) -> std::string {
    if (node == nullptr || node->kind == Kind::kAny) {
      return "Any";
    }
    const auto cached = cache.find(node.get());
    if (cached != cache.end()) {
      return cached->second;
    }
    std::string result;
    if (node->kind == Kind::kConstant) {
      result = std::to_string(node->value);
    } else if (node->kind == Kind::kSymbol) {
      result = "s" + std::to_string(node->resource_id) + "[" + std::to_string(node->dimension) + "]";
    } else {
      const auto lhs = format(node->lhs);
      const auto rhs = format(node->rhs);
      if (node->kind == Kind::kGuard) {
        result = "guard(" + lhs + "," + rhs + "==" + std::to_string(node->value) + ")";
      } else {
        const char *op = node->kind == Kind::kAdd         ? "+"
                         : node->kind == Kind::kMultiply  ? "*"
                         : node->kind == Kind::kFloorDiv  ? "//"
                         : node->kind == Kind::kBroadcast ? "broadcast"
                                                          : "?";
        result = std::string(op) + "(" + lhs + "," + rhs + ")";
      }
    }
    if (result.size() > kMaxExpressionLength) {
      result.resize(kMaxExpressionLength - 3);
      result += "...";
    }
    cache.emplace(node.get(), result);
    return result;
  };
  return format(node_);
}

SymbolicShape SymbolicShapeAnalyzer::GetOrCreateInputShape(const ReplayTensorMetadata &input) {
  const auto iter = tensor_shapes_.find(input.resource_id);
  if (iter != tensor_shapes_.end()) {
    return iter->second;
  }
  SymbolicShape shape;
  shape.reserve(input.shape.size());
  for (size_t i = 0; i < input.shape.size(); ++i) {
    shape.push_back(SymbolicDim::Symbol(input.resource_id, i));
  }
  tensor_shapes_[input.resource_id] = shape;
  return shape;
}

SymbolicShapeList SymbolicShapeAnalyzer::Analyze(const std::string &op_name,
                                                 const std::vector<ReplayTensorMetadata> &inputs,
                                                 const std::vector<ReplayTensorMetadata> &outputs,
                                                 bool allow_specialization) {
  std::vector<SymbolicShape> input_shapes;
  input_shapes.reserve(inputs.size());
  for (const auto &input : inputs) {
    input_shapes.push_back(GetOrCreateInputShape(input));
  }

  const auto normalized_name = NormalizeOpName(op_name);
  SymbolicShapeList output_shapes;
  if (IsMatMul(normalized_name)) {
    const bool default_layout =
      normalized_name == "matmulext" || normalized_name == "mmext" || normalized_name == "matmul";
    output_shapes = AnalyzeMatMul(input_shapes, inputs, outputs, default_layout);
  } else if (IsConcat(normalized_name)) {
    output_shapes = AnalyzeConcat(input_shapes, inputs, outputs);
  } else if (IsReduction(normalized_name) && !input_shapes.empty()) {
    output_shapes = AnalyzeReduction(input_shapes[0], inputs[0], outputs);
  } else if (IsPermutation(normalized_name) && !input_shapes.empty()) {
    output_shapes = AnalyzePermutation(input_shapes[0], inputs[0], outputs);
  } else if (IsSliceOrSplit(normalized_name) && !input_shapes.empty()) {
    output_shapes = AnalyzeSliceOrSplit(input_shapes[0], inputs[0], outputs);
  } else if (IsReshape(normalized_name) && !input_shapes.empty()) {
    output_shapes = AnalyzeReshape(input_shapes[0], inputs[0], outputs);
  } else if (IsElementwise(normalized_name)) {
    output_shapes = AnalyzeElementwise(input_shapes, inputs, outputs);
  } else {
    output_shapes = AnyOutputs(outputs);
  }

  if (output_shapes.size() != outputs.size()) {
    output_shapes = AnyOutputs(outputs);
  }
  if (allow_specialization && !IsPrecise(output_shapes)) {
    output_shapes = Specialize(inputs, outputs);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (output_shapes[i].size() != outputs[i].shape.size()) {
      output_shapes[i] = AnyShape(outputs[i].shape.size());
    }
    tensor_shapes_[outputs[i].resource_id] = output_shapes[i];
  }
  return output_shapes;
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeElementwise(const std::vector<SymbolicShape> &inputs,
                                                            const std::vector<ReplayTensorMetadata> &input_metadata,
                                                            const std::vector<ReplayTensorMetadata> &outputs) const {
  if (inputs.empty() || inputs.size() != input_metadata.size()) {
    return AnyOutputs(outputs);
  }
  size_t result_rank = 0;
  for (const auto &input : inputs) {
    result_rank = std::max(result_rank, input.size());
  }
  SymbolicShape broadcast_shape(result_rank, SymbolicDim::Constant(1));
  ShapeVector concrete_shape(result_rank, 1);
  for (size_t input_index = 0; input_index < inputs.size(); ++input_index) {
    const auto &input = inputs[input_index];
    const auto &metadata = input_metadata[input_index];
    if (input.size() != metadata.shape.size()) {
      return AnyOutputs(outputs);
    }
    const size_t offset = result_rank - input.size();
    for (size_t i = 0; i < input.size(); ++i) {
      int64_t concrete_result = 0;
      if (!ConcreteBroadcastDim(concrete_shape[offset + i], metadata.shape[i], &concrete_result)) {
        return AnyOutputs(outputs);
      }
      broadcast_shape[offset + i] = SymbolicDim::Broadcast(broadcast_shape[offset + i], input[i]);
      concrete_shape[offset + i] = concrete_result;
    }
  }
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    result.push_back(output.shape == concrete_shape ? broadcast_shape : AnyShape(output.shape.size()));
  }
  return result;
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeMatMul(const std::vector<SymbolicShape> &inputs,
                                                       const std::vector<ReplayTensorMetadata> &input_metadata,
                                                       const std::vector<ReplayTensorMetadata> &outputs,
                                                       bool default_layout) const {
  if (inputs.size() < 2 || input_metadata.size() < 2 || inputs[0].size() < 2 || inputs[1].size() < 2 ||
      outputs.size() != 1 || outputs[0].shape.size() < 2) {
    return AnyOutputs(outputs);
  }
  const auto &lhs = input_metadata[0].shape;
  const auto &rhs = input_metadata[1].shape;
  const auto &output = outputs[0].shape;
  const size_t output_batch_rank = output.size() - 2;
  SymbolicShape result(output.size(), SymbolicDim::Any());
  auto guard_contraction_dimensions = [&inputs, &lhs, &rhs, &result](size_t lhs_dimension, size_t rhs_dimension) {
    auto guarded_output_dimension = result.front();
    guarded_output_dimension =
      SymbolicDim::Guard(guarded_output_dimension, inputs[0][lhs_dimension], lhs[lhs_dimension]);
    guarded_output_dimension =
      SymbolicDim::Guard(guarded_output_dimension, inputs[1][rhs_dimension], rhs[rhs_dimension]);
    result.front() = std::move(guarded_output_dimension);
  };

  // Batch dimensions use ordinary broadcasting.
  for (size_t i = 0; i < output_batch_rank; ++i) {
    SymbolicDim expression = SymbolicDim::Constant(1);
    int64_t concrete = 1;
    if (i + lhs.size() >= output.size()) {
      const size_t lhs_index = i + lhs.size() - output.size();
      expression = SymbolicDim::Broadcast(expression, inputs[0][lhs_index]);
      if (!ConcreteBroadcastDim(concrete, lhs[lhs_index], &concrete)) {
        return AnyOutputs(outputs);
      }
    }
    if (i + rhs.size() >= output.size()) {
      const size_t rhs_index = i + rhs.size() - output.size();
      expression = SymbolicDim::Broadcast(expression, inputs[1][rhs_index]);
      if (!ConcreteBroadcastDim(concrete, rhs[rhs_index], &concrete)) {
        return AnyOutputs(outputs);
      }
    }
    if (concrete != output[i]) {
      return AnyOutputs(outputs);
    }
    result[i] = expression;
  }

  if (default_layout && lhs.back() == rhs[rhs.size() - 2] && lhs[lhs.size() - 2] == output[output.size() - 2] &&
      rhs.back() == output.back()) {
    result[result.size() - 2] = inputs[0][inputs[0].size() - 2];
    result.back() = inputs[1].back();
    guard_contraction_dimensions(inputs[0].size() - 1, inputs[1].size() - 2);
    return {result};
  }

  // Infer transpose flags only when the observed dimensions identify a unique
  // source. Ambiguous square matrices become Any instead of an unsafe guess.
  const bool lhs_m_matches_penultimate = lhs[lhs.size() - 2] == output[output.size() - 2];
  const bool lhs_m_matches_last = lhs[lhs.size() - 1] == output[output.size() - 2];
  size_t lhs_m_dimension = 0;
  if (lhs_m_matches_penultimate != lhs_m_matches_last) {
    lhs_m_dimension = lhs_m_matches_penultimate ? inputs[0].size() - 2 : inputs[0].size() - 1;
    result[result.size() - 2] = inputs[0][lhs_m_dimension];
  }
  const bool rhs_n_matches_last = rhs[rhs.size() - 1] == output.back();
  const bool rhs_n_matches_penultimate = rhs[rhs.size() - 2] == output.back();
  size_t rhs_n_dimension = 0;
  if (rhs_n_matches_last != rhs_n_matches_penultimate) {
    rhs_n_dimension = rhs_n_matches_last ? inputs[1].size() - 1 : inputs[1].size() - 2;
    result.back() = inputs[1][rhs_n_dimension];
  }
  if (result[result.size() - 2].IsPrecise() && result.back().IsPrecise()) {
    const auto lhs_k_dimension = lhs_m_dimension == inputs[0].size() - 2 ? inputs[0].size() - 1 : inputs[0].size() - 2;
    const auto rhs_k_dimension = rhs_n_dimension == inputs[1].size() - 1 ? inputs[1].size() - 2 : inputs[1].size() - 1;
    if (lhs[lhs_k_dimension] != rhs[rhs_k_dimension]) {
      return AnyOutputs(outputs);
    }
    guard_contraction_dimensions(lhs_k_dimension, rhs_k_dimension);
  }
  return {result};
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeConcat(const std::vector<SymbolicShape> &inputs,
                                                       const std::vector<ReplayTensorMetadata> &input_metadata,
                                                       const std::vector<ReplayTensorMetadata> &outputs) const {
  if (inputs.empty() || inputs.size() != input_metadata.size() || outputs.size() != 1) {
    return AnyOutputs(outputs);
  }
  const auto rank = outputs[0].shape.size();
  const auto has_rank_mismatch =
    std::any_of(inputs.begin(), inputs.end(), [rank](const auto &shape) { return shape.size() != rank; });
  if (has_rank_mismatch) {
    return AnyOutputs(outputs);
  }
  std::vector<size_t> candidate_axes;
  for (size_t axis = 0; axis < rank; ++axis) {
    bool valid = true;
    int64_t sum = 0;
    for (const auto &input : input_metadata) {
      if (input.shape.size() != rank) {
        valid = false;
        break;
      }
      int64_t next_sum = 0;
      if (__builtin_add_overflow(sum, input.shape[axis], &next_sum)) {
        valid = false;
        break;
      }
      sum = next_sum;
      for (size_t dim = 0; dim < rank; ++dim) {
        if (dim != axis && input.shape[dim] != outputs[0].shape[dim]) {
          valid = false;
        }
      }
    }
    if (valid && sum == outputs[0].shape[axis]) {
      candidate_axes.push_back(axis);
    }
  }
  if (candidate_axes.size() != 1) {
    return AnyOutputs(outputs);
  }
  const auto axis = candidate_axes[0];
  SymbolicShape result = inputs[0];
  for (size_t i = 1; i < inputs.size(); ++i) {
    result[axis] = SymbolicDim::Add(result[axis], inputs[i][axis]);
  }
  // The output expressions already validate the first input. Concat also
  // requires every other input extent outside the concat axis to match it;
  // those dimensions do not otherwise contribute to the output expression.
  // Preserve the captured relation as an exact guard rather than letting an
  // invalid shape reach a cached device task.
  for (size_t input_index = 1; input_index < inputs.size(); ++input_index) {
    for (size_t dimension = 0; dimension < rank; ++dimension) {
      if (dimension != axis) {
        result[axis] = SymbolicDim::Guard(result[axis], inputs[input_index][dimension],
                                          input_metadata[input_index].shape[dimension]);
      }
    }
  }
  return {result};
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeReduction(const SymbolicShape &input,
                                                          const ReplayTensorMetadata &input_metadata,
                                                          const std::vector<ReplayTensorMetadata> &outputs) const {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (output.shape.size() > input.size()) {
      result.push_back(AnyShape(output.shape.size()));
      continue;
    }
    SymbolicShape output_shape;
    output_shape.reserve(output.shape.size());
    size_t input_index = 0;
    bool ambiguous = false;
    for (size_t output_index = 0; output_index < output.shape.size(); ++output_index) {
      if (output.shape.size() == input.size() && output.shape[output_index] == 1 &&
          input_metadata.shape[output_index] != 1) {
        output_shape.push_back(SymbolicDim::Constant(1));
        input_index = output_index + 1;
        continue;
      }
      std::vector<size_t> candidates;
      for (size_t i = input_index; i < input_metadata.shape.size(); ++i) {
        if (input_metadata.shape[i] == output.shape[output_index]) {
          candidates.push_back(i);
        }
      }
      if (candidates.size() != 1) {
        ambiguous = true;
        break;
      }
      input_index = candidates[0] + 1;
      output_shape.push_back(input[candidates[0]]);
    }
    result.push_back(ambiguous ? AnyShape(output.shape.size()) : output_shape);
  }
  return result;
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzePermutation(const SymbolicShape &input,
                                                            const ReplayTensorMetadata &input_metadata,
                                                            const std::vector<ReplayTensorMetadata> &outputs) const {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (output.shape.size() != input.size()) {
      result.push_back(AnyShape(output.shape.size()));
      continue;
    }
    SymbolicShape shape;
    std::unordered_set<size_t> used;
    bool ambiguous = false;
    for (const auto dim : output.shape) {
      const auto match = UniqueMatchingDimension(input_metadata.shape, dim, used);
      if (!match.has_value()) {
        ambiguous = true;
        break;
      }
      used.insert(*match);
      shape.push_back(input[*match]);
    }
    result.push_back(ambiguous ? AnyShape(output.shape.size()) : shape);
  }
  return result;
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeReshape(const SymbolicShape &input,
                                                        const ReplayTensorMetadata &input_metadata,
                                                        const std::vector<ReplayTensorMetadata> &outputs) const {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  const auto input_element_count = ShapeElementCount(input_metadata.shape);
  SymbolicDim symbolic_input_element_count = SymbolicDim::Constant(1);
  for (const auto &dimension : input) {
    symbolic_input_element_count = SymbolicDim::Multiply(symbolic_input_element_count, dimension);
  }
  for (const auto &output : outputs) {
    const auto output_element_count = ShapeElementCount(output.shape);
    if (!input_element_count.has_value() || !output_element_count.has_value() ||
        *input_element_count != *output_element_count) {
      result.push_back(AnyShape(output.shape.size()));
      continue;
    }
    SymbolicShape shape(output.shape.size(), SymbolicDim::Any());
    std::unordered_set<size_t> used;
    for (size_t output_index = 0; output_index < output.shape.size(); ++output_index) {
      if (output.shape[output_index] == 1) {
        shape[output_index] = SymbolicDim::Constant(1);
        continue;
      }
      const auto match = UniqueMatchingDimension(input_metadata.shape, output.shape[output_index], used);
      if (match.has_value()) {
        used.insert(*match);
        shape[output_index] = input[*match];
      }
    }
    // Resolve one inferred reshape dimension from the element-count identity.
    std::vector<size_t> unknown;
    for (size_t i = 0; i < shape.size(); ++i) {
      if (!shape[i].IsPrecise()) {
        unknown.push_back(i);
      }
    }
    if (unknown.size() == 1) {
      SymbolicDim numerator = SymbolicDim::Constant(1);
      for (const auto &dim : input) {
        numerator = SymbolicDim::Multiply(numerator, dim);
      }
      SymbolicDim denominator = SymbolicDim::Constant(1);
      for (size_t i = 0; i < shape.size(); ++i) {
        if (i != unknown[0]) {
          denominator = SymbolicDim::Multiply(denominator, shape[i]);
        }
      }
      shape[unknown[0]] = SymbolicDim::FloorDiv(numerator, denominator);
    }
    if (!shape.empty()) {
      shape.front() = SymbolicDim::Guard(shape.front(), symbolic_input_element_count, *input_element_count);
    }
    result.push_back(shape);
  }
  return result;
}

SymbolicShapeList SymbolicShapeAnalyzer::AnalyzeSliceOrSplit(const SymbolicShape &input,
                                                             const ReplayTensorMetadata &input_metadata,
                                                             const std::vector<ReplayTensorMetadata> &outputs) const {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    if (output.shape.size() != input.size() || input_metadata.shape.size() != input.size()) {
      result.push_back(AnyShape(output.shape.size()));
      continue;
    }
    SymbolicShape shape;
    shape.reserve(output.shape.size());
    for (size_t i = 0; i < output.shape.size(); ++i) {
      if (output.shape[i] == input_metadata.shape[i]) {
        shape.push_back(input[i]);
        continue;
      }
      // The captured bounds/split sizes are immutable closure attributes. A
      // changed source extent may change clipping or partitioning semantics,
      // so retain the observed constant only behind an exact extent guard.
      shape.push_back(SymbolicDim::Guard(SymbolicDim::Constant(output.shape[i]), input[i], input_metadata.shape[i]));
    }
    result.push_back(std::move(shape));
  }
  return result;
}

bool SymbolicShapeAnalyzer::IsPrecise(const SymbolicShapeList &shapes) {
  for (const auto &shape : shapes) {
    const auto has_imprecise_dim =
      std::any_of(shape.begin(), shape.end(), [](const auto &dim) { return !dim.IsPrecise(); });
    if (has_imprecise_dim) {
      return false;
    }
  }
  return true;
}

SymbolicShapeList SymbolicShapeAnalyzer::Specialize(const std::vector<ReplayTensorMetadata> &inputs,
                                                    const std::vector<ReplayTensorMetadata> &outputs) {
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    SymbolicShape shape;
    shape.reserve(output.shape.size());
    for (const auto output_dim : output.shape) {
      SymbolicDim expression = SymbolicDim::Constant(output_dim);
      for (const auto &input : inputs) {
        for (size_t dim_index = 0; dim_index < input.shape.size(); ++dim_index) {
          expression =
            SymbolicDim::Guard(expression, SymbolicDim::Symbol(input.resource_id, dim_index), input.shape[dim_index]);
        }
      }
      shape.push_back(expression);
    }
    result.push_back(std::move(shape));
  }
  return result;
}

bool SymbolicShapeAnalyzer::GuardMatches(const SymbolicShapeList &symbolic_shapes,
                                         const std::vector<ReplayTensorMetadata> &captured_outputs,
                                         const ReplayRuntimeShapes &runtime_shapes, SymbolicEvaluationCache *cache) {
  if (symbolic_shapes.size() != captured_outputs.size() || !IsPrecise(symbolic_shapes)) {
    return false;
  }
  SymbolicEvaluationCache local_cache;
  auto *evaluation_cache = cache == nullptr ? &local_cache : cache;
  for (size_t output_index = 0; output_index < symbolic_shapes.size(); ++output_index) {
    if (symbolic_shapes[output_index].size() != captured_outputs[output_index].shape.size()) {
      return false;
    }
    for (size_t dim_index = 0; dim_index < symbolic_shapes[output_index].size(); ++dim_index) {
      const auto value = symbolic_shapes[output_index][dim_index].Evaluate(runtime_shapes, evaluation_cache);
      if (!value.has_value() || *value != captured_outputs[output_index].shape[dim_index]) {
        return false;
      }
    }
  }
  return true;
}
}  // namespace mindspore::pynative
