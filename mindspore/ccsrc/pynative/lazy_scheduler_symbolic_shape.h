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

#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMBOLIC_SHAPE_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMBOLIC_SHAPE_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "include/utils/visible.h"
#include "mindapi/base/shape_vector.h"

namespace mindspore::pynative {

// A tensor description deliberately contains metadata only.  Replay plans must
// not make tensor lifetime depend on the symbolic-shape analysis.
struct ReplayTensorMetadata {
  uint64_t resource_id{0};
  ShapeVector shape{};
  std::string dtype{};
  ShapeVector strides{};
  uint64_t storage_offset{0};
  bool has_storage_info{false};
  bool is_contiguous{true};
  bool needs_contiguous{false};
};

using ReplayRuntimeShapes = std::unordered_map<uint64_t, ShapeVector>;
using SymbolicEvaluationCache = std::unordered_map<const void *, std::optional<int64_t>>;

// The runtime symbolic domain used by LazyScheduler replay:
//   e ::= c | s | phi(e1, ..., ek) | Any.
// Nodes are immutable and shared so expressions propagated through a long
// operator trace remain compact.
class PYNATIVE_EXPORT SymbolicDim {
 public:
  enum class Kind : uint8_t { kAny = 0, kConstant, kSymbol, kAdd, kMultiply, kFloorDiv, kBroadcast, kGuard };

  SymbolicDim() = default;
  static SymbolicDim Any();
  static SymbolicDim Constant(int64_t value);
  static SymbolicDim Symbol(uint64_t resource_id, size_t dimension);
  static SymbolicDim Add(const SymbolicDim &lhs, const SymbolicDim &rhs);
  static SymbolicDim Multiply(const SymbolicDim &lhs, const SymbolicDim &rhs);
  static SymbolicDim FloorDiv(const SymbolicDim &lhs, const SymbolicDim &rhs);
  static SymbolicDim Broadcast(const SymbolicDim &lhs, const SymbolicDim &rhs);
  static SymbolicDim Guard(const SymbolicDim &value, const SymbolicDim &symbol, int64_t expected);

  bool IsPrecise() const;
  std::optional<int64_t> Evaluate(const ReplayRuntimeShapes &runtime_shapes) const;
  std::optional<int64_t> Evaluate(const ReplayRuntimeShapes &runtime_shapes, SymbolicEvaluationCache *cache) const;
  std::string ToString() const;

 private:
  struct Node;
  explicit SymbolicDim(std::shared_ptr<const Node> node) : node_(std::move(node)) {}
  static SymbolicDim Binary(Kind kind, const SymbolicDim &lhs, const SymbolicDim &rhs);
  static std::optional<int64_t> EvaluateNode(const std::shared_ptr<const Node> &node,
                                             const ReplayRuntimeShapes &runtime_shapes, SymbolicEvaluationCache *cache);
  std::shared_ptr<const Node> node_{nullptr};
};

using SymbolicShape = std::vector<SymbolicDim>;
using SymbolicShapeList = std::vector<SymbolicShape>;

class PYNATIVE_EXPORT SymbolicShapeAnalyzer {
 public:
  SymbolicShapeAnalyzer() = default;
  ~SymbolicShapeAnalyzer() = default;

  // Propagate one observed operator. Unknown or value-dependent relations
  // produce Any rather than guessing from a single concrete observation.
  SymbolicShapeList Analyze(const std::string &op_name, const std::vector<ReplayTensorMetadata> &inputs,
                            const std::vector<ReplayTensorMetadata> &outputs, bool allow_specialization = false);

  static bool IsPrecise(const SymbolicShapeList &shapes);
  // Build an exact-shape specialization for a statically inferred operator
  // whose generic transfer rule is not yet registered. Every input extent is
  // guarded before a captured output constant may be reused.
  static SymbolicShapeList Specialize(const std::vector<ReplayTensorMetadata> &inputs,
                                      const std::vector<ReplayTensorMetadata> &outputs);
  static bool GuardMatches(const SymbolicShapeList &symbolic_shapes,
                           const std::vector<ReplayTensorMetadata> &captured_outputs,
                           const ReplayRuntimeShapes &runtime_shapes, SymbolicEvaluationCache *cache = nullptr);

 private:
  SymbolicShape GetOrCreateInputShape(const ReplayTensorMetadata &input);
  SymbolicShapeList AnalyzeElementwise(const std::vector<SymbolicShape> &inputs,
                                       const std::vector<ReplayTensorMetadata> &input_metadata,
                                       const std::vector<ReplayTensorMetadata> &outputs) const;
  SymbolicShapeList AnalyzeMatMul(const std::vector<SymbolicShape> &inputs,
                                  const std::vector<ReplayTensorMetadata> &input_metadata,
                                  const std::vector<ReplayTensorMetadata> &outputs, bool default_layout) const;
  SymbolicShapeList AnalyzeConcat(const std::vector<SymbolicShape> &inputs,
                                  const std::vector<ReplayTensorMetadata> &input_metadata,
                                  const std::vector<ReplayTensorMetadata> &outputs) const;
  SymbolicShapeList AnalyzeReduction(const SymbolicShape &input, const ReplayTensorMetadata &input_metadata,
                                     const std::vector<ReplayTensorMetadata> &outputs) const;
  SymbolicShapeList AnalyzePermutation(const SymbolicShape &input, const ReplayTensorMetadata &input_metadata,
                                       const std::vector<ReplayTensorMetadata> &outputs) const;
  SymbolicShapeList AnalyzeReshape(const SymbolicShape &input, const ReplayTensorMetadata &input_metadata,
                                   const std::vector<ReplayTensorMetadata> &outputs) const;
  SymbolicShapeList AnalyzeSliceOrSplit(const SymbolicShape &input, const ReplayTensorMetadata &input_metadata,
                                        const std::vector<ReplayTensorMetadata> &outputs) const;

  std::unordered_map<uint64_t, SymbolicShape> tensor_shapes_{};
};
}  // namespace mindspore::pynative

#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMBOLIC_SHAPE_H_
