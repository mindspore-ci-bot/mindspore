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
#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_SHAPE_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_SHAPE_H_

#include <utility>
#include <vector>
#include "pynative/lazy_scheduler_symbolic_shape.h"

namespace mindspore::pynative {
// Detached exact-shape plans use the same input-extent predicates as
// SymbolicShapeAnalyzer::Specialize. Share their immutable guard DAG across
// output dimensions instead of copying the full chain for every dimension.
// Neither root validation nor per-entry replay guards are removed. The existing
// evaluation cache evaluates this shared chain once per selection traversal.
inline SymbolicShapeList SpecializeSharedShapeGuards(const std::vector<ReplayTensorMetadata> &inputs,
                                                     const std::vector<ReplayTensorMetadata> &outputs) {
  auto guarded_zero = SymbolicDim::Constant(0);
  for (const auto &input : inputs) {
    for (size_t index = 0; index < input.shape.size(); ++index) {
      guarded_zero =
        SymbolicDim::Guard(guarded_zero, SymbolicDim::Symbol(input.resource_id, index), input.shape[index]);
    }
  }
  SymbolicShapeList result;
  result.reserve(outputs.size());
  for (const auto &output : outputs) {
    SymbolicShape shape;
    shape.reserve(output.shape.size());
    for (const auto dimension : output.shape) {
      shape.push_back(SymbolicDim::Add(SymbolicDim::Constant(dimension), guarded_zero));
    }
    result.push_back(std::move(shape));
  }
  return result;
}
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_SHAPE_H_
