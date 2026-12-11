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
#include "pynative/lazy_scheduler_specialization_shape.h"

namespace mindspore::pynative {
/// Feature: Detached exact-shape specialization.
/// Description: Compare shared guards against the original per-output guard chains.
/// Expectation: Every input extent is still checked, including dimensions not present in outputs.
TEST(LazySchedulerDetachedShape, SharedGuardsPreserveEveryInputCheck) {
  const std::vector<ReplayTensorMetadata> inputs{{1, {2, 3, 4}, "Float32"}, {2, {4, 5}, "Float32"}};
  const std::vector<ReplayTensorMetadata> outputs{{3, {2, 5}, "Float32"}, {4, {0, 3, 5}, "Float32"}};
  const auto original = SymbolicShapeAnalyzer::Specialize(inputs, outputs);
  const auto shared = SpecializeSharedShapeGuards(inputs, outputs);
  const ReplayRuntimeShapes matching{{1, {2, 3, 4}}, {2, {4, 5}}};
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, matching));
  for (const auto &input : inputs) {
    auto missing = matching;
    missing.erase(input.resource_id);
    EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, missing));
    for (size_t dim = 0; dim < input.shape.size(); ++dim) {
      auto changed = matching;
      ++changed[input.resource_id][dim];
      EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, changed));
      EXPECT_EQ(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, changed),
                SymbolicShapeAnalyzer::GuardMatches(original, outputs, changed));
    }
    auto shortened = matching;
    shortened[input.resource_id].pop_back();
    EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, shortened));
  }
}

/// Feature: Shared immutable guard DAG.
/// Description: Multiple outputs reuse one input predicate chain.
/// Expectation: The original evaluator visits less than half as many nodes without weakening checks.
TEST(LazySchedulerDetachedShape, SharedGuardsReduceEvaluatedNodes) {
  const std::vector<ReplayTensorMetadata> inputs{{1, {2, 3, 4, 5}, "Float32"}, {2, {2, 3, 4, 5}, "Float32"}};
  const std::vector<ReplayTensorMetadata> outputs{{3, {2, 3, 4, 5}, "Float32"}, {4, {2, 3, 4, 5}, "Float32"}};
  const auto original = SymbolicShapeAnalyzer::Specialize(inputs, outputs);
  const auto shared = SpecializeSharedShapeGuards(inputs, outputs);
  const ReplayRuntimeShapes matching{{1, {2, 3, 4, 5}}, {2, {2, 3, 4, 5}}};
  SymbolicEvaluationCache original_cache, shared_cache;
  ASSERT_TRUE(SymbolicShapeAnalyzer::GuardMatches(original, outputs, matching, &original_cache));
  ASSERT_TRUE(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, matching, &shared_cache));
  EXPECT_LT(shared_cache.size() * 2, original_cache.size());
}

/// Feature: Exact output constants and empty shapes.
/// Description: Exercise scalar/empty outputs, absent inputs, zero and extreme constants.
/// Expectation: Shared guards have the same behavior as the original specialization.
TEST(LazySchedulerDetachedShape, EmptyAndExtremeOutputsMatchOriginal) {
  for (const auto &inputs : std::vector<std::vector<ReplayTensorMetadata>>{{}, {{1, {7}, "Float32"}}}) {
    for (const auto &outputs : std::vector<std::vector<ReplayTensorMetadata>>{
           {}, {{2, {}, "Float32"}}, {{2, {0, 1, std::numeric_limits<int64_t>::max()}, "Float32"}}}) {
      const auto original = SymbolicShapeAnalyzer::Specialize(inputs, outputs);
      const auto shared = SpecializeSharedShapeGuards(inputs, outputs);
      for (const auto &shapes : std::vector<ReplayRuntimeShapes>{{}, {{1, {7}}}, {{1, {8}}}}) {
        EXPECT_EQ(SymbolicShapeAnalyzer::GuardMatches(shared, outputs, shapes),
                  SymbolicShapeAnalyzer::GuardMatches(original, outputs, shapes));
      }
    }
  }
}
}  // namespace mindspore::pynative
