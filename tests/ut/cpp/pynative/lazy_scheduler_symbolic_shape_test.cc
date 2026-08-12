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

#include <memory>
#include <limits>
#include <utility>
#include "gtest/gtest.h"
#include "include/utils/stub_tensor.h"
#include "ir/value.h"
#include "pynative/lazy_scheduler_symbolic_shape.h"

namespace mindspore::pynative {
namespace {
ReplayTensorMetadata Tensor(uint64_t id, ShapeVector shape) {
  ReplayTensorMetadata metadata;
  metadata.resource_id = id;
  metadata.shape = std::move(shape);
  metadata.dtype = "Float32";
  return metadata;
}
}  // namespace

/// Feature: LazyScheduler symbolic-shape dataflow.
/// Description: MatMul dimensions are propagated from program-input symbols.
/// Expectation: A Device guard accepts matching metadata and rejects a changed output extent.
TEST(LazySchedulerSymbolicShape, MatMulGuard) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(3, {2, 4});
  const auto symbolic = analyzer.Analyze("MatMulExt", {Tensor(1, {2, 3}), Tensor(2, {3, 4})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3}}, {2, {3, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {5, 3}}, {2, {3, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 5}}, {2, {5, 4}}}));
}

/// Feature: LazyScheduler symbolic-shape dataflow.
/// Description: A reduction guard excludes a reduced input dimension.
/// Expectation: Changing only the reduced extent does not force Frontend replay.
TEST(LazySchedulerSymbolicShape, ReductionGuardIgnoresReducedExtent) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {2, 4});
  const auto symbolic = analyzer.Analyze("SumExt", {Tensor(1, {2, 3, 4})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 9, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {7, 9, 4}}}));
}

/// Feature: LazyScheduler symbolic-shape safety.
/// Description: Operators without a metadata transfer rule produce Any.
/// Expectation: Their Device guard is illegal and resolution must retain Frontend replay.
TEST(LazySchedulerSymbolicShape, UnknownRelationProducesAny) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {6});
  const auto symbolic = analyzer.Analyze("ValueDependentUnique", {Tensor(1, {8})}, {output});
  EXPECT_FALSE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {8}}}));
}

/// Feature: LazyScheduler backend bookkeeping replay.
/// Description: A reusable backend task has no Tensor outputs to shape-check.
/// Expectation: The empty symbolic output set is vacuously precise and its guard succeeds.
TEST(LazySchedulerSymbolicShape, EmptyOutputSetIsPrecise) {
  const SymbolicShapeList symbolic;
  EXPECT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {}, {}));
}

/// Feature: LazyScheduler shape specialization.
/// Description: A static backend-only operator can reuse an exact-shape plan.
/// Expectation: The specialization guards every captured input extent.
TEST(LazySchedulerSymbolicShape, StaticBackendSpecialization) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {6});
  const auto symbolic = analyzer.Analyze("StaticBackendCustom", {Tensor(1, {2, 3})}, {output}, true);
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {3, 2}}}));
}

/// Feature: LazyScheduler symbolic-shape functions.
/// Description: Elementwise broadcast is represented as a symbolic shape function.
/// Expectation: Runtime broadcast incompatibility invalidates Device replay.
TEST(LazySchedulerSymbolicShape, BroadcastGuard) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(3, {2, 5, 4});
  const auto symbolic = analyzer.Analyze("AddExt", {Tensor(1, {2, 1, 4}), Tensor(2, {1, 5, 4})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 1, 4}}, {2, {1, 5, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {3, 1, 4}}, {2, {1, 5, 4}}}));
}

/// Feature: LazyScheduler symbolic-shape functions.
/// Description: Concat requires equal input extents outside its concatenation axis.
/// Expectation: A non-axis mismatch cannot reach a cached Device task even when the captured output expression fits.
TEST(LazySchedulerSymbolicShape, ConcatGuardsNonAxisExtents) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(3, {6, 3});
  const auto symbolic = analyzer.Analyze("Concat", {Tensor(1, {2, 3}), Tensor(2, {4, 3})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3}}, {2, {4, 3}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3}}, {2, {4, 5}}}));
}

/// Feature: LazyScheduler symbolic-shape functions.
/// Description: Split outputs propagate untouched extents and guard partitioned extents.
/// Expectation: The captured partition validates, while a changed partitioned source extent falls back.
TEST(LazySchedulerSymbolicShape, SplitGuard) {
  SymbolicShapeAnalyzer analyzer;
  const auto first = Tensor(2, {2, 3, 4});
  const auto second = Tensor(3, {2, 5, 4});
  const auto symbolic = analyzer.Analyze("SplitWithSize", {Tensor(1, {2, 8, 4})}, {first, second});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {first, second}, {{1, {2, 8, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {first, second}, {{1, {2, 9, 4}}}));
}

/// Feature: LazyScheduler symbolic-shape DAG evaluation.
/// Description: Transformer residual paths can reuse the same shape expression on both sides of many broadcast nodes.
/// Expectation: Evaluation and verbose formatting visit shared nodes once and remain bounded.
TEST(LazySchedulerSymbolicShape, SharedDagEvaluationIsMemoized) {
  auto expression = SymbolicDim::Symbol(1, 0);
  for (size_t i = 0; i < 40; ++i) {
    expression = SymbolicDim::Broadcast(expression, expression);
  }
  EXPECT_EQ(expression.Evaluate({{1, {7}}}), std::optional<int64_t>(7));
  EXPECT_LE(expression.ToString().size(), static_cast<size_t>(256));
}

/// Feature: LazyScheduler backend-only view bridges.
/// Description: A SliceExtView name contains both "slice" and "view".
/// Expectation: Slice semantics take precedence and guard the sliced source extent.
TEST(LazySchedulerSymbolicShape, SliceViewUsesSliceTransfer) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {2, 5, 4});
  const auto symbolic = analyzer.Analyze("SliceExtView", {Tensor(1, {2, 8, 4})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 8, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 9, 4}}}));
}

/// Feature: LazyScheduler reshape symbolic-shape safety.
/// Description: A reshape transfer can map every output extent while leaving an input extent otherwise unused.
/// Expectation: Changing the ignored extent invalidates the captured element-count identity.
TEST(LazySchedulerSymbolicShape, ReshapeGuardsIgnoredInputExtents) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {2, 3});
  const auto symbolic = analyzer.Analyze("Reshape", {Tensor(1, {2, 3, 1})}, {output});
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3, 1}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {2, 3, 2}}}));
}

/// Feature: LazyScheduler view symbolic-shape safety.
/// Description: DiagonalView is a view operator, but it does not have reshape semantics.
/// Expectation: Static replay uses exact-shape specialization instead of a generic reshape transfer.
TEST(LazySchedulerSymbolicShape, GenericViewDoesNotUseReshapeTransfer) {
  SymbolicShapeAnalyzer analyzer;
  const auto output = Tensor(2, {3});
  const auto symbolic = analyzer.Analyze("DiagonalView", {Tensor(1, {3, 4})}, {output}, true);
  ASSERT_TRUE(SymbolicShapeAnalyzer::IsPrecise(symbolic));
  EXPECT_TRUE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {3, 4}}}));
  EXPECT_FALSE(SymbolicShapeAnalyzer::GuardMatches(symbolic, {output}, {{1, {3, 2}}}));
}

/// Feature: LazyScheduler replay resource lifetime.
/// Description: A reusable stub can release a completed intermediate value.
/// Expectation: The intermediate is destroyed while the replay descriptor remains reusable.
TEST(LazySchedulerSymbolicShape, ReusableStubReleasesIntermediateValue) {
  const auto stub = std::make_shared<stub::StubNode>();
  ValuePtr value = MakeValue<int64_t>(7);
  std::weak_ptr<Value> weak_value = value;
  stub->SetValue(value);
  value = nullptr;
  ASSERT_FALSE(weak_value.expired());
  stub->ClearValue();
  EXPECT_TRUE(weak_value.expired());
}

/// Feature: LazyScheduler symbolic-shape arithmetic safety.
/// Description: The only overflowing signed division is evaluated by a shape guard.
/// Expectation: Evaluation fails conservatively instead of invoking undefined behavior.
TEST(LazySchedulerSymbolicShape, FloorDivOverflowIsRejected) {
  const auto expression =
    SymbolicDim::FloorDiv(SymbolicDim::Constant(std::numeric_limits<int64_t>::min()), SymbolicDim::Constant(-1));
  EXPECT_FALSE(expression.Evaluate({}).has_value());
}
}  // namespace mindspore::pynative
