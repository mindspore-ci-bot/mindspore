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
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "ops_utils/result_type.h"

namespace mindspore::ops {
namespace {
// Only metadata is needed: result_type must not allocate or read Tensor data.
class TensorInferInfo : public InferInfo {
 public:
  TensorInferInfo(TypeId type, ShapeVector shape) : type_(type), shape_(std::move(shape)) {}
  ShapeVector GetShape() override { return shape_; }
  bool IsDynamic() override { return false; }
  bool IsDynamicRank() override { return shape_ == ShapeVector{-2}; }
  TypeId GetType() override { return type_; }
  bool IsNone() override { return false; }
  bool IsSequence() override { return false; }
  bool IsDynamicSequence() override { return false; }
  std::vector<InferInfoPtr> GetSequenceElements() override { return {}; }
  InferInfoPtr GetDynamicSequenceElement() override { return nullptr; }
  std::string DebugInfo() override { return "result_type metadata"; }

 private:
  ValuePtr GetValuePtr() override { return nullptr; }
  AbstractBasePtr GetAbstractPtr() override { return nullptr; }
  const std::string &BaseDebugInfo() override { return debug_; }
  TypeId type_;
  ShapeVector shape_;
  const std::string debug_{"result_type metadata"};
};

struct ResultTypeParam {
  TypeId lhs;
  ShapeVector lhs_shape;
  TypeId rhs;
  ShapeVector rhs_shape;
  TypeId expected;
};

class TestResultType : public testing::TestWithParam<ResultTypeParam> {};

TEST_P(TestResultType, TensorCategories) {
  const auto &param = GetParam();
  TensorInferInfo lhs(param.lhs, param.lhs_shape);
  TensorInferInfo rhs(param.rhs, param.rhs_shape);
  EXPECT_EQ(ResultType({&lhs, &rhs}, "ResultTypeTest"), param.expected);
  EXPECT_EQ(ResultType({&rhs, &lhs}, "ResultTypeTest"), param.expected);
  InferInfoPtrList inputs;
  inputs.push_back(std::make_unique<TensorInferInfo>(param.lhs, param.lhs_shape));
  inputs.push_back(std::make_unique<TensorInferInfo>(param.rhs, param.rhs_shape));
  EXPECT_EQ(ResultType(inputs, "ResultTypeTest"), param.expected);
}

// Expected dtypes follow torch 2.13 result_type, including zero-dimensional
// precedence rather than a simple maximum precision rule.
INSTANTIATE_TEST_CASE_P(TensorPromotion, TestResultType, testing::Values(
  ResultTypeParam{kNumberTypeFloat16, {2}, kNumberTypeFloat32, {2}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeFloat16, {2}, kNumberTypeFloat32, {}, kNumberTypeFloat16},
  ResultTypeParam{kNumberTypeFloat16, {}, kNumberTypeFloat32, {}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeFloat16, {0}, kNumberTypeFloat32, {}, kNumberTypeFloat16},
  ResultTypeParam{kNumberTypeInt32, {2}, kNumberTypeInt64, {}, kNumberTypeInt32},
  ResultTypeParam{kNumberTypeInt32, {2}, kNumberTypeFloat32, {}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeBool, {2}, kNumberTypeInt64, {}, kNumberTypeInt64},
  ResultTypeParam{kNumberTypeBFloat16, {2}, kNumberTypeFloat16, {2}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeFloat32, {2}, kNumberTypeComplex128, {}, kNumberTypeComplex64},
  ResultTypeParam{kNumberTypeFloat64, {2}, kNumberTypeComplex64, {}, kNumberTypeComplex128},
  ResultTypeParam{kNumberTypeComplex64, {2}, kNumberTypeComplex128, {}, kNumberTypeComplex64},
  ResultTypeParam{kNumberTypeBFloat16, {2}, kNumberTypeComplex128, {}, kNumberTypeComplex64},
  ResultTypeParam{kNumberTypeInt8, {2}, kNumberTypeUInt8, {2}, kNumberTypeInt16},
  ResultTypeParam{kNumberTypeUInt16, {2}, kNumberTypeFloat32, {2}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeFloat8E4M3FN, {2}, kNumberTypeFloat8E4M3FN, {2}, kNumberTypeFloat8E4M3FN},
  ResultTypeParam{kNumberTypeFloat16, {2}, kNumberTypeFloat8E5M2, {}, kNumberTypeFloat16},
  ResultTypeParam{kNumberTypeFloat32, {-1, 3}, kNumberTypeFloat16, {}, kNumberTypeFloat32},
  ResultTypeParam{kNumberTypeFloat32, {-2}, kNumberTypeFloat32, {}, kNumberTypeFloat32}));

TEST(ResultType, ThreeTensors) {
  TensorInferInfo input(kNumberTypeFloat16, {2, 1});
  TensorInferInfo tensor1(kNumberTypeFloat64, {});
  TensorInferInfo tensor2(kNumberTypeFloat32, {1, 3});
  EXPECT_EQ(ResultType({&input, &tensor1, &tensor2}, "ResultTypeTest"), kNumberTypeFloat32);
}

TEST(ResultType, UnsupportedPromotions) {
  TensorInferInfo half(kNumberTypeFloat16, {2});
  TensorInferInfo complex_scalar(kNumberTypeComplex128, {});
  EXPECT_THROW(ResultType({&half, &complex_scalar}, "ResultTypeTest"), std::exception);
  TensorInferInfo wide_unsigned(kNumberTypeUInt16, {2});
  TensorInferInfo integral(kNumberTypeInt32, {2});
  EXPECT_THROW(ResultType({&wide_unsigned, &integral}, "ResultTypeTest"), std::exception);
  TensorInferInfo float8(kNumberTypeFloat8E5M2, {2});
  EXPECT_THROW(ResultType({&half, &float8}, "ResultTypeTest"), std::exception);
}

TEST(ResultType, EmptyList) {
  EXPECT_EQ(ResultType(std::initializer_list<InferInfo *>{}, "ResultTypeTest"), kTypeUnknown);
}
}  // namespace
}  // namespace mindspore::ops
