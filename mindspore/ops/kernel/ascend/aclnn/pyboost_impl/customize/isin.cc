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

#include "kernel/ascend/aclnn/pyboost_impl/customize/isin.h"

#include <cmath>
#include <memory>
#include <tuple>
#include <vector>
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pyboost/functions/composite/empty_like.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "primitive/auto_generate/gen_ops_primitive_i.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
tensor::TensorPtr IsinCompare(const tensor::TensorPtr &lhs, const tensor::TensorPtr &rhs, bool invert) {
  return invert ? not_equal(lhs, rhs) : equal(lhs, rhs);
}

tensor::TensorPtr IsinSorting(const tensor::TensorPtr &elements, const tensor::TensorPtr &test_elements,
                              bool assume_unique, bool invert) {
  const auto zero = std::make_shared<Int64Imm>(0);
  const auto false_value = std::make_shared<BoolImm>(false);
  const auto true_value = std::make_shared<BoolImm>(true);
  auto elements_flat = reshape(elements, ShapeVector{-1});
  auto tests_flat = reshape(test_elements, ShapeVector{-1});
  tensor::TensorPtr inverse;
  if (!assume_unique) {
    auto unique_elements = unique2(elements_flat, false_value, true_value, false_value);
    elements_flat = std::get<0>(unique_elements);
    inverse = std::get<1>(unique_elements);
    tests_flat = std::get<0>(unique2(tests_flat, false_value, false_value, false_value));
  }
  auto combined = concat(std::make_shared<ValueTuple>(std::vector<ValuePtr>{elements_flat, tests_flat}), zero);
  auto sorted = sort_ext(combined, zero, false_value, true_value);
  auto values = std::get<0>(sorted);
  auto order = std::get<1>(sorted);
  const auto size = static_cast<int64_t>(values->DataSize());
  auto next = slice_ext(values, 0, 1, size, 1);
  auto previous = slice_ext(values, 0, 0, size - 1, 1);
  auto adjacent = IsinCompare(next, previous, invert);
  auto last = full_like(slice_ext(values, 0, 0, 1, 1), std::make_shared<BoolImm>(invert),
                        std::make_shared<Int64Imm>(kNumberTypeBool));
  auto duplicate_mask = concat(std::make_shared<ValueTuple>(std::vector<ValuePtr>{adjacent, last}), zero);
  // PTA restores stable-sort order with index_copy_, rather than a second sort.
  auto mask = empty_like(duplicate_mask, std::nullopt, std::nullopt);
  mask = inplace_index_copy(mask, zero, order, duplicate_mask);
  if (assume_unique) {
    mask = slice_ext(mask, 0, 0, static_cast<int64_t>(elements->DataSize()), 1);
  } else {
    mask = index_select(mask, zero, reshape(inverse, ShapeVector{-1}));
  }
  return reshape(mask, elements->shape());
}
}  // namespace

tensor::TensorPtr IsinAscendCustomize(const tensor::TensorPtr &elements, const tensor::TensorPtr &test_elements,
                                      const BoolImmPtr &assume_unique, const BoolImmPtr &invert) {
  MS_LOG(DEBUG) << "IsinAscendCustomize: native entry";
  auto output = InferOutput<1>(prim::kPrimIsin, elements, test_elements, assume_unique, invert);
  RequireGradGuard require_grad_guard(false);
  const auto invert_value = GetValue<bool>(invert);
  const auto elements_size = static_cast<int64_t>(elements->DataSize());
  const auto tests_size = static_cast<int64_t>(test_elements->DataSize());
  if (elements_size == 0 || tests_size == 0) {
    MS_LOG(DEBUG) << "IsinAscendCustomize: branch=empty";
    TensorMalloc(output);
    if (elements_size != 0) {
      const ScalarPtr fill_value = invert;
      DISPATCH_ACLNN(aclnnInplaceFillScalar, output, fill_value);
    }
    return output;
  }
  // Keep op-plugin's integer truncation at the algorithm boundary.
  const auto threshold = static_cast<int64_t>(10.0f * std::pow(static_cast<double>(elements_size), 0.145));
  if (tests_size < threshold) {
    MS_LOG(DEBUG) << "IsinAscendCustomize: branch=broadcast";
    auto lhs_shape = elements->shape();
    lhs_shape.push_back(1);
    ShapeVector rhs_shape(elements->shape().size(), 1);
    rhs_shape.push_back(tests_size);
    auto compared = IsinCompare(reshape(elements, lhs_shape), reshape(test_elements, rhs_shape), invert_value);
    auto axis = MakeValue(ShapeVector{-1})->cast<ValueTuplePtr>();
    auto keep_dims = std::make_shared<BoolImm>(false);
    return invert_value ? reduce_all(compared, axis, keep_dims) : reduce_any(compared, axis, keep_dims);
  }
  MS_LOG(DEBUG) << "IsinAscendCustomize: branch=sorting";
  return IsinSorting(elements, test_elements, GetValue<bool>(assume_unique), invert_value);
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
