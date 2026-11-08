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
#ifndef MINDSPORE_OPS_OPS_UTILS_RESULT_TYPE_H_
#define MINDSPORE_OPS_OPS_UTILS_RESULT_TYPE_H_

#include <initializer_list>
#include <string>
#include "ops_utils/op_utils.h"

namespace mindspore::ops {
namespace result_type_detail {
inline bool IsComplex(TypeId type) { return type == kNumberTypeComplex64 || type == kNumberTypeComplex128; }

inline bool IsFloating(TypeId type) {
  return type == kNumberTypeFloat16 || type == kNumberTypeBFloat16 || type == kNumberTypeFloat32 ||
         type == kNumberTypeFloat64 || type == kNumberTypeFloat8E4M3FN || type == kNumberTypeFloat8E5M2 ||
         type == kNumberTypeFloat8E8M0FNU;
}

inline bool IsWideUnsigned(TypeId type) {
  return type == kNumberTypeUInt16 || type == kNumberTypeUInt32 || type == kNumberTypeUInt64;
}

inline TypeId PromoteSkipUndefined(TypeId lhs, TypeId rhs, const std::string &op_name) {
  if (lhs == kTypeUnknown) {
    return rhs;
  }
  if (rhs == kTypeUnknown || lhs == rhs) {
    return lhs;
  }
  // ATen permits wide unsigned integers with ordinary floating types, but not
  // with other integers, complex types or float8 types.
  auto is_standard_float = [](TypeId type) {
    return type == kNumberTypeFloat16 || type == kNumberTypeBFloat16 || type == kNumberTypeFloat32 ||
           type == kNumberTypeFloat64;
  };
  if (IsWideUnsigned(lhs) && is_standard_float(rhs)) {
    return rhs;
  }
  if (IsWideUnsigned(rhs) && is_standard_float(lhs)) {
    return lhs;
  }
  return PromoteType(lhs, rhs, op_name);
}

inline TypeId CombineCategories(TypeId higher, TypeId lower, const std::string &op_name) {
  if (IsComplex(higher)) {
    return higher;
  }
  if (IsComplex(lower)) {
    if (IsFloating(higher)) {
      if (higher == kNumberTypeFloat32 || higher == kNumberTypeBFloat16) {
        return kNumberTypeComplex64;
      }
      if (higher == kNumberTypeFloat64) {
        return kNumberTypeComplex128;
      }
      MS_EXCEPTION(TypeError) << "For '" << op_name << "', the complex result type for " << TypeIdToString(higher)
                              << " cannot be represented by MindSpore.";
    }
    return lower;
  }
  if (IsFloating(higher)) {
    return higher;
  }
  if (higher == kNumberTypeBool || IsFloating(lower)) {
    return PromoteSkipUndefined(higher, lower, op_name);
  }
  return higher == kTypeUnknown ? lower : higher;
}

template <typename TensorRange>
inline TypeId ResultTypeFromTensors(const TensorRange &tensors, const std::string &op_name) {
  TypeId dim_result = kTypeUnknown;
  TypeId zero_result = kTypeUnknown;
  for (const auto &tensor : tensors) {
    MS_EXCEPTION_IF_NULL(tensor);
    auto &group = tensor->GetShape().empty() ? zero_result : dim_result;
    group = PromoteSkipUndefined(group, tensor->GetType(), op_name);
  }
  return CombineCategories(dim_result, zero_result, op_name);
}
}  // namespace result_type_detail

// Infer the common dtype of Tensor arguments with ATen result_type(TensorList)
// category precedence. Callers must pass Tensor inputs only, excluding Scalar
// parameters. InferInfo has no ATen wrapped-number flag. Unknown-rank shapes use
// the dimensional Tensor category, as in the existing general infer convention;
// the runtime infer uses the concrete rank. No Tensor allocation or cast occurs.
// Results requiring an unavailable MS dtype (e.g. complex32) raise TypeError.
inline TypeId ResultType(std::initializer_list<InferInfo *> tensors, const std::string &op_name) {
  return result_type_detail::ResultTypeFromTensors(tensors, op_name);
}

inline TypeId ResultType(const InferInfoPtrList &tensors, const std::string &op_name) {
  return result_type_detail::ResultTypeFromTensors(tensors, op_name);
}
}  // namespace mindspore::ops
#endif  // MINDSPORE_OPS_OPS_UTILS_RESULT_TYPE_H_
