/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/clamp_tensor.h"
#include <string>
#include <vector>
#include "mindspore/ops/ops_utils/op_utils.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
TypeId ClampTensorPromoteType(TypeId input_type, TypeId min_type, TypeId max_type, const std::string &op_name,
                              bool input_is_zero_dim, bool min_is_zero_dim, bool max_is_zero_dim) {
  TypeId dim_type = kMetaTypeNone;
  TypeId zero_type = kMetaTypeNone;
  const auto update_type = [&](TypeId type, bool is_zero_dim) {
    if (type == kMetaTypeNone) {
      return;
    }
    auto &group_type = is_zero_dim ? zero_type : dim_type;
    group_type = group_type == kMetaTypeNone ? type : PromoteType(group_type, type, op_name);
  };
  update_type(input_type, input_is_zero_dim);
  update_type(min_type, min_is_zero_dim);
  update_type(max_type, max_is_zero_dim);
  if (dim_type == kMetaTypeNone) {
    return zero_type;
  }
  return zero_type == kMetaTypeNone ? dim_type : PromoteTensorScalarType(dim_type, zero_type);
}

ShapeArray ClampTensorFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  if (input_infos[kInputIndex1]->IsNone() && input_infos[kInputIndex2]->IsNone()) {
    MS_EXCEPTION(RuntimeError) << "torch.clamp: At least one of 'min' or 'max' must not be None.";
  }

  const auto broadcast_shape = [&primitive](const ShapeVector &shape, const ShapeVector &bound_shape,
                                            const std::string &input_name, const std::string &bound_name) {
    if (!IsDynamicRank(shape) && !IsDynamicRank(bound_shape)) {
      // V3 produces a candidate without throwing. Reuse the broadcast predicate
      // to select clamp's exception category before the usual shape inference.
      const auto candidate = CalBroadCastShapeV3(shape, bound_shape);
      if (!IsBroadcastable(candidate, shape) || !IsBroadcastable(candidate, bound_shape)) {
        MS_EXCEPTION(RuntimeError) << "For '" << primitive->name() << "', " << input_name << ".shape " << shape
                                   << " and " << bound_name << ".shape " << bound_shape << " cannot broadcast.";
      }
    }
    return CalBroadCastShape(shape, bound_shape, primitive->name(), input_name, bound_name);
  };

  const auto &input0 = input_infos[kInputIndex0];
  MS_EXCEPTION_IF_NULL(input0);
  auto output_shape = input0->GetShape();

  const auto &input1 = input_infos[kInputIndex1];
  MS_EXCEPTION_IF_NULL(input1);
  if (!input1->IsNone()) {
    output_shape = broadcast_shape(output_shape, input1->GetShape(), "input", "min");
  }

  const auto &input2 = input_infos[kInputIndex2];
  MS_EXCEPTION_IF_NULL(input2);
  if (!input2->IsNone()) {
    output_shape = broadcast_shape(output_shape, input2->GetShape(), "input/min", "max");
  }

  return {output_shape};
}

std::vector<TypeId> ClampTensorFuncImpl::InferType(const PrimitivePtr &primitive,
                                                   const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(input_infos[kInputIndex0]);
  MS_EXCEPTION_IF_NULL(input_infos[kInputIndex1]);
  MS_EXCEPTION_IF_NULL(input_infos[kInputIndex2]);

  if (input_infos[kInputIndex1]->IsNone() && input_infos[kInputIndex2]->IsNone()) {
    MS_EXCEPTION(RuntimeError) << "torch.clamp: At least one of 'min' or 'max' must not be None.";
  }

  // PTA ResultTypeState promotes dimensional and zero-dimensional Tensors
  // separately, including input itself. A 0D Tensor retains its dtype within
  // its group; it is not a wrapped Python scalar.
  const auto &input = input_infos[kInputIndex0];
  const auto &min = input_infos[kInputIndex1];
  const auto &max = input_infos[kInputIndex2];
  const auto output_type =
    ClampTensorPromoteType(input->GetType(), min->IsNone() ? kMetaTypeNone : min->GetType(),
                           max->IsNone() ? kMetaTypeNone : max->GetType(), primitive->name(), input->GetShape().empty(),
                           !min->IsNone() && min->GetShape().empty(), !max->IsNone() && max->GetShape().empty());
  if (output_type == kNumberTypeBool) {
    MS_EXCEPTION(RuntimeError) << "For Clamp, the promoted output dtype must not be bool.";
  }

  return {output_type};
}
}  // namespace mindspore::ops
