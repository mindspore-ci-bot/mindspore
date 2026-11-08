/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#include "infer/ops_func_impl/reduce_all.h"
#include "ir/tensor.h"
#include "primitive/op_name.h"
#include "mindspore/ops/ops_utils/op_utils.h"
#include "infer/ops_func_impl/reduce_arithmetic.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "primitive/auto_generate/gen_ops_primitive_r.h"

namespace mindspore {
namespace ops {
BaseShapePtr ReduceAllFuncImpl::InferShape(const PrimitivePtr &primitive,
                                           const std::vector<AbstractBasePtr> &input_args) const {
  if (kInputIndex1 < input_args.size()) {
    MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]);
    MS_EXCEPTION_IF_NULL(input_args[kInputIndex1]->GetType());
    if (input_args[kInputIndex1]->GetType()->isa<TypeNone>()) {
      auto keep_dims_value = input_args[kInputIndex2]->GetValue();
      auto keep_dims_opt = GetScalarValue<bool>(keep_dims_value);
      if (MS_UNLIKELY(!keep_dims_opt.has_value())) {
        return std::make_shared<abstract::Shape>(ShapeVector({abstract::Shape::kShapeRankAny}));
      }
      auto keep_dims = keep_dims_opt.value();
      auto x_shape = input_args[kInputIndex0]->GetShape()->GetShapeVector();
      if (IsDynamicRank(x_shape)) {
        return std::make_shared<abstract::Shape>(x_shape);
      }
      return keep_dims ? std::make_shared<abstract::Shape>(ShapeVector(x_shape.size(), 1))
                       : std::make_shared<abstract::Shape>(ShapeVector({}));
    }
  }

  const auto axis = GetArrayValue<int64_t>(input_args[kInputIndex1]);
  if (axis.has_value() && axis->size() == 0) {
    return input_args[kInputIndex0]->GetShape()->Clone();
  }
  return ReduceInferShape(primitive, input_args);
}

TypePtr ReduceAllFuncImpl::InferType(const PrimitivePtr &primitive,
                                     const std::vector<AbstractBasePtr> &input_args) const {
  MS_EXCEPTION_IF_NULL(input_args[0]);
  MS_EXCEPTION_IF_NULL(input_args[0]->GetType());
  auto input_type = input_args[0]->GetType()->cast<TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(input_type);
  auto output_type = input_type->element()->type_id() == kNumberTypeUInt8 ? kUInt8 : kBool;
  return std::make_shared<TensorType>(output_type);
}

ShapeArray ReduceAllFuncImpl::InferShape(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto axis = input_values[kInputIndex1]->cast<ValueTuplePtr>();
  if (axis != nullptr && axis->value().empty()) {
    const auto input = input_values[kInputIndex0]->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(input);
    return {input->shape()};
  }
  return ReduceInferShape(primitive, input_values);
}

TypePtrList ReduceAllFuncImpl::InferType(const PrimitivePtr &primitive, const ValuePtrList &input_values) const {
  const auto &input_tensor = input_values[kInputIndex0]->cast<tensor::TensorPtr>();
  MS_EXCEPTION_IF_NULL(input_tensor);
  return {input_tensor->data_type() == kNumberTypeUInt8 ? kUInt8 : kBool};
}

REGISTER_SIMPLE_INFER(kNameReduceAll, ReduceAllFuncImpl)

}  // namespace ops
}  // namespace mindspore
