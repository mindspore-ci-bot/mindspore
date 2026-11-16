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

#include "infer/ops_func_impl/scaled_dot_product_attention.h"
#include "infer/ops_func_impl/scaled_dot_product_attention_utils.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ops_utils/op_utils.h"
#include "ir/tensor.h"
#include "primitive/auto_generate/gen_ops_primitive_s.h"
namespace mindspore::ops {
namespace sdpa {
TypeId ElementType(const TypePtr &type) {
  return type->isa<TensorType>() ? type->cast<TensorTypePtr>()->element()->type_id() : kTypeUnknown;
}
void CheckOptions(bool mask, bool causal, float p, bool flash) {
  if (mask && causal) {
    MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, attn_mask and is_causal=True cannot be combined.";
  }
  if (flash && p == 1.0f) {
    MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, dropout_p must be less than 1 in the fused path.";
  }
  if (!(p >= 0.0f && p <= 1.0f)) {
    MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, dropout_p must be in [0, 1].";
  }
}
}  // namespace sdpa
BaseShapePtr ScaledDotProductAttentionFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                           const std::vector<AbstractBasePtr> &inputs) const {
  std::vector<AbstractBasePtr> args{inputs[0], inputs[1], inputs[2], inputs[5],
                                    inputs[6], inputs[7], inputs[8], inputs[9]};
  auto q = args[0]->GetShape()->GetShapeVector();
  auto k = args[1]->GetShape()->GetShapeVector();
  auto v = args[2]->GetShape()->GetShapeVector();
  auto mask_type = sdpa::ElementType(args[3]->GetType());
  auto mask = mask_type == kTypeUnknown ? ShapeVector{} : args[3]->GetShape()->GetShapeVector();
  auto p = GetScalarValue<float>(args[4]->GetValue());
  auto causal = GetScalarValue<bool>(args[5]->GetValue());
  if (p.has_value() && causal.has_value()) {
    sdpa::CheckOptions(mask_type != kTypeUnknown, causal.value(), p.value(),
                       sdpa::UseFlash(q, k, v, sdpa::ElementType(args[0]->GetType()), mask_type));
  }
  auto gqa = GetScalarValue<bool>(args[7]->GetValue()).value_or(false);
  auto shapes = sdpa::OutputShapes(q, k, v, mask, sdpa::ElementType(args[0]->GetType()), mask_type, gqa);
  std::vector<BaseShapePtr> result;
  for (const auto &shape : shapes) {
    result.push_back(std::make_shared<abstract::TensorShape>(shape));
  }
  return std::make_shared<abstract::TupleShape>(result);
}
TypePtr ScaledDotProductAttentionFuncImpl::InferType(const PrimitivePtr &primitive,
                                                     const std::vector<AbstractBasePtr> &inputs) const {
  std::vector<AbstractBasePtr> args{inputs[0], inputs[1], inputs[2], inputs[5],
                                    inputs[6], inputs[7], inputs[8], inputs[9]};
  sdpa::CheckDtypes(sdpa::ElementType(args[0]->GetType()), sdpa::ElementType(args[1]->GetType()),
                    sdpa::ElementType(args[2]->GetType()), sdpa::ElementType(args[3]->GetType()));
  auto f = std::make_shared<TensorType>(kFloat32);
  return std::make_shared<Tuple>(TypePtrList{args[0]->GetType(), f, f, f, std::make_shared<TensorType>(kUInt8)});
}
ShapeArray ScaledDotProductAttentionFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                         const ValuePtrList &inputs) const {
  ValuePtrList args{inputs[0], inputs[1], inputs[2], inputs[5], inputs[6], inputs[7], inputs[8], inputs[9]};
  auto q = args[0]->cast<tensor::TensorPtr>();
  auto k = args[1]->cast<tensor::TensorPtr>();
  auto v = args[2]->cast<tensor::TensorPtr>();
  auto mask = args[3]->cast<tensor::TensorPtr>();
  sdpa::CheckOptions(
    mask != nullptr, GetValue<bool>(args[5]), GetValue<float>(args[4]),
    sdpa::UseFlash(q->shape(), k->shape(), v->shape(), q->data_type(), mask ? mask->data_type() : kTypeUnknown));
  return sdpa::OutputShapes(q->shape(), k->shape(), v->shape(), mask ? mask->shape() : ShapeVector{}, q->data_type(),
                            mask ? mask->data_type() : kTypeUnknown, GetValue<bool>(args[7]));
}
TypePtrList ScaledDotProductAttentionFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const ValuePtrList &inputs) const {
  ValuePtrList args{inputs[0], inputs[1], inputs[2], inputs[5], inputs[6], inputs[7], inputs[8], inputs[9]};
  auto q = args[0]->cast<tensor::TensorPtr>();
  auto k = args[1]->cast<tensor::TensorPtr>();
  auto v = args[2]->cast<tensor::TensorPtr>();
  auto mask = args[3]->cast<tensor::TensorPtr>();
  sdpa::CheckDtypes(q->data_type(), k->data_type(), v->data_type(), mask ? mask->data_type() : kTypeUnknown);
  return {q->Dtype(), kFloat32, kFloat32, kFloat32, kUInt8};
}
REGISTER_SIMPLE_INFER(kNameScaledDotProductAttention, ScaledDotProductAttentionFuncImpl)
}  // namespace mindspore::ops
