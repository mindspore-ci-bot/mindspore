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

#include "infer/ops_func_impl/scaled_dot_product_attention_grad.h"
#include "infer/ops_func_impl/scaled_dot_product_attention.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "ir/tensor.h"
#include "primitive/auto_generate/gen_ops_primitive_s.h"
namespace mindspore::ops {
BaseShapePtr ScaledDotProductAttentionGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                               const std::vector<AbstractBasePtr> &inputs) const {
  std::vector<AbstractBasePtr> args{inputs[0],  inputs[1],  inputs[2],  inputs[9],
                                    inputs[10], inputs[11], inputs[12], inputs[13]};
  std::vector<AbstractBasePtr> forward{inputs[0], inputs[1],  inputs[2],  inputs[0],  inputs[0],
                                       inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  (void)ScaledDotProductAttentionFuncImpl().InferShape(primitive, forward);
  auto mask = args[3]->GetType()->isa<TensorType>() ? args[3]->GetShape()
                                                    : std::make_shared<abstract::TensorShape>(ShapeVector{0});
  return std::make_shared<abstract::TupleShape>(
    std::vector<BaseShapePtr>{args[0]->GetShape(), args[1]->GetShape(), args[2]->GetShape(), mask});
}
TypePtr ScaledDotProductAttentionGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                         const std::vector<AbstractBasePtr> &inputs) const {
  std::vector<AbstractBasePtr> args{inputs[0],  inputs[1],  inputs[2],  inputs[9],
                                    inputs[10], inputs[11], inputs[12], inputs[13]};
  std::vector<AbstractBasePtr> forward{inputs[0], inputs[1],  inputs[2],  inputs[0],  inputs[0],
                                       inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  (void)ScaledDotProductAttentionFuncImpl().InferType(primitive, forward);
  auto mask = args[3]->GetType()->isa<TensorType>() ? args[3]->GetType() : args[0]->GetType();
  return std::make_shared<Tuple>(TypePtrList{args[0]->GetType(), args[1]->GetType(), args[2]->GetType(), mask});
}
ShapeArray ScaledDotProductAttentionGradFuncImpl::InferShape(const PrimitivePtr &primitive,
                                                             const ValuePtrList &inputs) const {
  ValuePtrList args{inputs[0], inputs[1], inputs[2], inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  ValuePtrList forward{inputs[0], inputs[1],  inputs[2],  inputs[0],  inputs[0],
                       inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  (void)ScaledDotProductAttentionFuncImpl().InferShape(primitive, forward);
  ShapeArray out;
  for (size_t i = 0; i < 4; ++i) {
    auto t = args[i]->cast<tensor::TensorPtr>();
    out.push_back(t ? t->shape() : ShapeVector{0});
  }
  return out;
}
TypePtrList ScaledDotProductAttentionGradFuncImpl::InferType(const PrimitivePtr &primitive,
                                                             const ValuePtrList &inputs) const {
  ValuePtrList args{inputs[0], inputs[1], inputs[2], inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  ValuePtrList forward{inputs[0], inputs[1],  inputs[2],  inputs[0],  inputs[0],
                       inputs[9], inputs[10], inputs[11], inputs[12], inputs[13]};
  (void)ScaledDotProductAttentionFuncImpl().InferType(primitive, forward);
  TypePtrList out;
  for (size_t i = 0; i < 4; ++i) {
    auto t = args[i]->cast<tensor::TensorPtr>();
    out.push_back(t ? t->Dtype() : args[0]->cast<tensor::TensorPtr>()->Dtype());
  }
  return out;
}
REGISTER_SIMPLE_INFER(kNameScaledDotProductAttentionGrad, ScaledDotProductAttentionGradFuncImpl)
}  // namespace mindspore::ops
