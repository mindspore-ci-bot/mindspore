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

#include "frontend/expander/bprop/bprop_irbuilder.h"
#include "frontend/expander/grad/grad_utils.h"
#include "ir/value.h"

namespace mindspore::expander::bprop {
REG_BPROP_BUILDER("ScaledDotProductAttention").SetBody(BODYFUNC(ib) {
  auto query = ib->GetInput(i0);
  auto key = ib->GetInput(i1);
  auto value = ib->GetInput(i2);
  auto mask = ib->GetInput(i5);
  auto p = ib->GetInput(i6);
  auto causal = ib->GetInput(i7);
  auto scale = ib->GetInput(i8);
  auto gqa = ib->GetInput(i9);
  auto out = ib->GetInput(i10);
  auto dout = ib->GetInput(i11);
  auto grad = ib->Emit(
    "ScaledDotProductAttentionGrad",
    {query, key, value, ib->TupleGetItem(dout, i0), ib->TupleGetItem(out, i0), ib->TupleGetItem(out, i1),
     ib->TupleGetItem(out, i2), ib->TupleGetItem(out, i3), ib->TupleGetItem(out, i4), mask, p, causal, scale, gqa});
  bool mask_grad = !ib->GetDtype(mask)->isa<TypeNone>() && ib->GetDtype(mask)->type_id() != kNumberTypeBool;
  return {ib->TupleGetItem(grad, i0),
          ib->TupleGetItem(grad, i1),
          ib->TupleGetItem(grad, i2),
          ib->OutZeros(ib->GetInput(i3)),
          ib->OutZeros(ib->GetInput(i4)),
          mask_grad ? ib->TupleGetItem(grad, i3) : ib->OutZeros(mask),
          ib->OutZeros(p),
          ib->OutZeros(causal),
          ib->OutZeros(scale),
          ib->OutZeros(gqa)};
});

}  // namespace mindspore::expander::bprop
