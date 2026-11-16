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

#include "kernel/ascend/aclnn/pyboost_impl/customize/scaled_dot_product_attention_grad.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/scaled_dot_product_attention_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_s.h"
namespace mindspore::kernel::pyboost {
ScaledDotProductAttentionGradResult ScaledDotProductAttentionGradAscendCustomize(
  const TensorPtr &query, const TensorPtr &key, const TensorPtr &value, const TensorPtr &dy, const TensorPtr &attention,
  const TensorPtr &softmax_max, const TensorPtr &softmax_sum, const TensorPtr &weights, const TensorPtr &drop_mask,
  const std::optional<TensorPtr> &attn_mask, const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
  const std::optional<FP32ImmPtr> &scale, const BoolImmPtr &enable_gqa) {
  auto outputs = InferOutput<4>(prim::kPrimScaledDotProductAttentionGrad, query, key, value, dy, attention, softmax_max,
                                softmax_sum, weights, drop_mask, attn_mask, dropout_p, is_causal, scale, enable_gqa);
  auto [dq, dk, dv, dmask] = outputs;
  TensorToDevice(query, key, value, attn_mask, dy, attention, softmax_max, softmax_sum, weights, drop_mask);
  TensorMalloc(outputs);
  double p = GetValue<float>(dropout_p);
  bool causal = GetValue<bool>(is_causal);
  double s = sdpa::Scale(query, scale);
  bool flash = ops::sdpa::UseFlash(query->shape(), key->shape(), value->shape(), query->data_type(),
                                   attn_mask.has_value() ? attn_mask.value()->data_type() : kTypeUnknown);
  if (flash) {
    auto mask = sdpa::FlashMask(query, key, attn_mask, causal);
    std::optional<TensorPtr> drop = p == 0 ? std::nullopt : std::optional<TensorPtr>(drop_mask);
    auto dpse = sdpa::Empty(query->data_type(), {0});
    auto dsink = sdpa::Empty(kNumberTypeFloat32, {0});
    std::vector<int64_t> empty;
    std::string layout = "BNSD";
    std::string softmax_layout = "";
    int64_t head = query->shape()[1], tokens = 2147483647, next = causal ? 0 : tokens, sparse = causal ? 2 : 0;
    int64_t precise = !causal && query->shape()[2] > 1 && attn_mask.has_value() ? 2 : 0;
    double keep = 1 - p;
    if (sdpa::IsA5()) {
      DISPATCH_ACLNN(aclnnFlashAttentionScoreGradV4, query, key, value, dy, nullptr, drop, nullptr, mask, softmax_max,
                     softmax_sum, nullptr, attention, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                     nullptr, empty, empty, empty, empty, empty, s, keep, tokens, next, head, layout, softmax_layout,
                     precise, sparse, static_cast<int64_t>(1), static_cast<int64_t>(0), static_cast<int64_t>(0),
                     static_cast<int64_t>(0), dq, dk, dv, nullptr, nullptr, dpse, dsink);
    } else {
      DISPATCH_ACLNN(aclnnFlashAttentionScoreGrad, query, key, value, dy, nullptr, drop, nullptr, mask, softmax_max,
                     softmax_sum, nullptr, attention, empty, s, keep, tokens, next, head, layout, precise, sparse, dq,
                     dk, dv, dpse);
    }
  } else {
    bool gqa = GetValue<bool>(enable_gqa);
    auto q = sdpa::Cast(query, kNumberTypeFloat32);
    auto k = sdpa::Cast(sdpa::Gqa(key, query->shape(), gqa), kNumberTypeFloat32);
    auto v = sdpa::Cast(sdpa::Gqa(value, query->shape(), gqa), kNumberTypeFloat32);
    auto grad = sdpa::Cast(dy, kNumberTypeFloat32);
    auto dropped = sdpa::Dropout(weights, drop_mask, p);
    auto gv = sdpa::Matmul(sdpa::Transpose(dropped), grad);
    auto gp = sdpa::Dropout(sdpa::SumTo(sdpa::Matmul(grad, sdpa::Transpose(v)), weights->shape()), drop_mask, p);
    auto gs = sdpa::Empty(kNumberTypeFloat32, weights->shape());
    DISPATCH_ACLNN(aclnnSoftmaxBackward, gp, weights, static_cast<int64_t>(-1), gs);
    auto gq = sdpa::SumTo(sdpa::Multiply(sdpa::Matmul(gs, k), s), query->shape());
    auto gk = sdpa::ReduceGqa(sdpa::Multiply(sdpa::Matmul(sdpa::Transpose(gs), q), s), key->shape(), gqa);
    gv = sdpa::ReduceGqa(gv, value->shape(), gqa);
    auto dtype = query->data_type();
    DISPATCH_ACLNN(aclnnCast, gq, dtype, dq);
    DISPATCH_ACLNN(aclnnCast, gk, dtype, dk);
    DISPATCH_ACLNN(aclnnCast, gv, dtype, dv);
    if (attn_mask.has_value() && attn_mask.value()->data_type() != kNumberTypeBool) {
      auto gm = sdpa::SumTo(gs, attn_mask.value()->shape());
      DISPATCH_ACLNN(aclnnCast, gm, dtype, dmask);
    }
  }
  // A boolean mask is non-differentiable; keep the internal placeholder initialized.
  if (attn_mask.has_value() && attn_mask.value()->data_type() == kNumberTypeBool) {
    sdpa::Fill(dmask, 0);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
