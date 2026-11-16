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

#include "kernel/ascend/aclnn/pyboost_impl/customize/scaled_dot_product_attention.h"
#include "kernel/ascend/aclnn/pyboost_impl/customize/scaled_dot_product_attention_utils.h"
#include "include/pynative/utils/pyboost/infer_output.h"
#include "primitive/auto_generate/gen_ops_primitive_s.h"
namespace mindspore::kernel::pyboost {
ScaledDotProductAttentionResult ScaledDotProductAttentionAscendCustomize(
  const TensorPtr &query, const TensorPtr &key, const TensorPtr &value, const TensorPtr &seed, const TensorPtr &offset,
  const std::optional<TensorPtr> &attn_mask, const FP32ImmPtr &dropout_p, const BoolImmPtr &is_causal,
  const std::optional<FP32ImmPtr> &scale, const BoolImmPtr &enable_gqa) {
  auto outputs = InferOutput<5>(prim::kPrimScaledDotProductAttention, query, key, value, seed, offset, attn_mask,
                                dropout_p, is_causal, scale, enable_gqa);
  auto [attention, softmax_max, softmax_sum, weights, drop_mask] = outputs;
  TensorToDevice(query, key, value, attn_mask);
  TensorMalloc(outputs);
  double p = GetValue<float>(dropout_p);
  bool causal = GetValue<bool>(is_causal);
  double s = sdpa::Scale(query, scale);
  bool flash = ops::sdpa::UseFlash(query->shape(), key->shape(), value->shape(), query->data_type(),
                                   attn_mask.has_value() ? attn_mask.value()->data_type() : kTypeUnknown);
  // Save the packed mask, not a newly sampled mask, for the dedicated backward operator.
  if (p > 0 && p < 1) {
    auto [seed_value, offset_value] = GetGeneratorState(seed, offset);
    auto shape =
      ops::sdpa::ScoreShape(query->shape(), key->shape(), value->shape(), flash || GetValue<bool>(enable_gqa));
    auto dtype = flash ? query->data_type() : kNumberTypeFloat32;
    DISPATCH_ACLNN(aclnnDropoutGenMaskV2, shape, p, seed_value, offset_value, dtype, drop_mask);
  } else if (p == 1) {
    sdpa::Fill(drop_mask, 0);
  }
  if (flash) {
    auto mask = sdpa::FlashMask(query, key, attn_mask, causal);
    std::optional<TensorPtr> drop = p == 0 ? std::nullopt : std::optional<TensorPtr>(drop_mask);
    auto softmax_out = sdpa::Empty(query->data_type(), {0});
    std::vector<int64_t> empty;
    std::string layout = "BNSD";
    std::string softmax_layout = "";
    int64_t head = query->shape()[1], tokens = 2147483647, next = causal ? 0 : tokens, sparse = causal ? 2 : 0;
    int64_t precise = !causal && query->shape()[2] > 1 && attn_mask.has_value() ? 2 : 0;
    double keep = 1 - p;
    if (sdpa::IsA5()) {
      DISPATCH_ACLNN(aclnnFlashAttentionScoreV4, query, key, value, nullptr, drop, nullptr, mask, nullptr, nullptr,
                     nullptr, nullptr, nullptr, nullptr, empty, empty, empty, empty, empty, s, keep, tokens, next, head,
                     layout, precise, sparse, static_cast<int64_t>(0), static_cast<int64_t>(1), softmax_layout,
                     static_cast<int64_t>(0), static_cast<int64_t>(0), softmax_max, softmax_sum, softmax_out,
                     attention);
    } else {
      DISPATCH_ACLNN(aclnnFlashAttentionScore, query, key, value, nullptr, drop, nullptr, mask, empty, s, keep, tokens,
                     next, head, layout, precise, sparse, softmax_max, softmax_sum, softmax_out, attention);
    }
  } else {
    bool gqa = GetValue<bool>(enable_gqa);
    auto k = sdpa::Gqa(key, query->shape(), gqa);
    auto v = sdpa::Gqa(value, query->shape(), gqa);
    auto scores = sdpa::MathScores(query, k, attn_mask, causal, s);
    sdpa::SafeSoftmax(scores, weights);
    auto dropped = sdpa::Dropout(weights, drop_mask, p);
    auto result = sdpa::Matmul(dropped, sdpa::Cast(v, kNumberTypeFloat32));
    auto dtype = query->data_type();
    DISPATCH_ACLNN(aclnnCast, result, dtype, attention);
  }
  return outputs;
}
}  // namespace mindspore::kernel::pyboost
