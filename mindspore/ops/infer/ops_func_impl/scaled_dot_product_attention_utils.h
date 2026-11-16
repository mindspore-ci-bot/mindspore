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

#ifndef MINDSPORE_OPS_INFER_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
#define MINDSPORE_OPS_INFER_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
#include <algorithm>
#include <numeric>
#include <limits>
#include <vector>
#include "ir/dtype/type.h"
#include "mindapi/base/shape_vector.h"
#include "utils/log_adapter.h"
#include "utils/shape_utils.h"
namespace mindspore::ops::sdpa {
inline ShapeVector Broadcast(const ShapeVector &a, const ShapeVector &b) {
  ShapeVector out(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < out.size(); ++i) {
    auto x = i < a.size() ? a[a.size() - 1 - i] : 1;
    auto y = i < b.size() ? b[b.size() - 1 - i] : 1;
    if (x != y && x != 1 && y != 1 && x >= 0 && y >= 0) {
      MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, batch dimensions must broadcast.";
    }
    out[out.size() - 1 - i] = x == 1 ? y : (y == 1 || x == y ? x : -1);
  }
  return out;
}
inline void CheckShapes(const ShapeVector &q, const ShapeVector &k, const ShapeVector &v) {
  if (q.size() < 2 || k.size() < 2 || v.size() < 2) {
    MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, query, key and value must have rank >= 2.";
  }
  if ((q.back() >= 0 && k.back() >= 0 && q.back() != k.back()) ||
      (k[k.size() - 2] >= 0 && v[v.size() - 2] >= 0 && k[k.size() - 2] != v[v.size() - 2])) {
    MS_EXCEPTION(ValueError)
      << "For scaled_dot_product_attention, Q/K embedding and K/V sequence dimensions must match.";
  }
}
inline bool UseFlash(const ShapeVector &q, const ShapeVector &k, const ShapeVector &v, TypeId dtype, TypeId mask) {
  if (q.size() != 4 || k.size() != 4 || v.size() != 4 || (mask != kTypeUnknown && mask != kNumberTypeBool)) {
    return false;
  }
  if (dtype == kNumberTypeFloat32 && (q.back() % 4 != 0 || k.back() % 4 != 0 || v.back() % 4 != 0)) {
    return false;
  }
  return q[1] > 0 && q[1] <= 2048 && k[1] > 0 && k[1] <= 2048 && q[1] % k[1] == 0 && q[3] >= 0 && q[3] <= 512;
}
inline int64_t GqaHeadCount(const ShapeVector &shape) {
  // Like ATen math GQA, read the head axis (-3) even when no repetition is needed.
  const auto rank = static_cast<int64_t>(shape.size());
  if (rank < 3) {
    MS_EXCEPTION(IndexError) << "Dimension out of range (expected to be in range of [" << -rank << ", " << rank - 1
                             << "], but got -3)";
  }
  return shape[shape.size() - 3];
}
inline ShapeVector GqaShape(const ShapeVector &q, ShapeVector kv, bool gqa) {
  if (!gqa) {
    return kv;
  }
  auto h = GqaHeadCount(q);
  auto n = GqaHeadCount(kv);
  if (h >= 0 && n >= 0 && (n == 0 || h % n != 0)) {
    MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, query heads must be divisible by key/value heads.";
  }
  kv[kv.size() - 3] = h;
  return kv;
}
inline ShapeVector ScoreShape(const ShapeVector &q, const ShapeVector &k, const ShapeVector &v, bool gqa) {
  CheckShapes(q, k, v);
  auto kk = GqaShape(q, k, gqa);
  (void)GqaShape(q, v, gqa);
  auto out = Broadcast(ShapeVector(q.begin(), q.end() - 2), ShapeVector(kk.begin(), kk.end() - 2));
  out.push_back(q[q.size() - 2]);
  out.push_back(k[k.size() - 2]);
  return out;
}
inline ShapeArray OutputShapes(const ShapeVector &q, const ShapeVector &k, const ShapeVector &v,
                               const ShapeVector &mask, TypeId dtype, TypeId mask_dtype, bool gqa) {
  if (IsDynamicRank(q) || IsDynamicRank(k) || IsDynamicRank(v)) {
    return ShapeArray(5, ShapeVector{-2});
  }
  CheckShapes(q, k, v);
  bool flash = UseFlash(q, k, v, dtype, mask_dtype);
  auto scores = ScoreShape(q, k, v, gqa || flash);
  if (mask_dtype != kTypeUnknown) {
    auto expanded = Broadcast(scores, mask);
    if (expanded.size() != scores.size()) {
      MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, attn_mask must broadcast to the score shape.";
    }
    for (size_t i = 0; i < scores.size(); ++i) {
      if (scores[i] >= 0 && expanded[i] >= 0 && scores[i] != expanded[i]) {
        MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, attn_mask must broadcast to the score shape.";
      }
    }
  }
  auto output = scores;
  if (!flash) {
    auto vv = GqaShape(q, v, gqa);
    auto batch = Broadcast(ShapeVector(scores.begin(), scores.end() - 2), ShapeVector(vv.begin(), vv.end() - 2));
    batch.push_back(q[q.size() - 2]);
    batch.push_back(v.back());
    output = batch;
  } else {
    output = {q[0], q[1], q[2], v.back()};
  }
  ShapeVector stats = flash ? ShapeVector{q[0], q[1], q[2], 8} : ShapeVector{0};
  int64_t count = 1;
  for (auto d : scores) {
    if (d < 0) {
      count = -1;
      break;
    }
    if (d != 0 && count > (std::numeric_limits<int64_t>::max() - 127) / d) {
      MS_EXCEPTION(ValueError) << "For scaled_dot_product_attention, score element count overflows int64.";
    }
    count *= d;
  }
  // aclnnDropoutGenMaskV2 emits one 16-byte block per 128 mask elements: ceil(count/128)*16 bytes.
  // Keep it identical to MS CalMaskShape and the PTA dropout_gen_mask length; any extra padding is rejected.
  ShapeVector drop{count < 0 ? -1 : ((count + 127) / 128) * 16};
  return {output, stats, stats, flash ? ShapeVector{0} : scores, drop};
}
inline void CheckDtypes(TypeId q, TypeId k, TypeId v, TypeId mask) {
  if (q != k || q != v || (q != kNumberTypeFloat16 && q != kNumberTypeBFloat16 && q != kNumberTypeFloat32)) {
    MS_EXCEPTION(TypeError) << "For scaled_dot_product_attention, query, key and value must have the same "
                               "float16, bfloat16 or float32 dtype on Ascend.";
  }
  if (mask != kTypeUnknown && mask != kNumberTypeBool && mask != q) {
    MS_EXCEPTION(TypeError) << "For scaled_dot_product_attention, attn_mask must be bool or match query dtype.";
  }
}
}  // namespace mindspore::ops::sdpa
#endif  // MINDSPORE_OPS_INFER_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
