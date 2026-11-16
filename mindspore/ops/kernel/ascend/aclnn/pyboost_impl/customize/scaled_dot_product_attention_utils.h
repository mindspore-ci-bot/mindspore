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

#ifndef MINDSPORE_OPS_PYBOOST_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
#define MINDSPORE_OPS_PYBOOST_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include "infer/ops_func_impl/scaled_dot_product_attention_utils.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"
#include "ir/tensor_new.h"
#include "utils/ms_context.h"
namespace mindspore::kernel::pyboost::sdpa {
using tensor::TensorPtr;
inline TensorPtr Empty(TypeId dtype, const ShapeVector &shape) {
  auto result = tensor::from_spec(dtype, shape, device::DeviceType::kAscend);
  TensorMalloc(result);
  return result;
}
inline ScalarPtr Scalar(double x) { return std::make_shared<FP64Imm>(x); }
inline void Fill(const TensorPtr &x, double value) {
  auto scalar = Scalar(value);
  DISPATCH_ACLNN(aclnnInplaceFillScalar, x, scalar);
}
inline TensorPtr Cast(const TensorPtr &x, TypeId dtype) {
  if (x->data_type() == dtype) {
    return x;
  }
  auto out = Empty(dtype, x->shape());
  DISPATCH_ACLNN(aclnnCast, x, dtype, out);
  return out;
}
inline TensorPtr Expand(const TensorPtr &x, const ShapeVector &shape) {
  if (x->shape() == shape) {
    return x;
  }
  auto out = Empty(x->data_type(), shape);
  DISPATCH_ACLNN(aclnnExpand, x, shape, out);
  return out;
}
inline TensorPtr Transpose(const TensorPtr &x) {
  auto shape = x->shape();
  std::swap(shape[shape.size() - 2], shape.back());
  ShapeVector perm(shape.size());
  std::iota(perm.begin(), perm.end(), 0);
  std::swap(perm[perm.size() - 2], perm.back());
  auto out = Empty(x->data_type(), shape);
  DISPATCH_ACLNN(aclnnPermute, x, perm, out);
  return out;
}
inline TensorPtr Matmul(const TensorPtr &a, const TensorPtr &b) {
  auto shape = ops::sdpa::Broadcast(ShapeVector(a->shape().begin(), a->shape().end() - 2),
                                    ShapeVector(b->shape().begin(), b->shape().end() - 2));
  shape.push_back(a->shape()[a->shape().size() - 2]);
  shape.push_back(b->shape().back());
  auto out = Empty(a->data_type(), shape);
  auto cube_math_type = GetCubeMathType(false);
  DISPATCH_ACLNN(aclnnMatmul, a, b, out, cube_math_type);
  return out;
}
inline TensorPtr Multiply(const TensorPtr &x, double value) {
  auto out = Empty(x->data_type(), x->shape());
  auto scalar = Scalar(value);
  DISPATCH_ACLNN(aclnnMuls, x, scalar, out);
  return out;
}
inline TensorPtr MaskedFill(const TensorPtr &x, const TensorPtr &mask, double value) {
  // This helper only receives fresh internal bias tensors, never a public input.
  auto scalar = Scalar(value);
  DISPATCH_ACLNN(aclnnInplaceMaskedFillScalar, x, mask, scalar);
  return x;
}
inline TensorPtr Gqa(const TensorPtr &x, const ShapeVector &q, bool enable) {
  auto target = ops::sdpa::GqaShape(q, x->shape(), enable);
  if (target == x->shape()) {
    return x;
  }
  auto axis = static_cast<int64_t>(target.size()) - 3;
  auto repeats = target[axis] / x->shape()[axis];
  auto out = Empty(x->data_type(), target);
  DISPATCH_ACLNN(aclnnRepeatInterleaveIntWithDim, x, repeats, axis, target[axis], out);
  return out;
}
inline TensorPtr View(const TensorPtr &x, const ShapeVector &shape) {
  // Only used on freshly produced contiguous intermediates, never on user views.
  return std::make_shared<tensor::Tensor>(x->data_type(), shape, x->device_address());
}
inline TensorPtr SumTo(const TensorPtr &x, const ShapeVector &target) {
  if (x->shape() == target) {
    return x;
  }
  auto shape = x->shape();
  ShapeVector axes;
  size_t pad = shape.size() - target.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i < pad || (target[i - pad] == 1 && shape[i] != 1)) {
      axes.push_back(static_cast<int64_t>(i));
      shape[i] = 1;
    }
  }
  auto out = Empty(x->data_type(), shape);
  auto dtype = x->data_type();
  DISPATCH_ACLNN(aclnnReduceSum, x, axes, true, dtype, out);
  return View(out, target);
}
inline TensorPtr ReduceGqa(const TensorPtr &grad, const ShapeVector &original, bool enable) {
  if (!enable || original.size() < 3) {
    return SumTo(grad, original);
  }
  auto head_axis = grad->shape().size() - 3;
  auto heads = original[original.size() - 3];
  auto groups = grad->shape()[head_axis] / heads;
  if (groups == 1) {
    return SumTo(grad, original);
  }
  auto shape = grad->shape();
  shape[head_axis] = heads;
  shape.insert(shape.begin() + head_axis + 1, groups);
  auto split = View(grad, shape);
  ShapeVector axes{static_cast<int64_t>(head_axis + 1)};
  shape.erase(shape.begin() + head_axis + 1);
  auto out = Empty(grad->data_type(), shape);
  auto dtype = grad->data_type();
  DISPATCH_ACLNN(aclnnReduceSum, split, axes, false, dtype, out);
  return SumTo(out, original);
}
inline TensorPtr CausalMask(int64_t l, int64_t s) {
  auto ones = Empty(kNumberTypeBool, {l, s});
  Fill(ones, 1);
  auto mask = Empty(kNumberTypeBool, {l, s});
  DISPATCH_ACLNN(aclnnTriu, ones, static_cast<int64_t>(1), mask);
  return mask;
}
inline std::optional<TensorPtr> FlashMask(const TensorPtr &q, const TensorPtr &k, const std::optional<TensorPtr> &mask,
                                          bool causal) {
  if (causal) {
    return CausalMask(2048, 2048);
  }
  if (!mask.has_value()) {
    return std::nullopt;
  }
  auto m = mask.value();
  auto shape = m->shape();
  ShapeVector target{q->shape()[0], q->shape()[1], q->shape()[2], k->shape()[2]};
  bool can_expand = shape.size() >= 2 && shape.size() <= 4;
  if (can_expand) {
    for (size_t i = 0; i < shape.size(); ++i) {
      auto d = target[4 - shape.size() + i];
      can_expand = can_expand && (shape[i] == 1 || shape[i] == d);
    }
  }
  bool supported =
    (shape.size() == 2 && shape[0] == target[2] && shape[1] == target[3]) ||
    (shape.size() == 4 && shape[2] == target[2] && shape[3] == target[3] &&
     ((shape[0] == target[0] && (shape[1] == target[1] || shape[1] == 1)) || (shape[0] == 1 && shape[1] == 1)));
  if (can_expand && !supported) {
    m = Expand(m, target);
  }
  auto out = Empty(kNumberTypeBool, m->shape());
  DISPATCH_ACLNN(aclnnLogicalNot, m, out);
  return out;
}
inline TensorPtr AddMaskBias(const TensorPtr &scores, const TensorPtr &discard) {
  // Convert the mask to an additive bias before addition, preserving NaN/Inf semantics of PTA.
  auto zero = Empty(kNumberTypeFloat32, discard->shape());
  Fill(zero, 0);
  auto bias = MaskedFill(zero, discard, -std::numeric_limits<double>::infinity());
  auto out = Empty(kNumberTypeFloat32, scores->shape());
  auto alpha = Scalar(1);
  DISPATCH_ACLNN(aclnnAdd, scores, bias, alpha, out);
  return out;
}
inline TensorPtr MathScores(const TensorPtr &q, const TensorPtr &k, const std::optional<TensorPtr> &mask, bool causal,
                            double scale) {
  // ATen math splits the scale between Q and K before matmul and accumulates half/bfloat16 in fp32.
  auto factor = std::sqrt(std::abs(scale));
  auto qq = Multiply(Cast(q, kNumberTypeFloat32), scale < 0 ? -factor : factor);
  auto kk = Multiply(Cast(k, kNumberTypeFloat32), factor);
  auto scores = Matmul(qq, Transpose(kk));
  if (causal) {
    scores = AddMaskBias(scores, CausalMask(q->shape()[q->shape().size() - 2], k->shape()[k->shape().size() - 2]));
  }
  if (mask.has_value()) {
    auto m = mask.value();
    if (m->data_type() == kNumberTypeBool) {
      auto discard = Empty(kNumberTypeBool, m->shape());
      DISPATCH_ACLNN(aclnnLogicalNot, m, discard);
      scores = AddMaskBias(scores, discard);
    } else {
      auto out = Empty(kNumberTypeFloat32, scores->shape());
      auto alpha = Scalar(1);
      m = Cast(m, kNumberTypeFloat32);
      DISPATCH_ACLNN(aclnnAdd, scores, m, alpha, out);
      scores = out;
    }
  }
  return scores;
}
inline void SafeSoftmax(const TensorPtr &scores, const TensorPtr &out) {
  // ATen _safe_softmax makes exactly the rows whose logits are all -inf zero.
  DISPATCH_ACLNN(aclnnSoftmax, scores, static_cast<int64_t>(-1), out);
  auto eq = Empty(kNumberTypeBool, scores->shape());
  auto neginf = Scalar(-std::numeric_limits<double>::infinity());
  DISPATCH_ACLNN(aclnnEqScalar, scores, neginf, eq);
  auto shape = scores->shape();
  shape.back() = 1;
  auto all = Empty(kNumberTypeBool, shape);
  ShapeVector dims{-1};
  DISPATCH_ACLNN(aclnnAll, eq, dims, true, all);
  auto zero = Scalar(0);
  DISPATCH_ACLNN(aclnnInplaceMaskedFillScalar, out, all, zero);
}
inline TensorPtr Dropout(const TensorPtr &x, const TensorPtr &mask, double p) {
  if (p == 0) {
    return x;
  }
  auto out = Empty(x->data_type(), x->shape());
  DISPATCH_ACLNN(aclnnDropoutDoMask, x, mask, p, out);
  return out;
}
inline bool IsA5() { return MsContext::GetInstance()->ascend_soc_version().find("950") != std::string::npos; }
inline double Scale(const TensorPtr &q, const std::optional<FP32ImmPtr> &scale) {
  return scale.has_value() ? static_cast<double>(GetValue<float>(scale.value())) : 1.0 / std::sqrt(q->shape().back());
}
}  // namespace mindspore::kernel::pyboost::sdpa
#endif  // MINDSPORE_OPS_PYBOOST_SCALED_DOT_PRODUCT_ATTENTION_UTILS_H_
