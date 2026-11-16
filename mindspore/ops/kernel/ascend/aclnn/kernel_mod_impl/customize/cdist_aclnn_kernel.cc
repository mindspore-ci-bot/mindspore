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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/cdist_aclnn_kernel.h"

#include <cmath>
#include <limits>
#include <vector>

#include "view/broadcast_to_strides_calc.h"

namespace mindspore {
namespace kernel {
namespace cdist {
namespace {
constexpr float kDefaultPValue = 2.0f;
constexpr int64_t kDefaultComputeMode = 0;
constexpr int64_t kEuclideanComputeMode = 2;

std::vector<int64_t> GetTensorStrideForView(const KernelTensor *tensor) {
  auto storage = tensor->tensor_storage_info();
  if (storage != nullptr) {
    return storage->strides;
  }
  const auto &shape = tensor->GetShapeVector();
  if (shape.empty()) {
    return {};
  }
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t stride = 1;
  for (size_t i = shape.size() - 1; i > 0; --i) {
    stride *= shape[i];
    strides[i - 1] = stride;
  }
  return strides;
}

void SetBatchBroadcastView(const KernelTensorPtr &kernel_tensor, const ShapeVector &target_shape) {
  auto tensor_storage_info =
    ops::BroadCastToStrideCalc(kernel_tensor->GetShapeVector(), GetTensorStrideForView(kernel_tensor.get()),
                               kernel_tensor->tensor_storage_info(), target_shape)[0];
  kernel_tensor->SetShapeVector(target_shape);
  kernel_tensor->set_tensor_storage_info(tensor_storage_info);
}
}  // namespace

void CdistAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                   const std::vector<KernelTensor *> &outputs) {
  auto p_dtype_id = inputs[kIndex2]->dtype_id();
  if (p_dtype_id == kMetaTypeNone) {
    p_value_ = kDefaultPValue;
  } else if (p_dtype_id == kNumberTypeFloat32) {
    p_value_ = inputs[kIndex2]->GetValueWithCheck<float>();
  } else {
    const auto p_value = inputs[kIndex2]->GetValueWithCheck<double>();
    if (p_value > static_cast<double>(std::numeric_limits<float>::max())) {
      MS_LOG(EXCEPTION) << "For Cdist, p should not exceed float32 range, but got " << p_value;
    }
    p_value_ = static_cast<float>(p_value);
  }
  compute_mode_ = (p_value_ == kDefaultPValue) ? kEuclideanComputeMode : kDefaultComputeMode;

  auto input_x = inputs[kIndex0];
  auto input_y = inputs[kIndex1];
  input_x_kernel_tensor_ = nullptr;
  input_y_kernel_tensor_ = nullptr;
  const auto &x_shape = inputs[kIndex0]->GetShapeVector();
  const auto &y_shape = inputs[kIndex1]->GetShapeVector();
  auto batch_shape = x_shape.size() >= y_shape.size() ? x_shape : y_shape;
  const auto x_batch_offset = batch_shape.size() - x_shape.size();
  const auto y_batch_offset = batch_shape.size() - y_shape.size();
  for (size_t i = 0; i + 2 < batch_shape.size(); ++i) {
    const auto x_dim = i < x_batch_offset ? 1 : x_shape[i - x_batch_offset];
    const auto y_dim = i < y_batch_offset ? 1 : y_shape[i - y_batch_offset];
    batch_shape[i] = x_dim == 1 ? y_dim : x_dim;
  }
  auto x_target = batch_shape;
  auto y_target = batch_shape;
  x_target[x_target.size() - 2] = x_shape[x_shape.size() - 2];
  x_target.back() = x_shape.back();
  y_target[y_target.size() - 2] = y_shape[y_shape.size() - 2];
  y_target.back() = y_shape.back();
  if (x_target != x_shape) {
    input_x_kernel_tensor_ = inputs[kIndex0]->CloneKernelTensor();
    SetBatchBroadcastView(input_x_kernel_tensor_, x_target);
    input_x = input_x_kernel_tensor_.get();
  }
  if (y_target != y_shape) {
    input_y_kernel_tensor_ = inputs[kIndex1]->CloneKernelTensor();
    SetBatchBroadcastView(input_y_kernel_tensor_, y_target);
    input_y = input_y_kernel_tensor_.get();
  }
  GetWorkspaceForResize(input_x, input_y, p_value_, compute_mode_, outputs[kIndex0]);
}

bool CdistAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                         const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  auto input_x = inputs[kIndex0];
  auto input_y = inputs[kIndex1];
  if (input_x_kernel_tensor_ != nullptr) {
    input_x_kernel_tensor_->set_device_ptr(inputs[kIndex0]->device_ptr());
    input_x = input_x_kernel_tensor_.get();
  }
  if (input_y_kernel_tensor_ != nullptr) {
    input_y_kernel_tensor_->set_device_ptr(inputs[kIndex1]->device_ptr());
    input_y = input_y_kernel_tensor_.get();
  }
  RunOp(stream_ptr, workspace, input_x, input_y, p_value_, compute_mode_, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(Cdist, CdistAscend);
}  // namespace cdist
}  // namespace kernel
}  // namespace mindspore
