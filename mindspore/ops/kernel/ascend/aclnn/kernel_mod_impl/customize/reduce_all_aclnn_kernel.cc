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
#include "kernel/ascend/aclnn/kernel_mod_impl/customize/reduce_all_aclnn_kernel.h"
#include <vector>
#include <memory>
#include <functional>
#include "ir/tensor.h"
#include "kernel/ascend/acl_ir/op_api_convert.h"
#include "abstract/ops/primitive_infer_map.h"
#include "ops_utils/op_utils.h"

namespace mindspore {
namespace kernel {
namespace reduce_all {

void ReduceAllAscend::GetWorkSpaceInfo(const std::vector<KernelTensor *> &inputs,
                                       const std::vector<KernelTensor *> &outputs) {
  ClearOpsWorkSpaceList();
  empty_axis_ = false;
  if (inputs[kIndex1]->GetType()->isa<TypeNone>()) {
    axis_ = std::vector<int64_t>{};
  } else {
    axis_ = device::ascend::ConvertKernelTensor<std::vector<int64_t>>(inputs[kIndex1]);
    empty_axis_ = axis_.empty();
  }

  if (empty_axis_) {
    if (inputs[kIndex0]->dtype_id() == kNumberTypeUInt8) {
      MAKE_SCALAR(0, kNumberTypeUInt8, zero_);
      truth_.SetType(std::make_shared<TensorType>(kBool));
      truth_.SetShape(std::make_shared<abstract::TensorShape>(inputs[kIndex0]->GetShapeVector()));
      GetWorkspaceForResizeNeScalar(inputs[kIndex0], zero_, &truth_);
      GetWorkspaceForResizeCast(&truth_, kNumberTypeUInt8, outputs[kIndex0]);
      workspace_size_list_.emplace_back(
        ops::CalOutputSize(truth_.GetShapeVector(), abstract::TypeIdSize(kNumberTypeBool)));
    } else {
      GetWorkspaceForResizeCast(inputs[kIndex0], kNumberTypeBool, outputs[kIndex0]);
    }
    return;
  }
  keep_dims_ = device::ascend::ConvertKernelTensor<bool>(inputs[kIndex2]);
  GetWorkspaceForResize(inputs[kIndex0], axis_, keep_dims_, outputs[kIndex0]);
}

bool ReduceAllAscend::Launch(const std::vector<KernelTensor *> &inputs, const std::vector<KernelTensor *> &workspace,
                             const std::vector<KernelTensor *> &outputs, void *stream_ptr) {
  MS_EXCEPTION_IF_NULL(stream_ptr);
  if (empty_axis_) {
    if (inputs[kIndex0]->dtype_id() == kNumberTypeUInt8) {
      truth_.set_device_ptr(workspace.back()->device_ptr());
      RunOpNeScalar(stream_ptr, workspace, inputs[kIndex0], zero_, &truth_);
      RunOpCast(stream_ptr, workspace, &truth_, kNumberTypeUInt8, outputs[kIndex0]);
    } else {
      RunOpCast(stream_ptr, workspace, inputs[kIndex0], kNumberTypeBool, outputs[kIndex0]);
    }
    return true;
  }
  RunOp(stream_ptr, workspace, inputs[kIndex0], axis_, keep_dims_, outputs[kIndex0]);
  return true;
}

MS_ACLNN_KERNEL_FACTORY_REG(ReduceAll, ReduceAllAscend);
}  // namespace reduce_all
}  // namespace kernel
}  // namespace mindspore
