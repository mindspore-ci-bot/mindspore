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
#include "kernel/ascend/aclnn/pyboost_impl/customize/index_copy.h"
#include <algorithm>
#include <set>
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pyboost/tensor_memory.h"
#include "kernel/ascend/aclnn/pyboost_impl/pyboost_aclnn_utils.h"

namespace mindspore::kernel::pyboost {
namespace {
// Only bypass ACLNN for a valid empty selection. All other inputs still receive
// the backend's parameter checks, including empty indices with invalid metadata.
bool IsEmptyIndexCopy(const tensor::TensorPtr &input, int64_t dim, const tensor::TensorPtr &index,
                      const tensor::TensorPtr &source) {
  if (index->shape() != ShapeVector{0} || input->data_type() != source->data_type() ||
      (index->data_type() != kNumberTypeInt32 && index->data_type() != kNumberTypeInt64)) {
    return false;
  }
  static const std::set<TypeId> supported_types = {kNumberTypeFloat16, kNumberTypeBFloat16,  kNumberTypeFloat32,
                                                   kNumberTypeFloat64, kNumberTypeInt8,      kNumberTypeInt16,
                                                   kNumberTypeInt32,   kNumberTypeInt64,     kNumberTypeUInt8,
                                                   kNumberTypeBool,    kNumberTypeComplex64, kNumberTypeComplex128};
  if (supported_types.count(input->data_type()) == 0) {
    return false;
  }
  const auto &input_shape = input->shape();
  const auto &source_shape = source->shape();
  const auto rank = static_cast<int64_t>(input_shape.size());
  const auto dim_count = std::max<int64_t>(rank, 1);
  if (dim < -dim_count || dim >= dim_count) {
    return false;
  }
  const auto axis = static_cast<size_t>(dim < 0 ? dim + dim_count : dim);
  if (rank == 0) {
    return source_shape == ShapeVector{0};
  }
  if (source_shape.size() != input_shape.size() || source_shape[axis] != 0) {
    return false;
  }
  for (size_t i = 0; i < input_shape.size(); ++i) {
    if (i != axis && input_shape[i] != source_shape[i]) {
      return false;
    }
  }
  return true;
}
}  // namespace

tensor::TensorPtr IndexCopyAscendCustomize(const tensor::TensorPtr &input, const Int64ImmPtr &dim,
                                           const tensor::TensorPtr &index, const tensor::TensorPtr &source) {
  // aclnnIndexCopy takes a mutable selfRef. Keep it separate from the public
  // input, as the PTA acl_op path does with self.clone().
  auto self = PyBoostUtils::CreateOutTensor(input->data_type(), input->shape());
  TensorToDevice(input, index, source);
  TensorMalloc(self);
  if (input->DataSize() != 0) {
    DISPATCH_ACLNN(aclnnInplaceCopy, self, input);
  }
  const auto axis = dim->value();
  if (IsEmptyIndexCopy(input, axis, index, source)) {
    return self;
  }

  // Keep the ACLNN output independent of selfRef as well: the API does not
  // specify that these two mutable tensor arguments may alias.
  auto output = PyBoostUtils::CreateOutTensor(input->data_type(), input->shape());
  TensorMalloc(output);
  DISPATCH_ACLNN(aclnnIndexCopy, self, axis, index, source, output);
  return output;
}
}  // namespace mindspore::kernel::pyboost
