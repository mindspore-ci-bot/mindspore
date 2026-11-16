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

#include <algorithm>
#include <memory>
#include "view/view_as_complex_strides_calc.h"
#include "utils/check_convert_utils.h"

namespace mindspore::ops {
std::pair<TensorStorageInfoPtr, TypeId> ViewAsComplexBasicTypeCalc(const tensor::TensorPtr &input_tensor) {
  MS_EXCEPTION_IF_NULL(input_tensor);
  const auto input_type = input_tensor->data_type();
  TypeId output_type;
  if (input_type == kNumberTypeFloat32) {
    output_type = kNumberTypeComplex64;
  } else if (input_type == kNumberTypeFloat64) {
    output_type = kNumberTypeComplex128;
  } else {
    MS_EXCEPTION(TypeError) << "For ViewAsComplex, input dtype must be float32 or float64, but got "
                            << TypeIdToString(input_type) << ".";
  }

  auto old_info = GetOldTensorInfo(input_tensor);
  auto shape = old_info->old_shape;
  auto strides = old_info->old_strides;
  if (shape.empty()) {
    MS_EXCEPTION(ValueError) << "For ViewAsComplex, input must have at least one dimension.";
  }
  if (shape.back() != 2) {
    MS_EXCEPTION(ValueError) << "For ViewAsComplex, the last dimension must have size 2, but got " << shape.back()
                             << ".";
  }
  if (strides.back() != 1) {
    MS_EXCEPTION(ValueError) << "For ViewAsComplex, the last dimension must have stride 1, but got " << strides.back()
                             << ".";
  }
  if (old_info->old_offset % 2 != 0) {
    MS_EXCEPTION(ValueError) << "For ViewAsComplex, storage offset must be divisible by 2.";
  }
  for (size_t i = 0; i + 1 < strides.size(); ++i) {
    // Singleton strides do not affect element addresses; ATen permits odd strides here.
    if (shape[i] != 1 && strides[i] % 2 != 0) {
      MS_EXCEPTION(ValueError) << "For ViewAsComplex, every stride except the last must be divisible by 2 "
                               << "unless its dimension has size 1.";
    }
  }

  shape.pop_back();
  strides.pop_back();
  std::transform(strides.begin(), strides.end(), strides.begin(), [](int64_t stride) { return stride / 2; });
  // The original real storage may contain an unused trailing real element. Represent
  // only complete complex elements in the storage metadata; the device address is shared.
  int64_t storage_elements = 1;
  for (const auto dim : old_info->ori_shape) {
    storage_elements *= dim;
  }
  ShapeVector storage_shape{storage_elements / 2};
  StridesVecotr storage_strides{1};
  const bool is_contiguous = IsContiguous(shape, strides);
  auto storage_info =
    std::make_shared<TensorStorageInfo>(std::move(shape), std::move(strides), old_info->old_offset / 2,
                                        std::move(storage_shape), std::move(storage_strides), is_contiguous);
  return {std::move(storage_info), output_type};
}
}  // namespace mindspore::ops
