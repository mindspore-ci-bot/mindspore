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
#include "infer/ops_func_impl/addcdiv_ext.h"
#include <string>
#include "ops_utils/result_type.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "include/utils/utils.h"

namespace mindspore {
namespace ops {
ShapeArray AddcdivExtFuncImpl::InferShape(const PrimitivePtr &primitive, const InferInfoPtrList &input_infos) const {
  MS_EXCEPTION_IF_NULL(input_infos[kInputIndex0]);
  auto output_shape = input_infos[kInputIndex0]->GetShape();
  std::vector<std::string> input_names = {"input", "tensor1", "tensor2"};
  for (size_t i = 1; i <= kInputIndex2; ++i) {
    auto input_shape = input_infos[i]->GetShape();
    output_shape = CalBroadCastShape(output_shape, input_shape, primitive->name(), input_names[i - 1], input_names[i]);
  }
  return {output_shape};
}

std::vector<TypeId> AddcdivExtFuncImpl::InferType(const PrimitivePtr &primitive,
                                                  const InferInfoPtrList &input_infos) const {
  // The scalar multiplier does not participate in TensorList promotion.
  return {
    ResultType({input_infos[kInputIndex0].get(), input_infos[kInputIndex1].get(), input_infos[kInputIndex2].get()},
               primitive->name())};
}

}  // namespace ops
}  // namespace mindspore
