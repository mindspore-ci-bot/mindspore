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
#ifndef MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_HCCL_ADAPTER_HCCL_DTYPE_H_
#define MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_HCCL_ADAPTER_HCCL_DTYPE_H_

#include <map>
#include "hccl/hccl_types.h"
#include "ir/dtype/type.h"
#include "utils/log_adapter.h"

namespace mindspore {
namespace hccl {
// Keep storage dtype conversion identical for direct and collective-library communication.
// Admission of transport/reduction types remains the responsibility of operator inference.
inline HcclDataType GetHcclDataType(TypeId type_id) {
  /* Correspondence between data_type and hcom data type in Ascend */
  static const std::map<TypeId, HcclDataType> types = {
    {TypeId::kNumberTypeBool, HCCL_DATA_TYPE_INT8},          {TypeId::kNumberTypeInt8, HCCL_DATA_TYPE_INT8},
    {TypeId::kNumberTypeInt16, HCCL_DATA_TYPE_INT16},        {TypeId::kNumberTypeInt32, HCCL_DATA_TYPE_INT32},
    {TypeId::kNumberTypeFloat16, HCCL_DATA_TYPE_FP16},       {TypeId::kNumberTypeFloat32, HCCL_DATA_TYPE_FP32},
    {TypeId::kNumberTypeInt64, HCCL_DATA_TYPE_INT64},        {TypeId::kNumberTypeUInt64, HCCL_DATA_TYPE_UINT64},
    {TypeId::kNumberTypeUInt8, HCCL_DATA_TYPE_UINT8},        {TypeId::kNumberTypeUInt16, HCCL_DATA_TYPE_UINT16},
    {TypeId::kNumberTypeUInt32, HCCL_DATA_TYPE_UINT32},      {TypeId::kNumberTypeFloat64, HCCL_DATA_TYPE_FP64},
    {TypeId::kNumberTypeBFloat16, HCCL_DATA_TYPE_BFP16},     {TypeId::kNumberTypeHiFloat8, HCCL_DATA_TYPE_HIF8},
    {TypeId::kNumberTypeFloat8E5M2, HCCL_DATA_TYPE_FP8E5M2}, {TypeId::kNumberTypeFloat8E4M3FN, HCCL_DATA_TYPE_FP8E4M3},
  };

  const auto iter = types.find(type_id);
  if (iter != types.end()) {
    return iter->second;
  }
  if (type_id == kNumberTypeComplex64) {
    return HCCL_DATA_TYPE_FP32;
  }
  MS_LOG(EXCEPTION) << "HcomDataType can't support Current Ascend Data Type : " << static_cast<int>(type_id);
  return HCCL_DATA_TYPE_RESERVED;
}
}  // namespace hccl
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PLUGIN_ASCEND_RES_MANAGER_HCCL_ADAPTER_HCCL_DTYPE_H_
