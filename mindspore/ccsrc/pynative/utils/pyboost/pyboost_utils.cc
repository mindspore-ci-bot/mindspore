/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "include/pynative/utils/pyboost/pyboost_utils.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include <cctype>
#endif
#include <string>
#include <memory>
#include <vector>
#include <algorithm>
#ifdef ENABLE_LAZY_SCHEDULER
#include <deque>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#endif
#include "abstract/ops/primitive_infer_map.h"
#include "ir/tensor_new.h"
#include "include/runtime/hardware_abstract/kernel_base/common_utils.h"
#include "include/pynative/utils/pyboost/kernel_mod_cache.h"
#include "mindapi/base/type_id.h"
#include "include/backend/common/device_address_utils.h"
#include "ops/ops_frontend_func_impl.h"
#include "ops/infer_info/infer_info_utils.h"
#include "ops/op_def.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "ops/op_def_utils.h"
#endif
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/runtime/pipeline/pipeline.h"
#include "pybind_api/gil_scoped_long_running.h"
#include "include/pynative/utils/pyboost/auto_generate/cast.h"
#include "primitive/array_ops.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "primitive/auto_generate/gen_ops_primitive_c.h"
#include "primitive/framework_ops.h"
#include "mindspore/ccsrc/include/backend/common/pass_manager/helper.h"
#include "mindspore/ccsrc/include/backend/common/pass_manager/op_adaptation_info_factory.h"
#ifdef ENABLE_LAZY_SCHEDULER
#include "include/pynative/utils/pyboost/op_runner.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pynative_execute.h"
#include "utils/flags.h"
#include "ir/value.h"
#endif

namespace mindspore {
namespace kernel {
namespace pyboost {
namespace {
#ifdef ENABLE_LAZY_SCHEDULER
bool LazySchedulerReplayVerboseEnabled() {
  auto runtime_conf = runtime::RuntimeConf::GetInstance();
  return runtime_conf != nullptr && runtime_conf->pynative_lazy_scheduler_verbose();
}
#endif

inline void CreateTensor(const TypeId &type_id, const ShapeVector &shape_vector, const AbstractBasePtr &abstract_tensor,
                         std::vector<tensor::TensorPtr> *outputs) {
  auto output_tensor = tensor::from_spec(type_id, shape_vector, device::DeviceType::kNone);
  output_tensor->set_need_pipeline_sync(true);
  MS_LOG(DEBUG) << "Create output tensor " << output_tensor->ToString();
  (void)outputs->emplace_back(std::move(output_tensor));
}

inline void CreateTensor(const TypeId &type_id, const ShapeVector &shape_vector,
                         std::vector<tensor::TensorPtr> *outputs) {
  auto output_tensor = tensor::from_spec(type_id, shape_vector, device::DeviceType::kNone);
  output_tensor->set_need_pipeline_sync(true);
  MS_LOG(DEBUG) << "Create output tensor " << output_tensor->ToString();
  (void)outputs->emplace_back(std::move(output_tensor));
}

#ifdef ENABLE_LAZY_SCHEDULER
void CollectValueResourceIds(const ValuePtr &value, std::unordered_set<uint64_t> *resources) {
  MS_EXCEPTION_IF_NULL(resources);
  if (value == nullptr) {
    return;
  }
  if (value->isa<tensor::Tensor>()) {
    const auto &tensor = value->cast<tensor::TensorPtr>();
    if (tensor != nullptr) {
      resources->insert(static_cast<uint64_t>(tensor->id()));
    }
    return;
  }
  if (value->isa<ValueSequence>()) {
    const auto &seq = value->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(seq);
    for (const auto &item : seq->value()) {
      CollectValueResourceIds(item, resources);
    }
    return;
  }
  if (value->isa<ValueDictionary>()) {
    const auto &dict_value = value->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dict_value);
    for (const auto &item : dict_value->value()) {
      CollectValueResourceIds(item.second, resources);
    }
  }
}

void CollectTensorMetadata(const ValuePtr &value, std::vector<runtime::PyBoostDeviceTask::TensorMetadata> *metadata) {
  MS_EXCEPTION_IF_NULL(metadata);
  if (value == nullptr) {
    return;
  }
  const auto &materialized = value;
  if (materialized == nullptr) {
    return;
  }
  if (materialized->isa<tensor::Tensor>()) {
    const auto &tensor = materialized->cast<tensor::TensorPtr>();
    MS_EXCEPTION_IF_NULL(tensor);
    runtime::PyBoostDeviceTask::TensorMetadata item;
    item.resource_id = static_cast<uint64_t>(tensor->id());
    item.shape = tensor->shape();
    item.dtype = tensor->Dtype() == nullptr ? "Unknown" : tensor->Dtype()->ToString();
    item.strides = tensor->stride();
    item.storage_offset = static_cast<uint64_t>(tensor->storage_offset());
    item.has_storage_info = tensor->storage_info() != nullptr;
    item.is_contiguous = tensor->is_contiguous();
    item.needs_contiguous = tensor->NeedContiguous();
    item.tensor = tensor;
    metadata->push_back(std::move(item));
    return;
  }
  if (materialized->isa<ValueSequence>()) {
    const auto &sequence = materialized->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(sequence);
    for (const auto &item : sequence->value()) {
      CollectTensorMetadata(item, metadata);
    }
    return;
  }
  if (materialized->isa<ValueDictionary>()) {
    const auto &dictionary = materialized->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dictionary);
    for (const auto &item : dictionary->value()) {
      CollectTensorMetadata(item.second, metadata);
    }
  }
}

constexpr size_t kInferCacheMaxSize = 4096;
constexpr size_t kInferCacheEvictSize = 1024;
std::unordered_map<std::string, AbstractBasePtr> g_mint_infer_cache;
std::deque<std::string> g_mint_infer_cache_order;
std::shared_mutex g_mint_infer_cache_mutex;
thread_local std::vector<PyBoostUtils::ReplayDispatchContext> g_replay_dispatch_context_stack;
thread_local std::vector<std::vector<std::shared_ptr<runtime::PyBoostDeviceTask>> *> g_compact_replay_task_recorders;

class CompactReplayTaskRecordingGuard {
 public:
  explicit CompactReplayTaskRecordingGuard(std::vector<std::shared_ptr<runtime::PyBoostDeviceTask>> *recorded_tasks) {
    g_compact_replay_task_recorders.push_back(recorded_tasks);
  }
  ~CompactReplayTaskRecordingGuard() { g_compact_replay_task_recorders.pop_back(); }
  CompactReplayTaskRecordingGuard(const CompactReplayTaskRecordingGuard &) = delete;
  CompactReplayTaskRecordingGuard &operator=(const CompactReplayTaskRecordingGuard &) = delete;
};

bool ContainsTensor(const ValuePtr &value) {
  if (value == nullptr) {
    return false;
  }
  if (value->isa<tensor::Tensor>()) {
    return true;
  }
  if (value->isa<ValueSequence>()) {
    const auto &sequence = value->cast<ValueSequencePtr>();
    return sequence != nullptr && std::any_of(sequence->value().begin(), sequence->value().end(), ContainsTensor);
  }
  if (value->isa<ValueDictionary>()) {
    const auto &dictionary = value->cast<ValueDictionaryPtr>();
    return dictionary != nullptr && std::any_of(dictionary->value().begin(), dictionary->value().end(),
                                                [](const auto &item) { return ContainsTensor(item.second); });
  }
  return false;
}

bool IsValueDependentOutputShape(const PrimitivePtr &prim, const std::vector<ValuePtr> &input_values) {
  if (prim == nullptr) {
    return true;
  }
  if (ops::GetOpDef(prim->name()) == nullptr && !abstract::GetPrimitiveInferImpl(prim).has_value()) {
    // Without registered inference metadata, a concrete observation cannot
    // prove that output shape is independent of tensor values.
    return true;
  }
  auto name = prim->name();
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  static const std::vector<std::string> value_dependent_ops = {
    "unique", "nonzero", "maskedselect", "bincount", "listdiff", "segment", "ragged", "dynamicbroadcastgradient"};
  if (std::any_of(value_dependent_ops.begin(), value_dependent_ops.end(),
                  [&name](const auto &token) { return name.find(token) != std::string::npos; })) {
    return true;
  }
  const auto value_depend_indices = ops::GetInputDependValueList(prim);
  return std::any_of(value_depend_indices.begin(), value_depend_indices.end(), [&input_values](int64_t index) {
    if (index < 0) {
      return std::any_of(input_values.begin(), input_values.end(), ContainsTensor);
    }
    const auto input_index = static_cast<size_t>(index);
    return input_index < input_values.size() && ContainsTensor(input_values[input_index]);
  });
}

void CollectWriteResourcesForSpecialMintOp(const std::vector<ValuePtr> &input_values,
                                           std::unordered_set<uint64_t> *write_resources) {
  MS_EXCEPTION_IF_NULL(write_resources);
  for (const auto &input_value : input_values) {
    CollectValueResourceIds(input_value, write_resources);
  }
}

void BuildPrimitiveAttrSignature(const PrimitivePtr &prim, std::ostringstream *oss) {
  MS_EXCEPTION_IF_NULL(oss);
  if (prim == nullptr) {
    *oss << "null_prim;";
    return;
  }
  const auto &attrs = prim->attrs();
  if (attrs.empty()) {
    *oss << "attrs=[];";
    return;
  }
  std::vector<std::string> attr_names;
  attr_names.reserve(attrs.size());
  for (const auto &item : attrs) {
    attr_names.push_back(item.first);
  }
  std::sort(attr_names.begin(), attr_names.end());
  *oss << "attrs=[";
  for (const auto &attr_name : attr_names) {
    const auto &attr_value = attrs.at(attr_name);
    *oss << attr_name << "=" << (attr_value == nullptr ? "null" : attr_value->ToString()) << ";";
  }
  *oss << "];";
}

void BuildAbstractSignature(const AbstractBasePtr &abs, std::ostringstream *oss) {
  MS_EXCEPTION_IF_NULL(oss);
  if (abs == nullptr) {
    *oss << "N;";
    return;
  }
  if (abs->isa<abstract::AbstractRefTensor>()) {
    const auto &ref_abs = abs->cast<abstract::AbstractRefPtr>();
    MS_EXCEPTION_IF_NULL(ref_abs);
    BuildAbstractSignature(ref_abs->CloneAsTensor(), oss);
    return;
  }
  if (abs->isa<abstract::AbstractTensor>()) {
    const auto &shape = abs->BuildShape();
    const auto &type = abs->BuildType();
    *oss << "T(" << (shape == nullptr ? "null_shape" : shape->ToString()) << ","
         << (type == nullptr ? "null_type" : type->ToString()) << ");";
    return;
  }
  if (abs->isa<abstract::AbstractSequence>()) {
    const auto &seq_abs = abs->cast<abstract::AbstractSequencePtr>();
    MS_EXCEPTION_IF_NULL(seq_abs);
    *oss << "S(" << abs->type_name() << ",dynamic=" << seq_abs->dynamic_len() << ")[";
    if (seq_abs->dynamic_len()) {
      BuildAbstractSignature(seq_abs->dynamic_len_element_abs(), oss);
    } else {
      for (const auto &element : seq_abs->elements()) {
        BuildAbstractSignature(element, oss);
      }
    }
    *oss << "];";
    return;
  }
  const auto &shape = abs->BuildShape();
  const auto &type = abs->BuildType();
  const auto &value = abs->BuildValue();
  *oss << "O(" << (shape == nullptr ? "null_shape" : shape->ToString()) << ","
       << (type == nullptr ? "null_type" : type->ToString()) << ","
       << (value == nullptr ? "null_value" : value->ToString()) << ");";
}

std::string BuildInferCacheKey(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_abs) {
  MS_EXCEPTION_IF_NULL(prim);
  std::ostringstream oss;
  oss << prim->name() << "|hash=" << prim->Hash() << "|";
  BuildPrimitiveAttrSignature(prim, &oss);
  for (const auto &abs : input_abs) {
    BuildAbstractSignature(abs, &oss);
  }
  return oss.str();
}

bool IsInferCacheableOutput(const AbstractBasePtr &output_abs) {
  if (output_abs == nullptr) {
    return false;
  }
  const auto &value = output_abs->BuildValue();
  return value == nullptr || value->ContainsValueAny();
}

bool IsInferCacheablePrimitive(const PrimitivePtr &prim) {
  // Tensor values are deliberately absent from the cache key. Operators whose
  // inference depends on any input value must therefore use normal inference.
  return prim != nullptr && ops::GetInputDependValueList(prim).empty();
}
#endif
}  // namespace

void PyBoostUtils::CreateOutputTensor(const TypeId &type_id, const ShapeVector &shape_vector,
                                      std::vector<tensor::TensorPtr> *outputs) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                     runtime::ProfilerEvent::kPyBoostCreateOutputTensor,
                                     runtime::ProfilerRecorder::kNoName, false);
  CreateTensor(type_id, shape_vector, outputs);
}

void PyBoostUtils::CreateOutputTensor(const AbstractBasePtr &abstract, std::vector<tensor::TensorPtr> *outputs) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                     runtime::ProfilerEvent::kPyBoostCreateOutputTensor,
                                     runtime::ProfilerRecorder::kNoName, false);
  MS_EXCEPTION_IF_NULL(abstract);
  if (abstract->isa<abstract::AbstractSequence>()) {
    const auto &seq = abstract->cast<abstract::AbstractSequencePtr>();
    const auto &elements = seq->elements();
    for (const auto &element : elements) {
      CreateOutputTensor(element, outputs);
    }
  } else if (abstract->isa<abstract::AbstractTensor>()) {
    const auto &abstract_tensor = abstract->cast<abstract::AbstractTensorPtr>();
    const auto &shape = abstract_tensor->GetShapeTrack();
    const auto &type = abstract_tensor->element()->GetTypeTrack();
    MS_LOG(DEBUG) << "get abstract tensor shape " << shape->ToString() << " type " << type->ToString();
    if (!shape->isa<abstract::Shape>()) {
      MS_LOG(EXCEPTION) << "AbstractTensor shape is valid " << shape->ToString();
    }
    const auto &shape_vector = shape->cast<abstract::ShapePtr>()->shape();
    CreateTensor(type->type_id(), shape_vector, abstract_tensor, outputs);
  } else if (abstract->isa<abstract::AbstractScalar>()) {
    const auto &scalar = abstract->cast<abstract::AbstractScalarPtr>();
    const auto &type = scalar->GetTypeTrack();
    MS_LOG(DEBUG) << "Create scalar tensor type " << type->ToString();
    CreateTensor(type->type_id(), {}, nullptr, outputs);
  } else {
    MS_LOG(EXCEPTION) << "Not support abstract " << abstract->ToString();
  }
}

tensor::TensorPtr PyBoostUtils::ScalarToTensor(const ScalarPtr &scalar) {
  if (scalar == nullptr) {
    MS_EXCEPTION(ArgumentError) << "Nullptr Error!";
  }
  return ScalarToTensor(scalar, scalar->type());
}

tensor::TensorPtr PyBoostUtils::ScalarToTensor(const ScalarPtr &scalar, const TypePtr &tensor_dtype) {
  MS_EXCEPTION_IF_NULL(scalar);
  MS_EXCEPTION_IF_NULL(tensor_dtype);

  TypePtr data_type = scalar->type();
  MS_EXCEPTION_IF_NULL(data_type);
  TypeId type_id = data_type->type_id();
  switch (type_id) {
    case kNumberTypeBool:
      return tensor::from_scalar(GetValue<bool>(scalar), tensor_dtype);
    case kNumberTypeInt8:
      return tensor::from_scalar(static_cast<int64_t>(GetValue<int8_t>(scalar)), tensor_dtype);
    case kNumberTypeInt16:
      return tensor::from_scalar(static_cast<int64_t>(GetValue<int16_t>(scalar)), tensor_dtype);
    case kNumberTypeInt32:
      return tensor::from_scalar(static_cast<int64_t>(GetValue<int32_t>(scalar)), tensor_dtype);
    case kNumberTypeInt64:
      return tensor::from_scalar(GetValue<int64_t>(scalar), tensor_dtype);
    case kNumberTypeUInt8:
      return tensor::from_scalar(static_cast<uint64_t>(GetValue<uint8_t>(scalar)), tensor_dtype);
    case kNumberTypeUInt16:
      return tensor::from_scalar(static_cast<uint64_t>(GetValue<uint16_t>(scalar)), tensor_dtype);
    case kNumberTypeUInt32:
      return tensor::from_scalar(static_cast<uint64_t>(GetValue<uint32_t>(scalar)), tensor_dtype);
    case kNumberTypeUInt64:
      return tensor::from_scalar(GetValue<uint64_t>(scalar), tensor_dtype);
    case kNumberTypeFloat32:
      return tensor::from_scalar(GetValue<float>(scalar), tensor_dtype);
    case kNumberTypeFloat64:
      return tensor::from_scalar(GetValue<double>(scalar), tensor_dtype);
    case kNumberTypeFloat16:
      return tensor::from_scalar(GetValue<float16>(scalar), tensor_dtype);
    case kNumberTypeBFloat16:
      return tensor::from_scalar(GetValue<bfloat16>(scalar), tensor_dtype);
    case kNumberTypeComplex64:
      return tensor::from_scalar(GetValue<std::complex<float>>(scalar), tensor_dtype);
    case kNumberTypeComplex128:
      return tensor::from_scalar(GetValue<std::complex<double>>(scalar), tensor_dtype);
    default:
      MS_LOG(EXCEPTION) << "When convert scalar to tensor, the scalar type: " << data_type << " is invalid.";
  }
}

void PyBoostUtils::CreateOutputTensor(const ValueSimpleInfoPtr &output_value_simple_info,
                                      std::vector<tensor::TensorPtr> *outputs) {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                     runtime::ProfilerEvent::kPyBoostCreateOutputTensor,
                                     runtime::ProfilerRecorder::kNoName, false);
  MS_EXCEPTION_IF_NULL(output_value_simple_info);
  size_t elem_size = output_value_simple_info->dtype_vector_.size();
  for (size_t i = 0; i < elem_size; ++i) {
    MS_LOG(DEBUG) << "Get tensor shape " << output_value_simple_info->shape_vector_[i] << ", type "
                  << TypeIdToType(output_value_simple_info->dtype_vector_[i]->type_id())->ToString();
    CreateTensor(output_value_simple_info->dtype_vector_[i]->type_id(), output_value_simple_info->shape_vector_[i],
                 outputs);
  }
}

bool PyBoostUtils::IsKernelModRegistered(device::DeviceType device_name, const std::string &op_name) {
  return PyboostKernelExtraFuncFactory::GetInstance().IsKernelModRegistered(device_name, op_name);
}

bool PyBoostUtils::IsPyBoostCustomRegistered(device::DeviceType device_name, const std::string &op_name) {
  return PyboostKernelExtraFuncFactory::GetInstance().IsPyBoostCustomRegistered(device_name, op_name);
}

kernel::KernelModPtr PyBoostUtils::CreateKernelMod(const PrimitivePtr &prim, const DeviceContext *device_context,
                                                   const std::vector<KernelTensor *> &inputs,
                                                   const std::vector<KernelTensor *> &outputs, bool with_prim_attr) {
  MS_EXCEPTION_IF_NULL(device_context);
  const auto &device_name = device::GetDeviceNameByType(device_context->device_context_key().device_type_);
  const auto &op_name = prim->name();

  auto &cache_helper = kernel::KernelModCache::GetInstance();

  const auto &key = with_prim_attr ? cache_helper.GetPrimAttrKernelModKey(prim, device_name, inputs)
                                   : cache_helper.GetKernelModKey(op_name, device_name, inputs);
  auto kernel_mod = cache_helper.GetKernelMod(key);
  if (kernel_mod != nullptr) {
    return kernel_mod;
  }

  static const auto ms_op_plugin_path = common::EnvHelper::GetInstance()->GetEnv("MS_OP_PLUGIN_PATH");
  if (ms_op_plugin_path != nullptr) {
    // if env var MS_OP_PLUGIN_PATH is set, then use custom op plugin to load op
    constexpr auto custom_op_name = "CustomOpPlugin";
    kernel_mod = device_context->GetKernelExecutor()->CreateKernelMod(custom_op_name);
    MS_EXCEPTION_IF_NULL(kernel_mod);

    if (kernel_mod->Init(prim, inputs, outputs)) {
      // use op plugin when init success
      cache_helper.SetCache(key, kernel_mod);
      PyboostKernelExtraFuncFactory::GetInstance().SetThreadPool(device::GetDeviceTypeByName(device_name), kernel_mod);
      return kernel_mod;
    }
    cache_helper.SetCache(key, kernel_mod);
    PyboostKernelExtraFuncFactory::GetInstance().SetThreadPool(device::GetDeviceTypeByName(device_name), kernel_mod);
  }

  kernel_mod = device_context->GetKernelExecutor()->CreateKernelMod(op_name);
  if (kernel_mod == nullptr) {
    MS_LOG(EXCEPTION) << "Create kernelmod for op " << op_name << " failed";
  }

  if (!kernel_mod->Init(prim, inputs, outputs)) {
    MS_LOG(EXCEPTION) << "KernelMod Init Failed: " << op_name;
  }
  cache_helper.SetCache(key, kernel_mod);
  PyboostKernelExtraFuncFactory::GetInstance().SetThreadPool(device::GetDeviceTypeByName(device_name), kernel_mod);

  return kernel_mod;
}

DeviceAddressPtr PyBoostUtils::MakeContiguousDeviceAddress(const tensor::TensorPtr &input_tensor) {
  const auto &storage_info = input_tensor->storage_info();
  const auto &device_sync = input_tensor->device_address();
  if (storage_info == nullptr) {
    return device_sync;
  }

  const auto &old_device_address = device_sync;
  MS_EXCEPTION_IF_NULL(old_device_address);
  GilReleaseWithCheck gil_release;

  const auto &device_context = device::DeviceContextManager::GetInstance().GetOrCreateDeviceContext(
    {old_device_address->GetDeviceType(), old_device_address->device_id()});
  MS_EXCEPTION_IF_NULL(device_context);

  auto stream_id = device_context->device_res_manager_->GetCurrentStreamId();
  auto address_size = GetTypeByte(TypeIdToType(input_tensor->data_type())) * SizeOf(storage_info->shape);
  auto new_device_address =
    std::make_shared<device::DeviceAddress>(nullptr, address_size, device_context->GetDeviceType(), stream_id);

  auto output_tensor =
    std::make_shared<tensor::Tensor>(input_tensor->data_type(), storage_info->shape, new_device_address);
  if (!device_context->GetKernelExecutor()->ExecuteKernelTask(runtime::KernelTaskType::kCONTIGUOUS_TASK, {input_tensor},
                                                              {output_tensor}, stream_id)) {
    MS_LOG(EXCEPTION) << "ExecuteKernelTask failed, task_type:" << runtime::KernelTaskType::kCONTIGUOUS_TASK;
  }

  runtime::Pipeline::Get().WaitForward();
  return new_device_address;
}

tensor::TensorPtr PyBoostUtils::CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                                   const TensorStorageInfoPtr &storage_info, const TypeId output_type) {
  MS_EXCEPTION_IF_NULL(input);
  MS_EXCEPTION_IF_NULL(storage_info);
  MS_EXCEPTION_IF_NULL(device_context);

  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative,
                                     runtime::ProfilerEvent::kPyBoostCreateOutputTensor,
                                     runtime::ProfilerRecorder::kNoName, false);
  auto output_tensor = tensor::from_spec(output_type, storage_info->shape, device::DeviceType::kNone);
  output_tensor->set_need_pipeline_sync(true);
  output_tensor->set_contiguous_callback(
    [](const tensor::TensorPtr &self_tensor) -> DeviceAddressPtr { return MakeContiguousDeviceAddress(self_tensor); });

  auto input_device_address = input->device_address();
  MS_EXCEPTION_IF_NULL(input_device_address);

  // Create view output address
  auto output_device_address = std::make_shared<device::DeviceAddress>(
    nullptr, input_device_address->GetSize(), device_context->GetDeviceType(), input_device_address->stream_id());
  MS_EXCEPTION_IF_NULL(output_device_address);
  output_device_address->set_tensor_storage_info(storage_info);
  output_device_address->set_device_pointer(input_device_address->device_pointer());
  output_tensor->set_device_address(output_device_address);
  MS_LOG(DEBUG) << "Create output tensor " << output_tensor->ToString() << " with " << storage_info->ToString();

  return output_tensor;
}

void PyBoostUtils::CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                      const TensorStorageInfoPtr &storage_info,
                                      std::vector<tensor::TensorPtr> *outputs) {
  MS_EXCEPTION_IF_NULL(input);
  outputs->push_back(CreateOutputTensor(device_context, input, storage_info, input->data_type()));
}

void PyBoostUtils::CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                      const TensorStorageInfoPtrList &storage_info_list,
                                      std::vector<tensor::TensorPtr> *outputs) {
  MS_ASSERT(storage_info_list.size() > 0);
  MS_EXCEPTION_IF_NULL(input);
  const auto input_type = input->data_type();
  for (const auto &storage_info : storage_info_list) {
    outputs->push_back(CreateOutputTensor(device_context, input, storage_info, input_type));
  }
}

void PyBoostUtils::CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                      const std::pair<TensorStorageInfoPtr, TypeId> &view_info,
                                      std::vector<tensor::TensorPtr> *outputs) {
  outputs->push_back(CreateOutputTensor(device_context, input, view_info.first, view_info.second));
}

void PyBoostUtils::CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                      const std::pair<std::vector<TensorStorageInfoPtr>, TypeId> &view_info,
                                      std::vector<tensor::TensorPtr> *outputs) {
  const auto &storage_info_list = view_info.first;
  MS_ASSERT(storage_info_list.size() > 0);
  for (const auto &storage_info : storage_info_list) {
    outputs->push_back(CreateOutputTensor(device_context, input, storage_info, view_info.second));
  }
}

void PyBoostUtils::CreateOutputTensor(
  const DeviceContext *device_context, const tensor::TensorPtr &input,
  const std::pair<std::vector<TensorStorageInfoPtr>, std::vector<TypeId>> &view_info,
  std::vector<tensor::TensorPtr> *outputs) {
  const auto &storage_info_list = view_info.first;
  const auto &type_id_list = view_info.second;
  MS_ASSERT(storage_info_list.size() > 0);
  MS_ASSERT(storage_info_list.size() == type_id_list.size());
  for (size_t i = 0; i < storage_info_list.size(); ++i) {
    outputs->push_back(CreateOutputTensor(device_context, input, storage_info_list[i], type_id_list[i]));
  }
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, const tensor::TensorPtr &tensor, bool is_view) {
  MallocForInput(device_context, CurrentStream::id(), tensor, is_view);
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, size_t stream_id,
                                  const tensor::TensorPtr &tensor, bool is_view) {
  if (tensor == nullptr) {
    return;
  }
  const auto &device_sync = tensor->device_address();
  auto device_address = std::static_pointer_cast<device::DeviceAddress>(device_sync);
  MS_EXCEPTION_IF_NULL(device_address);

  auto mem_type =
    tensor->is_parameter() ? memory::mem_pool::MemType::kWeight : memory::mem_pool::MemType::kPyNativeInput;
  device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, "PyNative", mem_type, device_address->GetSize(),
                                                 device_address.get());
  if (device_address->GetMutablePtr() != nullptr) {
    return;
  }

  if (device_address->size() == 0) {
    auto shape_size = std::accumulate(tensor->shape().begin(), tensor->shape().end(), static_cast<int64_t>(1),
                                      std::multiplies<int64_t>());
    if (shape_size != 0) {
      return;
    }
  }

  if (!device_context->device_res_manager_->AllocateMemory(device_address.get(), stream_id)) {
    MS_LOG(EXCEPTION) << "Allocate memory failed";
  }

  if (device_context->GetDeviceType() == device::DeviceType::kAscend) {
    runtime::OpExecutor::DispatchLaunchTask([tensor]() {
      MS_LOG(DEBUG) << "Start lazy copy for tensor " << tensor->ToString();
      runtime::DeviceAddressUtils::LazyCopy(tensor, CurrentStream::id());
    });
  } else {
    MS_LOG(DEBUG) << "Start lazy copy for tensor " << tensor->ToString();
    runtime::DeviceAddressUtils::LazyCopy(tensor, CurrentStream::id());
  }
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, const std::vector<tensor::TensorPtr> &tensors,
                                  bool is_view) {
  for (const auto &tensor : tensors) {
    MallocForInput(device_context, tensor, is_view);
  }
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, size_t stream_id,
                                  const std::vector<tensor::TensorPtr> &tensors, bool is_view) {
  for (const auto &tensor : tensors) {
    MallocForInput(device_context, stream_id, tensor, is_view);
  }
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, const ValueTuplePtr &value_tuple, bool is_view) {
  MS_EXCEPTION_IF_NULL(value_tuple);
  const auto &values = value_tuple->value();
  std::vector<tensor::TensorPtr> tensors;
  for (size_t i = 0; i < values.size(); ++i) {
    const auto &value = values[i];
    if (value != nullptr && value->isa<tensor::Tensor>()) {
      tensors.push_back(GetValue<tensor::TensorPtr>(value));
    }
  }
  return PyBoostUtils::MallocForInput(device_context, tensors, is_view);
}

void PyBoostUtils::MallocForInput(const DeviceContext *device_context, const std::optional<tensor::TensorPtr> &val,
                                  bool is_view) {
  if (!val.has_value()) {
    return;
  }
  MallocForInput(device_context, val.value(), is_view);
}

AbstractBasePtr PyBoostUtils::InferByOpDef(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_abs) {
  MS_EXCEPTION_IF_NULL(prim);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostInferByOpDef,
                                     prim->name(), false);
  auto op_def = mindspore::ops::GetOpDef(prim->name());
  if (op_def) {
    AbstractBasePtr output_abs;
    if (op_def->func_impl_.GeneralInferRegistered()) {
      output_abs = ops::DoGeneralInfer(prim, input_abs);
    } else {
      (void)op_def->func_impl_.CheckValidation(prim, input_abs);
      auto shape = op_def->func_impl_.InferShape(prim, input_abs);
      auto type = op_def->func_impl_.InferType(prim, input_abs);
      output_abs = mindspore::abstract::MakeAbstract(shape, type);
    }
    MS_LOG(DEBUG) << "Pynative Infer " << prim->name() << " by OpDef, got abstract: " << output_abs->ToString();
    return output_abs;
  } else {
    const auto &infer_map = abstract::GetPrimitiveInferMapPtr();
    const auto &iter = infer_map->find(prim);
    if (iter != infer_map->end()) {
      auto output_abs = iter->second.InferShapeAndType(nullptr, prim, input_abs);
      MS_LOG(DEBUG) << "Pynative Infer " << prim->name()
                    << " by C++ PrimitiveInferMap, got abstract: " << output_abs->ToString();
      return output_abs;
    } else {
      MS_LOG(EXCEPTION) << "Cannot found infer function for Op " << prim->name();
    }
  }
}

#ifdef ENABLE_LAZY_SCHEDULER
bool PyBoostUtils::IsMintInferCacheEnabled() {
  return pynative::PyNativeExecutor::IsLazySchedulerScopeActive() && pynative::PyNativeExecutor::IsInMintApiScope();
}

bool PyBoostUtils::TryGetInferCache(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_abs,
                                    AbstractBasePtr *output_abs) {
  MS_EXCEPTION_IF_NULL(output_abs);
  if (!IsMintInferCacheEnabled() || !IsInferCacheablePrimitive(prim)) {
    return false;
  }
  const auto cache_key = BuildInferCacheKey(prim, input_abs);
  std::shared_lock<std::shared_mutex> lock(g_mint_infer_cache_mutex);
  auto iter = g_mint_infer_cache.find(cache_key);
  if (iter == g_mint_infer_cache.end() || iter->second == nullptr) {
    return false;
  }
  *output_abs = iter->second->Clone();
  return *output_abs != nullptr;
}

void PyBoostUtils::UpdateInferCache(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_abs,
                                    const AbstractBasePtr &output_abs) {
  if (!IsMintInferCacheEnabled() || !IsInferCacheablePrimitive(prim) || !IsInferCacheableOutput(output_abs)) {
    return;
  }
  const auto cache_key = BuildInferCacheKey(prim, input_abs);
  const auto output_abs_clone = output_abs->Clone();
  if (output_abs_clone == nullptr) {
    return;
  }

  std::unique_lock<std::shared_mutex> lock(g_mint_infer_cache_mutex);
  auto iter = g_mint_infer_cache.find(cache_key);
  if (iter == g_mint_infer_cache.end()) {
    g_mint_infer_cache_order.push_back(cache_key);
  }
  g_mint_infer_cache[cache_key] = output_abs_clone;

  if (g_mint_infer_cache_order.size() <= kInferCacheMaxSize) {
    return;
  }
  const size_t evict_size = std::min(kInferCacheEvictSize, g_mint_infer_cache_order.size());
  for (size_t i = 0; i < evict_size; ++i) {
    const auto &evict_key = g_mint_infer_cache_order.front();
    g_mint_infer_cache.erase(evict_key);
    g_mint_infer_cache_order.pop_front();
  }
}

void PyBoostUtils::ClearMintInferCache() {
  std::unique_lock<std::shared_mutex> lock(g_mint_infer_cache_mutex);
  g_mint_infer_cache.clear();
  g_mint_infer_cache_order.clear();
}
#endif

void PyBoostUtils::DispatchRun(const std::shared_ptr<runtime::PyBoostDeviceTask> &task) {
#ifdef ENABLE_LAZY_SCHEDULER
  const bool replay_capture_active = pynative::PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing();
  if (replay_capture_active) {
    MaybeAttachDispatchMetaFromContext(task);
    if (!g_compact_replay_task_recorders.empty()) {
      if (task != nullptr) {
        const auto persistent_task = task->ClonePersistent();
        if (persistent_task != nullptr) {
          g_compact_replay_task_recorders.back()->push_back(persistent_task);
        }
      }
      return;
    }
    MaybeAttachCompactCustomReplayTask(task);
    pynative::PyNativeExecutor::GetInstance()->MaybeCaptureLazySchedulerReplayBackendTask(task);
  }
#endif
  GilReleaseWithCheck no_gil;
  static auto need_sync = runtime::OpExecutor::NeedSync();
  if (need_sync && !runtime::OpExecutor::GetInstance().async_for_graph()) {
    MS_LOG(INFO) << "PyBoost sync run device task";
    runtime::Pipeline::Get().WaitAll();
    task->Run();
  } else {
    runtime::ProfilerAnalyzer::GetInstance().RecordFlowData(task->task_id());
    runtime::OpExecutor::GetInstance().PushOpRunTask(task);
  }
}

#ifdef ENABLE_LAZY_SCHEDULER
bool PyBoostUtils::NeedBuildDispatchMeta() {
  return pynative::PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing();
}

bool PyBoostUtils::IsReplayCaptureActive() {
  if (!pynative::PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing()) {
    return false;
  }
  const auto &executor = pynative::PyNativeExecutor::GetInstance();
  // Re-entering a customized forward implementation while a pynative grad
  // transform is building or executing its tape can mutate the tape's
  // thread-local bookkeeping. Gradient captures already use their validated
  // backend task path, so compact custom-task recording is inference-only.
  return executor->IsLazySchedulerReplayCapturing() && !executor->IsLazySchedulerReplayGradientCapture() &&
         !executor->grad_flag() && !OpRunStatus::Get().RequireGrad();
}

bool PyBoostUtils::NeedCompactReplayTask(const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta) {
  return pynative::PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing() &&
         dispatch_meta.backend_replay_supported && !dispatch_meta.shape_value_dependent &&
         !dispatch_meta.has_side_effect && !dispatch_meta.has_inplace_or_view;
}

tensor::TensorPtr PyBoostUtils::CloneReplayValue(const tensor::TensorPtr &value) {
  if (value == nullptr) {
    return nullptr;
  }
  auto replay_tensor = tensor::from_spec(value->data_type(), value->shape(), device::DeviceType::kNone);
  replay_tensor->set_need_pipeline_sync(true);
  replay_tensor->set_storage_info(value->storage_info());
  return replay_tensor;
}

ValueTuplePtr PyBoostUtils::CloneReplayValue(const ValueTuplePtr &value) {
  if (value == nullptr) {
    return nullptr;
  }
  std::vector<ValuePtr> replay_values;
  replay_values.reserve(value->size());
  for (const auto &item : value->value()) {
    replay_values.push_back(CloneReplayValue(item));
  }
  return std::make_shared<ValueTuple>(std::move(replay_values));
}

ValuePtr PyBoostUtils::CloneReplayValue(const ValuePtr &value) {
  if (value == nullptr) {
    return nullptr;
  }
  if (value->isa<tensor::Tensor>()) {
    return CloneReplayValue(value->cast<tensor::TensorPtr>());
  }
  if (value->isa<ValueTuple>()) {
    return CloneReplayValue(value->cast<ValueTuplePtr>());
  }
  if (value->isa<ValueList>()) {
    const auto &list = value->cast<ValueListPtr>();
    std::vector<ValuePtr> replay_values;
    replay_values.reserve(list->size());
    for (const auto &item : list->value()) {
      replay_values.push_back(CloneReplayValue(item));
    }
    return std::make_shared<ValueList>(std::move(replay_values));
  }
  if (value->isa<ValueDictionary>()) {
    const auto &dictionary = value->cast<ValueDictionaryPtr>();
    std::vector<std::pair<ValuePtr, ValuePtr>> replay_values;
    replay_values.reserve(dictionary->value().size());
    for (const auto &item : dictionary->value()) {
      replay_values.emplace_back(item.first, CloneReplayValue(item.second));
    }
    return std::make_shared<ValueDictionary>(replay_values);
  }
  return value;
}

std::shared_ptr<OpRunner> PyBoostUtils::CloneReplayOp(const std::shared_ptr<OpRunner> &op) {
  if (op == nullptr) {
    return nullptr;
  }
  auto replay_op = std::make_shared<OpRunner>(op->primitive(), op->device_context());
  replay_op->set_stream_id(op->stream_id());
  replay_op->set_comm_handle(op->comm_handle());
  std::vector<tensor::TensorPtr> replay_outputs;
  replay_outputs.reserve(op->outputs().size());
  for (const auto &output : op->outputs()) {
    replay_outputs.push_back(CloneReplayValue(output));
  }
  replay_op->set_outputs(replay_outputs);
  PrepareOpOutputs(replay_op->device_context(), replay_op->stream_id(), replay_outputs);
  for (size_t i = 0; i < replay_outputs.size(); ++i) {
    const auto storage_info = op->outputs()[i] == nullptr ? nullptr : op->outputs()[i]->storage_info();
    const auto &address = replay_outputs[i] == nullptr ? nullptr : replay_outputs[i]->device_address();
    if (storage_info != nullptr && address != nullptr) {
      address->set_tensor_storage_info(storage_info);
    }
  }
  return replay_op;
}

std::shared_ptr<OpRunner> PyBoostUtils::CloneCustomReplayOp(const std::shared_ptr<OpRunner> &op) {
  if (op == nullptr) {
    return nullptr;
  }
  // Customized implementations rerun their own output inference while the
  // compact device tasks are recorded. Starting from the captured outputs
  // would append duplicate descriptors and can also allocate speculative
  // buffers that are never part of the replay plan.
  auto replay_op = std::make_shared<OpRunner>(op->primitive(), op->device_context());
  replay_op->set_stream_id(op->stream_id());
  replay_op->set_comm_handle(op->comm_handle());
  return replay_op;
}

void PyBoostUtils::PrepareCustomReplayInputDescriptors(const device::DeviceContext *device_context, size_t stream_id,
                                                       const std::vector<ValuePtr> &input_values) {
  if (device_context == nullptr) {
    return;
  }
  std::vector<runtime::PyBoostDeviceTask::TensorMetadata> metadata;
  for (const auto &value : input_values) {
    CollectTensorMetadata(value, &metadata);
  }
  std::vector<tensor::TensorPtr> tensors;
  std::vector<TensorStorageInfoPtr> storage_infos;
  tensors.reserve(metadata.size());
  storage_infos.reserve(metadata.size());
  for (const auto &item : metadata) {
    const auto tensor = item.tensor.lock();
    if (tensor != nullptr) {
      tensors.push_back(tensor);
      storage_infos.push_back(tensor->storage_info());
    }
  }
  // Custom implementations call PrepareOpInputs before recording their
  // device closures. Allocation-free replay clones need a target-device
  // address descriptor so that preparation recognizes them as initialized;
  // the real runtime address is rebound immediately before replay.
  PrepareOpOutputs(device_context, stream_id, tensors);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &tensor = tensors[i];
    const auto &address = tensor == nullptr ? nullptr : tensor->device_address();
    if (address == nullptr) {
      continue;
    }
    // CreateOutputTensorAddress makes the address visible to PrepareOpInputs,
    // but Tensor::storage_info() then resolves through that new address. Copy
    // the view layout saved before address creation so replayed custom kernels
    // preserve strides and offsets when their inputs are rebound.
    if (storage_infos[i] != nullptr) {
      address->set_tensor_storage_info(storage_infos[i]);
    }
  }
}

runtime::PyBoostDeviceTask::PyBoostDispatchMeta PyBoostUtils::RebindReplayDispatchMeta(
  const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
  const std::vector<ValuePtr> &replay_input_values, const std::shared_ptr<OpRunner> &replay_op) {
  if (replay_op == nullptr) {
    auto replay_meta = dispatch_meta;
    replay_meta.backend_replay_supported = false;
    return replay_meta;
  }
  auto replay_meta = RebindReplayDispatchMeta(dispatch_meta, replay_input_values, replay_op->outputs(),
                                              [replay_op](size_t stream_id) { replay_op->set_stream_id(stream_id); });
  return replay_meta;
}

runtime::PyBoostDeviceTask::PyBoostDispatchMeta PyBoostUtils::RebindReplayDispatchMeta(
  const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
  const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &compact_dispatch_meta) {
  auto replay_meta = dispatch_meta;
  const auto descriptor_matches = [](const auto &captured, const auto &speculative) {
    return captured.shape == speculative.shape && captured.dtype == speculative.dtype &&
           captured.strides == speculative.strides && captured.storage_offset == speculative.storage_offset &&
           captured.has_storage_info == speculative.has_storage_info &&
           captured.is_contiguous == speculative.is_contiguous &&
           captured.needs_contiguous == speculative.needs_contiguous;
  };
  if (!compact_dispatch_meta.backend_replay_supported || compact_dispatch_meta.op_name != replay_meta.op_name ||
      compact_dispatch_meta.shape_value_dependent || compact_dispatch_meta.has_side_effect ||
      compact_dispatch_meta.has_inplace_or_view ||
      compact_dispatch_meta.input_tensors.size() != replay_meta.input_tensors.size() ||
      compact_dispatch_meta.output_tensors.size() != replay_meta.output_tensors.size() ||
      !std::equal(replay_meta.input_tensors.begin(), replay_meta.input_tensors.end(),
                  compact_dispatch_meta.input_tensors.begin(), descriptor_matches) ||
      !std::equal(replay_meta.output_tensors.begin(), replay_meta.output_tensors.end(),
                  compact_dispatch_meta.output_tensors.begin(), descriptor_matches)) {
    replay_meta.backend_replay_supported = false;
    return replay_meta;
  }
  for (size_t i = 0; i < replay_meta.input_tensors.size(); ++i) {
    replay_meta.input_tensors[i].tensor = compact_dispatch_meta.input_tensors[i].tensor;
  }
  for (size_t i = 0; i < replay_meta.output_tensors.size(); ++i) {
    replay_meta.output_tensors[i].tensor = compact_dispatch_meta.output_tensors[i].tensor;
  }
  replay_meta.uses_compact_replay_descriptors = true;
  replay_meta.set_stream_id_func = compact_dispatch_meta.set_stream_id_func;
  return replay_meta;
}

void PyBoostUtils::MaybeAttachCompactCustomReplayTask(const std::shared_ptr<runtime::PyBoostDeviceTask> &task) {
  if (task == nullptr || task->has_replay_task() || g_replay_dispatch_context_stack.empty() ||
      !IsReplayCaptureActive()) {
    return;
  }
  const auto &dispatch_meta = task->dispatch_meta();
  if (!dispatch_meta.backend_replay_supported || dispatch_meta.shape_value_dependent || dispatch_meta.has_side_effect ||
      dispatch_meta.has_inplace_or_view) {
    return;
  }
  // The factory re-enters PyBoost and pushes another dispatch context. Keep
  // an owning copy: a vector reallocation would invalidate a reference to the
  // shared_ptr stored in the current stack entry, including in exception
  // handling below.
  const auto factory_state = g_replay_dispatch_context_stack.back().compact_replay_factory_state;
  if (factory_state == nullptr || factory_state->factory == nullptr || factory_state->failed) {
    return;
  }
  if (!factory_state->initialized) {
    factory_state->initialized = true;
    try {
      CompactReplayTaskRecordingGuard recording_guard(&factory_state->recorded_tasks);
      factory_state->factory();
    } catch (const std::exception &e) {
      factory_state->failed = true;
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] skip compact custom replay task"
                     << ", op=" << dispatch_meta.op_name << ", reason=speculative recording failed: " << e.what();
      }
      return;
    } catch (...) {
      factory_state->failed = true;
      if (LazySchedulerReplayVerboseEnabled()) {
        MS_LOG(INFO) << "[LazySchedulerReplay] skip compact custom replay task"
                     << ", op=" << dispatch_meta.op_name << ", reason=speculative recording failed";
      }
      return;
    }
  }
  if (factory_state->next_task_index >= factory_state->recorded_tasks.size()) {
    factory_state->failed = true;
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] skip compact custom replay task"
                   << ", op=" << dispatch_meta.op_name << ", reason=recorded task count mismatch"
                   << ", recorded=" << factory_state->recorded_tasks.size()
                   << ", consumed=" << factory_state->next_task_index;
    }
    return;
  }
  const auto &compact_task = factory_state->recorded_tasks[factory_state->next_task_index++];
  if (compact_task == nullptr) {
    factory_state->failed = true;
    return;
  }
  auto replay_meta = RebindReplayDispatchMeta(dispatch_meta, compact_task->dispatch_meta());
  if (!replay_meta.backend_replay_supported) {
    factory_state->failed = true;
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] skip compact custom replay task"
                   << ", op=" << dispatch_meta.op_name << ", reason=dispatch signature mismatch"
                   << ", original_inputs=" << dispatch_meta.input_tensors.size()
                   << ", compact_inputs=" << compact_task->dispatch_meta().input_tensors.size()
                   << ", original_outputs=" << dispatch_meta.output_tensors.size()
                   << ", compact_outputs=" << compact_task->dispatch_meta().output_tensors.size();
    }
    return;
  }
  // A customized implementation may retain capture-shaped intermediate
  // descriptors that are not represented by the outer operator's symbolic
  // output guard. Reusing those descriptors after an input-shape change is
  // unsafe even when the final output shape happens to stay unchanged.
  replay_meta.requires_exact_input_shapes = true;
  compact_task->set_dispatch_meta(std::move(replay_meta));
  task->SetReplayTask(compact_task);
}

runtime::PyBoostDeviceTask::PyBoostDispatchMeta PyBoostUtils::RebindReplayDispatchMeta(
  const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
  const std::vector<ValuePtr> &replay_input_values, const std::vector<tensor::TensorPtr> &replay_outputs,
  const std::function<void(size_t)> &set_stream_id_func) {
  auto replay_meta = dispatch_meta;
  std::vector<runtime::PyBoostDeviceTask::TensorMetadata> replay_inputs;
  for (const auto &value : replay_input_values) {
    CollectTensorMetadata(value, &replay_inputs);
  }
  if (replay_inputs.size() != replay_meta.input_tensors.size() ||
      replay_outputs.size() != replay_meta.output_tensors.size()) {
    replay_meta.backend_replay_supported = false;
    return replay_meta;
  }
  for (size_t i = 0; i < replay_inputs.size(); ++i) {
    replay_meta.input_tensors[i].tensor = replay_inputs[i].tensor;
  }
  for (size_t i = 0; i < replay_outputs.size(); ++i) {
    replay_meta.output_tensors[i].tensor = replay_outputs[i];
  }
  replay_meta.uses_compact_replay_descriptors = true;
  replay_meta.set_stream_id_func = set_stream_id_func;
  return replay_meta;
}

void PyBoostUtils::MaybeAttachCompactViewReplayTask(
  const std::shared_ptr<runtime::PyBoostDeviceTask> &task, const ReplayDispatchContext &context,
  const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta) {
  if (task == nullptr || context.device_context == nullptr || !dispatch_meta.backend_replay_supported ||
      !dispatch_meta.is_view || dispatch_meta.is_inplace || dispatch_meta.shape_value_dependent ||
      !pynative::PyNativeExecutor::IsCurrentThreadLazySchedulerReplayCapturing()) {
    return;
  }

  std::vector<ValuePtr> replay_inputs;
  replay_inputs.reserve(context.input_values.size());
  for (const auto &value : context.input_values) {
    replay_inputs.push_back(CloneReplayValue(value));
  }
  std::vector<tensor::TensorPtr> replay_outputs;
  replay_outputs.reserve(context.outputs.size());
  for (const auto &output : context.outputs) {
    replay_outputs.push_back(CloneReplayValue(output));
  }
  PrepareOpOutputs(context.device_context, context.default_stream_id, replay_outputs);
  for (size_t i = 0; i < replay_outputs.size(); ++i) {
    const auto storage_info = context.outputs[i] == nullptr ? nullptr : context.outputs[i]->storage_info();
    const auto &address = replay_outputs[i] == nullptr ? nullptr : replay_outputs[i]->device_address();
    if (storage_info != nullptr && address != nullptr) {
      address->set_tensor_storage_info(storage_info);
    }
  }
  auto replay_meta = RebindReplayDispatchMeta(dispatch_meta, replay_inputs, replay_outputs, context.set_stream_id_func);
  if (!replay_meta.backend_replay_supported) {
    return;
  }
  task->SetReplayRunFunc(
    [device_context = context.device_context, replay_inputs = std::move(replay_inputs),
     replay_outputs = std::move(replay_outputs)]() {
      for (const auto &value : replay_inputs) {
        std::vector<runtime::PyBoostDeviceTask::TensorMetadata> tensors;
        CollectTensorMetadata(value, &tensors);
        for (const auto &metadata : tensors) {
          PyBoostUtils::MallocForInput(device_context, metadata.tensor.lock(), true);
        }
      }
      // Own the output view descriptors for the lifetime of the replay task.
      (void)replay_outputs;
    },
    std::move(replay_meta));
}

BaseRef PyBoostUtils::RunOperation(const PrimitivePtr &prim, const VectorRef &args) {
  MS_EXCEPTION_IF_NULL(prim);
  MS_LOG(DEBUG) << "Operation start " << prim->name();
  auto result = prim->RunComputeFunction(args);
  if (result.is_null()) {
    result = RunComputeFunctionWithoutPyObj(prim, args);
  }
  if (result.is_null()) {
    return RunComputeFunction(prim, args);
  }
  return result;
}

runtime::PyBoostDeviceTask::PyBoostDispatchMeta PyBoostUtils::BuildDispatchMeta(
  const PrimitivePtr &prim, const std::vector<ValuePtr> &input_values, const std::vector<tensor::TensorPtr> &outputs,
  const device::DeviceContext *, size_t default_stream_id, const std::function<void(size_t)> &set_stream_id_func) {
  if (!NeedBuildDispatchMeta()) {
    return {};
  }
  runtime::PyBoostDeviceTask::PyBoostDispatchMeta meta;
  meta.op_name = prim == nullptr ? "Unknown" : prim->name();
  meta.shape_value_dependent = IsValueDependentOutputShape(prim, input_values);
  meta.set_stream_id_func = set_stream_id_func;
  meta.default_stream_id = default_stream_id;
  if (prim != nullptr) {
    meta.has_side_effect = prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) ||
                           prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN);
    meta.is_inplace = prim->inplace_prim();
    meta.is_view = prim->graph_view_prim();
    meta.has_inplace_or_view = meta.is_inplace || meta.is_view;
  }

  // Runtime view fast paths are selected only after their storage layout is
  // known, and not every YAML `view` operator is also a graph-level view.
  // A storage descriptor on a produced Tensor is the definitive indication
  // that this particular invocation aliases an input.
  if (!meta.is_view) {
    meta.is_view = std::any_of(outputs.begin(), outputs.end(), [](const tensor::TensorPtr &output) {
      return output != nullptr && output->storage_info() != nullptr;
    });
    meta.has_inplace_or_view = meta.is_inplace || meta.is_view;
  }

  for (const auto &input_value : input_values) {
    CollectValueResourceIds(input_value, &meta.read_resources);
    CollectTensorMetadata(input_value, &meta.input_tensors);
  }
  if (meta.has_side_effect || meta.has_inplace_or_view) {
    CollectWriteResourcesForSpecialMintOp(input_values, &meta.write_resources);
  }
  for (const auto &output : outputs) {
    if (output != nullptr) {
      meta.write_resources.insert(static_cast<uint64_t>(output->id()));
      runtime::PyBoostDeviceTask::TensorMetadata item;
      item.resource_id = static_cast<uint64_t>(output->id());
      item.shape = output->shape();
      item.dtype = output->Dtype() == nullptr ? "Unknown" : output->Dtype()->ToString();
      item.strides = output->stride();
      item.storage_offset = static_cast<uint64_t>(output->storage_offset());
      item.has_storage_info = output->storage_info() != nullptr;
      item.is_contiguous = output->is_contiguous();
      item.needs_contiguous = output->NeedContiguous();
      item.tensor = output;
      meta.output_tensors.push_back(std::move(item));
    }
  }
  const bool has_valid_resources = !meta.read_resources.empty() || !meta.write_resources.empty();
  meta.backend_replay_supported = has_valid_resources && meta.set_stream_id_func != nullptr;
  return meta;
}

runtime::PyBoostDeviceTask::PyBoostDispatchMeta PyBoostUtils::BuildDispatchMeta(
  const PrimitivePtr &prim, const std::vector<ValuePtr> &input_values, const std::vector<tensor::TensorPtr> &outputs,
  const device::DeviceContext *device_context, const std::function<void(size_t)> &set_stream_id_func) {
  size_t default_stream_id = kDefaultStreamIndex;
  if (device_context != nullptr && device_context->device_res_manager_ != nullptr) {
    default_stream_id = device_context->device_res_manager_->GetCurrentStreamId();
  }
  return BuildDispatchMeta(prim, input_values, outputs, device_context, default_stream_id, set_stream_id_func);
}

void PyBoostUtils::PushReplayDispatchContext(ReplayDispatchContext context) {
  g_replay_dispatch_context_stack.emplace_back(std::move(context));
}

void PyBoostUtils::PopReplayDispatchContext() {
  if (g_replay_dispatch_context_stack.empty()) {
    return;
  }
  g_replay_dispatch_context_stack.pop_back();
}

void PyBoostUtils::SetCurrentCompactReplayTaskFactory(std::function<void()> factory) {
  if (g_replay_dispatch_context_stack.empty() || factory == nullptr) {
    return;
  }
  auto state = std::make_shared<CompactReplayTaskFactoryState>();
  state->factory = std::move(factory);
  g_replay_dispatch_context_stack.back().compact_replay_factory_state = std::move(state);
}

void PyBoostUtils::MaybeAttachDispatchMetaFromContext(const std::shared_ptr<runtime::PyBoostDeviceTask> &task) {
  if (!NeedBuildDispatchMeta() || task == nullptr || g_replay_dispatch_context_stack.empty()) {
    return;
  }
  const auto &context = g_replay_dispatch_context_stack.back();
  const auto &current_meta = task->dispatch_meta();
  // View implementations may construct dispatch metadata before DispatchRun,
  // but still rely on the surrounding context for compact replay descriptors.
  MaybeAttachCompactViewReplayTask(task, context, current_meta);
  if (current_meta.set_stream_id_func != nullptr || current_meta.backend_replay_supported) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] backend task already has dispatch meta"
                   << ", backend_replay_supported=" << current_meta.backend_replay_supported
                   << ", has_side_effect=" << current_meta.has_side_effect
                   << ", has_inplace_or_view=" << current_meta.has_inplace_or_view;
    }
    return;
  }
  runtime::PyBoostDeviceTask::PyBoostDispatchMeta dispatch_meta;
  if (context.op != nullptr) {
    dispatch_meta = BuildDispatchMeta(context.op->primitive(), context.input_values, context.op->outputs(),
                                      context.op->device_context(), context.op->stream_id(),
                                      [op = context.op](size_t stream_id) { op->set_stream_id(stream_id); });
    MaybeAttachCompactViewReplayTask(task, context, dispatch_meta);
    task->set_dispatch_meta(std::move(dispatch_meta));
    if (LazySchedulerReplayVerboseEnabled()) {
      const auto &attached_meta = task->dispatch_meta();
      MS_LOG(INFO) << "[LazySchedulerReplay] attach backend dispatch meta from op context"
                   << ", op=" << context.op->primitive()->name() << ", inputs=" << context.input_values.size()
                   << ", outputs=" << context.op->outputs().size()
                   << ", backend_replay_supported=" << attached_meta.backend_replay_supported
                   << ", has_side_effect=" << attached_meta.has_side_effect
                   << ", has_inplace_or_view=" << attached_meta.has_inplace_or_view
                   << ", read_resources=" << attached_meta.read_resources.size()
                   << ", write_resources=" << attached_meta.write_resources.size();
    }
    return;
  }
  if (context.set_stream_id_func == nullptr) {
    if (LazySchedulerReplayVerboseEnabled()) {
      MS_LOG(INFO) << "[LazySchedulerReplay] skip backend dispatch meta attach: missing set_stream_id_func";
    }
    return;
  }
  dispatch_meta = BuildDispatchMeta(context.primitive, context.input_values, context.outputs, context.device_context,
                                    context.default_stream_id, context.set_stream_id_func);
  MaybeAttachCompactViewReplayTask(task, context, dispatch_meta);
  task->set_dispatch_meta(std::move(dispatch_meta));
  if (LazySchedulerReplayVerboseEnabled()) {
    const auto &attached_meta = task->dispatch_meta();
    MS_LOG(INFO) << "[LazySchedulerReplay] attach backend dispatch meta from primitive context"
                 << ", op=" << (context.primitive == nullptr ? std::string("null") : context.primitive->name())
                 << ", inputs=" << context.input_values.size() << ", outputs=" << context.outputs.size()
                 << ", backend_replay_supported=" << attached_meta.backend_replay_supported
                 << ", has_side_effect=" << attached_meta.has_side_effect
                 << ", has_inplace_or_view=" << attached_meta.has_inplace_or_view
                 << ", read_resources=" << attached_meta.read_resources.size()
                 << ", write_resources=" << attached_meta.write_resources.size();
  }
}
#endif

void PyBoostUtils::GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                                   const abstract::AbstractBasePtr &input_abs, size_t index,
                                   std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                                   std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                                   const TensorPtr &tensor) {
  MS_EXCEPTION_IF_NULL(tensor);
  MS_EXCEPTION_IF_NULL(kernel_tensor_list);
  MS_EXCEPTION_IF_NULL(kernel_tensor_ptr_list);

  auto device_address = tensor->device_address();
  MS_EXCEPTION_IF_NULL(device_address);
  auto tmp_abs = input_abs;
  if (input_abs == nullptr) {
    tmp_abs = tensor->ToAbstract()->Broaden();
  }
  auto shape = tmp_abs->GetShape();
  auto type = tmp_abs->GetType();
  auto value = tmp_abs->GetValue();
  auto kernel_tensor = std::make_shared<KernelTensor>(shape, type, value);
  kernel_tensor->set_device_address(device_address);
  kernel_tensor->SetShapeVector(tensor->shape());
  kernel_tensor->set_format(tensor->format());
  kernel_tensor->set_dtype_id(tensor->data_type());
  MS_LOG(DEBUG) << "Create input " << tmp_abs->ToString() << " device address for " << index
                << "th input, Shape: " << shape->ToString() << ", Type: " << type->ToString()
                << ", Value: " << (value ? value->ToString() : "nullptr") << " device address:" << device_address.get()
                << ", kernel tensor: " << kernel_tensor->ToString();
  (void)kernel_tensor_ptr_list->emplace_back(kernel_tensor);
  (void)kernel_tensor_list->emplace_back(kernel_tensor.get());
}

std::vector<kernel::KernelTensor *> PyBoostUtils::GetRawKernelTensor(
  const std::vector<kernel::KernelTensorPtr> &input_kernel_tensor) {
  std::vector<kernel::KernelTensor *> input_kernel_tensors;
  std::transform(input_kernel_tensor.begin(), input_kernel_tensor.end(), std::back_inserter(input_kernel_tensors),
                 [](const auto &item) { return item.get(); });
  return input_kernel_tensors;
}

void PyBoostUtils::GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                                   const abstract::AbstractBasePtr &input_abs, size_t index,
                                   std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                                   std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                                   const std::vector<tensor::TensorPtr> &tensors) {
  for (const auto &tensor : tensors) {
    // input_abs is not used in GetKernelTensor when value is TensorPtr.
    GetKernelTensor(device_context, stream_id, nullptr, index, kernel_tensor_list, kernel_tensor_ptr_list, tensor);
  }
}

void PyBoostUtils::GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                                   const abstract::AbstractBasePtr &input_abs, size_t index,
                                   std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                                   std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                                   const ValueTuplePtr &value_tuple) {
  MS_EXCEPTION_IF_NULL(value_tuple);
  const auto values = value_tuple->value();
  const auto tensor_num = static_cast<size_t>(std::count_if(values.cbegin(), values.cend(), [](const ValuePtr &value) {
    return value != nullptr && value->isa<tensor::Tensor>();
  }));
  if (tensor_num == values.size() && tensor_num != 0) {
    for (const auto &value : values) {
      const auto &tensor = value->cast<tensor::TensorPtr>();
      GetKernelTensor(device_context, stream_id, nullptr, index, kernel_tensor_list, kernel_tensor_ptr_list, tensor);
    }
  } else {
    auto kernel_tensor =
      runtime::DeviceAddressUtils::CreateInputKernelTensor(device_context, stream_id, input_abs, index, value_tuple);
    MS_EXCEPTION_IF_NULL(kernel_tensor);
    MS_EXCEPTION_IF_NULL(kernel_tensor_ptr_list);
    MS_EXCEPTION_IF_NULL(kernel_tensor_list);
    (void)kernel_tensor_ptr_list->emplace_back(kernel_tensor);
    (void)kernel_tensor_list->emplace_back(kernel_tensor.get());
  }
}

std::vector<kernel::KernelTensorPtr> PyBoostUtils::CreateWorkSpaceKernelTensors(
  const KernelModPtr &kernel_mod, const device::DeviceContext *device_context, const std::string &op_name) {
  MS_EXCEPTION_IF_NULL(device_context);
  MS_EXCEPTION_IF_NULL(device_context->device_res_manager_);
  MS_EXCEPTION_IF_NULL(kernel_mod);

  const auto &workspace_sizes = kernel_mod->GetWorkspaceSizeList();
  std::vector<kernel::KernelTensorPtr> workspaces_kernel_tensors;
  for (const auto workspace_size : workspace_sizes) {
    auto kernel_tensor =
      AnfAlgo::CreateKernelTensor(nullptr, workspace_size, Format::DEFAULT_FORMAT, kTypeUnknown, ShapeVector(),
                                  device::GetDeviceNameByType(device_context->device_context_key().device_type_),
                                  device_context->device_context_key().device_id_);
    (void)workspaces_kernel_tensors.emplace_back(kernel_tensor);
  }

  for (size_t i = 0; i < workspace_sizes.size(); ++i) {
    auto kernel_tensor = workspaces_kernel_tensors[i];
    MS_EXCEPTION_IF_NULL(kernel_tensor);
    auto device_address = kernel_tensor->device_address();
    MS_EXCEPTION_IF_NULL(device_address);
    device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddMemInfo, "PyNative", memory::mem_pool::MemType::kWorkSpace,
                                                   device_address->GetSize(), device_address.get());
    if (device_address->GetPtr() == nullptr &&
        !device_context->device_res_manager_->AllocateMemory(device_address.get(), CurrentStream::id())) {
      MS_LOG(EXCEPTION) << "Allocate workspace memory failed";
    }
    MS_LOG(DEBUG) << "workspace[" << i << "]:" << device_address->GetPtr() << " size:" << device_address->GetSize();
  }
  return workspaces_kernel_tensors;
}

PyboostKernelExtraFuncFactory &PyboostKernelExtraFuncFactory::GetInstance() {
  static PyboostKernelExtraFuncFactory instance;
  return instance;
}

void PyBoostUtils::LaunchKernel(const PrimitivePtr &primitive, const DeviceContext *device_context,
                                const AddressInfoPair &input_address_info, const AddressInfoPair &output_address_info,
                                size_t stream_id, bool with_prim_attr) {
  const auto &real_name = primitive->name();
  // KernelMod init
  auto kernel_mod = PyBoostUtils::CreateKernelMod(primitive, device_context, input_address_info.first,
                                                  output_address_info.first, with_prim_attr);
  MS_EXCEPTION_IF_NULL(kernel_mod);
  // KernelMod resize
  if (kernel_mod->Resize(input_address_info.first, output_address_info.first) == kernel::KRET_RESIZE_FAILED) {
    MS_LOG(INTERNAL_EXCEPTION) << "#dmsg#Kernel build failed:#dmsg#CPU kernel op [" << real_name << "] resize failed.";
  }
  // Get workspace kernel tensors
  const auto &workspace_kernel_tensors =
    PyBoostUtils::CreateWorkSpaceKernelTensors(kernel_mod, device_context, primitive->name());

  auto workspaces = PyBoostUtils::GetRawKernelTensor(workspace_kernel_tensors);

  auto launch_kernel_func = [&]() {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeLaunchTask,
                                       real_name, false);
    void *stream_ptr = device_context->device_res_manager_->GetStream(stream_id);
    if (!kernel_mod->Launch(input_address_info.first, workspaces, output_address_info.first, stream_ptr)) {
      MS_LOG(EXCEPTION) << "Launch kernel failed, name: " << real_name;
    }
    static bool sync_stream = runtime::RuntimeConf::GetInstance()->launch_blocking();
    if (sync_stream) {
      if (!device_context->device_res_manager_->SyncStream(stream_id)) {
        MS_LOG(EXCEPTION) << "SyncStream failed, op name " << real_name;
      }
    }
  };

  const auto &device_name = device_context->GetDeviceType();
  if (!PyboostKernelExtraFuncFactory::GetInstance().IsEnableProfiler(device_name)) {
    launch_kernel_func();
  } else {
    PyboostKernelExtraFuncFactory::GetInstance().LaunchKernelWithProfiler(device_name, device_context, real_name, {},
                                                                          [&]() { launch_kernel_func(); });
  }
  if (kernel_mod->IsNeedUpdateOutputShapeAndSize()) {
    kernel_mod->UpdateOutputShapeAndSize(input_address_info.first, output_address_info.first);
  }
  runtime::DeviceAddressUtils::ProcessCrossStreamAddress(real_name, device_context, stream_id, input_address_info.first,
                                                         output_address_info.first);
  MS_LOG(DEBUG) << real_name << " Launch end";
}

void PyBoostUtils::GetConstInputToAttr(const PrimitivePtr &op_prim, const std::string &op_name,
                                       device::DeviceType device_type, bool is_dynamic_shape,
                                       mindspore::HashSet<size_t> *input_to_attr_index) {
  if (op_name == prim::kPrimCustom->name()) {
    // Custom op needs to set reg dynamically
    mindspore::HashSet<size_t> attr_indexes;
    PrimitiveReadLock read_lock(op_prim->shared_mutex());
    opt::GetCustomOpAttrIndex(op_prim, input_to_attr_index);
    return;
  }

  // Ascend const input to attr move to AscendVmOpAdapter
  if (device_type == device::DeviceType::kAscend) {
    return;
  }

  auto reg_info =
    opt::OpAdaptationInfoRegister::GetInstance().GetOpAdaptationInfo(op_name, device_type, is_dynamic_shape);
  if (reg_info == nullptr) {
    return;
  }
  MS_EXCEPTION_IF_NULL(input_to_attr_index);
  for (auto &iter : reg_info->input_attr_map()) {
    (void)input_to_attr_index->insert(iter.first);
  }
}

namespace {
TypeId GetTypeIdFromAbstractTensor(const AbstractBasePtr &abs_base) {
  if (abs_base->isa<abstract::AbstractTensor>()) {
    auto abs_tensor = std::dynamic_pointer_cast<abstract::AbstractTensor>(abs_base);
    return abs_tensor->element()->BuildType()->type_id();
  }
  return abs_base->BuildType()->type_id();
}

std::pair<std::vector<TypeId>, std::vector<TypeId>> GetOutputTypeFromAbstractBase(const AbstractBasePtr &abs_base) {
  std::vector<TypeId> output_dtype;
  std::vector<TypeId> output_type;
  if (abs_base->isa<abstract::AbstractTuple>()) {
    auto abs_tuple = std::dynamic_pointer_cast<abstract::AbstractTuple>(abs_base);
    for (auto &abs : abs_tuple->elements()) {
      (void)output_dtype.emplace_back(GetTypeIdFromAbstractTensor(abs));
      (void)output_type.emplace_back(session::AnfRuntimeAlgorithm::GetAbstractObjectType(abs));
    }
  } else {
    (void)output_type.emplace_back(session::AnfRuntimeAlgorithm::GetAbstractObjectType(abs_base));
    (void)output_dtype.emplace_back(GetTypeIdFromAbstractTensor(abs_base));
  }
  return std::make_pair(output_type, output_dtype);
}

std::pair<std::vector<TypeId>, std::vector<TypeId>> GetInputTypeFromAbstractBase(
  const std::vector<AbstractBasePtr> &abs_vec) {
  std::vector<TypeId> input_dtype;
  std::vector<TypeId> input_type;
  for (auto &abs : abs_vec) {
    if (abs->isa<abstract::AbstractTuple>()) {
      // a tuple tensors have same type
      auto abs_tuple = std::dynamic_pointer_cast<abstract::AbstractTuple>(abs);
      if (abs_tuple->elements().empty()) {
        input_dtype.emplace_back(kTypeUnknown);
        continue;
      }
      input_dtype.emplace_back(abs_tuple->elements()[0]->BuildType()->type_id());
    } else {
      input_dtype.emplace_back(GetTypeIdFromAbstractTensor(abs));
    }
    input_type.emplace_back(session::AnfRuntimeAlgorithm::GetAbstractObjectType(abs));
  }
  return std::make_pair(input_type, input_dtype);
}

bool InputDtypeMatch(TypeId input_attr, TypeId input_type) {
  if (input_attr == input_type || kTypeUnknown == input_type) {
    return true;
  }
  if (input_attr == kNumberTypeInt32 && (input_type == kNumberTypeInt16 || input_type == kNumberTypeInt64)) {
    return true;
  }
  if (input_attr == kNumberTypeFloat32 && (input_type == kNumberTypeFloat16 || input_type == kNumberTypeFloat64)) {
    return true;
  }
  return false;
}

bool IsObjectDtypeWeaklyMatched(const std::vector<TypeId> &object_dtypes,
                                const std::vector<DataType> &kernel_data_types) {
  // only support CPU
  for (size_t i = 0; i < object_dtypes.size(); i++) {
    // For optional input, the real input object type can be a None.
    if (!InputDtypeMatch(kernel_data_types[i].dtype, object_dtypes[i])) {
      return false;
    }
  }
  return true;
}

bool IsObjectStrictlyMatched(const std::vector<TypeId> &object_types, const std::vector<TypeId> &object_dtypes,
                             const std::vector<DataType> &kernel_data_types) {
  if (object_dtypes.size() != kernel_data_types.size()) {
    return false;
  }

  for (size_t i = 0; i < object_dtypes.size(); i++) {
    auto is_tuple = (kernel_data_types[i].object_type == kObjectTypeTuple);
    // For optional input, the real input object type can be a None.Tuple data-type unknown means empty tuple.
    if (object_dtypes[i] != kernel_data_types[i].dtype) {
      if ((!is_tuple || object_dtypes[i] != kTypeUnknown) &&
          !(object_types[i] == kMetaTypeNone && kernel_data_types[i].is_optional)) {
        return false;
      }
    }
  }

  return true;
}

std::pair<bool, KernelAttr> GetKernelAttr(
  const std::string &op_name, const kernel::KernelModPtr &kernel_mod,
  const std::pair<std::vector<TypeId>, std::vector<TypeId>> &inputs_types_dtypes,
  const std::pair<std::vector<TypeId>, std::vector<TypeId>> &outputs_types_dtypes) {
  const auto &support_list = kernel_mod->GetOpSupport();
  for (auto &cur_kernel_attr : support_list) {
    if (cur_kernel_attr.GetSkipCheck()) {
      return {true, cur_kernel_attr};
    }
    auto data_pair = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    const auto &[input_data_types, output_data_types] = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    if (IsObjectStrictlyMatched(inputs_types_dtypes.first, inputs_types_dtypes.second, input_data_types) &&
        IsObjectStrictlyMatched(outputs_types_dtypes.first, outputs_types_dtypes.second, output_data_types)) {
      return std::make_pair(true, cur_kernel_attr);
    }
  }

  for (auto &cur_kernel_attr : support_list) {
    auto data_pair = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    const auto &[input_data_types, output_data_types] = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    if (IsObjectDtypeWeaklyMatched(inputs_types_dtypes.second, input_data_types) &&
        IsObjectDtypeWeaklyMatched(outputs_types_dtypes.second, output_data_types)) {
      return std::make_pair(false, cur_kernel_attr);
    }
  }
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  for (auto &input_type : inputs_types_dtypes.second) {
    (void)inputs.emplace_back(TypeIdToString(input_type));
  }
  for (auto &output_type : outputs_types_dtypes.second) {
    (void)outputs.emplace_back(TypeIdToString(output_type));
  }
  std::string support_types;
  for (auto &cur_kernel_attr : support_list) {
    auto data_pair = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    const auto &[input_data_types, output_data_types] = kernel::GetInOutDataTypesFromKernelAttr(cur_kernel_attr);
    std::string input_types_str = TypeIdToString(input_data_types[0].dtype);
    for (size_t i = 1; i < input_data_types.size(); ++i) {
      input_types_str += " " + TypeIdToString(input_data_types[i].dtype);
    }
    std::string input_str = "input[" + input_types_str + "]";

    std::string output_types_str = TypeIdToString(output_data_types[0].dtype);
    for (size_t i = 1; i < output_data_types.size(); ++i) {
      output_types_str += " " + TypeIdToString(output_data_types[i].dtype);
    }
    std::string output_str = "output[" + output_types_str + "]";
    support_types += input_str + ", " + output_str + ";";
  }

  MS_EXCEPTION(TypeError) << "Select CPU operator[" << op_name
                          << "] fail! Unsupported data type!\nThe supported data types are " << support_types
                          << ",\n but get input[" << inputs << "], output[" << outputs << "].";
}
}  // namespace

std::pair<bool, KernelAttr> PyBoostUtils::SelectKernel(const std::vector<AbstractBasePtr> &inputs_abs,
                                                       const AbstractBasePtr &outputs_abs,
                                                       const DeviceContext *device_context,
                                                       const std::string &op_name) {
  // only support CPU
  const auto &kernel_mod = device_context->GetKernelExecutor()->CreateKernelMod(op_name);
  if (kernel_mod == nullptr) {
    if (common::EnvHelper::GetInstance()->GetEnv("MS_OP_PLUGIN_PATH") != nullptr) {
      // if env var MS_OP_PLUGIN_PATH is set, then use custom op plugin to load op
      MS_LOG(INFO) << "The kernel " << op_name << " unregistered, use custom op plugin";
      return {true, KernelAttr()};
    }
    MS_LOG(EXCEPTION) << "The kernel " << op_name << " unregistered.";
  }
  return GetKernelAttr(op_name, kernel_mod, GetInputTypeFromAbstractBase(inputs_abs),
                       GetOutputTypeFromAbstractBase(outputs_abs));
}

std::optional<tensor::TensorPtr> PyBoostUtils::CastTensor(const std::optional<tensor::TensorPtr> &tensor,
                                                          const TypeId &type_id, device::DeviceType device_type) {
  if (!tensor.has_value()) {
    return tensor;
  }
  if (tensor.value()->Dtype()->type_id() == type_id) {
    return tensor;
  }
  auto type_id64 = std::make_shared<Int64Imm>(static_cast<int64_t>(type_id));
  const auto &cast_op = CREATE_PYBOOST_OP(Cast, device_type);
  cast_op->set_primitive(prim::kPrimCast);
  return cast_op->Call(tensor.value(), type_id64);
}

tensor::TensorPtr PyBoostUtils::CastTensor(const tensor::TensorPtr &tensor, const TypeId &type_id,
                                           device::DeviceType device_type) {
  if (tensor->Dtype()->type_id() == type_id) {
    return tensor;
  }
  auto type_id64 = std::make_shared<Int64Imm>(static_cast<int64_t>(type_id));
  const auto &cast_op = CREATE_PYBOOST_OP(Cast, device_type);
  return cast_op->Call(tensor, type_id64);
}

std::vector<tensor::TensorPtr> PyBoostUtils::CastTensor(const std::vector<tensor::TensorPtr> &tensors,
                                                        const std::vector<TypeId> &type_id_list,
                                                        device::DeviceType device_type) {
  if (tensors.size() != type_id_list.size()) {
    MS_LOG(EXCEPTION) << "before cast tensor output size is not equal after cast";
  }
  std::vector<tensor::TensorPtr> output_tensors;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &output = CastTensor(tensors[i], type_id_list[i], device_type);
    (void)output_tensors.emplace_back(output);
  }
  return output_tensors;
}

std::vector<tensor::TensorPtr> PyBoostUtils::CastTensor(const std::vector<tensor::TensorPtr> &tensors, TypeId type_id,
                                                        device::DeviceType device_type) {
  // tuple input
  std::vector<tensor::TensorPtr> output_tensors;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto &output = CastTensor(tensors[i], type_id, device_type);
    (void)output_tensors.emplace_back(output);
  }
  return output_tensors;
}

bool ProfileTracker::ProfileTrackerTask(const PrimitivePtr &primitive) {
  static bool enable_trace_mem = device::tracker::MemTrackerManager::GetInstance().IsEnabled();
  if (MS_UNLIKELY(enable_trace_mem || device::tracker::MemTrackerManager::GetInstance().enable_memory_debug_info())) {
    PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([primitive]() {
      // wait for event
      runtime::Pipeline::Get().launch_stage()->Wait();
      device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(AddNestedTask, "PyNative", primitive->name(), "");
    }));
  }
  bool skip_tracker = !enable_trace_mem;
  return skip_tracker;
}

void ProfileTracker::TrackerInputTensors(const PrimitivePtr &primitive, const std::vector<tensor::TensorPtr> &tensors) {
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([primitive, tensors]() {
    for (const auto &tensor : tensors) {
      MS_EXCEPTION_IF_NULL(tensor);
      const auto &device_sync = tensor->device_address();
      auto device_address = std::static_pointer_cast<device::DeviceAddress>(device_sync);
      if (device_address == nullptr) {
        MS_LOG(WARNING) << "Tracker: input tensor device address is nullptr, primitive: " << primitive->name();
        continue;
      }
      MS_EXCEPTION_IF_NULL(device_address);
      if (device_address->GetPtr() == nullptr) {
        MS_LOG(WARNING) << "Tracker: input tensor device ptr is nullptr, primitive: " << primitive->name();
        continue;
      }
      device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(
        MarkTensorAsInput, "PyNative", device::GetDeviceNameByType(device_address->GetDeviceType()),
        device_address->GetPtr(), tensor->data_type(), tensor->shape(), device_address->GetTensorStorageInfo());
    }
  }));
}

void ProfileTracker::TrackerOutputTensors(const PrimitivePtr &primitive,
                                          const std::vector<tensor::TensorPtr> &tensors) {
  PyBoostUtils::DispatchRun(std::make_shared<runtime::PyBoostDeviceTask>([primitive, tensors]() {
    for (const auto &tensor : tensors) {
      MS_EXCEPTION_IF_NULL(tensor);
      const auto &device_sync = tensor->device_address();
      auto device_address = std::static_pointer_cast<device::DeviceAddress>(device_sync);
      if (device_address == nullptr) {
        MS_LOG(WARNING) << "Tracker: input tensor device address is nullptr, primitive: " << primitive->name();
        continue;
      }
      MS_EXCEPTION_IF_NULL(device_address);
      if (device_address->GetPtr() == nullptr) {
        MS_LOG(WARNING) << "Tracker: input tensor device ptr is nullptr, primitive: " << primitive->name();
        continue;
      }
      device::tracker::CALL_MEMORY_TRACKER_WITH_FILE(
        MarkTensorAsOutput, "PyNative", device::GetDeviceNameByType(device_address->GetDeviceType()),
        device_address->GetPtr(), tensor->data_type(), tensor->shape(), device_address->GetTensorStorageInfo());
    }
    device::tracker::CALL_MEMORY_TRACKER(DelNestedTask);
  }));
}
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
