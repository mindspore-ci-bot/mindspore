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

#ifndef MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_PYBOOST_UTILS_H_
#define MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_PYBOOST_UTILS_H_

#include <memory>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <set>
#include <tuple>
#include <type_traits>
#include "utils/convert_utils.h"
#include "include/utils/tensor_future.h"
#include "include/pynative/utils/runtime/op_executor.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "view/view_strides_calculator.h"
#include "include/backend/common/device_address_utils.h"
#include "include/utils/operator/primitive_utils.h"
#include "include/pynative/utils/pyboost/pyboost_kernel_extra_func.h"
#include "utils/simple_info.h"
#include "include/runtime/hardware_abstract/kernel_base/common_utils.h"
#include "include/utils/pynative/abstract_converter.h"
#include "ops/ops_func_impl/simple_infer.h"
#include "tools/profiler/profiler.h"

namespace mindspore {
namespace kernel {
namespace pyboost {
using AbstractConverter = pynative::AbstractConverter;
using AddressInfoPair = std::pair<std::vector<kernel::KernelTensor *>, std::vector<kernel::KernelTensorPtr>>;
using Tensor = tensor::Tensor;
class OpRunner;

class PYBOOST_API PyBoostUtils {
 public:
#ifdef ENABLE_DYGE
  struct CompactReplayTaskFactoryState {
    std::function<void()> factory{nullptr};
    std::vector<std::shared_ptr<runtime::PyBoostDeviceTask>> recorded_tasks{};
    size_t next_task_index{0};
    bool initialized{false};
    bool failed{false};
  };

  struct ReplayDispatchContext {
    std::shared_ptr<OpRunner> op{nullptr};
    PrimitivePtr primitive{nullptr};
    std::vector<tensor::TensorPtr> outputs{};
    const device::DeviceContext *device_context{nullptr};
    size_t default_stream_id{kDefaultStreamIndex};
    std::function<void(size_t)> set_stream_id_func{nullptr};
    std::vector<ValuePtr> input_values{};
    std::shared_ptr<CompactReplayTaskFactoryState> compact_replay_factory_state{nullptr};
    bool side_effect_free_branch{false};
  };

  class ReplayDispatchContextGuard {
   public:
    ReplayDispatchContextGuard(const ReplayDispatchContextGuard &) = delete;
    ReplayDispatchContextGuard &operator=(const ReplayDispatchContextGuard &) = delete;

    template <typename... Args>
    explicit ReplayDispatchContextGuard(const std::shared_ptr<OpRunner> &op, const Args &...args) {
      if (op == nullptr || !NeedBuildDispatchMeta()) {
        return;
      }
      ReplayDispatchContext context;
      context.op = op;
      (CollectDispatchInputValues(&context.input_values, args), ...);
      PushReplayDispatchContext(std::move(context));
      active_ = true;
    }

    template <typename... Args>
    ReplayDispatchContextGuard(const PrimitivePtr &prim, const std::vector<tensor::TensorPtr> &outputs,
                               const device::DeviceContext *device_context, size_t default_stream_id,
                               const std::function<void(size_t)> &set_stream_id_func, const Args &...args) {
      if (!NeedBuildDispatchMeta()) {
        return;
      }
      ReplayDispatchContext context;
      context.primitive = prim;
      context.outputs = outputs;
      context.device_context = device_context;
      context.default_stream_id = default_stream_id;
      context.set_stream_id_func = set_stream_id_func;
      (CollectDispatchInputValues(&context.input_values, args), ...);
      PushReplayDispatchContext(std::move(context));
      active_ = true;
    }

    ~ReplayDispatchContextGuard() {
      if (!active_) {
        return;
      }
      PopReplayDispatchContext();
    }

    void SetCompactReplayTaskFactory(std::function<void()> factory) {
      if (active_ && factory != nullptr) {
        SetCurrentCompactReplayTaskFactory(std::move(factory));
      }
    }

   private:
    bool active_{false};
  };

#endif
  static AbstractBasePtr InferByOpDef(const PrimitivePtr &prim, const std::vector<AbstractBasePtr> &input_abs);
  static void DispatchRun(const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
#ifdef ENABLE_DYGE
  // An explicit, thread-local construction scope reuses the existing compact
  // recorder. DispatchRun itself and the ordinary inference path are unchanged.
  static void ConstructReplayTasks(const std::function<void()> &construct,
                                   std::vector<std::shared_ptr<runtime::PyBoostDeviceTask>> *tasks);
  static bool NeedBuildDispatchMeta();
  static bool IsReplayCaptureActive();
  // A kernel implementation may refine its own conditional effect only
  // after selecting a branch proven not to mutate observable state.
  static void MarkCurrentReplayScopeReadOnly(const PrimitivePtr &prim);
  // Record only a selected identity branch that is independent of input shape.
  static void MarkCurrentReplayScopeIdentity(const PrimitivePtr &prim, const tensor::TensorPtr &input);
  static bool NeedCompactReplayTask(const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta);
  static std::shared_ptr<OpRunner> CloneReplayOp(const std::shared_ptr<OpRunner> &op);
  static std::shared_ptr<OpRunner> CloneCustomReplayOp(const std::shared_ptr<OpRunner> &op);
  static tensor::TensorPtr CloneReplayValue(const tensor::TensorPtr &value);
  static ValuePtr CloneReplayValue(const ValuePtr &value);
  static ValueTuplePtr CloneReplayValue(const ValueTuplePtr &value);

  template <typename T>
  static std::optional<T> CloneReplayValue(const std::optional<T> &value) {
    if (!value.has_value()) {
      return std::nullopt;
    }
    return CloneReplayValue(value.value());
  }

  template <typename T>
  static std::vector<T> CloneReplayValue(const std::vector<T> &values) {
    std::vector<T> result;
    result.reserve(values.size());
    for (const auto &value : values) {
      result.emplace_back(CloneReplayValue(value));
    }
    return result;
  }

  template <typename... T>
  static std::tuple<T...> CloneReplayValue(const std::tuple<T...> &values) {
    return std::apply([](const auto &...value) { return std::make_tuple(CloneReplayValue(value)...); }, values);
  }

  template <typename T>
  static T CloneReplayValue(const T &value) {
    return value;
  }

  template <typename... Args>
  static auto CloneReplayArguments(const Args &...args) {
    return std::make_tuple(CloneReplayValue(args)...);
  }

  template <typename... Args>
  static auto CloneCustomReplayArguments(const device::DeviceContext *device_context, size_t stream_id,
                                         const Args &...args) {
    auto replay_args = CloneReplayArguments(args...);
    if (device_context == nullptr) {
      return replay_args;
    }
    std::vector<ValuePtr> input_values;
    std::apply([&input_values](const auto &...value) { (CollectDispatchInputValues(&input_values, value), ...); },
               replay_args);
    PrepareCustomReplayInputDescriptors(device_context, stream_id, input_values);
    return replay_args;
  }

  template <typename... Args>
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta BuildReplayDispatchMeta(
    const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta, const std::shared_ptr<OpRunner> &replay_op,
    const Args &...args) {
    std::vector<ValuePtr> input_values;
    (CollectDispatchInputValues(&input_values, args), ...);
    return RebindReplayDispatchMeta(dispatch_meta, input_values, replay_op);
  }

  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta BuildDispatchMeta(
    const PrimitivePtr &prim, const std::vector<ValuePtr> &input_values, const std::vector<tensor::TensorPtr> &outputs,
    const device::DeviceContext *device_context, size_t default_stream_id,
    const std::function<void(size_t)> &set_stream_id_func);
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta BuildDispatchMeta(
    const PrimitivePtr &prim, const std::vector<ValuePtr> &input_values, const std::vector<tensor::TensorPtr> &outputs,
    const device::DeviceContext *device_context, const std::function<void(size_t)> &set_stream_id_func);
  template <typename... Args>
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta BuildDispatchMeta(
    const PrimitivePtr &prim, const std::vector<tensor::TensorPtr> &outputs,
    const device::DeviceContext *device_context, size_t default_stream_id,
    const std::function<void(size_t)> &set_stream_id_func, const Args &...args) {
    if (!NeedBuildDispatchMeta()) {
      return {};
    }
    std::vector<ValuePtr> input_values;
    (CollectDispatchInputValues(&input_values, args), ...);
    return BuildDispatchMeta(prim, input_values, outputs, device_context, default_stream_id, set_stream_id_func);
  }
  template <typename... Args>
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta BuildDispatchMeta(
    const PrimitivePtr &prim, const std::vector<tensor::TensorPtr> &outputs,
    const device::DeviceContext *device_context, const std::function<void(size_t)> &set_stream_id_func,
    const Args &...args) {
    if (!NeedBuildDispatchMeta()) {
      return {};
    }
    std::vector<ValuePtr> input_values;
    (CollectDispatchInputValues(&input_values, args), ...);
    return BuildDispatchMeta(prim, input_values, outputs, device_context, set_stream_id_func);
  }

#endif
  static DeviceAddressPtr MakeContiguousDeviceAddress(const tensor::TensorPtr &input_tensor);

  // Create kernel tensors
  static std::vector<kernel::KernelTensorPtr> CreateWorkSpaceKernelTensors(const KernelModPtr &kernel_mod,
                                                                           const device::DeviceContext *device_context,
                                                                           const std::string &op_name);

 private:
#ifdef ENABLE_DYGE
  static void PrepareCustomReplayInputDescriptors(const device::DeviceContext *device_context, size_t stream_id,
                                                  const std::vector<ValuePtr> &input_values);
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta RebindReplayDispatchMeta(
    const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
    const std::vector<ValuePtr> &replay_input_values, const std::shared_ptr<OpRunner> &replay_op);
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta RebindReplayDispatchMeta(
    const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
    const std::vector<ValuePtr> &replay_input_values, const std::vector<tensor::TensorPtr> &replay_outputs,
    const std::function<void(size_t)> &set_stream_id_func);
  static runtime::PyBoostDeviceTask::PyBoostDispatchMeta RebindReplayDispatchMeta(
    const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta,
    const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &compact_dispatch_meta);
  static void MaybeAttachCompactViewReplayTask(const std::shared_ptr<runtime::PyBoostDeviceTask> &task,
                                               const ReplayDispatchContext &context,
                                               const runtime::PyBoostDeviceTask::PyBoostDispatchMeta &dispatch_meta);
  static void MaybeAttachCompactCustomReplayTask(const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
#endif
  // Create view output tensor
  static tensor::TensorPtr CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                              const TensorStorageInfoPtr &storage_info, const TypeId output_type);

 public:
  // Create view output tensors
  static void CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                 const TensorStorageInfoPtr &storage_info, std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                 const TensorStorageInfoPtrList &storage_info_list,
                                 std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                 const std::pair<TensorStorageInfoPtr, TypeId> &view_info,
                                 std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                 const std::pair<std::vector<TensorStorageInfoPtr>, TypeId> &view_info,
                                 std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const DeviceContext *device_context, const tensor::TensorPtr &input,
                                 const std::pair<std::vector<TensorStorageInfoPtr>, std::vector<TypeId>> &view_info,
                                 std::vector<tensor::TensorPtr> *outputs);

  // Create output tensors
  static void CreateOutputTensor(const AbstractBasePtr &abstract, std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const ValueSimpleInfoPtr &output_value_simple_info,
                                 std::vector<tensor::TensorPtr> *outputs);
  static void CreateOutputTensor(const TypeId &type_id, const ShapeVector &shape_vector,
                                 std::vector<tensor::TensorPtr> *outputs);

  // Create input device address without kernel tensor
  template <typename... Args>
  static void PrepareOpInputs(const DeviceContext *device_context, size_t stream_id, const Args &...args) {
    size_t index = 0;
    auto add_index = [&index]() { return index++; };
    (runtime::DeviceAddressUtils::CreateInputTensorAddress(device_context, stream_id, add_index(), args), ...);
  }

  template <typename... T>
  static void MallocOpInputs(const DeviceContext *device_context, const T &...args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocInput,
                                       runtime::ProfilerRecorder::kNoName, false);
    (PyBoostUtils::MallocForInput(device_context, args, false), ...);
  }

  template <typename... T>
  static void MallocOpInputsWithStream(const DeviceContext *device_context, size_t stream_id, const T &...args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocInput,
                                       runtime::ProfilerRecorder::kNoName, false);
    (PyBoostUtils::MallocForInput(device_context, stream_id, args, false), ...);
  }

  static void MallocInternalOpInputs(const DeviceContext *device_context,
                                     const std::vector<tensor::TensorPtr> &tensors) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocInput,
                                       runtime::ProfilerRecorder::kNoName, false);
    for (const auto &tensor : tensors) {
      if (tensor != nullptr) {
        PyBoostUtils::MallocForInput(device_context, tensor, false);
      }
    }
  }

  template <typename... T>
  static void MallocOpInputsForView(const DeviceContext *device_context, const T &...args) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocInput,
                                       runtime::ProfilerRecorder::kNoName, false);
    (PyBoostUtils::MallocForInput(device_context, args, true), ...);
  }

  template <typename... T, std::size_t... Index>
  static void GetAddressInfoHelper(const DeviceContext *device_context, size_t stream_id,
                                   const std::vector<AbstractBasePtr> &input_abs,
                                   std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                                   std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                                   std::index_sequence<Index...>, const T &...args) {
    (GetKernelTensor(device_context, stream_id, input_abs[Index], Index, kernel_tensor_list, kernel_tensor_ptr_list,
                     args),
     ...);
  }

  template <typename... T>
  static AddressInfoPair GetAddressInfo(const DeviceContext *device_context, size_t stream_id,
                                        const std::vector<AbstractBasePtr> &input_abs, const T &...args) {
    std::vector<kernel::KernelTensor *> kernel_tensor_list;
    // Kernel tensor is a raw ppointer, kernel tensor ptr need to be returned.
    std::vector<kernel::KernelTensorPtr> kernel_tensor_ptr_list;
    if (input_abs.empty()) {
      std::vector<AbstractBasePtr> tmp_abs(sizeof...(args), nullptr);
      GetAddressInfoHelper(device_context, stream_id, tmp_abs, &kernel_tensor_list, &kernel_tensor_ptr_list,
                           std::make_index_sequence<sizeof...(T)>(), args...);
    } else {
      GetAddressInfoHelper(device_context, stream_id, input_abs, &kernel_tensor_list, &kernel_tensor_ptr_list,
                           std::make_index_sequence<sizeof...(T)>(), args...);
    }
    return std::make_pair(kernel_tensor_list, kernel_tensor_ptr_list);
  }

  static void MallocForInput(const DeviceContext *device_context, const tensor::TensorPtr &tensor, bool is_view);
  static void MallocForInput(const DeviceContext *device_context, size_t stream_id, const tensor::TensorPtr &tensor,
                             bool is_view);
  static void MallocForInput(const DeviceContext *device_context, const std::optional<tensor::TensorPtr> &val,
                             bool is_view);
  static void MallocForInput(const DeviceContext *device_context, const std::vector<tensor::TensorPtr> &tensors,
                             bool is_view);
  static void MallocForInput(const DeviceContext *device_context, size_t stream_id,
                             const std::vector<tensor::TensorPtr> &tensors, bool is_view);
  static void MallocForInput(const DeviceContext *device_context, const ValueTuplePtr &value_tuple, bool is_view);

  static void LaunchKernel(const PrimitivePtr &primitive, const device::DeviceContext *device_context,
                           const AddressInfoPair &input_address_info, const AddressInfoPair &output_address_info,
                           size_t stream_id = kDefaultStreamIndex, bool with_prim_attr = false);

  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list, const TensorPtr &tensor) {
    GetKernelTensor(device_context, stream_id, nullptr, index, kernel_tensor_list, kernel_tensor_ptr_list, tensor);
  }

  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                              const abstract::AbstractBasePtr &input_abs, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list, const TensorPtr &tensor);

  template <typename T>
  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                              const abstract::AbstractBasePtr &input_abs, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                              const std::optional<T> &val) {
    if (val.has_value()) {
      GetKernelTensor(device_context, stream_id, input_abs, index, kernel_tensor_list, kernel_tensor_ptr_list,
                      val.value());
    } else {
      // Construct none kernel tensor
      MS_EXCEPTION_IF_NULL(kernel_tensor_list);
      MS_EXCEPTION_IF_NULL(kernel_tensor_ptr_list);

      const auto &kernel_tensor =
        AnfAlgo::CreateKernelTensor(std::make_shared<abstract::TensorShape>(ShapeVector()), kTypeNone, kNone, nullptr,
                                    0, kOpFormat_DEFAULT, kTypeNone->type_id(), ShapeVector(),
                                    device::GetDeviceNameByType(device_context->device_context_key().device_type_),
                                    device_context->device_context_key().device_id_);
      kernel_tensor->set_stream_id(stream_id);
      (void)kernel_tensor_list->emplace_back(kernel_tensor.get());
      (void)kernel_tensor_ptr_list->emplace_back(kernel_tensor);
    }
  }

  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                              const abstract::AbstractBasePtr &input_abs, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                              const std::vector<tensor::TensorPtr> &tensors);

  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                              const abstract::AbstractBasePtr &input_abs, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list,
                              const ValueTuplePtr &value_tuple);

  template <typename T>
  static void GetKernelTensor(const DeviceContext *device_context, size_t stream_id,
                              const abstract::AbstractBasePtr &input_abs, size_t index,
                              std::vector<kernel::KernelTensor *> *kernel_tensor_list,
                              std::vector<kernel::KernelTensorPtr> *kernel_tensor_ptr_list, const T &val) {
    // Value ptr alloc device address and malloc mem here
    auto kernel_tensor =
      runtime::DeviceAddressUtils::CreateInputKernelTensor(device_context, stream_id, input_abs, index, val);
    MS_EXCEPTION_IF_NULL(kernel_tensor);
    MS_EXCEPTION_IF_NULL(kernel_tensor_ptr_list);
    MS_EXCEPTION_IF_NULL(kernel_tensor_list);
    (void)kernel_tensor_ptr_list->emplace_back(kernel_tensor);
    (void)kernel_tensor_list->emplace_back(kernel_tensor.get());
  }

  // Create output tensor device address without kernel tensor
  static void PrepareOpOutputs(const DeviceContext *device_context, size_t stream_id,
                               const std::vector<tensor::TensorPtr> &outputs) {
    runtime::DeviceAddressUtils::CreateOutputTensorAddress(device_context, stream_id, outputs);
  }

  // Create output tensor device address without kernel tensor
  static void MallocOpOutputs(const DeviceContext *device_context, const std::vector<tensor::TensorPtr> &outputs) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocOutput,
                                       runtime::ProfilerRecorder::kNoName, false);
    runtime::DeviceAddressUtils::MallocForOutputs(device_context, outputs);
  }

  // Create output tensor device address without kernel tensor
  static void MallocOpOutputsWithStream(const DeviceContext *device_context, size_t stream_id,
                                        const std::vector<tensor::TensorPtr> &outputs) {
    runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyBoostMallocOutput,
                                       runtime::ProfilerRecorder::kNoName, false);
    runtime::DeviceAddressUtils::MallocForOutputs(device_context, stream_id, outputs);
  }

  static std::vector<kernel::KernelTensor *> GetRawKernelTensor(
    const std::vector<kernel::KernelTensorPtr> &input_kernel_tensor);

  // Check kernel mod is reg
  static bool IsKernelModRegistered(device::DeviceType device_name, const std::string &op_name);
  static bool IsPyBoostCustomRegistered(device::DeviceType device_name, const std::string &op_name);

  // Check if enable internal kernel
  static bool IsEnableInternalKernel(const std::string &name) {
    static bool is_set;
    static bool is_enable;
    static std::set<std::string> disable_kernel_list;

    if (is_set) {
      if (!is_enable) {
        return false;
      }
      bool disable_internal_kernel =
        std::find(disable_kernel_list.begin(), disable_kernel_list.end(), name) != disable_kernel_list.end();
      return !disable_internal_kernel;
    }

    auto ms_context = MsContext::GetInstance();
    auto enable_infer_boost = ms_context->IsEnableInferBoost();
    auto enable_internal_kernel = common::GetEnv("MS_ENABLE_INTERNAL_KERNELS");
    is_enable = enable_infer_boost && (enable_internal_kernel != "off");

    std::string env = common::GetEnv("MS_DISABLE_INTERNAL_KERNELS_LIST");
    if (!env.empty()) {
      common::SplitString(env, ',', &disable_kernel_list);
    }
    bool disable_internal_kernel =
      std::find(disable_kernel_list.begin(), disable_kernel_list.end(), name) != disable_kernel_list.end();

    is_set = true;
    return is_enable && !disable_internal_kernel;
  }

  static kernel::KernelModPtr CreateKernelMod(const PrimitivePtr &prim, const DeviceContext *device_context,
                                              const std::vector<KernelTensor *> &inputs,
                                              const std::vector<KernelTensor *> &outputs, bool with_prim_attr);
  // return IsStrictlyMatched and KernelAttr
  static std::pair<bool, KernelAttr> SelectKernel(const std::vector<AbstractBasePtr> &inputs_abs,
                                                  const AbstractBasePtr &outputs_abs,
                                                  const DeviceContext *device_context, const std::string &op_name);
  static std::optional<tensor::TensorPtr> CastTensor(const std::optional<tensor::TensorPtr> &tensor,
                                                     const TypeId &type_id, device::DeviceType device_type);
  static tensor::TensorPtr CastTensor(const tensor::TensorPtr &tensor, const TypeId &type_id,
                                      device::DeviceType device_type);
  static std::vector<tensor::TensorPtr> CastTensor(const std::vector<tensor::TensorPtr> &tensors,
                                                   const std::vector<TypeId> &type_id_list,
                                                   device::DeviceType device_type);
  // ValueTuple input
  static std::vector<tensor::TensorPtr> CastTensor(const std::vector<tensor::TensorPtr> &tensors, TypeId type_id,
                                                   device::DeviceType device_type);
  template <typename... T>
  static std::pair<bool, KernelAttr> SelectKernel(AbstractConverter *converter, const DeviceContext *device_context,
                                                  const std::string &op_name,
                                                  const ValueSimpleInfoPtr &output_value_simple_info,
                                                  const T &...args) {
    // Get inputs abstract
    std::vector<AbstractBasePtr> input_abs;
    ((void)input_abs.emplace_back(converter->ConvertAbstract(args)), ...);

    // Get output abstract
    auto output_abs = TransformValueSimpleInfoToAbstract(*output_value_simple_info);
    return SelectKernel(input_abs, output_abs, device_context, op_name);
  }
  static ValueTuplePtr ConvertTensorVectorToTuple(const std::vector<TensorPtr> &tensor_list) {
    std::vector<ValuePtr> value_vector;
    for (const auto &tensor : tensor_list) {
      (void)value_vector.emplace_back(tensor);
    }
    auto result = std::make_shared<ValueTuple>(value_vector);
    MS_LOG(DEBUG) << "Convert TensorList to ValueTuple " << result->ToString();
    return result;
  }
  static BaseRef RunOperation(const PrimitivePtr &prim, const VectorRef &args);

  static TensorPtr ScalarToTensor(const ScalarPtr &scalar);
  static TensorPtr ScalarToTensor(const ScalarPtr &scalar, const TypePtr &tensor_dtype);

  static bool IsBool(const TensorPtr &input_tensor) { return input_tensor->data_type() == TypeId::kNumberTypeBool; }

  static bool IsBool(const ScalarPtr &alpha) { return alpha->isa<BoolImm>(); }

  static bool IsIntegral(const TensorPtr &input_tensor) {
    return input_tensor->data_type() >= TypeId::kNumberTypeInt &&
           input_tensor->data_type() <= TypeId::kNumberTypeUInt64;
  }

  static bool IsIntegral(const ScalarPtr &alpha) { return alpha->isa<IntegerImm>(); }

  static bool IsFloat(const TensorPtr &input_tensor) {
    return input_tensor->data_type() >= TypeId::kNumberTypeFloat &&
           input_tensor->data_type() <= TypeId::kNumberTypeHiFloat8;
  }

  static bool IsFloat(const ScalarPtr &alpha) { return alpha->isa<FloatImm>(); }

  static bool IsComplex(const TensorPtr &input_tensor) {
    return input_tensor->data_type() >= TypeId::kNumberTypeComplex &&
           input_tensor->data_type() <= TypeId::kNumberTypeComplex128;
  }
  static void GetConstInputToAttr(const PrimitivePtr &op_prim, const std::string &op_name,
                                  device::DeviceType device_type, bool is_dynamic_shape,
                                  mindspore::HashSet<size_t> *input_to_attr_index);

 private:
#ifdef ENABLE_DYGE
  static void PushReplayDispatchContext(ReplayDispatchContext context);
  static void PopReplayDispatchContext();
  static void SetCurrentCompactReplayTaskFactory(std::function<void()> factory);
  static void MaybeAttachDispatchMetaFromContext(const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
  static void CollectDispatchInputValues(std::vector<ValuePtr> *inputs, const ValuePtr &value) {
    if (inputs == nullptr || value == nullptr) {
      return;
    }
    inputs->push_back(value);
  }
  static void CollectDispatchInputValues(std::vector<ValuePtr> *inputs, const tensor::TensorPtr &tensor) {
    if (inputs == nullptr || tensor == nullptr) {
      return;
    }
    inputs->push_back(tensor);
  }
  template <typename T>
  static void CollectDispatchInputValues(std::vector<ValuePtr> *inputs, const std::optional<T> &value) {
    if (value.has_value()) {
      CollectDispatchInputValues(inputs, value.value());
    }
  }
  template <typename T>
  static void CollectDispatchInputValues(std::vector<ValuePtr> *inputs, const std::vector<T> &values) {
    for (const auto &value : values) {
      CollectDispatchInputValues(inputs, value);
    }
  }
  template <typename T>
  static void CollectDispatchInputValues(std::vector<ValuePtr> *inputs, const std::shared_ptr<T> &value) {
    if constexpr (std::is_base_of_v<Value, T>) {
      CollectDispatchInputValues(inputs, std::static_pointer_cast<Value>(value));
    }
  }
  template <typename T>
  static void CollectDispatchInputValues(std::vector<ValuePtr> *, const T &) {}
#endif
};

template <typename T>
std::vector<T> ConvertValueTupleToVector(const ValueTuplePtr &tuple) {
  std::vector<T> result;
  const auto &values = tuple->value();
  for (const auto &value : values) {
    (void)result.emplace_back(GetValue<T>(value));
  }
  MS_LOG(DEBUG) << "Convert ValueTuple to vector " << result;
  return result;
}

template <typename T>
std::vector<T> ConvertValueTupleToVector(const std::optional<ValueTuplePtr> &tuple) {
  if (!tuple.has_value()) {
    return {};
  }
  return ConvertValueTupleToVector<T>(tuple.value());
}

// Shield kernel hardware differences. Call some func of derived classes based on base classes.
// Just like SetThreadPool
class PYBOOST_API PyboostKernelExtraFuncFactory {
 public:
  static PyboostKernelExtraFuncFactory &GetInstance();
  PyboostKernelExtraFuncFactory() = default;
  ~PyboostKernelExtraFuncFactory() = default;
  void AddPyboostKernelExtraFunc(device::DeviceType device, const PyboostKernelExtraFuncPtr &func) {
    kernel_func_map_[device] = func;
  }

  void SetThreadPool(device::DeviceType device_name, const kernel::KernelModPtr &kernel) {
    auto iter = kernel_func_map_.find(device_name);
    if (iter == kernel_func_map_.end()) {
      return;
    }
    iter->second->SetThreadPool(kernel);
  }

  bool IsKernelModRegistered(device::DeviceType device_name, const std::string &op_name) {
    auto iter = kernel_func_map_.find(device_name);
    if (iter == kernel_func_map_.end()) {
      return true;
    }
    return iter->second->IsKernelModRegistered(op_name);
  }

  bool IsPyBoostCustomRegistered(device::DeviceType device_name, const std::string &op_name) {
    auto iter = kernel_func_map_.find(device_name);
    if (iter == kernel_func_map_.end()) {
      return true;
    }
    return iter->second->IsPyBoostCustomRegistered(op_name);
  }

  bool IsEnableProfiler(device::DeviceType device_name) {
    auto iter = kernel_func_map_.find(device_name);
    if (iter == kernel_func_map_.end()) {
      return false;
    }
    return iter->second->IsEnableProfiler();
  }

  void LaunchKernelWithProfiler(device::DeviceType device_name, const device::DeviceContext *device_context,
                                const std::string &op_name, const std::vector<BaseShapePtr> &base_shape,
                                const std::function<void()> &func) {
    auto iter = kernel_func_map_.find(device_name);
    if (iter == kernel_func_map_.end()) {
      return;
    }
    iter->second->LaunchKernelWithProfiler(op_name, device_context, base_shape, func);
  }

 private:
  mindspore::HashMap<device::DeviceType, PyboostKernelExtraFuncPtr> kernel_func_map_;
};

class PyboostKernelExtraFuncRegistrar {
 public:
  PyboostKernelExtraFuncRegistrar(device::DeviceType device_type, const PyboostKernelExtraFuncPtr &func) {
    PyboostKernelExtraFuncFactory::GetInstance().AddPyboostKernelExtraFunc(device_type, func);
  }

  ~PyboostKernelExtraFuncRegistrar() = default;
};

#define REG_PYBOOST_KERNEL_EXTRA_FUN(DEVICE, func)                                                          \
  static PyboostKernelExtraFuncRegistrar g_##op_name##PyboostKernelExtraFunc(device::DeviceType::k##DEVICE, \
                                                                             std::make_shared<func>())

class PYBOOST_API ProfileTracker {
 public:
  static bool ProfileTrackerTask(const PrimitivePtr &primitive);

  template <typename... Args>
  static void ProfileTrackerInput(const PrimitivePtr &primitive, bool skip_tracker, const Args &...args) {
    if (MS_UNLIKELY(mindspore::runtime::ProfilerAnalyzer::GetInstance().profiler_enable())) {
      static auto ascend_profiler = mindspore::profiler::Profiler::GetInstance(kAscendDevice);
      if (ascend_profiler != nullptr && ascend_profiler->EnableRecordShapes()) {
        std::vector<tensor::TensorPtr> tensors;
        (CollectTrackerTensor(args, &tensors), ...);
        std::vector<ShapeVector> input_shapes;
        std::vector<std::string> input_types;
        for (const auto &tensor : tensors) {
          input_shapes.emplace_back(tensor->shape_c());
          input_types.emplace_back(tensor->Dtype()->ToString());
        }
        mindspore::runtime::ProfilerAnalyzer::GetInstance().RecordShapesData(primitive->name(), input_shapes,
                                                                             input_types);
      }
    }
    if (MS_LIKELY(skip_tracker)) {
      return;
    }
    std::vector<tensor::TensorPtr> tensors;
    (CollectTrackerTensor(args, &tensors), ...);
    TrackerInputTensors(primitive, tensors);
  }

  template <typename... Args>
  static void ProfileTrackerOutput(const PrimitivePtr &primitive, bool skip_tracker, const std::tuple<Args...> &tuple) {
    if (MS_LIKELY(skip_tracker)) {
      return;
    }
    std::vector<tensor::TensorPtr> tensors;
    std::apply([&tensors](const Args &...args) { (CollectTrackerTensor(args, &tensors), ...); }, tuple);
    TrackerOutputTensors(primitive, tensors);
  }

  template <typename T>
  static void ProfileTrackerOutput(const PrimitivePtr &primitive, bool skip_tracker, const std::vector<T> &vals) {
    if (MS_LIKELY(skip_tracker)) {
      return;
    }
    std::vector<tensor::TensorPtr> tensors;
    for (const auto &val : vals) {
      CollectTrackerTensor(val, &tensors);
    }
    TrackerOutputTensors(primitive, tensors);
  }

  static void ProfileTrackerOutput(const PrimitivePtr &primitive, bool skip_tracker, const ValuePtr &val) {
    if (MS_LIKELY(skip_tracker)) {
      return;
    }
    std::vector<tensor::TensorPtr> tensors;
    CollectTrackerTensor(val, &tensors);
    TrackerOutputTensors(primitive, tensors);
  }

 private:
  inline static void CollectTrackerTensor(const ValuePtr &val, std::vector<tensor::TensorPtr> *tensors) {
    auto tensor = std::dynamic_pointer_cast<tensor::Tensor>(val);
    if (tensor != nullptr) {
      tensors->emplace_back(tensor);
    }
  }

  inline static void CollectTrackerTensor(const tensor::TensorPtr &tensor, std::vector<tensor::TensorPtr> *tensors) {
    if (tensor != nullptr) {
      tensors->emplace_back(tensor);
    }
  }

  inline static void CollectTrackerTensor(const ValueTuplePtr &tensor_tuple, std::vector<tensor::TensorPtr> *tensors) {
    for (const auto &val : tensor_tuple->value()) {
      CollectTrackerTensor(val, tensors);
    }
  }

  template <typename T>
  static void CollectTrackerTensor(const std::optional<T> &opt, std::vector<tensor::TensorPtr> *tensors) {
    if (opt.has_value()) {
      CollectTrackerTensor(opt.value(), tensors);
    }
  }

  template <typename T>
  static void CollectTrackerTensor(const T &opt, std::vector<tensor::TensorPtr> *tensors) {
    return;
  }

  static void TrackerInputTensors(const PrimitivePtr &primitive, const std::vector<tensor::TensorPtr> &tensors);

  static void TrackerOutputTensors(const PrimitivePtr &primitive, const std::vector<tensor::TensorPtr> &tensors);
};
}  // namespace pyboost
}  // namespace kernel
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_KERNEL_PYBOOST_PYBOOST_UTILS_H_
