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
#include "pynative/lazy_scheduler_specialization.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <chrono>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <set>
#include <unordered_set>
#include "pynative/lazy_scheduler_replay.h"
#include "pynative/lazy_scheduler_construction_scope.h"
#include "pynative/lazy_scheduler_specialization_shape.h"
#include "include/utils/tensor_py.h"
#include "include/utils/tensor_utils.h"
#include "include/pynative/utils/pyboost/functions/auto_grad_guard.h"
#include "include/pynative/utils/pyboost/functions/auto_generate/functions.h"
#include "include/pynative/utils/pyboost/pyboost_utils.h"
#include "include/pynative/utils/pynative_utils.h"
#include "include/runtime/hardware_abstract/device_context/device_context_manager.h"
#include "pybind11/stl.h"

namespace mindspore::pynative {
namespace {
using TensorPtr = tensor::TensorPtr;
using Clock = std::chrono::steady_clock;
thread_local bool g_detached_capture_enabled = false;

TensorPtr Snapshot(const TensorPtr &tensor, const ShapeVector &shape) {
  auto copy = std::make_shared<tensor::Tensor>(tensor->data_type(), shape, tensor->device_address());
  copy->set_storage_info(tensor->storage_info());
  copy->set_need_pipeline_sync(false);
  return copy;
}

void VisitTensors(const ValuePtr &value, const std::function<void(const TensorPtr &)> &visit) {
  if (value == nullptr || value->isa<stub::StubNode>()) return;
  if (value->isa<tensor::Tensor>()) {
    visit(value->cast<TensorPtr>());
  } else if (value->isa<ValueSequence>()) {
    for (const auto &item : value->cast<ValueSequencePtr>()->value()) VisitTensors(item, visit);
  } else if (value->isa<ValueDictionary>()) {
    for (const auto &item : value->cast<ValueDictionaryPtr>()->value()) VisitTensors(item.second, visit);
  }
}

bool HasDescriptorOnlyConstruction(const std::string &name) {
  // Fail closed until a constructor is audited for data reads, RNG and direct
  // launches. Unknown operators must not run on metadata-only Tensor objects.
  static const std::unordered_set<std::string> supported{"AddExt",
                                                         "AddScalar",
                                                         "Mul",
                                                         "Muls",
                                                         "MatMulExt",
                                                         "MatMul",
                                                         "Reshape",
                                                         "Transpose",
                                                         "ExpandDims",
                                                         "ToDtype",
                                                         "Cos",
                                                         "Sin",
                                                         "Neg",
                                                         "Concat",
                                                         "Rsqrt",
                                                         "PowTensorScalar",
                                                         "MeanExt",
                                                         "SiLU",
                                                         "Embedding",
                                                         "Arange",
                                                         "Ones",
                                                         "OnesLikeExt",
                                                         "Triu",
                                                         "MaskedFill",
                                                         "Greater",
                                                         "Equal",
                                                         "BitwiseOrTensor",
                                                         "InplaceMul",
                                                         "InplaceCopy",
                                                         "Clone",
                                                         "ToDevice",
                                                         "FlashAttentionScore",
                                                         "NarrowView",
                                                         "BroadcastTo",
                                                         "BroadcastToView",
                                                         "Contiguous",
                                                         "Dense",
                                                         "FillTensor",
                                                         "SelectExtView",
                                                         "Softmax"};
  return supported.count(name) != 0;
}

ShapeVector ReadLiteralReductionAxes(const ValuePtr &axis) {
  ShapeVector axes;
  if (axis->isa<Int64Imm>()) {
    axes.push_back(GetValue<int64_t>(axis));
  } else if (axis->isa<ValueSequence>()) {
    for (const auto &item : axis->cast<ValueSequencePtr>()->value()) {
      if (!item->isa<Int64Imm>()) throw std::runtime_error("Detached ReduceMean needs literal integer axes");
      axes.push_back(GetValue<int64_t>(item));
    }
  } else {
    throw std::runtime_error("Detached ReduceMean does not read Tensor-valued axes");
  }
  return axes;
}

FrontendOpRunInfoPtr CloneLegacyDescriptor(const FrontendOpRunInfoPtr &prototype, DetachedFrontendFrame &frame) {
  auto legacy = std::make_shared<FrontendOpRunInfo>(*prototype);
  legacy->op_grad_info = std::make_shared<OpGradInfo>(*prototype->op_grad_info);
  legacy->op_grad_info->op_prim = std::make_shared<Primitive>(*prototype->op_grad_info->op_prim);
  legacy->op_grad_info->input_value = frame.Clone(prototype->op_grad_info->input_value);
  legacy->op_grad_info->input_abs.clear();
  legacy->op_grad_info->out_abs = nullptr;
  legacy->op_grad_info->out_value = nullptr;
  legacy->op_grad_info->clone_value = nullptr;
  legacy->op_grad_info->output_value_simple_info = nullptr;
  legacy->base_op_run_info.expanded_input_values = frame.Clone(prototype->base_op_run_info.expanded_input_values);
  legacy->base_op_run_info.abstract = nullptr;
  legacy->base_op_run_info.output_tensors.clear();
  legacy->real_out = nullptr;
  legacy->stub_output = frame.Clone(prototype->stub_output);
  return legacy;
}

PyboostOpRunInfoPtr PrepareLegacyCaptureInfo(const FrontendOpRunInfoPtr &legacy) {
  auto info = std::make_shared<PyboostOpRunInfo>();
  info->op_prim = legacy->op_grad_info->op_prim;
  info->device_target = legacy->base_op_run_info.device_target;
  info->is_mint_api = true;
  info->stub_output = legacy->stub_output;
  auto &meta = *info->EnsureLazySchedulerMetadata();
  stub::FlattenStubNode(legacy->stub_output, &meta.lazy_output_stubs);
  meta.lazy_output_stub_count = meta.lazy_output_stubs.size();
  const auto &input = legacy->op_grad_info->input_value.front();
  if (input->isa<stub::StubNode>()) {
    stub::FlattenStubNode(input->cast<stub::StubNodePtr>(), &meta.lazy_input_stubs);
  } else if (input->isa<tensor::Tensor>()) {
    meta.lazy_direct_input_tensors.push_back(input->cast<TensorPtr>());
  } else {
    throw std::runtime_error("Detached legacy input must be a Tensor or promise");
  }
  return info;
}

std::pair<std::vector<bool>, ShapeVector> InferLegacyReductionShape(const ShapeVector &shape, const ShapeVector &axes,
                                                                    bool keep_dims) {
  std::vector<bool> reduced(shape.size(), axes.empty());
  for (auto axis : axes) {
    if (axis < 0) axis += static_cast<int64_t>(shape.size());
    if (axis < 0 || axis >= static_cast<int64_t>(shape.size())) {
      throw std::runtime_error("Detached ReduceMean axis is outside the input rank");
    }
    reduced[static_cast<size_t>(axis)] = true;
  }
  ShapeVector output_shape;
  for (size_t index = 0; index < shape.size(); ++index) {
    if (!reduced[index])
      output_shape.push_back(shape[index]);
    else if (keep_dims)
      output_shape.push_back(1);
  }
  return {std::move(reduced), std::move(output_shape)};
}

bool IsSupportedMeanDtype(TypeId dtype) {
  return dtype == kNumberTypeFloat16 || dtype == kNumberTypeFloat32 || dtype == kNumberTypeBFloat16;
}

void ConstructLegacyDescriptor(const FrontendOpRunInfoPtr &legacy, const ShapeVector &axes, bool keep_dims,
                               bool noop_empty, bool identity, const PyboostOpRunInfoPtr &op_info) {
  const auto &argument = legacy->op_grad_info->input_value.front();
  const auto value = argument->isa<stub::StubNode>() ? argument->cast<stub::StubNodePtr>()->WaitValue() : argument;
  const auto input = value->cast<TensorPtr>();
  if (input == nullptr) throw std::runtime_error("Detached legacy input did not resolve to a Tensor");
  if (identity) {
    legacy->stub_output->SetValue(input);
    return;
  }
  const auto &shape = input->shape();
  const auto [reduced, output_shape] = InferLegacyReductionShape(shape, axes, keep_dims);
  const auto dtype = input->data_type();
  if (IsSupportedMeanDtype(dtype) && !noop_empty && !shape.empty() &&
      std::all_of(shape.begin(), shape.end(), [](int64_t dim) { return dim > 0; })) {
    // Canonical, duplicate-free axes preserve ReduceMean's set semantics.
    // Supplying all axes explicitly also preserves its empty-axis reduction.
    std::vector<ValuePtr> normalized_axes;
    for (size_t index = 0; index < reduced.size(); ++index) {
      if (reduced[index]) normalized_axes.push_back(std::make_shared<Int64Imm>(static_cast<int64_t>(index)));
    }
    PyNativeAlgo::PyBoost::MintApiScopeGuard mint_scope(op_info);
    kernel::pyboost::OpRunStatus::Get().set_run_info(
      kernel::pyboost::OpStatus(op_info->async_status.disable_mix_precision, op_info->device_target));
    kernel::pyboost::RequireGradGuard no_grad(false);
    auto output = kernel::pyboost::mean_ext(input, std::make_shared<ValueTuple>(normalized_axes),
                                            std::make_shared<BoolImm>(keep_dims), std::nullopt);
    (void)kernel::pyboost::OpRunStatus::Get().GetLastOp();
    if (output->shape() != output_shape || output->data_type() != dtype) {
      throw std::runtime_error("Detached ReduceMean lowering changed output metadata");
    }
    legacy->stub_output->SetValue(output);
    return;
  }
  // No legacy infer/dispatch, Python callback or runtime queue is entered.
  // Replay keeps the genuine legacy task on its ordinary Frontend lane.
  auto output = std::make_shared<tensor::Tensor>(input->data_type(), output_shape);
  const auto context = device::DeviceContextManager::GetInstance().GetDeviceContext("Ascend");
  kernel::pyboost::PyBoostUtils::PrepareOpOutputs(context.get(), kDefaultStreamIndex, {output});
  legacy->stub_output->SetValue(output);
}

DetachedFrontendFactory MakeLegacyDescriptorFactory(const std::shared_ptr<CapturedLegacyReplayTask> &task) {
  const auto &original = task->prototype();
  const auto &name = original->base_op_run_info.op_name;
  if (name != "ReduceMean" && name != "StopGradient") {
    throw std::runtime_error("Unaudited detached legacy constructor: " + name);
  }
  const auto &arguments = original->op_grad_info->input_value;
  if (arguments.empty() || (name == "ReduceMean" && arguments.size() != 2 && arguments.size() != 3)) {
    throw std::runtime_error("Unexpected detached legacy argument count: " + name);
  }
  ShapeVector axes;
  bool keep_dims = false;
  if (name == "ReduceMean") {
    axes = ReadLiteralReductionAxes(arguments[1]);
    const auto keep = original->op_grad_info->op_prim->GetAttr("keep_dims");
    keep_dims = keep != nullptr && GetValue<bool>(keep);
    // Legacy OpDef conversion may append a prim_init attribute to the input
    // vector. Keep the original task's convention rather than dropping it.
    if (arguments.size() == 3) {
      if (!arguments[2]->isa<BoolImm>()) {
        throw std::runtime_error("Detached ReduceMean needs a literal keep_dims flag");
      }
      keep_dims = GetValue<bool>(arguments[2]);
    }
  }
  const auto noop_attr = original->op_grad_info->op_prim->GetAttr("noop_with_empty_axes");
  const bool noop_empty = noop_attr != nullptr && GetValue<bool>(noop_attr);
  if (name == "ReduceMean" && noop_empty && axes.empty()) {
    throw std::runtime_error("Detached ReduceMean does not support noop_with_empty_axes");
  }
  // The legacy engine is never run by a constructor worker. The audited
  // floating-point subset builds existing MeanExt Backend tasks under the
  // metadata-only recorder; other cases retain a genuine Frontend fallback.
  auto prototype = std::make_shared<FrontendOpRunInfo>(*original);
  prototype->op_grad_info = std::make_shared<OpGradInfo>(*original->op_grad_info);
  prototype->op_grad_info->op_prim = std::make_shared<Primitive>(*original->op_grad_info->op_prim);
  const auto run = task->run_func();
  DetachedFrontendFactory factory;
  factory.arguments = arguments;
  factory.arguments.insert(factory.arguments.end(), original->base_op_run_info.expanded_input_values.begin(),
                           original->base_op_run_info.expanded_input_values.end());
  factory.instantiate = [prototype, run, axes, keep_dims, noop_empty,
                         identity = name == "StopGradient"](DetachedFrontendFrame &frame) {
    auto legacy = CloneLegacyDescriptor(prototype, frame);
    auto info = PrepareLegacyCaptureInfo(legacy);
    auto construct = [legacy, axes, keep_dims, noop_empty, identity](const PyboostOpRunInfoPtr &op_info) {
      ConstructLegacyDescriptor(legacy, axes, keep_dims, noop_empty, identity, op_info);
    };
    DetachedFrontendNode node{info, construct, []() {}};
    node.frontend_override = std::make_shared<CapturedLegacyReplayTask>(run, legacy);
    node.inference_identity = identity;
    return node;
  };
  return factory;
}
}  // namespace

bool DetachedFrontendCaptureEnabled() { return g_detached_capture_enabled; }

ValuePtr DetachedFrontendFrame::Clone(const ValuePtr &value) {
  if (value == nullptr) return nullptr;
  if (value->isa<tensor::Tensor>()) return Clone(value->cast<TensorPtr>());
  if (value->isa<stub::StubNode>()) return Clone(value->cast<stub::StubNodePtr>());
  if (value->isa<ValueSequence>()) {
    std::vector<ValuePtr> items;
    for (const auto &item : value->cast<ValueSequencePtr>()->value()) items.push_back(Clone(item));
    return value->isa<ValueTuple>() ? ValuePtr(std::make_shared<ValueTuple>(items))
                                    : ValuePtr(std::make_shared<ValueList>(items));
  }
  return value;
}

TensorPtr DetachedFrontendFrame::Clone(const TensorPtr &value) {
  if (value == nullptr) return nullptr;
  const auto found = tensors_.find(value.get());
  if (found == tensors_.end()) throw std::runtime_error("Detached construction cannot read an unsnapshotted Tensor");
  return found->second;
}

ValueTuplePtr DetachedFrontendFrame::Clone(const ValueTuplePtr &value) {
  return value == nullptr ? nullptr : Clone(ValuePtr(value))->cast<ValueTuplePtr>();
}

stub::StubNodePtr DetachedFrontendFrame::Clone(const stub::StubNodePtr &value) {
  if (value == nullptr) return nullptr;
  auto found = stubs_.find(value.get());
  if (found != stubs_.end()) return found->second;
  if (value->isa<stub::SequenceNode>()) {
    const auto &elements = value->cast<stub::SequenceNodePtr>()->Elements();
    auto result = std::make_shared<stub::SequenceNode>(elements.size());
    stubs_[value.get()] = result;
    for (size_t i = 0; i < elements.size(); ++i) result->SetElement(i, Clone(elements[i]));
    return result;
  }
  // TensorWrapper::MakeFuture uses the base StubNode, not TensorNode.
  // Neither kind needs to inspect the source promise's live value.
  if (typeid(*value) != typeid(stub::StubNode) && !value->isa<stub::TensorNode>()) {
    throw std::runtime_error("Detached construction needs Tensor promises: " + value->type_name());
  }
  stub::StubNodePtr result =
    value->isa<stub::TensorNode>() ? std::make_shared<stub::TensorNode>() : std::make_shared<stub::StubNode>();
  stubs_[value.get()] = result;
  return result;
}

ReplaySymIntBindings::Sources DetachedFrontendFrame::CloneSources(const ReplaySymIntBindings::Sources &sources) {
  ReplaySymIntBindings::Sources result;
  for (const auto &[id, source] : sources) {
    auto copy = std::make_shared<ReplaySymIntSource>();
    if (source->stub != nullptr) {
      copy->stub = Clone(source->stub);
      const auto original = source->tensor.lock();
      const auto frozen = tensors_.find(original.get());
      if (frozen != tensors_.end()) copy->stub->SetValue(frozen->second);
    } else {
      copy->tensor = Clone(source->tensor.lock());
    }
    result.emplace(id, std::move(copy));
  }
  return result;
}

PyboostOpRunInfoPtr DetachedFrontendFrame::CloneInfo(const PyboostOpRunInfoPtr &info) {
  auto result = std::make_shared<PyboostOpRunInfo>();
  result->source_type = info->source_type;
  // Generated builtin constructors need the primitive's C++ metadata, not a
  // Python PrimitivePy::_clone callback on the GIL-free worker.
  result->op_prim = std::make_shared<Primitive>(*info->op_prim);
  result->mix_precision_type = info->mix_precision_type;
  result->async_status = info->async_status;
  result->device_target = info->device_target;
  result->stream_id = info->stream_id;
  result->mix_type = info->mix_type;
  result->is_mint_api = info->is_mint_api;
  if (info->symint_bindings != nullptr) {
    result->symint_bindings = info->symint_bindings->WithSources(CloneSources(info->symint_bindings->sources()));
  }
  if (info->lazy_scheduler_metadata != nullptr) {
    result->lazy_scheduler_metadata = std::make_unique<PyboostLazySchedulerMetadata>(*info->lazy_scheduler_metadata);
    auto &meta = *result->lazy_scheduler_metadata;
    meta.lazy_replay_handle.reset();
    for (auto &stub : meta.lazy_input_stubs) stub = Clone(stub);
    for (auto &stub : meta.lazy_output_stubs) stub = Clone(stub);
    for (auto &tensor : meta.lazy_direct_input_tensors) tensor = Clone(tensor.lock());
  }
  if (info->stub_output != nullptr) result->stub_output = Clone(info->stub_output);
  return result;
}

void RecordDetachedFrontendFactory(const PyboostOpRunInfoPtr &info, DetachedFrontendFactory factory) {
  const auto source = PyNativeExecutor::GetCurrentLazySchedulerReplayHandle();
  if (source == nullptr || !source->symint_enabled_ || info == nullptr || info->lazy_scheduler_metadata == nullptr)
    return;
  const auto index = info->lazy_scheduler_metadata->lazy_replay_capture_id;
  if (index >= source->replay_queue_.size()) return;
  auto task = std::dynamic_pointer_cast<CapturedPyboostReplayTask>(source->replay_queue_[index].frontend_task);
  if (task != nullptr) task->set_detached_factory(std::make_shared<DetachedFrontendFactory>(std::move(factory)));
}

void DetachedFrontendTemplate::SnapshotTensor(const TensorPtr &value) {
  if (snapshots_.count(value.get()) == 0) snapshots_[value.get()] = Snapshot(value, value->shape());
}

std::string DetachedFrontendTemplate::DescribeUnsupportedEntry(const LazySchedulerReplayHandle &source, size_t index) {
  const auto &entry = source.replay_queue_[index];
  const auto task = std::dynamic_pointer_cast<CapturedPyboostReplayTask>(entry.frontend_task);
  std::string reason = entry.op_name;
  if (task == nullptr || task->detached_factory() == nullptr) reason += " (no factory)";
  if (entry.has_unscoped_side_effect || entry.mutates_external_state) reason += " (effects)";
  if (!HasDescriptorOnlyConstruction(entry.op_name)) reason += " (unaudited constructor)";
  if (std::any_of(entry.frontend_input_bindings.begin(), entry.frontend_input_bindings.end(),
                  [](const auto &binding) { return binding.replay_source != nullptr; }))
    reason += " (materialized edge)";
  return reason;
}

std::optional<DetachedFrontendFactory> DetachedFrontendTemplate::TryCreateFactory(
  const LazySchedulerReplayHandle &source, size_t index, std::string *rejection_reason) {
  const auto &entry = source.replay_queue_[index];
  auto task = std::dynamic_pointer_cast<CapturedPyboostReplayTask>(entry.frontend_task);
  auto legacy = std::dynamic_pointer_cast<CapturedLegacyReplayTask>(entry.frontend_task);
  const bool legacy_supported = legacy != nullptr && (entry.op_name == "ReduceMean" || entry.op_name == "StopGradient");
  const bool generated_supported = task != nullptr && task->detached_factory() != nullptr &&
                                   (HasDescriptorOnlyConstruction(entry.op_name) ||
                                    (entry.op_name == "FuncDropoutExt" && entry.shape_invariant_identity));
  if ((!legacy_supported && !generated_supported) || entry.has_unscoped_side_effect || entry.mutates_external_state ||
      std::any_of(entry.frontend_input_bindings.begin(), entry.frontend_input_bindings.end(),
                  [](const auto &binding) { return binding.replay_source != nullptr; })) {
    *rejection_reason = DescribeUnsupportedEntry(source, index);
    return std::nullopt;
  }
  return legacy_supported ? MakeLegacyDescriptorFactory(legacy) : *task->detached_factory();
}

void DetachedFrontendTemplate::CaptureFactories(const LazySchedulerReplayHandle &source) {
  std::set<std::string> rejected;
  for (size_t index = 0; index < source.replay_queue_.size(); ++index) {
    std::string reason;
    auto factory = TryCreateFactory(source, index, &reason);
    if (!factory.has_value()) {
      rejected.insert(reason);
      continue;
    }
    factories_.push_back(std::move(*factory));
    for (const auto &argument : factories_.back().arguments) {
      VisitTensors(argument, [this](const TensorPtr &value) { SnapshotTensor(value); });
    }
  }
  if (!rejected.empty()) {
    std::ostringstream message;
    message << "Detached constructor not available for";
    for (const auto &name : rejected) message << " " << name << ";";
    throw std::runtime_error(message.str());
  }
}

void DetachedFrontendTemplate::SeedExternalPromises(const LazySchedulerReplayHandle &source) {
  // Inputs created before capture can still be represented by completed
  // TensorWrapper futures. They have no producer in this graph. Seed their
  // private promises from frozen/root-overridden descriptors, never wait on
  // a newly cloned empty promise in the worker.
  std::unordered_set<const stub::StubNode *> produced;
  for (const auto &entry : source.replay_queue_) {
    for (const auto &stub : entry.output_stubs) produced.insert(stub.get());
  }
  std::unordered_set<const stub::StubNode *> seeded;
  std::vector<std::pair<stub::StubNodePtr, TensorPtr>> external_promises;
  std::function<void(const ValuePtr &)> collect = [&](const ValuePtr &value) {
    if (value == nullptr) return;
    if (value->isa<stub::StubNode>()) {
      const auto stub = value->cast<stub::StubNodePtr>();
      if (produced.count(stub.get()) != 0 || !seeded.insert(stub.get()).second) return;
      std::vector<TensorPtr> values;
      tensor::FlattenOutputs(stub->WaitValue(), &values);
      if (values.size() != 1) throw std::runtime_error("Detached external promise must contain one Tensor");
      SnapshotTensor(values.front());
      external_promises.emplace_back(stub, values.front());
    } else if (value->isa<ValueSequence>()) {
      for (const auto &item : value->cast<ValueSequencePtr>()->value()) collect(item);
    }
  };
  for (const auto &factory : factories_)
    for (const auto &argument : factory.arguments) collect(argument);
  if (!factories_.empty()) {
    const auto first = factories_.front().instantiate;
    factories_.front().instantiate = [first, external_promises](DetachedFrontendFrame &frame) {
      for (const auto &[stub, value] : external_promises) frame.Clone(stub)->SetValue(frame.Clone(value));
      return first(frame);
    };
  }
}

void DetachedFrontendTemplate::CaptureRootsAndGuards(const LazySchedulerReplayHandle &source) {
  for (const auto &arg : source.static_args_) {
    const auto tensor = tensor::ConvertToTensor(py::reinterpret_borrow<py::object>(arg));
    if (tensor == nullptr) throw std::runtime_error("Detached prototype requires Tensor roots");
    SnapshotTensor(tensor);
    roots_.push_back(tensor.get());
  }
  sources_ = source.symint_sources_;
  for (const auto &item : sources_) {
    const auto &sym = item.second;
    if (sym->stub == nullptr) {
      const auto value = sym->tensor.lock();
      if (value == nullptr) throw std::runtime_error("Detached SymInt root expired");
      SnapshotTensor(value);
    }
  }
  for (const auto &[boundary, guards] : source.symint_guards_) {
    for (const auto &guard : guards) guards_[boundary].emplace_back(guard.expression, guard.expected);
  }
  outputs_ = source.captured_output_stubs_;
  device_type_ = source.captured_device_target_;
}

std::shared_ptr<DetachedFrontendTemplate> DetachedFrontendTemplate::Create(
  const std::shared_ptr<LazySchedulerReplayHandle> &source) {
  std::lock_guard<std::recursive_mutex> lock(source->mutex_);
  if (!source->EnsureOwnerThread() || source->state_ != LazySchedulerReplayHandle::State::kCaptured ||
      !source->frontend_replay_only_ || !source->symint_enabled_ || source->IsGradientCapture()) {
    throw std::runtime_error("Detached specialization requires a captured SymInt Frontend inference plan");
  }
  if (source->static_kwargs_.size() != 0)
    throw std::runtime_error("Detached prototype requires positional Tensor roots");
  auto result = std::make_shared<DetachedFrontendTemplate>();
  result->CaptureFactories(*source);
  result->SeedExternalPromises(*source);
  result->CaptureRootsAndGuards(*source);
  // This opt-in template is created inside the initial capture request. Its
  // Frontend-only partition is already known; do not defer its initialization
  // to the first replay on the next shape. Charge the work to planning and
  // keep the ordinary Frontend capture/replay implementation unchanged.
  if (source->cached_replay_stages_.empty()) {
    const auto planning_start = Clock::now();
    source->BuildReplayStageCache(
      std::vector<runtime::ReplayTaskStage>(source->replay_queue_.size(), runtime::ReplayTaskStage::kPyBoostTask));
    source->timing_counters_.planning_ns +=
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - planning_start).count();
  }
  return result;
}

std::shared_ptr<DetachedSpecialization> DetachedFrontendTemplate::NewJob(const std::vector<ShapeVector> &shapes,
                                                                         bool profile) const {
  if (shapes.size() != roots_.size()) throw std::invalid_argument("Detached specialization input count mismatch");
  for (const auto &shape : shapes)
    for (auto dim : shape) {
      if (dim < 0) throw std::invalid_argument("Detached specialization needs concrete nonnegative shapes");
    }
  auto job = std::make_shared<DetachedSpecialization>();
  // py::tuple/dict members are created on the Python owner, not the worker.
  job->handle_ = std::make_shared<LazySchedulerReplayHandle>();
  job->template_ = shared_from_this();
  job->shapes_ = shapes;
  job->owner_ = std::this_thread::get_id();
  job->profile_ = profile;
  return job;
}

std::shared_ptr<device::DeviceContext> DetachedSpecialization::InitializePrivateState() {
  const auto &blueprint = *template_;
  frame_.tensors_.reserve(blueprint.snapshots_.size());
  frame_.stubs_.reserve(blueprint.factories_.size());
  for (const auto &[original, value] : blueprint.snapshots_)
    frame_.tensors_[original] = Snapshot(value, value->shape());
  for (size_t i = 0; i < shapes_.size(); ++i) {
    auto root = Snapshot(blueprint.snapshots_.at(blueprint.roots_[i]), shapes_[i]);
    // Metadata only: do not expose the old shape's input allocation to constructors.
    root->set_device_address(nullptr);
    root->set_storage_info(nullptr);
    frame_.tensors_[blueprint.roots_[i]] = root;
    roots_.push_back(root);
  }
  const auto context = device::DeviceContextManager::GetInstance().GetDeviceContext("Ascend");
  if (context == nullptr) throw std::runtime_error("Detached specialization requires an initialized Ascend context");
  kernel::pyboost::PyBoostUtils::PrepareOpOutputs(context.get(), kDefaultStreamIndex, roots_);
  sources_ = frame_.CloneSources(blueprint.sources_);
  guards_ = blueprint.guards_;
  for (const auto &output : blueprint.outputs_) outputs_.push_back(frame_.Clone(output));
  auto &target = *handle_;
  target.replay_queue_.reserve(blueprint.factories_.size());
  target.owner_thread_ = std::this_thread::get_id();
  target.state_ = LazySchedulerReplayHandle::State::kCapturing;
  target.capture_open_.store(true, std::memory_order_release);
  target.frontend_replay_available_ = true;
  target.backend_replay_available_ = true;
  target.symint_enabled_ = true;
  target.captured_device_target_ = blueprint.device_type_;
  return context;
}

void DetachedSpecialization::ValidateShapeGuards(size_t boundary) const {
  const auto found = guards_.find(boundary);
  if (found == guards_.end()) return;
  for (const auto &[expression, expected] : found->second) {
    std::unordered_map<uint64_t, ShapeVector> shapes;
    for (auto id : expression.resources()) shapes[id] = sources_.at(id)->Shape();
    if (expression.Evaluate(shapes) != expected)
      throw std::runtime_error("Detached specialization SymInt guard failed");
  }
}

void DetachedSpecialization::ResolveSpecializedReplayLevels() {
  auto &target = *handle_;
  // This private handle is SymInt-enabled and exact-shape specialized. Preserve
  // the stable resolver's legality checks, but share each operator's immutable
  // input predicate chain across its output dimensions. Ordinary captures keep
  // their existing representation and replay implementation unchanged.
  if (target.replay_queue_.empty()) throw std::runtime_error("Detached replay queue is empty");
  for (auto &entry : target.replay_queue_) {
    entry.symbolic_output_shapes.clear();
    if (entry.backend_shape_specializable) {
      entry.symbolic_output_shapes = SpecializeSharedShapeGuards(entry.input_metadata, entry.output_metadata);
    } else {
      for (const auto &output : entry.output_metadata) {
        entry.symbolic_output_shapes.emplace_back(output.shape.size(), SymbolicDim::Any());
      }
    }
    const bool device_legal = target.backend_replay_available_ &&
                              (entry.device_identity_bridge || !entry.backend_tasks.empty()) &&
                              SymbolicShapeAnalyzer::IsPrecise(entry.symbolic_output_shapes);
    const bool frontend_legal = target.frontend_replay_available_ && entry.frontend_task != nullptr;
    if (!device_legal && !frontend_legal) {
      throw std::runtime_error("Detached operator has no legal replay boundary: " + entry.op_name);
    }
  }
}

void DetachedSpecialization::PrecompileReplayPartition() {
  auto &target = *handle_;
  target.PrecompileDeviceReplayStages();
  if (target.cached_replay_stages_.size() != target.replay_queue_.size()) {
    // Unlike a general capture, these audited constructors have inferred every
    // boundary's metadata without executing a kernel. Compile the mixed plan
    // here too: legacy boundaries stay Frontend, and their updated tensors are
    // checked by the existing exact region guards during replay. Never enable
    // pure-Device batching/release payloads for this mixed-identity path.
    SymbolicEvaluationCache evaluation_cache;
    std::vector<runtime::ReplayTaskStage> stages;
    stages.reserve(target.replay_queue_.size());
    for (const auto &entry : target.replay_queue_) {
      const auto stage =
        target.SelectReplayStage(entry, target.runtime_shapes_, target.runtime_tensors_, &evaluation_cache);
      if (stage == runtime::ReplayTaskStage::kNone) {
        throw std::runtime_error("Detached replay stage cannot be precompiled: " + entry.op_name);
      }
      stages.push_back(stage);
    }
    target.BuildReplayStageCache(stages);
  }
  if (target.cached_replay_stages_.size() != target.replay_queue_.size() ||
      target.cached_device_region_by_entry_.size() != target.replay_queue_.size()) {
    throw std::runtime_error("Detached replay partition is incomplete before publication");
  }
  // Commit the selected stages in this exact-shape, metadata-only plan.
  // Keeping unused Frontend alternatives makes the generic binding planner
  // conservatively treat every produced Tensor as replaceable. Only genuine
  // Frontend boundaries may replace identities here; a changed root signature
  // rejects the private plan instead of broadening it to another shape.
  for (size_t index = 0; index < target.replay_queue_.size(); ++index) {
    if (target.cached_replay_stages_[index] == runtime::ReplayTaskStage::kDeviceTask) {
      target.replay_queue_[index].frontend_task = nullptr;
    }
  }
  target.OptimizeDeviceBindingPlans();
  // Preserve the same boundary validation, but compare prevalidated TypeIds
  // instead of reconstructing dtype strings on each cache hit.
  target.CompileDeviceRegionDtypeGuards();
  // Immutable diagnostics: Stats() never reads a handle being replayed by the
  // owner while a background ticket is queried.
  precompiled_entries_ = target.cached_replay_stages_.size();
  precompiled_frontend_entries_ = std::count(target.cached_replay_stages_.begin(), target.cached_replay_stages_.end(),
                                             runtime::ReplayTaskStage::kPyBoostTask);
  precompiled_device_regions_ = target.cached_device_regions_.size();
}

void DetachedSpecialization::CollectCapturedOutputs() {
  auto &target = *handle_;
  target.capture_open_.store(false, std::memory_order_release);
  target.captured_output_stubs_ = outputs_;
  for (const auto &stub : outputs_) {
    std::vector<TensorPtr> values;
    tensor::FlattenOutputs(stub->WaitValue(), &values);
    if (values.size() != 1) throw std::runtime_error("Detached output must contain exactly one Tensor");
    auto id = static_cast<uint64_t>(values.front()->id());
    target.captured_output_resource_ids_.insert(id);
    target.captured_output_resource_order_.push_back(id);
  }
  for (const auto &root : roots_) target.static_input_resource_ids_.insert(static_cast<uint64_t>(root->id()));
}

void DetachedSpecialization::Build() {
  if (started_.exchange(true)) throw std::runtime_error("Detached specialization can only build once");
  const auto start = Clock::now();
  auto phase_start = start;
  // Opt-in worker-only attribution. The default build/replay path performs
  // no per-entry clock reads or profiling-map updates.
  const auto phase = [&](const char *name) {
    if (!profile_) return;
    const auto end = Clock::now();
    phase_ms_[name] += std::chrono::duration<double, std::milli>(end - phase_start).count();
    phase_start = end;
  };
  DetachedConstructionScope construction_scope;
  kernel::pyboost::IsolatedOpRunStatus isolated_status;
  const auto &blueprint = *template_;
  const auto device_context = InitializePrivateState();
  auto &target = *handle_;
  phase("initialize_private_state");
  for (size_t index = 0; index < blueprint.factories_.size(); ++index) {
    auto node = blueprint.factories_[index].instantiate(frame_);
    if (index == 0) ValidateShapeGuards(0);
    phase("instantiate_frontend_node");
    if (!target.CapturePyBoostTask(node.info, node.run, node.set_exception)) {
      throw std::runtime_error("Detached Frontend task registration failed");
    }
    if (node.frontend_override != nullptr) {
      node.frontend_override->set_replay_stage(runtime::ReplayTaskStage::kPyBoostTask);
      target.replay_queue_.back().frontend_task = node.frontend_override;
    }
    phase("register_frontend_node");
    std::vector<std::shared_ptr<runtime::PyBoostDeviceTask>> tasks;
    kernel::pyboost::PyBoostUtils::ConstructReplayTasks([&]() { node.run(node.info); }, &tasks);
    phase("construct_backend_tasks");
    for (const auto &task : tasks) (void)target.CaptureBackendTask(node.info, task);
    phase("capture_backend_tasks");
    tasks_ += tasks.size();
    target.FinalizePyBoostCapture(node.info);
    auto &entry = target.replay_queue_.back();
    // Concrete args were resolved against private SymInt sources during task
    // construction. Exact root-shape guards protect this per-shape plan.
    entry.symint_bindings = nullptr;
    if (entry.output_metadata.empty()) {
      for (const auto &stub : entry.output_stubs) {
        std::vector<TensorPtr> values;
        tensor::FlattenOutputs(stub->WaitValue(), &values);
        for (const auto &value : values) {
          const auto id = static_cast<uint64_t>(value->id());
          target.tensor_refs_[id] = value;
          entry.output_metadata.push_back({id, value->shape(), value->Dtype()->ToString()});
          entry.retained_view_outputs.push_back(value);
        }
      }
    }
    if ((node.inference_identity || entry.op_name == "FuncDropoutExt") && entry.output_metadata.size() == 1) {
      entry.shape_invariant_identity = true;
      entry.identity_input_resource_id = entry.output_metadata.front().resource_id;
    }
    ValidateShapeGuards(index + 1);
    phase("finalize_entry_and_guards");
  }
  CollectCapturedOutputs();
  phase("collect_outputs");
  target.CompileFrontendIdentityBridges();
  phase("identity_bridges");
  target.state_ = LazySchedulerReplayHandle::State::kCaptured;
  ResolveSpecializedReplayLevels();
  phase("resolve_replay_levels");
  target.CaptureStorageAliases();
  phase("storage_aliases");
  target.BuildPythonShapeGuardPlan();
  phase("python_shape_guards");
  if (!target.BuildDeviceBindingPlans()) throw std::runtime_error("Detached device binding construction failed");
  phase("device_binding_plans");
  target.BuildLifetimePlan();
  phase("lifetime_plan");
  target.CompileFrontendStubReplay();
  phase("frontend_stub_plan");
  target.runtime_tensors_ = target.BuildRuntimeTensorBindings();
  target.runtime_shapes_ = target.BuildRuntimeShapes();
  phase("runtime_bindings");
  target.CompileRootDeviceGuards();
  phase("root_device_guards");
  PrecompileReplayPartition();
  phase("precompile_device_stages");
  // These maps are builder scratch, not plan owners. Release them on the
  // constructing worker before publication, rather than during owner-thread
  // job destruction in the next timed Frontend request. Persistent tasks,
  // fallback closures, roots and final outputs retain everything they use.
  frame_.stubs_.clear();
  frame_.tensors_.clear();
  sources_.clear();
  guards_.clear();
  phase("release_builder_scratch");
  // No FinishCapture, Pipeline::WaitAll, allocation retirement or NPU replay.
  build_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  ready_.store(true, std::memory_order_release);
}

py::tuple DetachedSpecialization::Publish() {
  if (std::this_thread::get_id() != owner_) throw std::runtime_error("Publish detached plan on its owner thread");
  if (!ready_.load(std::memory_order_acquire)) throw std::runtime_error("Detached plan is not ready");
  if (published_) throw std::runtime_error("Detached plan was already published");
  auto &target = *handle_;
  py::tuple inputs(roots_.size());
  for (size_t i = 0; i < roots_.size(); ++i) inputs[i] = tensor::PackTensorToPyObject(roots_[i]);
  target.CaptureStaticInputSignature(inputs, py::dict());
  target.owner_thread_ = owner_;
  py::tuple outputs(outputs_.size());
  for (size_t i = 0; i < outputs_.size(); ++i) {
    const auto id = target.captured_output_resource_order_.at(i);
    const auto value = target.tensor_refs_.at(id).lock();
    if (value == nullptr) throw std::runtime_error("Detached output descriptor expired");
    outputs[i] = tensor::PackTensorToPyObject(value);
    target.captured_output_tensor_objects_.push_back(outputs[i]);
  }
  published_ = true;
  return py::make_tuple(handle_, inputs, outputs);
}

py::dict DetachedSpecialization::Stats() const {
  py::dict result;
  const auto ready = ready_.load(std::memory_order_acquire);
  result["ready"] = ready;
  if (ready) {
    result["build_ms"] = build_ms_;
    result["constructed_backend_tasks"] = tasks_;
    result["frontend_entries"] = template_->size();
    result["precompiled_entries"] = precompiled_entries_;
    result["precompiled_frontend_entries"] = precompiled_frontend_entries_;
    result["precompiled_device_regions"] = precompiled_device_regions_;
    if (profile_) result["phase_ms"] = phase_ms_;
  }
  return result;
}

void RegisterDetachedSpecialization(const py::module &module) {
  auto writable = module;
  writable.def("set_detached_frontend_capture", [](bool enabled) {
    const auto previous = g_detached_capture_enabled;
    g_detached_capture_enabled = enabled;
    return previous;
  });
  py::class_<DetachedFrontendTemplate, std::shared_ptr<DetachedFrontendTemplate>>(module, "DetachedFrontendTemplate")
    .def_static("from_handle", &DetachedFrontendTemplate::Create)
    .def("new_job", &DetachedFrontendTemplate::NewJob, py::arg("shapes"), py::arg("profile") = false)
    .def("size", &DetachedFrontendTemplate::size);
  py::class_<DetachedSpecialization, std::shared_ptr<DetachedSpecialization>>(module, "DetachedSpecialization")
    .def("build", &DetachedSpecialization::Build, py::call_guard<py::gil_scoped_release>())
    .def("publish", &DetachedSpecialization::Publish)
    .def("stats", &DetachedSpecialization::Stats);
}
}  // namespace mindspore::pynative
