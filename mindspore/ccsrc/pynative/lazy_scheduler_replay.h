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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "pybind11/pybind11.h"
#include "include/utils/visible.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "pynative/lazy_scheduler_symbolic_shape.h"
#include "runtime/pipeline/task/task.h"

namespace mindspore::pynative {
namespace py = pybind11;

class PYNATIVE_EXPORT LazySchedulerReplayHandle : public std::enable_shared_from_this<LazySchedulerReplayHandle> {
 public:
  LazySchedulerReplayHandle() = default;
  ~LazySchedulerReplayHandle() = default;
  LazySchedulerReplayHandle(const LazySchedulerReplayHandle &) = delete;
  LazySchedulerReplayHandle &operator=(const LazySchedulerReplayHandle &) = delete;

  void BeginCapture(const py::tuple &static_args = py::tuple(), const py::dict &static_kwargs = py::dict());
  void CancelCapture();
  void FinishCapture(const py::object &output);
  bool Replay();
  bool UpdateFallbackOutput(const py::object &output);
  bool IsReplayable() const;
  bool IsCaptured() const;
  bool RequiresBackendReplay() const;
  std::string LastInvalidReason() const;

  bool CapturePyBoostTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::function<void(const PyboostOpRunInfoPtr &)> &run_func,
                          const std::function<void()> &set_exception_func);
  bool CaptureBackendTask(const PyboostOpRunInfoPtr &op_run_info,
                          const std::shared_ptr<runtime::PyBoostDeviceTask> &task);
  bool CaptureBackendTask(const std::shared_ptr<runtime::DeviceOpRunTask> &task);
  void RecordDispatch(const std::shared_ptr<runtime::AsyncTask> &task);
  void MarkBackendUnsupported(const std::string &reason);
  void MarkUnsupported(const std::string &reason);

 private:
  enum class State : uint8_t { kIdle = 0, kCapturing, kCaptured, kInvalid };

  struct FrontendTensorBinding {
    uint64_t resource_id{0};
    std::weak_ptr<tensor::Tensor> tensor{};
  };

  struct ReplayQueueEntry {
    size_t capture_id{SIZE_MAX};
    std::string debug_name{};
    std::shared_ptr<runtime::AsyncTask> frontend_task{nullptr};
    std::vector<std::shared_ptr<runtime::AsyncTask>> backend_tasks{};
    std::vector<ReplayTensorMetadata> input_metadata{};
    std::vector<ReplayTensorMetadata> output_metadata{};
    std::vector<FrontendTensorBinding> frontend_input_bindings{};
    SymbolicShapeList symbolic_output_shapes{};
    std::vector<stub::StubNodePtr> output_stubs{};
    // A Device view creates its output Tensor wrapper synchronously. Keep the
    // wrapper as a replay descriptor while ReleaseIntermediateResources drops
    // its allocation between executions.
    std::vector<tensor::TensorPtr> retained_view_outputs{};
    bool backend_shape_specializable{false};
  };

  bool EnsureOwnerThread();
  void ClearCaptureData();
  void CaptureStaticInputSignature(const py::tuple &static_args, const py::dict &static_kwargs);
  void FlattenOutputStubNodes(const py::object &output, std::vector<stub::StubNodePtr> *captured_output_stubs);
  void CaptureOutputResources(const py::object &output);
  bool BindCapturedOutputStubs();
  bool PublishCapturedOutputs();
  bool ValidateReplayInputs();
  bool SetFallbackOutput(const py::object &output);
  bool ResolveReplayLevels();
  bool ReplayCapturedQueue();
  void CaptureStorageAliases();
  ReplayRuntimeShapes BuildRuntimeShapes() const;
  using ReplayTensorBindings = std::unordered_map<uint64_t, tensor::TensorPtr>;
  ReplayTensorBindings BuildRuntimeTensorBindings() const;
  bool RefreshStorageAliases(uint64_t resource_id, const tensor::TensorPtr &tensor,
                             ReplayTensorBindings *runtime_tensors, ReplayRuntimeShapes *runtime_shapes) const;
  bool RefreshFrontendOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                              ReplayRuntimeShapes *runtime_shapes) const;
  bool PrepareFrontendTensorBindings(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool PrepareDeviceTensorBindings(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors) const;
  bool RefreshDeviceOutputs(const ReplayQueueEntry &entry, ReplayTensorBindings *runtime_tensors,
                            ReplayRuntimeShapes *runtime_shapes) const;
  bool InputDtypesMatch(const ReplayQueueEntry &entry, const ReplayTensorBindings &runtime_tensors) const;
  bool DeviceOutputsAvailable(const ReplayQueueEntry &entry) const;
  bool RebindDeviceOutputs(const ReplayQueueEntry &entry) const;
  runtime::ReplayTaskStage SelectReplayStage(const ReplayQueueEntry &entry, const ReplayRuntimeShapes &runtime_shapes,
                                             const ReplayTensorBindings &runtime_tensors,
                                             SymbolicEvaluationCache *evaluation_cache) const;
  void ReleaseIntermediateResources();
  void DisableBackendReplay(const std::string &reason);
  void DisableFrontendReplay(const std::string &reason);
  bool HasFrontendReplayEntries() const;
  bool HasBackendReplayEntries() const;
  bool AnyReplayTierAvailable() const;
  void RefreshLastInvalidReason();

  State state_{State::kIdle};
  // Backend tasks may arrive on a pipeline worker after the frontend capture
  // call returns.  Keep a lock-free gate so replay-generated tasks can avoid
  // re-entering the capture mutex while the owner thread waits for them.
  std::atomic<bool> capture_open_{false};
  bool frontend_replay_available_{false};
  bool backend_replay_available_{false};
  std::vector<ReplayQueueEntry> replay_queue_{};
  std::vector<stub::StubNodePtr> captured_output_stubs_{};
  std::vector<py::object> captured_output_tensor_objects_{};
  std::vector<uint64_t> captured_output_resource_order_{};
  py::tuple static_args_{};
  py::dict static_kwargs_{};
  std::vector<ShapeVector> static_input_shapes_{};
  std::vector<std::string> static_input_dtypes_{};
  std::unordered_map<uint64_t, std::weak_ptr<tensor::Tensor>> tensor_refs_{};
  std::unordered_map<uint64_t, std::vector<uint64_t>> storage_aliases_{};
  std::unordered_set<uint64_t> static_input_resource_ids_{};
  std::unordered_set<uint64_t> captured_output_resource_ids_{};
  device::DeviceType captured_device_target_{device::DeviceType::kUnknown};
  std::thread::id owner_thread_{};
  bool requires_backend_replay_{false};
  std::string frontend_unavailable_reason_{};
  std::string backend_unavailable_reason_{};
  std::string last_invalid_reason_{};
  mutable std::recursive_mutex mutex_{};
};
}  // namespace mindspore::pynative

#endif  // MINDSPORE_MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_REPLAY_H_
