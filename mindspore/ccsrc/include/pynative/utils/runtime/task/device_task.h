/**
 * Copyright 2022-2024 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_RUNTIME_TASK_DEVICE_TASK_H_
#define MINDSPORE_MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_RUNTIME_TASK_DEVICE_TASK_H_

#include <utility>
#include <vector>
#include <memory>
#include <future>
#ifdef ENABLE_LAZY_SCHEDULER
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#endif

#ifdef ENABLE_LAZY_SCHEDULER
#include "include/utils/stream_util.h"
#endif
#include "runtime/pipeline/task/task.h"
#include "include/backend/common/kernel_graph/session_basic.h"
#include "include/pynative/utils/runtime/op_compiler.h"

namespace mindspore {
namespace runtime {
class PYNATIVE_UTILS_EXPORT OpTaskContext {
 public:
  OpTaskContext(GraphId graph_id, KernelGraphPtr graph, session::BackendOpRunInfoPtr op_run_info,
                OpCompilerInfoPtr op_compiler_info, bool is_pynative_infer)
      : graph_id_(graph_id),
        graph_(std::move(graph)),
        op_run_info_(std::move(op_run_info)),
        op_compiler_info_(std::move(op_compiler_info)),
        is_pyantive_infer_(is_pynative_infer) {}
  ~OpTaskContext() = default;

  GraphId graph_id() const { return graph_id_; }
  const KernelGraphPtr &graph() const { return graph_; }
  const session::BackendOpRunInfoPtr &op_run_info() const { return op_run_info_; }
  const device::DeviceContext *device_context() const { return op_compiler_info_->device_context_; }
  bool is_pynative_infer() const { return is_pyantive_infer_; }
  const OpCompilerInfoPtr &op_compiler_info() const { return op_compiler_info_; }

 private:
  GraphId graph_id_;
  KernelGraphPtr graph_;
  session::BackendOpRunInfoPtr op_run_info_;
  OpCompilerInfoPtr op_compiler_info_;
  bool is_pyantive_infer_;
};

class PYNATIVE_UTILS_EXPORT DeviceOpTask : public AsyncTask {
 public:
  DeviceOpTask(std::shared_ptr<OpTaskContext> context, TaskType task_type)
      : AsyncTask(task_type), context_(std::move(context)) {}
  ~DeviceOpTask() override = default;

  void Run() override {}

  const std::shared_ptr<OpTaskContext> &context() { return context_; }

 protected:
  std::shared_ptr<OpTaskContext> context_;
};

class PYNATIVE_UTILS_EXPORT DeviceOpRunTask : public DeviceOpTask {
 public:
#ifdef ENABLE_LAZY_SCHEDULER
  DeviceOpRunTask(std::shared_ptr<OpTaskContext> context,
                  std::function<void(const std::shared_ptr<OpTaskContext> &context)> run_func, bool persistent = false,
                  bool manage_compiler_status = true);
#else
  DeviceOpRunTask(std::shared_ptr<OpTaskContext> context,
                  std::function<void(const std::shared_ptr<OpTaskContext> &context)> run_func);
#endif
  ~DeviceOpRunTask() override;
  void Run() override;
#ifdef ENABLE_LAZY_SCHEDULER
  std::shared_ptr<DeviceOpRunTask> ClonePersistent() const;
  std::shared_ptr<DeviceOpRunTask> CloneForReplay() const;
  void SetReplayPrepareFunc(std::function<void(const std::shared_ptr<OpTaskContext> &context)> prepare_func) {
    prepare_func_ = std::move(prepare_func);
  }
  void SetReplayRunFunc(std::function<void(const std::shared_ptr<OpTaskContext> &context)> replay_run_func) {
    replay_run_func_ = std::move(replay_run_func);
  }
  void ClearReplayFunctions() {
    prepare_func_ = nullptr;
    replay_run_func_ = nullptr;
  }
  void PrepareForReplay() const;
#endif

 private:
  std::function<void(const std::shared_ptr<OpTaskContext> &context)> run_func_;
#ifdef ENABLE_LAZY_SCHEDULER
  std::function<void(const std::shared_ptr<OpTaskContext> &context)> prepare_func_{nullptr};
  std::function<void(const std::shared_ptr<OpTaskContext> &context)> replay_run_func_{nullptr};
  bool persistent_{false};
  bool manage_compiler_status_{true};
#endif
};

class PYNATIVE_UTILS_EXPORT PyBoostDeviceTask : public AsyncTask {
 public:
#ifdef ENABLE_LAZY_SCHEDULER
  struct TensorMetadata {
    uint64_t resource_id{0};
    ShapeVector shape{};
    std::string dtype{};
    ShapeVector strides{};
    uint64_t storage_offset{0};
    bool has_storage_info{false};
    bool is_contiguous{true};
    bool needs_contiguous{false};
    std::weak_ptr<tensor::Tensor> tensor{};
  };

  struct PyBoostDispatchMeta {
    std::string op_name{};
    bool backend_replay_supported{false};
    bool uses_compact_replay_descriptors{false};
    bool has_side_effect{true};
    bool has_inplace_or_view{true};
    bool is_inplace{false};
    bool is_view{false};
    bool shape_value_dependent{true};
    bool requires_exact_input_shapes{false};
    size_t default_stream_id{kDefaultStreamIndex};
    std::unordered_set<uint64_t> read_resources{};
    std::unordered_set<uint64_t> write_resources{};
    std::vector<TensorMetadata> input_tensors{};
    std::vector<TensorMetadata> output_tensors{};
    std::function<void(size_t)> set_stream_id_func{nullptr};
  };

  explicit PyBoostDeviceTask(std::function<void()> run_func)
      : AsyncTask(kPyBoostOpTask), run_func_(std::move(run_func)), persistent_(false) {}
  PyBoostDeviceTask(std::function<void()> run_func, bool persistent)
      : AsyncTask(kPyBoostOpTask), run_func_(std::move(run_func)), persistent_(persistent) {}
  explicit PyBoostDeviceTask(std::function<void()> run_func, PyBoostDispatchMeta dispatch_meta)
      : AsyncTask(kPyBoostOpTask),
        run_func_(std::move(run_func)),
        persistent_(false),
        dispatch_meta_(std::make_unique<PyBoostDispatchMeta>(std::move(dispatch_meta))) {}
  PyBoostDeviceTask(std::function<void()> run_func, PyBoostDispatchMeta dispatch_meta, bool persistent)
      : AsyncTask(kPyBoostOpTask),
        run_func_(std::move(run_func)),
        persistent_(persistent),
        dispatch_meta_(std::make_unique<PyBoostDispatchMeta>(std::move(dispatch_meta))) {}
  ~PyBoostDeviceTask() = default;

  void Run() override;
  const PyBoostDispatchMeta &dispatch_meta() const {
    return dispatch_meta_ == nullptr ? DefaultDispatchMeta() : *dispatch_meta_;
  }
  void set_dispatch_meta(PyBoostDispatchMeta dispatch_meta) {
    dispatch_meta_ = std::make_unique<PyBoostDispatchMeta>(std::move(dispatch_meta));
  }
  void SetReplayRunFunc(std::function<void()> replay_run_func, PyBoostDispatchMeta replay_dispatch_meta) {
    replay_run_func_ = std::move(replay_run_func);
    replay_dispatch_meta_ = std::make_unique<PyBoostDispatchMeta>(std::move(replay_dispatch_meta));
  }
  void SetReplayTask(std::shared_ptr<PyBoostDeviceTask> replay_task) { replay_task_ = std::move(replay_task); }
  void SetPostRunFunc(std::function<void()> post_run_func) { post_run_func_ = std::move(post_run_func); }
  std::shared_ptr<PyBoostDeviceTask> ClonePersistent() const;
  void OverrideStreamId(size_t stream_id) const {
    const auto &meta = dispatch_meta();
    if (meta.set_stream_id_func != nullptr) {
      meta.set_stream_id_func(stream_id);
    }
  }
  void PrepareForReplay() const;
  void ResetToDefaultStream() const;
  bool persistent() const { return persistent_; }
  bool has_replay_task() const { return replay_run_func_ != nullptr || replay_task_ != nullptr; }
#else
  explicit PyBoostDeviceTask(std::function<void()> run_func) : AsyncTask(kPyBoostOpTask), run_func_(run_func) {}
  ~PyBoostDeviceTask() = default;

  void Run() override;
#endif

 private:
#ifdef ENABLE_LAZY_SCHEDULER
  static const PyBoostDispatchMeta &DefaultDispatchMeta();
#endif

  std::function<void()> run_func_;
#ifdef ENABLE_LAZY_SCHEDULER
  std::function<void()> replay_run_func_{nullptr};
  std::shared_ptr<PyBoostDeviceTask> replay_task_{nullptr};
  std::function<void()> post_run_func_{nullptr};
  bool persistent_{false};
  std::unique_ptr<PyBoostDispatchMeta> dispatch_meta_{nullptr};
  std::unique_ptr<PyBoostDispatchMeta> replay_dispatch_meta_{nullptr};
#endif
};

class PYNATIVE_UTILS_EXPORT DeviceLaunchTask : public AsyncTask {
 public:
  explicit DeviceLaunchTask(std::function<void()> run_func) : AsyncTask(kKernelTask), run_func_(std::move(run_func)) {}
  ~DeviceLaunchTask() = default;

  void Run() override;

 private:
  std::function<void()> run_func_;
};

class PYNATIVE_UTILS_EXPORT PassthroughDeviceTask : public AsyncTask {
 public:
  explicit PassthroughDeviceTask(std::function<void(void)> run_func)
      : AsyncTask(kDeviceOpTask), run_func_(std::move(run_func)) {}
  ~PassthroughDeviceTask() override = default;
  void Run() override;

 private:
  std::function<void(void)> run_func_;
};

class PYNATIVE_UTILS_EXPORT PassthroughNoWaitDeviceTask : public AsyncTask {
 public:
  explicit PassthroughNoWaitDeviceTask(std::function<void(void)> run_func)
      : AsyncTask(kDeviceOpTask), run_func_(std::move(run_func)) {}
  ~PassthroughNoWaitDeviceTask() override = default;
  void Run() override;

 private:
  std::function<void(void)> run_func_;
};
}  // namespace runtime
}  // namespace mindspore
#endif  // MINDSPORE_MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_RUNTIME_TASK_DEVICE_TASK_H_
