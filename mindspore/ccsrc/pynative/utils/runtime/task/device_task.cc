/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include <string>
#include "tools/profiler/profiler.h"
#include "include/runtime/pipeline/pipeline.h"
#include "include/pynative/utils/runtime/task/device_task.h"

namespace mindspore {
namespace runtime {
namespace {
constexpr auto kProfilerNamePyboost = "pyboost";
constexpr auto kPassthroughNamePyboost = "passthrough";
constexpr auto kPassthroughNoWaitNamePyboost = "passthrough_no_wait";
}  // namespace

#ifdef ENABLE_LAZY_SCHEDULER
const PyBoostDeviceTask::PyBoostDispatchMeta &PyBoostDeviceTask::DefaultDispatchMeta() {
  static const PyBoostDispatchMeta default_meta;
  return default_meta;
}
#endif

DeviceOpRunTask::DeviceOpRunTask(std::shared_ptr<OpTaskContext> context,
#ifdef ENABLE_LAZY_SCHEDULER
                                 std::function<void(const std::shared_ptr<OpTaskContext> &context)> run_func,
                                 bool persistent, bool manage_compiler_status)
    : DeviceOpTask(std::move(context), kDeviceOpTask),
      run_func_(std::move(run_func)),
      persistent_(persistent),
      manage_compiler_status_(manage_compiler_status) {
  if (manage_compiler_status_ && context_ != nullptr && context_->op_compiler_info() != nullptr) {
    context_->op_compiler_info()->UpdateStatus(false);
  }
#else
                                 std::function<void(const std::shared_ptr<OpTaskContext> &context)> run_func)
    : DeviceOpTask(std::move(context), kDeviceOpTask), run_func_(std::move(run_func)) {
  context_->op_compiler_info()->UpdateStatus(false);
#endif
}

DeviceOpRunTask::~DeviceOpRunTask() {
#ifdef ENABLE_LAZY_SCHEDULER
  if (manage_compiler_status_ && context_ != nullptr && context_->op_compiler_info() != nullptr) {
    context_->op_compiler_info()->UpdateStatus(true);
  }
#else
  context_->op_compiler_info()->UpdateStatus(true);
#endif
}

void DeviceOpRunTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeDeviceTask,
                                     context_->op_run_info()->base_op_run_info.op_name, false, false, task_id_);
  Pipeline::Get().launch_stage()->Wait();
#ifdef ENABLE_LAZY_SCHEDULER
  PrepareForReplay();
#endif
  MS_EXCEPTION_IF_NULL(run_func_);
  run_func_(context_);
#ifdef ENABLE_LAZY_SCHEDULER
  if (!persistent_) {
    run_func_ = nullptr;
  }
#else
  run_func_ = nullptr;
#endif
}

#ifdef ENABLE_LAZY_SCHEDULER
void DeviceOpRunTask::PrepareForReplay() const {
  if (prepare_func_ != nullptr) {
    prepare_func_(context_);
  }
}

std::shared_ptr<DeviceOpRunTask> DeviceOpRunTask::ClonePersistent() const {
  if (run_func_ == nullptr) {
    return nullptr;
  }
  auto task = std::make_shared<DeviceOpRunTask>(context_, run_func_, true, false);
  task->SetReplayPrepareFunc(prepare_func_);
  task->SetReplayRunFunc(replay_run_func_);
  return task;
}

std::shared_ptr<DeviceOpRunTask> DeviceOpRunTask::CloneForReplay() const {
  if (run_func_ == nullptr) {
    return nullptr;
  }
  auto effective_run_func = (replay_run_func_ != nullptr) ? replay_run_func_ : run_func_;
  auto task = std::make_shared<DeviceOpRunTask>(context_, effective_run_func);
  task->SetReplayPrepareFunc(prepare_func_);
  return task;
}
#endif

void DeviceLaunchTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeLaunchTask,
                                     kProfilerNamePyboost, false, false, task_id_);
  if (run_func_) {
    run_func_();
  } else {
    MS_LOG(EXCEPTION) << "No run function!";
  }
  run_func_ = nullptr;
}

void PyBoostDeviceTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeDeviceTask,
                                     kProfilerNamePyboost, false, false, task_id_);
  if (run_func_) {
    run_func_();
  } else {
    MS_LOG(EXCEPTION) << "No run function!";
  }
#ifdef ENABLE_LAZY_SCHEDULER
  if (post_run_func_ != nullptr) {
    auto post_run_func = std::move(post_run_func_);
    post_run_func();
  }
  if (!persistent_) {
    run_func_ = nullptr;
    replay_run_func_ = nullptr;
    replay_task_ = nullptr;
    replay_dispatch_meta_ = nullptr;
  }
#else
  run_func_ = nullptr;
#endif
}

#ifdef ENABLE_LAZY_SCHEDULER
std::shared_ptr<PyBoostDeviceTask> PyBoostDeviceTask::ClonePersistent() const {
  if (replay_task_ != nullptr) {
    return replay_task_->ClonePersistent();
  }
  const auto &persistent_run_func = replay_run_func_ != nullptr ? replay_run_func_ : run_func_;
  if (persistent_run_func == nullptr) {
    return nullptr;
  }
  const auto *persistent_dispatch_meta =
    replay_run_func_ != nullptr ? replay_dispatch_meta_.get() : dispatch_meta_.get();
  if (persistent_dispatch_meta == nullptr) {
    return std::make_shared<PyBoostDeviceTask>(persistent_run_func, true);
  }
  return std::make_shared<PyBoostDeviceTask>(persistent_run_func, *persistent_dispatch_meta, true);
}

void PyBoostDeviceTask::PrepareForReplay() const { ResetToDefaultStream(); }

void PyBoostDeviceTask::ResetToDefaultStream() const { OverrideStreamId(dispatch_meta().default_stream_id); }
#endif

void PassthroughDeviceTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeDeviceTask,
                                     kPassthroughNamePyboost, false, false, task_id_);
  Pipeline::Get().launch_stage()->Wait();
  run_func_();
}

void PassthroughNoWaitDeviceTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeDeviceTask,
                                     kPassthroughNoWaitNamePyboost, false, false, task_id_);
  run_func_();
}
}  // namespace runtime
}  // namespace mindspore
