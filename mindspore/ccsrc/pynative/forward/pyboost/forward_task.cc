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

#include "include/pynative/forward/pyboost/forward_task.h"

#include <string>
#include <memory>
#include "include/pynative/utils/pynative_execute.h"
#include "tools/profiler/profiler.h"

namespace mindspore {
namespace pynative {
namespace {
std::shared_ptr<LazySchedulerReplayHandle> CaptureCurrentLazySchedulerReplayHandle() {
  return PyNativeExecutor::GetCurrentLazySchedulerReplayHandle();
}
}  // namespace

PyboostTask::PyboostTask(std::function<void(const PyboostOpRunInfoPtr &op_run_info)> run_func,
                         PyboostOpRunInfoPtr op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      op_run_info_(std::move(op_run_info)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

FrontendTask::FrontendTask(std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_func,
                           FrontendOpRunInfoPtr op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      op_run_info_(std::move(op_run_info)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

FrontendTask::FrontendTask(std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_infer_func,
                           std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_dispatch_func,
                           FrontendOpRunInfoPtr op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_infer_func_(std::move(run_infer_func)),
      run_dispatch_func_(std::move(run_dispatch_func)),
      op_run_info_(std::move(op_run_info)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

PassthroughFrontendTask::PassthroughFrontendTask(std::function<void(void)> run_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

PassthroughFrontendTask::PassthroughFrontendTask(std::function<void(void)> run_func,
                                                 std::function<void()> set_exception_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      set_exception_func_(std::move(set_exception_func)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

ViewPyboostPromiseTask::ViewPyboostPromiseTask(std::function<void(void)> run_func,
                                               std::function<void()> set_exception_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      set_exception_func_(std::move(set_exception_func)),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

SliceOpFrontendTask::SliceOpFrontendTask(
  std::function<void(const std::vector<ValuePtr> &input_values, const std::vector<SliceOpInfoPtr> &slice_op_infos,
                     bool requires_grad, const stub::StubNodePtr &stub_output, size_t stream_id)>
    run_func,
  std::vector<ValuePtr> input_values, std::vector<SliceOpInfoPtr> slice_op_infos, bool requires_grad,
  const stub::StubNodePtr &stub_output, size_t stream_id)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      input_values_(std::move(input_values)),
      slice_op_infos_(std::move(slice_op_infos)),
      requires_grad_(requires_grad),
      stub_output_(stub_output),
      stream_id_(stream_id),
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle()) {}

void PyboostTask::Run() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     op_run_info_ != nullptr ? op_run_info_->op_prim->name() : "Others", false, false,
                                     task_id_);
  run_func_(op_run_info_);
  op_run_info_ = nullptr;
}

void PyboostTask::SetException(const std::exception_ptr &e) {
  if (op_run_info_ == nullptr) {
    return;
  }
  MS_EXCEPTION_IF_NULL(op_run_info_->stub_output);
  op_run_info_->stub_output->SetException(e);
}

void FrontendTask::Run() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     op_run_info_ != nullptr ? op_run_info_->base_op_run_info.op_name : "Others", false,
                                     false, task_id_);
  if (run_func_) {
    run_func_(op_run_info_);
  } else if (run_infer_func_ && run_dispatch_func_) {
    run_infer_func_(op_run_info_);
    run_dispatch_func_(op_run_info_);
  }
  op_run_info_ = nullptr;
}

void FrontendTask::RunInferOnly() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  if (run_infer_func_) {
    run_infer_func_(op_run_info_);
  }
}

void FrontendTask::RunDispatchOnly() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  if (run_dispatch_func_) {
    run_dispatch_func_(op_run_info_);
  }
  op_run_info_ = nullptr;
}

void FrontendTask::SetException(const std::exception_ptr &e) {
  if (op_run_info_ == nullptr) {
    return;
  }
  MS_EXCEPTION_IF_NULL(op_run_info_->stub_output);
  op_run_info_->stub_output->SetException(e);
}

void PassthroughFrontendTask::Run() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     runtime::ProfilerRecorder::kNoName, false, false, task_id_);
  run_func_();
}

void PassthroughFrontendTask::SetException(const std::exception_ptr &e) {
  if (set_exception_func_ == nullptr) {
    MS_LOG(ERROR) << "set_exception_func_ is null";
    return;
  }
  set_exception_func_();
}

void ViewPyboostPromiseTask::Run() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  static const std::string op_name = "View Operators";
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     op_name, false, false, task_id_);
  run_func_();
}

void ViewPyboostPromiseTask::SetException(const std::exception_ptr &e) {
  if (set_exception_func_ == nullptr) {
    MS_LOG(ERROR) << "set_exception_func_ is null";
    return;
  }
  set_exception_func_();
}

void CapturedPyboostReplayTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     op_run_info_ != nullptr ? op_run_info_->op_prim->name() : "Others", false, false,
                                     task_id_);
  run_func_(op_run_info_);
}

void CapturedPyboostReplayTask::SetException(const std::exception_ptr &e) {
  if (set_exception_func_ == nullptr) {
    MS_LOG(ERROR) << "set_exception_func_ is null";
    return;
  }
  set_exception_func_();
}

void SliceOpFrontendTask::Run() {
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     "Slice Op", false, false, task_id_);
  run_func_(input_values_, slice_op_infos_, requires_grad_, stub_output_, stream_id_);
  input_values_.clear();
  slice_op_infos_.clear();
  stub_output_ = nullptr;
}

void SliceOpFrontendTask::SetException(const std::exception_ptr &e) {
  if (stub_output_ == nullptr) {
    return;
  }
  stub_output_->SetException(e);
}

void BackendTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeBackendTask,
                                     runtime::ProfilerRecorder::kNoName, false, false, task_id_);
  run_func_(op_run_info_, backend_op_run_info_);
  op_run_info_ = nullptr;
}

void AllocViewMemBackendTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeBackendTask,
                                     std::string("AllocView"), false, false, task_id_);
  run_func_(op_run_info_, input_tensor_, input_idx_, need_wait_);
  op_run_info_ = nullptr;
  input_tensor_ = nullptr;
}

void AllocViewMemBackendTask::SetException(const std::exception_ptr &e) {
  if (op_run_info_ == nullptr || op_run_info_->stub_output == nullptr) {
    return;
  }
  op_run_info_->stub_output->SetException(e);
}

void ContiguousBackendTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeBackendTask,
                                     std::string("Contiguous"), false, false, task_id_);
  run_func_(tensor_);
  tensor_ = nullptr;
}

void ViewKernelBackendTask::Run() {
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeBackendTask,
                                     std::string("ViewKernel"), false, false, task_id_);
  run_func_(op_run_info_, task_type_);
  op_run_info_ = nullptr;
}
}  // namespace pynative
}  // namespace mindspore
