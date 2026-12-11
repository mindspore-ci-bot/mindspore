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
#include <utility>
#include <vector>
#include "include/pynative/utils/pynative_execute.h"
#include "tools/profiler/profiler.h"

namespace mindspore {
namespace pynative {
#ifdef ENABLE_DYGE
namespace {
std::shared_ptr<LazySchedulerReplayHandle> CaptureCurrentLazySchedulerReplayHandle() {
  return PyNativeExecutor::GetCurrentLazySchedulerReplayHandle();
}
}  // namespace

#endif
PyboostTask::PyboostTask(std::function<void(const PyboostOpRunInfoPtr &op_run_info)> run_func,
                         PyboostOpRunInfoPtr op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      op_run_info_(std::move(op_run_info))
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

FrontendTask::FrontendTask(std::function<void(const FrontendOpRunInfoPtr &op_run_info)> run_func,
                           FrontendOpRunInfoPtr op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      op_run_info_(std::move(op_run_info))
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

PassthroughFrontendTask::PassthroughFrontendTask(std::function<void(void)> run_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func))
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

PassthroughFrontendTask::PassthroughFrontendTask(std::function<void(void)> run_func,
                                                 std::function<void()> set_exception_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      set_exception_func_(std::move(set_exception_func))
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

ViewPyboostPromiseTask::ViewPyboostPromiseTask(std::function<void(void)> run_func,
                                               std::function<void()> set_exception_func)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      set_exception_func_(std::move(set_exception_func))
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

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
      stream_id_(stream_id)
#ifdef ENABLE_DYGE
      ,
      lazy_scheduler_replay_handle_(CaptureCurrentLazySchedulerReplayHandle())
#endif
{
}

void PyboostTask::Run() {
#ifdef ENABLE_DYGE
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
#endif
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
#ifdef ENABLE_DYGE
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
#endif
  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kPyNativeFrontendTask,
                                     op_run_info_ != nullptr ? op_run_info_->base_op_run_info.op_name : "Others", false,
                                     false, task_id_);
  run_func_(op_run_info_);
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
#ifdef ENABLE_DYGE
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
#endif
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
#ifdef ENABLE_DYGE
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
#endif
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

#ifdef ENABLE_DYGE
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

CapturedLegacyReplayTask::CapturedLegacyReplayTask(std::function<void(const FrontendOpRunInfoPtr &)> run_func,
                                                   const FrontendOpRunInfoPtr &op_run_info)
    : AsyncTask(runtime::kFrontendTask),
      run_func_(std::move(run_func)),
      prototype_(std::make_shared<FrontendOpRunInfo>(*op_run_info)) {
  prototype_->op_grad_info = std::make_shared<OpGradInfo>(*op_run_info->op_grad_info);
  prototype_->op_grad_info->op_prim = op_run_info->op_grad_info->op_prim->Clone();
  prototype_->base_op_run_info.lazy_replay_capture_id = SIZE_MAX;
}

void CapturedLegacyReplayTask::Run() {
  auto info = std::make_shared<FrontendOpRunInfo>(*prototype_);
  info->op_grad_info = std::make_shared<OpGradInfo>(*prototype_->op_grad_info);
  if (prototype_->op_grad_info->op_prim->IsPythonPrim()) {
    pybind11::gil_scoped_acquire gil;
    info->op_grad_info->op_prim = prototype_->op_grad_info->op_prim->Clone();
  } else {
    info->op_grad_info->op_prim = prototype_->op_grad_info->op_prim->Clone();
  }
  // Tensor wrappers can keep their identity while their shape changes. Legacy
  // inference's id-keyed abstract cache is not a valid replay shape guard.
  PyNativeExecutor::GetInstance()->forward_executor()->ClearNodeAbsMap();
  run_func_(info);
  info->stub_output->SetValue(info->real_out);
}

void CapturedLegacyReplayTask::SetException(const std::exception_ptr &error) {
  if (prototype_->stub_output != nullptr) {
    prototype_->stub_output->SetException(error);
  }
}

#endif
void SliceOpFrontendTask::Run() {
#ifdef ENABLE_DYGE
  LazySchedulerReplayThreadContextGuard replay_context_guard(lazy_scheduler_replay_handle_);
#endif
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
