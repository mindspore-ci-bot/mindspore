/**
 * Copyright 2023-2024 Huawei Technologies Co., Ltd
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

#include "include/runtime/pipeline/async_rqueue.h"

#include <algorithm>
#include <stdexcept>
#include <utility>
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
#include "include/utils/signal_util.h"
#endif
#include "include/runtime/utils/runtime_conf/thread_bind_core.h"
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "include/runtime/hardware_abstract/device_context/device_context.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "utils/flags.h"
#include "utils/log_adapter.h"
#include "utils/ms_exception.h"
#include "tools/profiler/profiler.h"

namespace mindspore {
namespace runtime {
namespace {
constexpr size_t kThreadNameThreshold = 15;
constexpr auto kMsDevHostBlockingRun = "MS_DEV_HOST_BLOCKING_RUN";
}  // namespace

thread_local kThreadWaitLevel current_level_{kThreadWaitLevel::kLevelUnknown};

AsyncRQueue::~AsyncRQueue() {
  try {
    WorkerJoin();
  } catch (const std::exception &e) {
    MS_LOG(INFO) << "WorkerJoin failed, error msg:" << e.what();
  }
}

void AsyncRQueue::SetThreadName() const {
// Set thread name for gdb debug
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  (void)pthread_setname_np(pthread_self(), name_.substr(0, kThreadNameThreshold).c_str());
#endif
}

void AsyncRQueue::BindCoreForThread() {
  auto &bind_core_manager = ThreadBindCore::GetInstance();
  if (!bind_core_manager.is_enable_thread_bind_core_) {
    return;
  }

  // Bind core for pynative pipeline thread.
  const auto &core_list = bind_core_manager.get_thread_bind_core_list(kBindCoreModule::kPYNATIVE);
  if (core_list.empty()) {
    MS_LOG(WARNING) << "Failed to bind thread core as no available core assigned to Pynative threads.";
  } else {
    if (const auto it = thread_to_core_idx.find(name_); it != thread_to_core_idx.end()) {
      bind_core_manager.bind_thread_core({core_list[it->second]});
      return;
    }
  }

  // Bind core for runtime batch launch thread.
  auto runtime_conf_instance = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf_instance);
  if (!runtime_conf_instance->IsKernelLaunchGroupConfigured()) {
    return;
  }

  uint32_t group_launch_thread_num = runtime_conf_instance->group_launch_thread_num();
  std::map<std::string, int> batch_launch_thread_to_core_idx;
  const std::string kBatchLaunch = "batch_launch_";
  for (uint32_t i = 0; i < group_launch_thread_num; i++) {
    batch_launch_thread_to_core_idx.emplace((kBatchLaunch + std::to_string(i)), i);
  }

  auto iter = batch_launch_thread_to_core_idx.find(name_);
  if (iter == batch_launch_thread_to_core_idx.end()) {
    return;
  }

  const auto &batch_launch_core_list = bind_core_manager.get_thread_bind_core_list(kBindCoreModule::kBATCHLAUNCH);
  if (batch_launch_core_list.empty()) {
    MS_LOG(WARNING) << "Failed to bind thread core as no available core assigned to batch launch threads.";
  } else {
    auto bind_code_index = iter->second;
    std::vector<int> cpu_list = {batch_launch_core_list[bind_code_index]};
    bind_core_manager.bind_thread_core(cpu_list);
    MS_LOG(INFO) << "The thread: " << name_ << " bind core : " << cpu_list;
  }
}

bool AsyncRQueue::EnableParallelDispatch() const {
  if (wait_level_ != kThreadWaitLevel::kLevelBackend || !ParallelDispatchCapability()) {
    return false;
  }
  auto runtime_conf = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf);
  return runtime_conf->pynative_dispatch_opt_enabled();
}

size_t AsyncRQueue::GetParallelWindowSize() const {
  auto runtime_conf = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf);
  return std::max<size_t>(1, runtime_conf->pynative_dispatch_window_size());
}

size_t AsyncRQueue::GetParallelStreamLaneCount() const {
  auto runtime_conf = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf);
  const auto configured_lanes = runtime_conf->pynative_dispatch_parallel_workers();
  if (configured_lanes > 0) {
    return std::max<size_t>(1, std::min<size_t>(3, configured_lanes));
  }

  size_t cpu_num = std::thread::hardware_concurrency();
  if (cpu_num < 8) {
    return 1;
  }
  if (cpu_num < 16) {
    return 2;
  }
  return 3;
}

bool AsyncRQueue::IsTaskHasSideEffect(const AsyncTaskPtr &task) const {
  auto pyboost_task = std::dynamic_pointer_cast<PyBoostDeviceTask>(task);
  if (pyboost_task != nullptr) {
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    return !dispatch_meta.is_mint_api || dispatch_meta.has_side_effect || dispatch_meta.has_inplace_or_view ||
           dispatch_meta.has_unknown_risk;
  }

  auto device_task = std::dynamic_pointer_cast<DeviceOpRunTask>(task);
  if (device_task == nullptr || device_task->context() == nullptr) {
    return true;
  }
  const auto &op_run_info = device_task->context()->op_run_info();
  if (op_run_info == nullptr || op_run_info->op_prim == nullptr) {
    return true;
  }
  const auto &prim = op_run_info->op_prim;
  if (prim->inplace_prim() || prim->graph_view_prim()) {
    return true;
  }
  if (prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) ||
      prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN)) {
    return true;
  }
  return false;
}

AsyncRQueue::ResourceId AsyncRQueue::GetTensorResourceId(const tensor::TensorPtr &tensor) const {
  if (tensor == nullptr) {
    return 0;
  }
  // Tensor id is monotonic and stable across memory address reuse.
  return static_cast<ResourceId>(tensor->id());
}

void AsyncRQueue::CollectValueResourceIds(const ValuePtr &value, std::unordered_set<ResourceId> *resources) const {
  MS_EXCEPTION_IF_NULL(resources);
  if (value == nullptr) {
    return;
  }
  if (value->isa<tensor::Tensor>()) {
    auto resource_id = GetTensorResourceId(value->cast<tensor::TensorPtr>());
    if (resource_id != 0) {
      (void)resources->insert(resource_id);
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

bool AsyncRQueue::BuildTaskResourceSignature(const AsyncTaskPtr &task, TaskResourceAccess *resource_access) const {
  MS_EXCEPTION_IF_NULL(resource_access);
  resource_access->read_resources.clear();
  resource_access->write_resources.clear();

  auto pyboost_task = std::dynamic_pointer_cast<PyBoostDeviceTask>(task);
  if (pyboost_task != nullptr) {
    const auto &dispatch_meta = pyboost_task->dispatch_meta();
    if (!dispatch_meta.is_mint_api || !dispatch_meta.has_valid_resources) {
      return false;
    }
    resource_access->read_resources = dispatch_meta.read_resources;
    resource_access->write_resources = dispatch_meta.write_resources;
    return !resource_access->read_resources.empty() || !resource_access->write_resources.empty();
  }

  auto device_task = std::dynamic_pointer_cast<DeviceOpRunTask>(task);
  if (device_task == nullptr || device_task->context() == nullptr) {
    return false;
  }
  const auto &op_run_info = device_task->context()->op_run_info();
  if (op_run_info == nullptr) {
    return false;
  }
  const auto &base_op_info = op_run_info->base_op_run_info;
  for (const auto &input_value : base_op_info.expanded_input_values) {
    CollectValueResourceIds(input_value, &resource_access->read_resources);
  }
  if (base_op_info.output_tensors.empty()) {
    return false;
  }
  for (const auto &output_tensor : base_op_info.output_tensors) {
    auto resource_id = GetTensorResourceId(output_tensor);
    if (resource_id != 0) {
      (void)resource_access->write_resources.insert(resource_id);
    }
  }
  return !resource_access->read_resources.empty() || !resource_access->write_resources.empty();
}

bool AsyncRQueue::IsParallelDispatchCandidate(const AsyncTaskPtr &task, TaskResourceAccess *resource_access) const {
  // Mint-only rollout: backend parallel dispatch is applied to mint-tagged PyBoost tasks only.
  if (task == nullptr || task->task_type() != kPyBoostOpTask ||
      std::dynamic_pointer_cast<PyBoostDeviceTask>(task) == nullptr) {
    return false;
  }
  if (IsTaskHasSideEffect(task)) {
    return false;
  }
  return BuildTaskResourceSignature(task, resource_access);
}

bool AsyncRQueue::HasResourceConflict(const TaskResourceAccess &first, const TaskResourceAccess &second) const {
  auto has_intersection = [](const std::unordered_set<ResourceId> &lhs, const std::unordered_set<ResourceId> &rhs) {
    for (const auto &id : lhs) {
      if (rhs.count(id) != 0) {
        return true;
      }
    }
    return false;
  };
  return has_intersection(first.write_resources, second.write_resources) ||
         has_intersection(first.write_resources, second.read_resources) ||
         has_intersection(first.read_resources, second.write_resources);
}

size_t AsyncRQueue::AssignStreamForTask(
  const TaskResourceAccess &resource_access, const std::vector<std::pair<TaskResourceAccess, size_t>> &assigned_tasks) {
  // Conservative policy: if this task conflicts with any earlier task in the window,
  // keep it on the default stream.
  for (const auto &assigned_task : assigned_tasks) {
    if (HasResourceConflict(resource_access, assigned_task.first)) {
      return default_stream_id_;
    }
  }

  if (extra_stream_ids_.empty()) {
    return default_stream_id_;
  }

  const auto stream_id = extra_stream_ids_[next_extra_stream_index_ % extra_stream_ids_.size()];
  next_extra_stream_index_++;
  return stream_id;
}

void AsyncRQueue::EnsureStreamsCreated(const AsyncTaskPtr &task) {
  if (streams_initialized_) {
    return;
  }
  streams_initialized_ = true;

  auto device_task = std::dynamic_pointer_cast<DeviceOpRunTask>(task);
  if (device_task != nullptr && device_task->context() != nullptr) {
    const auto &op_run_info = device_task->context()->op_run_info();
    if (op_run_info == nullptr) {
      return;
    }
    const auto *device_context = device_task->context()->device_context();
    if (device_context == nullptr || device_context->device_res_manager_ == nullptr) {
      return;
    }
    stream_owner_device_context_ = device_context;
    destroy_stream_func_ = [device_context](size_t stream_id) {
      (void)device_context->device_res_manager_->DestroyStream(stream_id);
    };
    default_stream_id_ = op_run_info->base_op_run_info.stream_id;
    if (default_stream_id_ == 0) {
      default_stream_id_ = device_context->device_res_manager_->GetCurrentStreamId();
    }

    const auto stream_lane_count = GetParallelStreamLaneCount();
    if (stream_lane_count <= 1) {
      return;
    }
    const auto extra_stream_count = stream_lane_count - 1;
    extra_stream_ids_.reserve(extra_stream_count);
    for (size_t i = 0; i < extra_stream_count; ++i) {
      size_t stream_id = 0;
      if (device_context->device_res_manager_->CreateStream(&stream_id)) {
        extra_stream_ids_.push_back(stream_id);
      }
    }
    return;
  }

  auto pyboost_task = std::dynamic_pointer_cast<PyBoostDeviceTask>(task);
  if (pyboost_task == nullptr) {
    return;
  }
  const auto &dispatch_meta = pyboost_task->dispatch_meta();
  if (dispatch_meta.current_stream_id_func == nullptr || dispatch_meta.create_stream_func == nullptr) {
    return;
  }
  stream_owner_device_context_ = nullptr;
  destroy_stream_func_ = dispatch_meta.destroy_stream_func;
  default_stream_id_ = dispatch_meta.current_stream_id_func();
  const auto stream_lane_count = GetParallelStreamLaneCount();
  if (stream_lane_count <= 1) {
    return;
  }
  const auto extra_stream_count = stream_lane_count - 1;
  extra_stream_ids_.reserve(extra_stream_count);
  for (size_t i = 0; i < extra_stream_count; ++i) {
    size_t stream_id = 0;
    if (dispatch_meta.create_stream_func(&stream_id)) {
      extra_stream_ids_.push_back(stream_id);
    }
  }
}

void AsyncRQueue::OverrideTaskStreamId(const AsyncTaskPtr &task, size_t stream_id) const {
  auto pyboost_task = std::dynamic_pointer_cast<PyBoostDeviceTask>(task);
  if (pyboost_task != nullptr) {
    pyboost_task->OverrideStreamId(stream_id);
    return;
  }

  auto device_task = std::dynamic_pointer_cast<DeviceOpRunTask>(task);
  if (device_task == nullptr || device_task->context() == nullptr) {
    return;
  }
  const auto &op_run_info = device_task->context()->op_run_info();
  if (op_run_info == nullptr) {
    return;
  }
  op_run_info->base_op_run_info.stream_id = stream_id;
}

void AsyncRQueue::SetTaskExceptionForBatch(const std::vector<PendingTask> &batch, size_t start_index,
                                           const std::exception_ptr &e_ptr) const {
  for (size_t i = start_index; i < batch.size(); ++i) {
    if (batch[i].task != nullptr) {
      batch[i].task->SetException(e_ptr);
    }
  }
}

bool AsyncRQueue::ScheduleWithStreams(const std::vector<PendingTask> &batch) {
  if (batch.empty()) {
    return true;
  }

  EnsureStreamsCreated(batch.front().task);

  std::vector<std::pair<TaskResourceAccess, size_t>> assigned_tasks;
  assigned_tasks.reserve(batch.size());
  for (const auto &pending_task : batch) {
    auto stream_id = AssignStreamForTask(pending_task.resource_access, assigned_tasks);
    assigned_tasks.emplace_back(pending_task.resource_access, stream_id);
  }

  for (size_t i = 0; i < batch.size(); ++i) {
    OverrideTaskStreamId(batch[i].task, assigned_tasks[i].second);
    try {
      batch[i].task->Run();
    } catch (...) {
      auto e_ptr = std::current_exception();
      SetTaskExceptionForBatch(batch, i + 1, e_ptr);
      throw;
    }
  }
  return true;
}

bool AsyncRQueue::ProcessTaskBatch(const AsyncTaskPtr &task) {
  if (!EnableParallelDispatch()) {
    return false;
  }

  TaskResourceAccess resource_access;
  if (!IsParallelDispatchCandidate(task, &resource_access)) {
    return false;
  }

  std::vector<PendingTask> batch;
  batch.reserve(GetParallelWindowSize());
  batch.emplace_back(PendingTask{task, std::move(resource_access)});
  tasks_queue_->Dequeue();

  while (!tasks_queue_->IsEmpty() && batch.size() < GetParallelWindowSize()) {
    const auto &next_task = tasks_queue_->Head();
    if (next_task == nullptr || next_task->task_type() == kExitTask) {
      break;
    }
    TaskResourceAccess next_access;
    if (!IsParallelDispatchCandidate(next_task, &next_access)) {
      // Non-candidate backend task is a fence.
      break;
    }
    batch.emplace_back(PendingTask{next_task, std::move(next_access)});
    tasks_queue_->Dequeue();
  }

  (void)ScheduleWithStreams(batch);
  return true;
}

void AsyncRQueue::WorkerLoop() {
#if !defined(_WIN32) && !defined(_WIN64) && !defined(__APPLE__)
  // cppcheck-suppress unreadVariable
  SignalGuard sig([](int, siginfo_t *, void *) {
    int this_pid = getpid();
    (void)kill(this_pid, SIGTERM);
  });
#endif

  // Thread init.
  SetThreadName();
  runtime::ProfilerAnalyzer::GetInstance().SetThreadIdToName(std::this_thread::get_id(), name_);
  {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    thread_id_to_wait_level_[std::this_thread::get_id()] = wait_level_;
  }

  BindCoreForThread();

  while (true) {
    std::shared_ptr<AsyncTask> task = tasks_queue_->Head();
    MS_LOG(DEBUG) << "Get task";
    MS_EXCEPTION_IF_NULL(task);

    if (task->task_type() == kExitTask) {
      tasks_queue_->Dequeue();
      MS_LOG(DEBUG) << "Thread exit";
      return;
    }

    running_task_num_.fetch_add(1, std::memory_order_acq_rel);
    struct RunningGuard {
      explicit RunningGuard(std::atomic<size_t> *counter) : counter_(counter) {}
      ~RunningGuard() { counter_->fetch_sub(1, std::memory_order_acq_rel); }
      std::atomic<size_t> *counter_{nullptr};
    } running_guard(&running_task_num_);

    try {
      if (!ProcessTaskBatch(task)) {
        task->Run();
        tasks_queue_->Dequeue();
      }
    } catch (const std::exception &e) {
      MS_LOG(INFO) << "Run task failed, error msg:" << e.what();
      MsException::Instance().SetException();
      auto e_ptr = std::current_exception();
      while (!tasks_queue_->IsEmpty()) {
        auto &queued_task = tasks_queue_->Head();
        if (queued_task->task_type() == kExitTask) {
          break;
        }
        queued_task->SetException(e_ptr);
        tasks_queue_->Dequeue();
      }
    } catch (...) {
      MS_LOG(INFO) << "Run task failed.";
      MsException::Instance().SetException();
      auto e_ptr = std::current_exception();
      while (!tasks_queue_->IsEmpty()) {
        auto &queued_task = tasks_queue_->Head();
        if (queued_task->task_type() == kExitTask) {
          break;
        }
        queued_task->SetException(e_ptr);
        tasks_queue_->Dequeue();
      }
    }
  }
}

void AsyncRQueue::Push(const AsyncTaskPtr &task) {
  static bool blocking_run = common::GetEnv(kMsDevHostBlockingRun) == "1";
  if (blocking_run || disable_multi_thread_) {
    task->Run();
    return;
  }
  if (worker_ == nullptr) {
    worker_ = std::make_unique<std::thread>([this]() { WorkerLoop(); });
  }

  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }

  if (current_level_ >= wait_level_) {
    MS_LOG(EXCEPTION) << "Cannot push task from thread " << current_level_ << " to queue " << wait_level_;
  }
  tasks_queue_->Enqueue(task);
}

bool AsyncRQueue::CanPush() const {
  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }
  return current_level_ < wait_level_;
}

void AsyncRQueue::Wait() {
  if (worker_ == nullptr) {
    return;
  }
  if (current_level_ == kThreadWaitLevel::kLevelUnknown) {
    // cppcheck-suppress unreadVariable
    std::unique_lock<std::mutex> lock(level_mutex_);
    current_level_ = thread_id_to_wait_level_[std::this_thread::get_id()];
  }

  if (current_level_ >= wait_level_) {
    MS_LOG(DEBUG) << "No need to wait, current level " << current_level_ << " AsyncQueue name " << name_;
    // Only need to wait the low level thread.
    return;
  }

  runtime::ProfilerRecorder profiler(runtime::ProfilerModule::kPynative, runtime::ProfilerEvent::kWait, name_, false,
                                     false);

  MS_LOG(DEBUG) << "Start to wait thread " << name_;
  while (!tasks_queue_->IsEmpty() || running_task_num_.load(std::memory_order_acquire) != 0) {
  }
  MsException::Instance().CheckException();
  MS_LOG(DEBUG) << "End to wait thread " << name_;
}

bool AsyncRQueue::Empty() {
  return tasks_queue_->IsEmpty() && (running_task_num_.load(std::memory_order_acquire) == 0);
}

void AsyncRQueue::Clear() {
  {
    if (Empty()) {
      return;
    }
    ClearTaskWithException();

    // Avoid to push task after WorkerJoin.
    if (worker_ != nullptr && worker_->joinable()) {
      auto task = std::make_shared<WaitTask>();
      tasks_queue_->Enqueue(task);
    }
  }
  // There is still one task in progress
  Wait();
}

void AsyncRQueue::Reset() {
  if (Empty()) {
    return;
  }
  ClearTaskWithException();
  MS_LOG(DEBUG) << "Reset AsyncQueue";
}

void AsyncRQueue::ClearTaskWithException() {
  auto e_ptr = std::make_exception_ptr(std::runtime_error("Clean up tasks that are not yet running"));
  while (!tasks_queue_->IsEmpty()) {
    auto &task = tasks_queue_->Head();
    task->SetException(e_ptr);
    tasks_queue_->Dequeue();
  }
}

void AsyncRQueue::DestroyCreatedStreams() {
  if (!streams_initialized_) {
    return;
  }

  if (destroy_stream_func_ != nullptr) {
    for (auto stream_id : extra_stream_ids_) {
      destroy_stream_func_(stream_id);
    }
  } else if (stream_owner_device_context_ != nullptr && stream_owner_device_context_->device_res_manager_ != nullptr) {
    for (auto stream_id : extra_stream_ids_) {
      (void)stream_owner_device_context_->device_res_manager_->DestroyStream(stream_id);
    }
  }
  extra_stream_ids_.clear();
  default_stream_id_ = 0;
  next_extra_stream_index_ = 0;
  stream_owner_device_context_ = nullptr;
  destroy_stream_func_ = nullptr;
  streams_initialized_ = false;
}

void AsyncRQueue::WorkerJoin() {
  try {
    if (worker_ == nullptr) {
      return;
    }
    // Avoid worker thread join itself which will cause deadlock
    if (worker_->joinable() && worker_->get_id() != std::this_thread::get_id()) {
      {
        auto task = std::make_shared<ExitTask>();
        tasks_queue_->Enqueue(task);
        MS_LOG(DEBUG) << "Push exit task and notify all";
      }
      worker_->join();
      worker_ = nullptr;
      DestroyCreatedStreams();
      MS_LOG(DEBUG) << "Worker join finish";
      MsException::Instance().CheckException();
    }
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "WorkerJoin failed: " << e.what();
  } catch (...) {
    MS_LOG(ERROR) << "WorkerJoin failed";
  }
}

void AsyncRQueue::ChildAfterForkPre() {
  thread_id_to_wait_level_.clear();
  current_level_ = kThreadWaitLevel::kLevelUnknown;
}

void AsyncRQueue::ChildAfterFork() {
  MS_LOG(DEBUG) << "AsyncQueue " << name_ << " reinitialize after fork";
  if (worker_ != nullptr) {
    MS_LOG(DEBUG) << "Release and recreate worker_.";
    (void)worker_.release();
    worker_ = nullptr;
  }
  tasks_queue_ = std::make_unique<RingQueue<AsyncTaskPtr, kQueueCapacity>>();
  running_task_num_.store(0, std::memory_order_release);
  DestroyCreatedStreams();
  MS_LOG(DEBUG) << "AsyncQueue " << name_ << " reinitialize after fork done.";
}

void AsyncRQueue::ParentBeforeFork() {
  WorkerJoin();
  if (worker_ != nullptr) {
    (void)worker_.release();
    worker_ = nullptr;
  }
  tasks_queue_ = std::make_unique<RingQueue<AsyncTaskPtr, kQueueCapacity>>();
  running_task_num_.store(0, std::memory_order_release);
  DestroyCreatedStreams();
}

void AsyncRQueue::SetSpin(bool spin) {
  tasks_queue_->set_spin(spin);
  MS_LOG(INFO) << "Thread " << name_ << " is set spin to " << spin;
}
}  // namespace runtime
}  // namespace mindspore
