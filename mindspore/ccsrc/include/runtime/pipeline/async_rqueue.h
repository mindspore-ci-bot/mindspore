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

#ifndef MINDSPORE_CCSRC_INCLUDE_RUNTIME_PIPELINE_ASYNC_R_QUEUE_H_
#define MINDSPORE_CCSRC_INCLUDE_RUNTIME_PIPELINE_ASYNC_R_QUEUE_H_

#include <memory>
#include <thread>
#include <mutex>
#include <map>
#include <vector>
#include <string>
#include <atomic>
#include <cstdint>
#include <functional>
#include <unordered_set>
#include <unordered_map>
#include <utility>

#include "runtime/pipeline/visible.h"
#include "runtime/pipeline/task/task.h"
#include "ir/tensor.h"
#include "ir/value.h"
#include "runtime/pipeline/ring_queue.h"

namespace mindspore {
namespace device {
class DeviceContext;
}  // namespace device
namespace runtime {
class AsyncTask;
using AsyncTaskPtr = std::shared_ptr<AsyncTask>;

constexpr auto kQueueCapacity = 1024;
enum kThreadWaitLevel : int {
  kLevelUnknown = 0,
  kLevelPython,
  kLevelFrontend,
  kLevelGrad,
  kLevelBackend,
  kLevelDevice,
  kLevelStressDetect,
};

// Create a new thread to execute the tasks in the queue sequentially.
class RUNTIME_PIPELINE_EXPORT AsyncRQueue {
 public:
  explicit AsyncRQueue(std::string name, kThreadWaitLevel wait_level)
      : tasks_queue_(std::make_unique<RingQueue<AsyncTaskPtr, kQueueCapacity>>()),
        name_(std::move(name)),
        wait_level_(wait_level) {}
  virtual ~AsyncRQueue();

  // Add task to the end of the queue.
  virtual void Push(const AsyncTaskPtr &task);

  bool CanPush() const;

  // Wait for all async task finish executing.
  virtual void Wait();

  // Check if the queue is empty.
  virtual bool Empty();

  // clear tasks of queue, and wait last task.
  void Clear();

  // When an exception occurs, the state needs to be reset.
  void Reset();

  // Thread join before the process exit.
  virtual void WorkerJoin();

  // Reinit resources after fork occurs.
  virtual void ChildAfterFork();

  // Call once before all ChildAfterFork
  static void ChildAfterForkPre();

  virtual void ParentBeforeFork();

  bool Spin() { return tasks_queue_->spin(); }

  void SetSpin(bool spin);

  bool IsMultiThreadDisabled() const { return disable_multi_thread_; }

  void SetMultiThreadDisabled(bool disabled) { disable_multi_thread_ = disabled; }

 protected:
  void WorkerLoop();
  void SetThreadName() const;

  // Queue-level optimization capability hook.
  virtual bool ParallelDispatchCapability() const { return false; }
  // Allow derived queues to handle a batch and dequeue consumed tasks internally.
  virtual bool ProcessTaskBatch(const AsyncTaskPtr &task);

  size_t GetParallelWindowSize() const;
  std::unique_ptr<RingQueue<AsyncTaskPtr, kQueueCapacity>> tasks_queue_;

  std::unique_ptr<std::thread> worker_{nullptr};
  std::string name_;
  kThreadWaitLevel wait_level_;
  inline static std::unordered_map<std::thread::id, kThreadWaitLevel> thread_id_to_wait_level_;
  inline static std::mutex level_mutex_;

 private:
  using ResourceId = uint64_t;
  struct TaskResourceAccess {
    std::unordered_set<ResourceId> read_resources;
    std::unordered_set<ResourceId> write_resources;
  };

  struct PendingTask {
    AsyncTaskPtr task;
    TaskResourceAccess resource_access;
  };

  bool EnableParallelDispatch() const;
  bool IsParallelDispatchCandidate(const AsyncTaskPtr &task, TaskResourceAccess *resource_access) const;
  bool BuildTaskResourceSignature(const AsyncTaskPtr &task, TaskResourceAccess *resource_access) const;
  bool IsTaskHasSideEffect(const AsyncTaskPtr &task) const;
  ResourceId GetTensorResourceId(const tensor::TensorPtr &tensor) const;
  void CollectValueResourceIds(const ValuePtr &value, std::unordered_set<ResourceId> *resources) const;
  bool HasResourceConflict(const TaskResourceAccess &first, const TaskResourceAccess &second) const;

  bool ScheduleWithStreams(const std::vector<PendingTask> &batch);
  size_t AssignStreamForTask(const TaskResourceAccess &resource_access,
                             const std::vector<std::pair<TaskResourceAccess, size_t>> &assigned_tasks);
  size_t GetParallelStreamLaneCount() const;
  void EnsureStreamsCreated(const AsyncTaskPtr &task);
  void OverrideTaskStreamId(const AsyncTaskPtr &task, size_t stream_id) const;
  void DestroyCreatedStreams();
  void SetTaskExceptionForBatch(const std::vector<PendingTask> &batch, size_t start_index,
                                const std::exception_ptr &e_ptr) const;

  void ClearTaskWithException();

  void BindCoreForThread();

#if defined(__APPLE__)
  bool disable_multi_thread_{true};
#else
  bool disable_multi_thread_{false};
#endif
  std::atomic<size_t> running_task_num_{0};

  bool streams_initialized_{false};
  size_t default_stream_id_{0};
  std::vector<size_t> extra_stream_ids_;
  size_t next_extra_stream_index_{0};
  const device::DeviceContext *stream_owner_device_context_{nullptr};
  std::function<void(size_t)> destroy_stream_func_{nullptr};

  std::map<std::string, int> thread_to_core_idx = {
    {"frontend_queue", 0}, {"backend_queue", 1}, {"launch_queue", 2}, {"bprop_queue", 3}};
};
}  // namespace runtime
using AsyncRQueuePtr = std::unique_ptr<runtime::AsyncRQueue>;
}  // namespace mindspore

#endif  // MINDSPORE_CCSRC_INCLUDE_RUNTIME_PIPELINE_ASYNC_R_QUEUE_H_
