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

#ifndef MINDSPORE_CCSRC_PYNATIVE_REPLAY_TASK_H_
#define MINDSPORE_CCSRC_PYNATIVE_REPLAY_TASK_H_

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include "backend/ms_backend/runtime/graph_executor/kernel_capture/capture_graph.h"
#include "include/pynative/utils/runtime/task/device_task.h"
#include "runtime/pipeline/task/task.h"

namespace mindspore::pynative {
// Record a contiguous backend region on its first replay, then launch the
// recorded graph on subsequent replays. The scheduler owns shape, pointer,
// dependency and storage guards for the region.
class AclGraphReplayTask {
 public:
  // Type-safe wrapper around PyBoostDeviceTask or DeviceOpRunTask.
  struct BackendTaskRef {
    std::shared_ptr<runtime::PyBoostDeviceTask> pyboost;
    std::shared_ptr<runtime::DeviceOpRunTask> device_op;

    bool Run() {
      if (pyboost != nullptr) {
        pyboost->set_task_id(runtime::AsyncTask::MakeId());
        pyboost->PrepareForReplay();
        pyboost->Run();
        return true;
      } else if (device_op != nullptr) {
        auto clone = device_op->CloneForReplay();
        if (clone != nullptr) {
          clone->set_task_id(runtime::AsyncTask::MakeId());
          clone->PrepareForReplay();
          clone->Run();
          return true;
        }
      }
      return false;
    }
  };

  AclGraphReplayTask(CaptureGraphPtr capture_graph, uint32_t stream_id, std::vector<BackendTaskRef> tasks)
      : capture_graph_(std::move(capture_graph)), stream_id_(stream_id), tasks_(std::move(tasks)) {}

  bool Prepare() const { return capture_graph_ != nullptr; }
  bool Execute();
  bool is_recorded() const { return !first_replay_; }

  static std::shared_ptr<AclGraphReplayTask> BuildFromBackendSegment(std::vector<BackendTaskRef> tasks,
                                                                     uint32_t stream_id);

 private:
  CaptureGraphPtr capture_graph_;
  uint32_t stream_id_;
  std::vector<BackendTaskRef> tasks_;
  bool first_replay_{true};
};

}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PYNATIVE_REPLAY_TASK_H_
