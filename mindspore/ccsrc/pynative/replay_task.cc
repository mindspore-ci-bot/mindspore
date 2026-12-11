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

#include "pynative/replay_task.h"

#include <memory>
#include <utility>
#include <vector>
#include <algorithm>

#include "include/runtime/pipeline/pipeline.h"
#include "include/pynative/utils/runtime/op_runner.h"

namespace mindspore::pynative {

bool AclGraphReplayTask::Execute() {
  if (capture_graph_ == nullptr) {
    return false;
  }

  if (first_replay_) {
    // The Ascend driver enters recording mode.  Each backend task's kernel
    // launch is captured into the aclmdlRI model instead of executing.
    // After CaptureEnd, the model is compiled.  ExecuteCaptureGraph then
    // runs the entire model in a single command submission.
    if (!capture_graph_->CaptureBegin(stream_id_)) {
      return false;
    }
    for (auto &task_ref : tasks_) {
      if (!task_ref.Run()) {
        capture_graph_->CaptureEnd(stream_id_);
        return false;
      }
    }
    // PyBoost Device closures may enqueue their actual kernel launches on the
    // launch lane. Capture must remain active until those launches have
    // reached the Ascend stream.
    runtime::Pipeline::Get().launch_stage()->Wait();
    capture_graph_->CaptureEnd(stream_id_);
    first_replay_ = false;
  }

  // Execute the recorded graph.  On the first replay this is the initial
  // execution after recording; on subsequent replays this is a direct
  // aclmdlRIExecuteAsync call.
  capture_graph_->ExecuteCaptureGraph(stream_id_);
  return true;
}

std::shared_ptr<AclGraphReplayTask> AclGraphReplayTask::BuildFromBackendSegment(std::vector<BackendTaskRef> tasks,
                                                                                uint32_t stream_id) {
  if (tasks.empty()) {
    return nullptr;
  }
  if (std::any_of(tasks.begin(), tasks.end(),
                  [](const auto &task) { return task.pyboost == nullptr && task.device_op == nullptr; })) {
    return nullptr;
  }

  auto device_context = runtime::OpRunner::GetDeviceContext(device::DeviceType::kAscend);
  if (device_context == nullptr || device_context->device_res_manager_ == nullptr) {
    MS_LOG(WARNING) << "[LazySchedulerReplay] failed to get Ascend device context for aclgraph lowering";
    return nullptr;
  }
  auto capture_graph = device_context->device_res_manager_->CreateCaptureGraph();
  if (capture_graph == nullptr) {
    MS_LOG(WARNING) << "[LazySchedulerReplay] Ascend device resource manager did not create CaptureGraph";
    return nullptr;
  }

  return std::make_shared<AclGraphReplayTask>(std::move(capture_graph), stream_id, std::move(tasks));
}

}  // namespace mindspore::pynative
