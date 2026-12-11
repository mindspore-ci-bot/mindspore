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

#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_DEVICE_TASK_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_DEVICE_TASK_H_

#include <memory>
#include <tuple>
#include <utility>
#include "include/pynative/utils/pyboost/op_runner.h"

namespace mindspore::kernel::pyboost {
#ifdef ENABLE_DYGE
PYBOOST_API bool IsTrainingReplayCaptureActive();
#endif

// Bind the actual launch operands once. During training capture the persistent
// task binds the same kernel to storage-free descriptors, outside the autograd tape.
template <typename Kernel, typename... Args>
void DispatchOpTask(const std::shared_ptr<OpRunner> &op, Kernel kernel, const Args &...args) {
  auto task = std::make_shared<runtime::PyBoostDeviceTask>([kernel, op, args...] { kernel(op, args...); });
#ifdef ENABLE_DYGE
  if (IsTrainingReplayCaptureActive()) {
    auto meta = PyBoostUtils::BuildDispatchMeta(
      op->primitive(), op->outputs(), op->device_context(), op->stream_id(),
      [op](size_t stream) { op->set_stream_id(stream); }, args...);
    if (PyBoostUtils::NeedCompactReplayTask(meta)) {
      const auto replay_op = PyBoostUtils::CloneReplayOp(op);
      std::apply(
        [&](const auto &...operands) {
          auto replay_meta = PyBoostUtils::BuildReplayDispatchMeta(meta, replay_op, operands...);
          if (replay_meta.backend_replay_supported) {
            task->set_dispatch_meta(std::move(meta));
            task->SetReplayRunFunc([kernel, replay_op, operands...] { kernel(replay_op, operands...); },
                                   std::move(replay_meta));
          }
        },
        PyBoostUtils::CloneReplayArguments(args...));
    }
  }
#endif
  PyBoostUtils::DispatchRun(task);
}
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_DEVICE_TASK_H_
