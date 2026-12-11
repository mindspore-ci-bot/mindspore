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
#ifndef MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_CAPTURE_H_
#define MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_CAPTURE_H_

#include <cstddef>
#include <memory>
#include "include/backend/visible.h"

namespace mindspore::runtime {
class PyBoostDeviceTask;
}

namespace mindspore::kernel::pyboost {
class CommHandle;
#ifdef ENABLE_DYGE
// Ordinary device-task capture supports gradients. This is NOT permission to
// re-enter an inference-only compact custom-forward recorder during autograd.
// Keep the executor's inline TLS implementation out of device plugin headers.
PYBOOST_API bool IsBackendReplayCaptureActive();
// Record at the caller's logical wait position. The caller must enqueue this
// task through its original frontend/backend path. Null means ordinary eager.
PYBOOST_API std::shared_ptr<runtime::PyBoostDeviceTask> CaptureCommWaitTask(
  const std::shared_ptr<CommHandle> &comm_handle, size_t stream_id);
#endif
}  // namespace mindspore::kernel::pyboost
#endif  // MINDSPORE_CCSRC_INCLUDE_PYNATIVE_UTILS_PYBOOST_REPLAY_CAPTURE_H_
