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

#ifndef MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_FRONTEND_DISPATCH_OPT_QUEUE_H_
#define MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_FRONTEND_DISPATCH_OPT_QUEUE_H_

#include <string>
#include <vector>
#include <unordered_set>
#include <memory>
#include "include/runtime/pipeline/async_rqueue.h"
#include "include/utils/stub_tensor.h"

namespace mindspore {
namespace pynative {
class FrontendTask;
}  // namespace pynative
namespace runtime {
class RUNTIME_PIPELINE_EXPORT FrontendDispatchOptQueue : public AsyncRQueue {
 public:
  FrontendDispatchOptQueue(std::string name, kThreadWaitLevel wait_level)
      : AsyncRQueue(std::move(name), wait_level) {}
  ~FrontendDispatchOptQueue() override = default;

 protected:
  bool ProcessTaskBatch(const AsyncTaskPtr &task) override;

 private:
  using ResourceId = uint64_t;
  struct FrontendTaskMeta {
    std::unordered_set<ResourceId> input_stub_ids;
    std::unordered_set<ResourceId> output_stub_ids;
  };

  bool EnableFrontendParallelInfer() const;
  bool IsFrontendTaskInferCandidate(const std::shared_ptr<pynative::FrontendTask> &task,
                                    FrontendTaskMeta *task_meta) const;
  void CollectStubNodeIds(const ValuePtr &value, std::unordered_set<ResourceId> *stub_ids) const;
  void CollectOutputStubNodeIds(const stub::StubNodePtr &output_stub, std::unordered_set<ResourceId> *stub_ids) const;
  bool HasStubDependency(const std::unordered_set<ResourceId> &input_stub_ids,
                         const std::unordered_set<ResourceId> &produced_stub_ids) const;
  void RunInferTasksParallel(const std::vector<std::shared_ptr<pynative::FrontendTask>> &tasks) const;
};
}  // namespace runtime
}  // namespace mindspore

#endif  // MINDSPORE_MINDSPORE_CCSRC_RUNTIME_PIPELINE_FRONTEND_DISPATCH_OPT_QUEUE_H_
