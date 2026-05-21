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

#include "runtime/pipeline/frontend_dispatch_opt_queue.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <utility>
#include <vector>
#include "include/runtime/utils/runtime_conf/runtime_conf.h"
#include "include/utils/thread_pool.h"
#include "include/utils/stub_tensor.h"
#include "ops/op_def.h"
#include "ops/ops_frontend_func_impl.h"
#include "include/pynative/forward/pyboost/forward_task.h"
#include "utils/flags.h"

namespace mindspore {
namespace runtime {
namespace {
using FrontendTaskPtr = std::shared_ptr<pynative::FrontendTask>;

void SetExceptionForTasks(const std::vector<FrontendTaskPtr> &tasks, size_t start_idx, const std::exception_ptr &e_ptr) {
  for (size_t i = start_idx; i < tasks.size(); ++i) {
    if (tasks[i] != nullptr) {
      tasks[i]->SetException(e_ptr);
    }
  }
}
}  // namespace

bool FrontendDispatchOptQueue::EnableFrontendParallelInfer() const {
  auto runtime_conf = RuntimeConf::GetInstance();
  MS_EXCEPTION_IF_NULL(runtime_conf);
  return runtime_conf->pynative_dispatch_opt_enabled() && runtime_conf->pynative_frontend_parallel_infer_enabled();
}

void FrontendDispatchOptQueue::CollectStubNodeIds(const ValuePtr &value, std::unordered_set<ResourceId> *stub_ids) const {
  MS_EXCEPTION_IF_NULL(stub_ids);
  if (value == nullptr) {
    return;
  }
  if (value->isa<stub::StubNode>()) {
    auto stub_node = value->cast<stub::StubNodePtr>();
    CollectOutputStubNodeIds(stub_node, stub_ids);
    return;
  }
  if (value->isa<ValueSequence>()) {
    const auto &seq = value->cast<ValueSequencePtr>();
    MS_EXCEPTION_IF_NULL(seq);
    for (const auto &item : seq->value()) {
      CollectStubNodeIds(item, stub_ids);
    }
    return;
  }
  if (value->isa<ValueDictionary>()) {
    const auto &dict_value = value->cast<ValueDictionaryPtr>();
    MS_EXCEPTION_IF_NULL(dict_value);
    for (const auto &item : dict_value->value()) {
      CollectStubNodeIds(item.second, stub_ids);
    }
  }
}

void FrontendDispatchOptQueue::CollectOutputStubNodeIds(const stub::StubNodePtr &output_stub,
                                                        std::unordered_set<ResourceId> *stub_ids) const {
  MS_EXCEPTION_IF_NULL(stub_ids);
  if (output_stub == nullptr) {
    return;
  }
  std::vector<stub::StubNodePtr> flatten_nodes;
  stub::FlattenStubNode(output_stub, &flatten_nodes);
  for (const auto &node : flatten_nodes) {
    if (node != nullptr) {
      (void)stub_ids->insert(static_cast<ResourceId>(reinterpret_cast<uintptr_t>(node.get())));
    }
  }
}

bool FrontendDispatchOptQueue::HasStubDependency(const std::unordered_set<ResourceId> &input_stub_ids,
                                                 const std::unordered_set<ResourceId> &produced_stub_ids) const {
  for (const auto &stub_id : input_stub_ids) {
    if (produced_stub_ids.count(stub_id) != 0) {
      return true;
    }
  }
  return false;
}

bool FrontendDispatchOptQueue::IsFrontendTaskInferCandidate(const FrontendTaskPtr &task,
                                                            FrontendTaskMeta *task_meta) const {
  MS_EXCEPTION_IF_NULL(task_meta);
  task_meta->input_stub_ids.clear();
  task_meta->output_stub_ids.clear();

  if (task == nullptr) {
    return false;
  }
  if (!task->is_split_runnable()) {
    return false;
  }
  const auto &op_run_info = task->op_run_info();
  if (op_run_info == nullptr || op_run_info->op_grad_info == nullptr || op_run_info->op_grad_info->op_prim == nullptr) {
    return false;
  }

  const auto &prim = op_run_info->op_grad_info->op_prim;
  if (prim->inplace_prim() || prim->graph_view_prim()) {
    return false;
  }
  if (prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_MEM) || prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_IO) ||
      prim->HasAttr(GRAPH_FLAG_SIDE_EFFECT_HIDDEN)) {
    return false;
  }

  // Keep frontend parallel infer on pure-C++ infer paths only.
  const auto op_name = prim->name();
  if (ops::GetOpFrontendFuncImplPtr(op_name) == nullptr && ops::GetOpDef(op_name) == nullptr) {
    return false;
  }

  for (const auto &input_value : op_run_info->op_grad_info->input_value) {
    CollectStubNodeIds(input_value, &task_meta->input_stub_ids);
  }
  CollectOutputStubNodeIds(op_run_info->stub_output, &task_meta->output_stub_ids);
  return true;
}

void FrontendDispatchOptQueue::RunInferTasksParallel(const std::vector<FrontendTaskPtr> &tasks) const {
  if (tasks.empty()) {
    return;
  }

  std::atomic<bool> has_exception{false};
  std::vector<std::exception_ptr> exceptions(tasks.size(), nullptr);
  std::vector<common::Task> infer_tasks;
  infer_tasks.reserve(tasks.size());

  for (size_t i = 0; i < tasks.size(); ++i) {
    infer_tasks.emplace_back([&tasks, &has_exception, &exceptions, i]() {
      if (has_exception.load(std::memory_order_acquire)) {
        return common::SUCCESS;
      }
      try {
        tasks[i]->RunInferOnly();
      } catch (...) {
        exceptions[i] = std::current_exception();
        has_exception.store(true, std::memory_order_release);
        return common::FAIL;
      }
      return common::SUCCESS;
    });
  }

  (void)common::ThreadPool::GetInstance().SyncRun(infer_tasks);
  for (const auto &e_ptr : exceptions) {
    if (e_ptr != nullptr) {
      std::rethrow_exception(e_ptr);
    }
  }
}

bool FrontendDispatchOptQueue::ProcessTaskBatch(const AsyncTaskPtr &task) {
  if (!EnableFrontendParallelInfer()) {
    return AsyncRQueue::ProcessTaskBatch(task);
  }

  auto head_frontend_task = std::dynamic_pointer_cast<pynative::FrontendTask>(task);
  if (head_frontend_task == nullptr) {
    return false;
  }

  std::vector<FrontendTaskPtr> batch;
  batch.reserve(GetParallelWindowSize());
  while (!tasks_queue_->IsEmpty() && batch.size() < GetParallelWindowSize()) {
    const auto &next_task = tasks_queue_->Head();
    if (next_task == nullptr || next_task->task_type() == kExitTask) {
      break;
    }
    auto frontend_task = std::dynamic_pointer_cast<pynative::FrontendTask>(next_task);
    if (frontend_task == nullptr) {
      break;
    }
    batch.emplace_back(frontend_task);
    tasks_queue_->Dequeue();
  }

  if (batch.empty()) {
    return false;
  }

  size_t idx = 0;
  while (idx < batch.size()) {
    FrontendTaskMeta meta;
    if (!IsFrontendTaskInferCandidate(batch[idx], &meta)) {
      try {
        batch[idx]->Run();
      } catch (...) {
        auto e_ptr = std::current_exception();
        SetExceptionForTasks(batch, idx, e_ptr);
        throw;
      }
      ++idx;
      continue;
    }

    // Build a maximal contiguous independent infer group.
    std::vector<FrontendTaskPtr> infer_group;
    std::unordered_set<ResourceId> produced_stub_ids;
    size_t start_idx = idx;
    while (idx < batch.size()) {
      FrontendTaskMeta cur_meta;
      if (!IsFrontendTaskInferCandidate(batch[idx], &cur_meta) ||
          HasStubDependency(cur_meta.input_stub_ids, produced_stub_ids)) {
        break;
      }
      infer_group.emplace_back(batch[idx]);
      produced_stub_ids.insert(cur_meta.output_stub_ids.begin(), cur_meta.output_stub_ids.end());
      ++idx;
    }

    if (infer_group.empty()) {
      try {
        batch[idx]->Run();
      } catch (...) {
        auto e_ptr = std::current_exception();
        SetExceptionForTasks(batch, idx, e_ptr);
        throw;
      }
      ++idx;
      continue;
    }

    try {
      if (infer_group.size() > 1) {
        RunInferTasksParallel(infer_group);
      } else {
        infer_group[0]->RunInferOnly();
      }

      for (size_t i = 0; i < infer_group.size(); ++i) {
        infer_group[i]->RunDispatchOnly();
      }
    } catch (...) {
      auto e_ptr = std::current_exception();
      SetExceptionForTasks(batch, start_idx, e_ptr);
      throw;
    }
  }

  return true;
}
}  // namespace runtime
}  // namespace mindspore
