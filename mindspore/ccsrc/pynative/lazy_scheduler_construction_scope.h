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
#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_CONSTRUCTION_SCOPE_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_CONSTRUCTION_SCOPE_H_

#include "include/utils/visible.h"

namespace mindspore::pynative {
// Metadata-only, inference-only construction on privately owned Tensor/view
// descriptors. No live frontend/backend/launch/bprop queue may be a sink.
class PYNATIVE_EXPORT DetachedConstructionScope {
 public:
  DetachedConstructionScope();
  ~DetachedConstructionScope();
  DetachedConstructionScope(const DetachedConstructionScope &) = delete;
  DetachedConstructionScope &operator=(const DetachedConstructionScope &) = delete;
};

PYNATIVE_EXPORT bool IsDetachedConstructionActive();
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_CONSTRUCTION_SCOPE_H_
