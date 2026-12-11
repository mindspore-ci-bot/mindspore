/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CCSRC_INCLUDE_UTILS_PYNATIVE_GRAD_PY_OBJECT_H_
#define MINDSPORE_CCSRC_INCLUDE_UTILS_PYNATIVE_GRAD_PY_OBJECT_H_
#include <memory>
#include <utility>
#include "include/utils/tensor_py.h"

namespace mindspore {
namespace tensor {
struct GradPyObject {
  TensorPtr tensor;
  // TensorPyUserData releases its Python reference while holding the GIL.
  TensorPyUserData source;

  void operator()(Tensor *) const {}
};

inline TensorPtr PreserveGradPyObject(const TensorPtr &grad, const py::object &source) {
  // Retain the wrapper in the gradient shared_ptr's control block, not in
  // Tensor user_data. The wrapper's Tensor does not own this control block,
  // and data/storage mutations still affect the exact original Tensor.
  GradPyObject holder{grad, {}};
  holder.source.obj = source;
  return TensorPtr(grad.get(), std::move(holder));
}

inline PyObject *GetGradPyObject(const TensorPtr &grad) {
  // A newly computed/replaced gradient has a different control block, so it
  // cannot accidentally return a Python wrapper belonging to an old value.
  const auto holder = std::get_deleter<GradPyObject>(grad);
  if (holder != nullptr) {
    auto result = holder->source.obj;
    // Subclass initialization may rebind the wrapper to a different Tensor.
    if (ConvertPyObjectToTensor(result.ptr()).get() != grad.get()) {
      return nullptr;
    }
    result.inc_ref();
    return result.ptr();
  }
  return nullptr;
}
}  // namespace tensor
}  // namespace mindspore
#endif
