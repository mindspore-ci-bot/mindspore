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
#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMINT_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMINT_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "pybind11/pybind11.h"
#include "mindapi/base/shape_vector.h"
#include "include/utils/visible.h"
#include "ir/value.h"
#include "ir/scalar.h"
#include "include/utils/stub_tensor.h"

namespace mindspore::pynative {
// Python constructs these expressions from actual shape arithmetic, not by
// matching the concrete input/output extents of an observed operator.
class PYNATIVE_EXPORT ReplaySymIntExpr {
 public:
  explicit ReplaySymIntExpr(const pybind11::tuple &records);
  int64_t Evaluate(const std::unordered_map<uint64_t, ShapeVector> &shapes) const;
  bool is_bool() const { return is_bool_; }
  size_t size() const { return nodes_.size(); }
  std::vector<uint64_t> resources() const;

 private:
  enum class Op : uint8_t { kConstant, kSymbol, kAdd, kSub, kMul, kFloorDiv, kMod, kEq, kNe, kLt, kLe, kGt, kGe };
  struct Node {
    int64_t EvaluateBinary(int64_t left, int64_t right) const;
    Op op{Op::kConstant};
    int64_t value{0};
    uint64_t resource{0};
    size_t dimension{0};
    size_t rank{0};
    size_t lhs{0};
    size_t rhs{0};
  };
  std::vector<Node> nodes_{};
  bool is_bool_{false};
};

struct ReplaySymIntSource {
  std::weak_ptr<tensor::Tensor> tensor;
  stub::StubNodePtr stub;
  ShapeVector Shape() const;
};

class PYNATIVE_EXPORT ReplaySymIntBindings {
 public:
  using Sources = std::unordered_map<uint64_t, std::shared_ptr<ReplaySymIntSource>>;
  struct Slot {
    size_t component;
    ReplaySymIntExpr expression;
    int64_t captured_value;
  };
  void Add(size_t argument, size_t component, ReplaySymIntExpr expression, int64_t captured_value,
           const Sources &sources);
  bool Has(size_t index) const { return arguments_.count(index) != 0; }
  bool empty() const { return arguments_.empty(); }
  void ValidateIndices(const std::vector<size_t> &supported) const;
  const Sources &sources() const { return sources_; }
  std::shared_ptr<ReplaySymIntBindings> WithSources(const Sources &sources) const;
  bool MatchesCapturedValues(const std::unordered_map<uint64_t, ShapeVector> &shapes) const;
  int64_t Resolve(size_t index, int64_t original) const;
  std::vector<int64_t> Resolve(size_t index, const std::vector<int64_t> &original) const;
  Int64ImmPtr Resolve(size_t index, const Int64ImmPtr &original) const;
  ScalarPtr Resolve(size_t index, const ScalarPtr &original) const;
  ValueTuplePtr Resolve(size_t index, const ValueTuplePtr &original) const;
  template <typename T>
  std::optional<T> Resolve(size_t index, const std::optional<T> &original) const {
    return original.has_value() ? std::make_optional(Resolve(index, *original)) : std::nullopt;
  }

 private:
  std::unordered_map<uint64_t, ShapeVector> Shapes() const;
  std::unordered_map<size_t, std::vector<Slot>> arguments_;
  Sources sources_;
};

PYNATIVE_EXPORT void RegisterReplaySymIntType(const pybind11::object &type);
PYNATIVE_EXPORT bool IsReplaySymInt(PyObject *value);
PYNATIVE_EXPORT int64_t ReplaySymIntHint(PyObject *value);

class PYNATIVE_EXPORT ReplaySymIntArgScope {
 public:
  explicit ReplaySymIntArgScope(PyObject *arguments);
  explicit ReplaySymIntArgScope(const std::vector<PyObject *> &arguments);
  ~ReplaySymIntArgScope();
  static std::shared_ptr<ReplaySymIntBindings> Take();
  static bool HasBindings();

 private:
  void Initialize(const std::vector<PyObject *> &arguments);
  ReplaySymIntArgScope *previous_{nullptr};
  std::shared_ptr<ReplaySymIntBindings> bindings_{nullptr};
};

template <typename T>
T ResolveReplaySymIntArg(const std::shared_ptr<ReplaySymIntBindings> &bindings, size_t index, const T &original) {
  return bindings != nullptr && bindings->Has(index) ? bindings->Resolve(index, original) : original;
}
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SYMINT_H_
