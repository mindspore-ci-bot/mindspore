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
#include "pynative/lazy_scheduler_symint.h"

#include <memory>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include "pynative/lazy_scheduler_replay.h"
#include "include/pynative/utils/pynative_execute.h"
#include "include/utils/pynative/py_parse.h"
#include "include/utils/tensor_py.h"
#include "include/utils/tensor_utils.h"

namespace mindspore::pynative {
namespace py = pybind11;
namespace {
int64_t EvaluatePythonDivision(int64_t left, int64_t right, bool modulo) {
  if (right == 0) {
    throw std::domain_error("SymInt division by zero");
  }
  if (left == std::numeric_limits<int64_t>::min() && right == -1) {
    if (modulo) {
      return 0;
    }
    throw std::overflow_error("SymInt division overflows int64");
  }
  const auto remainder = left % right;
  const bool round_down = remainder != 0 && ((remainder < 0) != (right < 0));
  // Python // floors toward -infinity, unlike C++ integer division.
  return !modulo ? left / right - (round_down ? 1 : 0) : remainder + (round_down ? right : 0);
}

thread_local ReplaySymIntArgScope *g_symint_scope = nullptr;
int64_t ReadInt(const py::handle &value) {
  if (!PyLong_CheckExact(value.ptr())) {
    throw py::type_error("SymInt records require exact Python integers");
  }
  const auto result = PyLong_AsLongLong(value.ptr());
  if (PyErr_Occurred()) {
    throw py::error_already_set();
  }
  return result;
}

size_t ReadIndex(const py::handle &value) {
  const auto index = ReadInt(value);
  if (index < 0) {
    throw py::value_error("SymInt record indices must be nonnegative");
  }
  return static_cast<size_t>(index);
}
}  // namespace

void RegisterReplaySymIntType(const py::object &type) {
  if (!PyType_Check(type.ptr())) {
    throw py::type_error("Expected the Python SymInt type");
  }
  py_parse::RegisterSymIntParser(reinterpret_cast<PyTypeObject *>(type.ptr()), ReplaySymIntHint);
}

bool IsReplaySymInt(PyObject *value) { return py_parse::IsSymInt(value); }

int64_t ReplaySymIntHint(PyObject *value) {
  if (!ReplaySymIntArgScope::HasBindings()) {
    // Outside a recognized operator boundary, concretization must record an
    // exact guard through __index__, never silently drop the expression.
    auto concrete = py::reinterpret_steal<py::object>(PyNumber_Index(value));
    if (!concrete) {
      throw py::error_already_set();
    }
    return ReadInt(concrete);
  }
  return ReadInt(py::reinterpret_borrow<py::object>(value).attr("_replay_hint")());
}

ShapeVector ReplaySymIntSource::Shape() const {
  auto current = tensor.lock();
  if (stub != nullptr) {
    std::vector<tensor::TensorPtr> outputs;
    tensor::FlattenOutputs(stub->WaitValue(), &outputs);
    if (outputs.size() != 1) {
      throw std::runtime_error("SymInt producer did not publish one Tensor");
    }
    current = outputs.front();
  }
  if (current == nullptr) {
    throw std::runtime_error("SymInt Tensor source expired");
  }
  return current->shape();
}

std::vector<uint64_t> ReplaySymIntExpr::resources() const {
  std::vector<uint64_t> result;
  for (const auto &node : nodes_) {
    if (node.op == Op::kSymbol && std::find(result.begin(), result.end(), node.resource) == result.end()) {
      result.push_back(node.resource);
    }
  }
  return result;
}

void ReplaySymIntBindings::Add(size_t argument, size_t component, ReplaySymIntExpr expression, int64_t captured_value,
                               const Sources &sources) {
  for (const auto resource : expression.resources()) {
    const auto iter = sources.find(resource);
    if (iter == sources.end()) {
      throw py::value_error("SymInt belongs to a different capture or has no registered Tensor source");
    }
    sources_.emplace(*iter);
  }
  arguments_[argument].push_back(Slot{component, std::move(expression), captured_value});
}

bool ReplaySymIntBindings::MatchesCapturedValues(const std::unordered_map<uint64_t, ShapeVector> &shapes) const {
  for (const auto &source : sources_) {
    if (shapes.count(source.first) == 0) return false;
  }
  try {
    for (const auto &argument : arguments_) {
      for (const auto &slot : argument.second) {
        if (slot.expression.Evaluate(shapes) != slot.captured_value) return false;
      }
    }
  } catch (const std::exception &) {
    // Invalid/rank-changing expressions must enter Frontend resolution (or
    // reject replay), never reuse a stale captured scalar kernel argument.
    return false;
  }
  return true;
}

std::shared_ptr<ReplaySymIntBindings> ReplaySymIntBindings::WithSources(const Sources &sources) const {
  auto result = std::make_shared<ReplaySymIntBindings>();
  result->arguments_ = arguments_;
  for (const auto &item : sources_) result->sources_.emplace(item.first, sources.at(item.first));
  return result;
}

std::unordered_map<uint64_t, ShapeVector> ReplaySymIntBindings::Shapes() const {
  std::unordered_map<uint64_t, ShapeVector> result;
  for (const auto &item : sources_) {
    result.emplace(item.first, item.second->Shape());
  }
  return result;
}

void ReplaySymIntBindings::ValidateIndices(const std::vector<size_t> &supported) const {
  for (const auto &item : arguments_) {
    if (std::find(supported.begin(), supported.end(), item.first) == supported.end()) {
      throw std::runtime_error("This operator argument cannot preserve SymInt expressions yet");
    }
  }
}

int64_t ReplaySymIntBindings::Resolve(size_t index, int64_t original) const {
  const auto iter = arguments_.find(index);
  if (iter == arguments_.end()) return original;
  if (iter->second.size() != 1 || iter->second.front().component != SIZE_MAX) {
    throw std::runtime_error("SymInt scalar/sequence argument mismatch");
  }
  return iter->second.front().expression.Evaluate(Shapes());
}

std::vector<int64_t> ReplaySymIntBindings::Resolve(size_t index, const std::vector<int64_t> &original) const {
  auto result = original;
  const auto shapes = Shapes();
  for (const auto &slot : arguments_.at(index)) {
    const auto component = slot.component == SIZE_MAX && result.size() == 1 ? 0 : slot.component;
    if (component >= result.size()) throw std::runtime_error("SymInt sequence argument changed size");
    result[component] = slot.expression.Evaluate(shapes);
  }
  return result;
}

Int64ImmPtr ReplaySymIntBindings::Resolve(size_t index, const Int64ImmPtr &original) const {
  return std::make_shared<Int64Imm>(Resolve(index, GetValue<int64_t>(original)));
}

ScalarPtr ReplaySymIntBindings::Resolve(size_t index, const ScalarPtr &original) const {
  return std::make_shared<Int64Imm>(Resolve(index, GetValue<int64_t>(original)));
}

ValueTuplePtr ReplaySymIntBindings::Resolve(size_t index, const ValueTuplePtr &original) const {
  std::vector<int64_t> values;
  for (const auto &value : original->value()) values.push_back(GetValue<int64_t>(value));
  const auto resolved = Resolve(index, values);
  std::vector<ValuePtr> output;
  for (const auto value : resolved) output.push_back(std::make_shared<Int64Imm>(value));
  return std::make_shared<ValueTuple>(std::move(output));
}

void ReplaySymIntArgScope::Initialize(const std::vector<PyObject *> &arguments) {
  const auto handle = PyNativeExecutor::GetCurrentLazySchedulerReplayHandle();
  if (handle != nullptr && handle->IsSymIntEnabled()) {
    auto bindings = std::make_shared<ReplaySymIntBindings>();
    for (size_t index = 0; index < arguments.size(); ++index) {
      const auto add = [&](PyObject *value, size_t component) {
        if (IsReplaySymInt(value)) {
          const auto symbolic = py::reinterpret_borrow<py::object>(value);
          const auto records = symbolic.attr("_replay_expression")().cast<py::tuple>();
          // Guard the actual hint accepted by typed argument conversion, not
          // a later re-evaluation after a source Tensor may have changed.
          const auto captured_value = ReadInt(symbolic.attr("_replay_hint")());
          bindings->Add(index, component, ReplaySymIntExpr(records), captured_value, handle->symint_sources());
        }
      };
      auto *arg = arguments[index];
      if (arg == nullptr) continue;
      if (PyTuple_Check(arg) || PyList_Check(arg)) {
        const auto count = PySequence_Size(arg);
        for (Py_ssize_t component = 0; component < count; ++component) {
          auto item = py::reinterpret_steal<py::object>(PySequence_GetItem(arg, component));
          add(item.ptr(), static_cast<size_t>(component));
        }
      } else {
        add(arg, SIZE_MAX);
      }
    }
    if (!bindings->empty()) bindings_ = std::move(bindings);
  }
  previous_ = g_symint_scope;
  g_symint_scope = this;
}

ReplaySymIntArgScope::ReplaySymIntArgScope(PyObject *arguments) {
  std::vector<PyObject *> values;
  const auto count = PySequence_Size(arguments);
  if (count < 0) throw py::error_already_set();
  for (Py_ssize_t i = 0; i < count; ++i) {
    values.push_back(PyTuple_Check(arguments) ? PyTuple_GetItem(arguments, i) : PyList_GetItem(arguments, i));
  }
  Initialize(values);
}

ReplaySymIntArgScope::ReplaySymIntArgScope(const std::vector<PyObject *> &arguments) { Initialize(arguments); }
ReplaySymIntArgScope::~ReplaySymIntArgScope() { g_symint_scope = previous_; }
std::shared_ptr<ReplaySymIntBindings> ReplaySymIntArgScope::Take() {
  return g_symint_scope == nullptr ? nullptr : std::exchange(g_symint_scope->bindings_, nullptr);
}
bool ReplaySymIntArgScope::HasBindings() { return g_symint_scope != nullptr && g_symint_scope->bindings_ != nullptr; }

ReplaySymIntExpr::ReplaySymIntExpr(const py::tuple &records) {
  static const std::unordered_map<std::string, Op> operations{
    {"add", Op::kAdd}, {"sub", Op::kSub}, {"mul", Op::kMul}, {"floordiv", Op::kFloorDiv},
    {"mod", Op::kMod}, {"eq", Op::kEq},   {"ne", Op::kNe},   {"lt", Op::kLt},
    {"le", Op::kLe},   {"gt", Op::kGt},   {"ge", Op::kGe}};
  if (records.empty()) {
    throw py::value_error("A SymInt expression cannot be empty");
  }
  nodes_.reserve(records.size());
  for (const auto &value : records) {
    if (!py::isinstance<py::tuple>(value)) {
      throw py::type_error("A SymInt record must be a tuple");
    }
    const auto record = py::reinterpret_borrow<py::tuple>(value);
    if (record.empty() || !py::isinstance<py::str>(record[0])) {
      throw py::value_error("A SymInt record must name an operation");
    }
    const auto name = record[0].cast<std::string>();
    Node node;
    if (name == "constant" && record.size() == 2) {
      node.value = ReadInt(record[1]);
    } else if (name == "symbol" && record.size() == 4) {
      node.op = Op::kSymbol;
      node.resource = ReadIndex(record[1]);
      node.dimension = ReadIndex(record[2]);
      node.rank = ReadIndex(record[3]);
      if (node.dimension >= node.rank) {
        throw py::value_error("Symbolic dimension is outside the captured rank");
      }
    } else {
      const auto iter = operations.find(name);
      if (iter == operations.end() || record.size() != 3) {
        throw py::value_error("Unknown or malformed SymInt operation: " + name);
      }
      node.op = iter->second;
      node.lhs = ReadIndex(record[1]);
      node.rhs = ReadIndex(record[2]);
      if (node.lhs >= nodes_.size() || node.rhs >= nodes_.size()) {
        throw py::value_error("SymInt operands must precede their consumer");
      }
      if (nodes_[node.lhs].op >= Op::kEq || nodes_[node.rhs].op >= Op::kEq) {
        throw py::type_error("A symbolic predicate cannot be used as an integer operand");
      }
    }
    nodes_.push_back(node);
  }
  is_bool_ = nodes_.back().op >= Op::kEq;
}

int64_t ReplaySymIntExpr::Node::EvaluateBinary(int64_t left, int64_t right) const {
  int64_t result = value;
  bool overflow = false;
  switch (op) {
    case Op::kAdd:
      overflow = __builtin_add_overflow(left, right, &result);
      break;
    case Op::kSub:
      overflow = __builtin_sub_overflow(left, right, &result);
      break;
    case Op::kMul:
      overflow = __builtin_mul_overflow(left, right, &result);
      break;
    case Op::kFloorDiv:
    case Op::kMod: {
      result = EvaluatePythonDivision(left, right, op == Op::kMod);
      break;
    }
    case Op::kEq:
      result = left == right;
      break;
    case Op::kNe:
      result = left != right;
      break;
    case Op::kLt:
      result = left < right;
      break;
    case Op::kLe:
      result = left <= right;
      break;
    case Op::kGt:
      result = left > right;
      break;
    case Op::kGe:
      result = left >= right;
      break;
    default:
      throw std::logic_error("Invalid compiled SymInt operation");
  }
  if (overflow) {
    throw std::overflow_error("SymInt arithmetic overflows int64");
  }
  return result;
}

int64_t ReplaySymIntExpr::Evaluate(const std::unordered_map<uint64_t, ShapeVector> &shapes) const {
  // Worker-safe: the compiled representation contains no Python objects and
  // requires no GIL. Each invocation owns its values; no stale replay cache.
  std::vector<int64_t> values;
  values.reserve(nodes_.size());
  for (const auto &node : nodes_) {
    int64_t result = node.value;
    if (node.op == Op::kSymbol) {
      const auto iter = shapes.find(node.resource);
      if (iter == shapes.end() || iter->second.size() != node.rank ||
          std::any_of(iter->second.begin(), iter->second.end(), [](int64_t dim) { return dim < 0; })) {
        throw std::runtime_error("SymInt resource is unavailable or its runtime rank/extent is invalid");
      }
      result = iter->second[node.dimension];
    } else if (node.op != Op::kConstant) {
      const auto left = values[node.lhs];
      const auto right = values[node.rhs];
      result = node.EvaluateBinary(left, right);
    }
    values.push_back(result);
  }
  return values.back();
}
}  // namespace mindspore::pynative
