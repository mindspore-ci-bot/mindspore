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
#ifndef MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_H_
#define MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_H_

#include <string>
#include <thread>
#include <utility>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include "include/pynative/utils/pynative_execute.h"
#include "pynative/lazy_scheduler_symint.h"

namespace mindspore::pynative {
class DetachedFrontendTemplate;
class DetachedSpecialization;

// All mutable descriptors and promises belong to one construction/replay
// instance. No worker reads a live inference Tensor's shape or stub value.
class PYNATIVE_EXPORT DetachedFrontendFrame {
 public:
  ValuePtr Clone(const ValuePtr &value);
  tensor::TensorPtr Clone(const tensor::TensorPtr &value);
  stub::StubNodePtr Clone(const stub::StubNodePtr &value);
  template <typename T>
  std::shared_ptr<T> Clone(const std::shared_ptr<T> &value) {
    if constexpr (std::is_base_of_v<stub::StubNode, T>) {
      return std::dynamic_pointer_cast<T>(Clone(std::static_pointer_cast<stub::StubNode>(value)));
    } else {
      return value;
    }
  }
  template <typename T>
  T Clone(const T &value) {
    return value;
  }
  template <typename T>
  std::optional<T> Clone(const std::optional<T> &value) {
    return value ? std::make_optional(Clone(*value)) : std::nullopt;
  }
  template <typename T>
  std::vector<T> Clone(const std::vector<T> &values) {
    std::vector<T> result;
    result.reserve(values.size());
    for (const auto &value : values) result.push_back(Clone(value));
    return result;
  }
  template <typename... T>
  auto Clone(const std::tuple<T...> &values) {
    return std::apply([this](const auto &...value) { return std::make_tuple(Clone(value)...); }, values);
  }
  // ValueTuple may contain Tensor/StubNode leaves (e.g. Cat).
  ValueTuplePtr Clone(const ValueTuplePtr &value);
  PyboostOpRunInfoPtr CloneInfo(const PyboostOpRunInfoPtr &info);
  ReplaySymIntBindings::Sources CloneSources(const ReplaySymIntBindings::Sources &sources);

 private:
  friend class DetachedFrontendTemplate;
  friend class DetachedSpecialization;
  std::unordered_map<const tensor::Tensor *, tensor::TensorPtr> tensors_;
  std::unordered_map<const stub::StubNode *, stub::StubNodePtr> stubs_;
};

struct DetachedFrontendNode {
  PyboostOpRunInfoPtr info;
  std::function<void(const PyboostOpRunInfoPtr &)> run;
  std::function<void()> set_exception;
  std::shared_ptr<runtime::AsyncTask> frontend_override{nullptr};
  bool inference_identity{false};
};

struct DetachedFrontendFactory {
  std::function<DetachedFrontendNode(DetachedFrontendFrame &)> instantiate;
  std::vector<ValuePtr> arguments;
};

PYNATIVE_EXPORT void RecordDetachedFrontendFactory(const PyboostOpRunInfoPtr &info, DetachedFrontendFactory factory);
PYNATIVE_EXPORT bool DetachedFrontendCaptureEnabled();

template <typename T>
void CollectDetachedArgument(std::vector<ValuePtr> *values, const T &value) {
  if constexpr (std::is_convertible_v<T, ValuePtr>) values->push_back(value);
}
template <typename T>
void CollectDetachedArgument(std::vector<ValuePtr> *values, const std::optional<T> &value) {
  if (value) CollectDetachedArgument(values, *value);
}
template <typename T>
void CollectDetachedArgument(std::vector<ValuePtr> *values, const std::vector<T> &items) {
  for (const auto &item : items) CollectDetachedArgument(values, item);
}

// Called only by generated Python-entry capture code, never by Replay().
template <typename Factory, typename... Args>
void CaptureDetachedFrontendFactory(const PyboostOpRunInfoPtr &info, Factory &&factory, const Args &...args) {
  DetachedFrontendFactory node;
  node.instantiate = std::forward<Factory>(factory);
  (CollectDetachedArgument(&node.arguments, args), ...);
  RecordDetachedFrontendFactory(info, std::move(node));
}

class PYNATIVE_EXPORT DetachedFrontendTemplate : public std::enable_shared_from_this<DetachedFrontendTemplate> {
 public:
  static std::shared_ptr<DetachedFrontendTemplate> Create(const std::shared_ptr<LazySchedulerReplayHandle> &source);
  std::shared_ptr<DetachedSpecialization> NewJob(const std::vector<ShapeVector> &shapes, bool profile = false) const;
  size_t size() const { return factories_.size(); }

 private:
  friend class DetachedSpecialization;
  void SnapshotTensor(const tensor::TensorPtr &value);
  static std::string DescribeUnsupportedEntry(const LazySchedulerReplayHandle &source, size_t index);
  static std::optional<DetachedFrontendFactory> TryCreateFactory(const LazySchedulerReplayHandle &source, size_t index,
                                                                 std::string *rejection_reason);
  void CaptureFactories(const LazySchedulerReplayHandle &source);
  void SeedExternalPromises(const LazySchedulerReplayHandle &source);
  void CaptureRootsAndGuards(const LazySchedulerReplayHandle &source);
  std::vector<DetachedFrontendFactory> factories_;
  std::unordered_map<const tensor::Tensor *, tensor::TensorPtr> snapshots_;
  std::vector<const tensor::Tensor *> roots_;
  std::vector<stub::StubNodePtr> outputs_;
  ReplaySymIntBindings::Sources sources_;
  std::unordered_map<size_t, std::vector<std::pair<ReplaySymIntExpr, int64_t>>> guards_;
  device::DeviceType device_type_{device::DeviceType::kUnknown};
};

class PYNATIVE_EXPORT DetachedSpecialization {
 public:
  void Build();
  pybind11::tuple Publish();
  pybind11::dict Stats() const;
  const std::shared_ptr<LazySchedulerReplayHandle> &handle() const { return handle_; }

 private:
  friend class DetachedFrontendTemplate;
  std::shared_ptr<device::DeviceContext> InitializePrivateState();
  void CollectCapturedOutputs();
  void ValidateShapeGuards(size_t boundary) const;
  void ResolveSpecializedReplayLevels();
  void PrecompileReplayPartition();
  std::shared_ptr<LazySchedulerReplayHandle> handle_;
  std::shared_ptr<const DetachedFrontendTemplate> template_;
  std::vector<ShapeVector> shapes_;
  DetachedFrontendFrame frame_;
  std::vector<tensor::TensorPtr> roots_;
  std::vector<stub::StubNodePtr> outputs_;
  ReplaySymIntBindings::Sources sources_;
  std::unordered_map<size_t, std::vector<std::pair<ReplaySymIntExpr, int64_t>>> guards_;
  std::thread::id owner_;
  std::atomic<bool> started_{false};
  std::atomic<bool> ready_{false};
  bool published_{false};
  bool profile_{false};
  std::unordered_map<std::string, double> phase_ms_;
  double build_ms_{0};
  size_t tasks_{0};
  size_t precompiled_entries_{0};
  size_t precompiled_frontend_entries_{0};
  size_t precompiled_device_regions_{0};
};

PYNATIVE_EXPORT void RegisterDetachedSpecialization(const pybind11::module &module);
}  // namespace mindspore::pynative
#endif  // MINDSPORE_CCSRC_PYNATIVE_LAZY_SCHEDULER_SPECIALIZATION_H_
