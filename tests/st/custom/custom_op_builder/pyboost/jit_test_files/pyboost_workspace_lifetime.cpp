/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include <cstdint>
#include <cstring>
#include <vector>

#include "ms_extension/api.h"

#ifdef CUSTOM_ASCEND_OP
#include "acl/acl.h"
#endif

namespace {

constexpr size_t kWorkspaceBytes = 2 * 1024 * 1024 + 4096;
constexpr uint32_t kSentinel = 0x11111111u;
constexpr uint32_t kPoison = 0xA5A5A5A5u;
constexpr int kReuseTries = 8;

void WriteU32(void *dst, uint32_t value) {
#ifdef CUSTOM_ASCEND_OP
  auto ret = aclrtMemcpy(dst, sizeof(value), &value, sizeof(value), ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "aclrtMemcpy H2D failed, ret=" << ret;
  }
#else
  *static_cast<uint32_t *>(dst) = value;
#endif
}

uint32_t ReadU32(void *src) {
#ifdef CUSTOM_ASCEND_OP
  uint32_t value = 0;
  auto ret = aclrtMemcpy(&value, sizeof(value), src, sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "aclrtMemcpy D2H failed, ret=" << ret;
  }
  return value;
#else
  return *static_cast<uint32_t *>(src);
#endif
}

void WriteResult(void *dst, uint32_t value, uint32_t reused) {
  uint32_t result[2] = {value, reused};
#ifdef CUSTOM_ASCEND_OP
  auto ret = aclrtMemcpy(dst, sizeof(result), result, sizeof(result), ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    MS_LOG(EXCEPTION) << "aclrtMemcpy result H2D failed, ret=" << ret;
  }
#else
  std::memcpy(dst, result, sizeof(result));
#endif
}

}  // namespace

// Writes a sentinel into workspace, then asks the same stream allocator for
// another block of the same size before reading the sentinel back.
// output[0] is the value read from workspace. output[1] is 1 when that
// allocation returned the workspace address.
class WorkspaceLifetimeRunner : public ms::pynative::PyboostRunner {
 public:
  WorkspaceLifetimeRunner(const std::string &op_name, bool throw_after_check)
      : PyboostRunner(op_name), throw_after_check_(throw_after_check) {}

  size_t CalcWorkspace() override { return kWorkspaceBytes; }

  void ProcessWithWorkspace() override { WriteU32(workspace_ptr(), kSentinel); }

  void LaunchKernel() override {
    auto *res_manager = _device_context_->device_res_manager_.get();
    std::vector<void *> held;
    held.reserve(kReuseTries);
    void *same = nullptr;
    for (int i = 0; i < kReuseTries; ++i) {
      void *other = res_manager->AllocateMemory(kWorkspaceBytes, stream_id());
      if (other == nullptr) {
        break;
      }
      held.push_back(other);
      if (other == workspace_ptr()) {
        same = other;
        break;
      }
    }
    if (same != nullptr) {
      WriteU32(same, kPoison);
    }
    uint32_t value = ReadU32(workspace_ptr());
    WriteResult(outputs()[0].GetDataPtr(), value, same != nullptr ? 1u : 0u);
    for (void *other : held) {
      res_manager->FreeMemory(other);
    }
    if (throw_after_check_) {
      MS_LOG(EXCEPTION) << "workspace lifetime exception path";
    }
  }

 private:
  bool throw_after_check_;
};

void workspace_lifetime(const ms::Tensor &out, bool throw_after_check) {
  std::make_shared<WorkspaceLifetimeRunner>("WorkspaceLifetime", throw_after_check)->Run({}, {out});
}

auto pyboost_workspace_lifetime(const ms::Tensor &out, bool throw_after_check) {
  return ms::pynative::PyboostRunner::Call<0>(workspace_lifetime, out, throw_after_check);
}

PYBIND11_MODULE(MS_EXTENSION_NAME, m) {
  m.def(
    "check", [](const ms::Tensor &out) { return pyboost_workspace_lifetime(out, false); }, "check workspace lifetime",
    pybind11::arg("out"));
  m.def(
    "check_throw", [](const ms::Tensor &out) { return pyboost_workspace_lifetime(out, true); },
    "check workspace lifetime then throw", pybind11::arg("out"));
}
