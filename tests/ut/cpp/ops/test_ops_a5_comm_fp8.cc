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

#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "infer/ops_func_impl/communication/op_comm_func_impl.h"
#include "ops_utils/op_utils.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace ops {
namespace {
class TestA5CommFP8 : public testing::Test {
 protected:
  void SetUp() override {
    context_ = MsContext::GetInstance();
    old_target_ = context_->get_param<std::string>(MS_CTX_DEVICE_TARGET);
    old_soc_ = context_->ascend_soc_version();
    context_->set_param<std::string>(MS_CTX_DEVICE_TARGET, "Ascend");
  }
  void TearDown() override {
    context_->set_ascend_soc_version(old_soc_);
    context_->set_param<std::string>(MS_CTX_DEVICE_TARGET, old_target_);
  }
  std::shared_ptr<MsContext> context_;
  std::string old_target_;
  std::string old_soc_;
};

const std::vector<TypeId> kAdditionalTypes = {kNumberTypeFloat8E4M3FN, kNumberTypeFloat8E5M2, kNumberTypeHiFloat8};

TEST_F(TestA5CommFP8, A5Admission) {
  context_->set_ascend_soc_version("ascend950");
  for (auto type : kAdditionalTypes) {
    EXPECT_EQ(CheckInferType("CommRegression", type), type);
    EXPECT_NE(GetCommTransportValidTypes().count(TypeIdToType(type)), 0);
  }
}

TEST_F(TestA5CommFP8, OlderSocAndCpuKeepExistingAdmission) {
  for (const auto &soc : {"", "ascend910", "ascend910b", "ascend910_93", "ascend310p"}) {
    context_->set_ascend_soc_version(soc);
    for (auto type : kAdditionalTypes) {
      EXPECT_ANY_THROW(CheckInferType("CommRegression", type));
      EXPECT_EQ(GetCommTransportValidTypes().count(TypeIdToType(type)), 0);
    }
  }
  context_->set_ascend_soc_version("ascend950");
  context_->set_param<std::string>(MS_CTX_DEVICE_TARGET, "CPU");
  for (auto type : kAdditionalTypes) {
    EXPECT_ANY_THROW(CheckInferType("CommRegression", type));
    EXPECT_EQ(GetCommTransportValidTypes().count(TypeIdToType(type)), 0);
  }
}

TEST_F(TestA5CommFP8, TransportDoesNotAdmitReductions) {
  context_->set_ascend_soc_version("ascend950");
  for (auto type : kAdditionalTypes) {
    EXPECT_ANY_THROW(CheckReduceInferType("CommRegression", type));
    EXPECT_ANY_THROW(CheckInferTypes("CommRegression", type, type, true));
  }
}

// Runtime family aliases must use the same capability policy as normalized SoC values.
TEST_F(TestA5CommFP8, RegisteredFamilyAliasesAdmission) {
  for (const auto &soc : {"Ascend950", "Ascend950DT_95A1", "Ascend950PR_959a"}) {
    context_->set_ascend_soc_version(soc);
    for (auto type : kAdditionalTypes) {
      EXPECT_EQ(CheckInferType("CommRegression", type), type) << soc;
      EXPECT_NE(GetCommTransportValidTypes().count(TypeIdToType(type)), 0) << soc;
    }
  }
}

TEST_F(TestA5CommFP8, InvalidSocDoesNotEnableAdmission) {
  for (const auto &soc : {"unknown", "ascend", "ascend94", "ascend950garbage", "ascend1000000000000000000000", "ascend960", "Ascend960DT_9601"}) {
    context_->set_ascend_soc_version(soc);
    for (auto type : kAdditionalTypes) {
      EXPECT_ANY_THROW(CheckInferType("CommRegression", type));
      EXPECT_EQ(GetCommTransportValidTypes().count(TypeIdToType(type)), 0) << soc;
    }
  }
}

TEST_F(TestA5CommFP8, RegisteredFamilyDoesNotEnableCpuOrGpu) {
  for (const auto &target : {"CPU", "GPU"}) {
    context_->set_param<std::string>(MS_CTX_DEVICE_TARGET, target);
    context_->set_ascend_soc_version("Ascend950DT_95A1");
    for (auto type : kAdditionalTypes) {
      EXPECT_ANY_THROW(CheckInferType("CommRegression", type));
      EXPECT_EQ(GetCommTransportValidTypes().count(TypeIdToType(type)), 0);
    }
  }
}

TEST_F(TestA5CommFP8, FamilyAliasesTransportDoesNotAdmitReductions) {
  context_->set_ascend_soc_version("Ascend950DT_95A1");
  for (auto type : kAdditionalTypes) {
    EXPECT_ANY_THROW(CheckReduceInferType("CommRegression", type));
    EXPECT_ANY_THROW(CheckInferTypes("CommRegression", type, type, true));
  }
}
}  // namespace
}  // namespace ops
}  // namespace mindspore
