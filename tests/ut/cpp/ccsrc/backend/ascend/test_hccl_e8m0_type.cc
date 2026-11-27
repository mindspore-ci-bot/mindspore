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
#include "gtest/gtest.h"
#include "kernel/ascend/hccl/hcom_util.h"
#include "utils/ms_context.h"

namespace mindspore {
namespace {
class TestHcclE8M0Type : public testing::Test {
 protected:
  void SetUp() override { old_soc_ = MsContext::GetInstance()->ascend_soc_version(); }
  void TearDown() override { MsContext::GetInstance()->set_ascend_soc_version(old_soc_); }
  std::string old_soc_;
};

TEST_F(TestHcclE8M0Type, NativeMappingOnA5) {
  MsContext::GetInstance()->set_ascend_soc_version("ascend950");
  EXPECT_EQ(HcomUtil::ConvertHcclType(kNumberTypeFloat8E8M0FNU), HCCL_DATA_TYPE_FP8E8M0);
}

TEST_F(TestHcclE8M0Type, NativeMappingRejectsOtherSocs) {
  for (const auto &soc : {"", "ascend910", "ascend910b", "ascend910_93", "ascend310p"}) {
    MsContext::GetInstance()->set_ascend_soc_version(soc);
    EXPECT_ANY_THROW(HcomUtil::ConvertHcclType(kNumberTypeFloat8E8M0FNU));
  }
}

// Runtime family aliases exercise the same gate used by direct HCCL and InnerComm.
TEST_F(TestHcclE8M0Type, RegisteredFamilyAliasesNativeMapping) {
  for (const auto &soc : {"Ascend950", "Ascend950DT_95A1", "Ascend950PR_959a"}) {
    MsContext::GetInstance()->set_ascend_soc_version(soc);
    EXPECT_EQ(HcomUtil::ConvertHcclType(kNumberTypeFloat8E8M0FNU), HCCL_DATA_TYPE_FP8E8M0) << soc;
  }
}

TEST_F(TestHcclE8M0Type, InvalidSocRejectsNativeMapping) {
  for (const auto &soc : {"unknown", "ascend", "ascend94", "ascend950garbage", "ascend1000000000000000000000", "ascend960", "Ascend960DT_9601"}) {
    MsContext::GetInstance()->set_ascend_soc_version(soc);
    EXPECT_ANY_THROW(HcomUtil::ConvertHcclType(kNumberTypeFloat8E8M0FNU));
  }
}

TEST_F(TestHcclE8M0Type, OneByteStorage) {
  uint32_t size = 0;
  ASSERT_TRUE(HcomUtil::GetHcomTypeSize(HCCL_DATA_TYPE_FP8E8M0, &size));
  EXPECT_EQ(size, 1);
}
}  // namespace
}  // namespace mindspore
