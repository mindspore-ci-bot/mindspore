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

#include "gtest/gtest.h"
#include "utils/ascend_soc_traits.h"

namespace mindspore {
namespace ascend_soc {
namespace {
constexpr const char *kHcclFeatures[] = {kAscendFeatureHcclFp8Transport, kAscendFeatureHcclFp64UInt64Reduce,
                                      kAscendFeatureHcclE8M0Transport};

TEST(TestAscendSocHcclTraits, RegisteredAscend950Family) {
  for (const auto &soc : {"ascend950", "Ascend950", "Ascend950DT_95A1", "Ascend950PR_959a"}) {
    for (const auto *feature : kHcclFeatures) {
      EXPECT_TRUE(SocSupportsAscendFeatureForSocVersion(soc, feature)) << soc << ":" << feature;
    }
  }
}

TEST(TestAscendSocHcclTraits, OlderModelsAndSkuDigitsAreNotSuccessorGenerations) {
  for (const auto &soc : {"ascend910", "ascend910b", "ascend910_93", "ascend310p", "ascend310b", "ascend949",
                          "Ascend910B1", "Ascend910_9391", "Ascend310P3", "Ascend949DT_9999"}) {
    for (const auto *feature : kHcclFeatures) {
      EXPECT_FALSE(SocSupportsAscendFeatureForSocVersion(soc, feature)) << soc << ":" << feature;
    }
  }
}

TEST(TestAscendSocHcclTraits, EmptyOrMalformedModelsDoNotEnableCapabilities) {
  for (const auto &soc : {"", "unknown", "ascend", "Ascend", "ascend94", "ascend950garbage", "Ascend950garbage",
                          "ascend1000000000000000000000", "Ascend950DT/95A1", "ascend-950", "ascend960", "Ascend960DT_9601"}) {
    for (const auto *feature : kHcclFeatures) {
      EXPECT_FALSE(SocSupportsAscendFeatureForSocVersion(soc, feature)) << soc << ":" << feature;
    }
  }
}

TEST(TestAscendSocHcclTraits, GenerationPolicyIncludesRegisteredSuccessors) {
  // Exercise ordering without inventing or registering a real successor chip.
  const auto successor = static_cast<AscendSocGeneration>(static_cast<int>(AscendSocGeneration::kAscend950) + 1);
  for (const auto *feature : kHcclFeatures) {
    EXPECT_FALSE(SocSupportsAscendFeatureForGeneration(AscendSocGeneration::kUnknown, feature));
    EXPECT_FALSE(SocSupportsAscendFeatureForGeneration(AscendSocGeneration::kAscend910_93, feature));
    EXPECT_TRUE(SocSupportsAscendFeatureForGeneration(AscendSocGeneration::kAscend950, feature));
    EXPECT_TRUE(SocSupportsAscendFeatureForGeneration(successor, feature));
  }
  EXPECT_FALSE(SocSupportsAscendFeatureForGeneration(successor, "unknown_feature"));
}

TEST(TestAscendSocHcclTraits, ExistingFeaturesKeepTheirOwnPolicies) {
  EXPECT_TRUE(SocSupportsAscendFeatureForSocVersion("ascend950", kAscendFeatureTrainHighPrecisionDtypeLine));
  EXPECT_FALSE(SocSupportsAscendFeatureForSocVersion("ascend1000", kAscendFeatureTrainHighPrecisionDtypeLine));
  EXPECT_FALSE(SocSupportsAscendFeatureForSocVersion("ascend1000", "unknown_feature"));
}
}  // namespace
}  // namespace ascend_soc
}  // namespace mindspore
