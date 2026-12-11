# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Warm SymInt plans must not rescan all protected roots at every last-use release."""

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('operators', [8, 64])
def test_warm_symint_protection_snapshot_once_per_replay(operators):
    """
    Feature: Linear protected-storage preparation for warm backend replay.
    Description: A chain consumes many closure roots, changes their addresses, and revisits cached shapes.
    Expectation: One protection build per successful replay, exact fresh values, no recapture or root corruption.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.ones((1, 2, 4), np.float32)).to('Ascend')
    weights = [Tensor(np.full((4,), index + 1., np.float32)).to('Ascend') for index in range(operators)]
    calls = []

    def workload(value):
        calls.append(1)
        value = value.reshape(value.shape[0], value.shape[1], 4)
        for weight in weights:
            value = mint.add(value, weight)
        return value

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                          dynamic_shape_policy='specialize', plan_cache_size=4)
    scheduler.capture(workload, root)
    root.assign_value(Tensor(np.ones((1, 5, 4), np.float32)).to('Ascend'))
    scheduler.replay().asnumpy()
    before = scheduler.timing_stats()
    for index, length in enumerate((2, 5, 2, 5)):
        data = np.full((1, length, 4), index + 2., np.float32)
        root.assign_value(Tensor(data).to('Ascend'))
        # Replace a closure-owned root allocation between hits. A process-wide
        # cached pointer set would not protect this new address or its aliases.
        replacement = np.full((4,), 10. + index, np.float32)
        weights[0].assign_value(Tensor(replacement).to('Ascend'))
        actual = scheduler.replay().asnumpy()
        expected = data + (operators * (operators + 1) // 2 - 1 + 10 + index)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(root.asnumpy(), data)
        np.testing.assert_array_equal(weights[0].asnumpy(), replacement)
    after = scheduler.timing_stats()
    assert len(calls) == 2
    assert after['cache_hits'] - before['cache_hits'] == 4
    assert after['replanning_calls'] == before['replanning_calls']
    assert after['storage_protection_builds'] - before['storage_protection_builds'] == 4
    assert after['storage_protection_resources'] > before['storage_protection_resources']
    assert after['device_replay_entries'] - before['device_replay_entries'] >= 4 * operators
    assert after['frontend_replay_entries'] == before['frontend_replay_entries']
    assert not scheduler.capture_report()['plan']['retained_device_buffers_active']
