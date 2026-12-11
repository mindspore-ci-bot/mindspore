# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""A reordered capture must really change replay order, while retaining semantics."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


def initialize_costs():
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    ms.runtime.clear_lazy_scheduler_op_costs()
    # Synthetic ranking costs exercise the planner, not a performance claim.
    ms.runtime.register_lazy_scheduler_op_cost('AddExt', [[4], [4]], ['Float32', 'Float32'], 50., 1.)
    ms.runtime.register_lazy_scheduler_op_cost('Mul', [[4], [4]], ['Float32', 'Float32'], 1., 100.)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('enabled', [False, True])
def test_replay_uses_compiled_topological_order(enabled):
    """
    Feature: Replay order, not only capture execution, follows a cached schedule.
    Description: A long-device multiply is independent of a slow-host add before their join.
    Expectation: Only explicit reorder changes the queue, and changed input data still computes exactly.
    """
    initialize_costs()
    x, y, z = [Tensor(np.full(4, value, np.float32)).to('Ascend') for value in (1., 2., 3.)]
    calls = []

    def workload(a, b, c):
        calls.append(1)
        left = mint.add(a, b)
        right = mint.mul(a, c)
        return mint.add(left, right)

    try:
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=enabled, window_size=16, enable_aclgraph=False,
                                             dynamic_shape_policy='specialize')
        scheduler.capture(workload, x, y, z)
        plan = scheduler.capture_report()['plan']
        assert plan['reorder_requested'] is enabled
        if enabled:
            assert plan['reorder_order'] == [1, 0, 2], plan
            assert plan['reorder_execution_order'] == plan['reorder_order']
            assert plan['reorder_moved_nodes'] == 2
        else:
            assert plan['reorder_moved_nodes'] == 0
        for value in (2., 4., -3.):
            x.copy_(Tensor(np.full(4, value, np.float32)).to('Ascend'))
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full(4, value * 4 + 2, np.float32))
        assert calls == [1]
        assert scheduler.timing_stats()['reordered_replay_calls'] == (3 if enabled else 0)
        assert scheduler.timing_stats()['replanning_calls'] == 0
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_replay_reordering_does_not_cross_alias_mutation():
    """
    Feature: Aliased in-place effects stay ordered relative to surrounding reads.
    Description: Read x, update a view of x, then read x again before joining the values.
    Expectation: Replay preserves both the old-value and new-value reads and performs one update.
    """
    initialize_costs()
    x = Tensor(np.full(4, 2., np.float32)).to('Ascend')
    y = Tensor(np.full(4, 3., np.float32)).to('Ascend')
    z = Tensor(np.full(4, 5., np.float32)).to('Ascend')

    def workload(a, b, c):
        before = mint.mul(a, b)
        view = a.reshape((2, 2))
        view.add_(1.)
        after = mint.mul(a, c)
        return mint.add(before, after)

    try:
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=True, window_size=32, enable_aclgraph=False,
                                             dynamic_shape_policy='specialize')
        scheduler.capture(workload, x, y, z)
        assert scheduler.capture_report()['plan']['reorder_fence_nodes'] > 0
        for value in (2., 4., -3.):
            x.copy_(Tensor(np.full(4, value, np.float32)).to('Ascend'))
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full(4, value * 8 + 5, np.float32))
            np.testing.assert_array_equal(x.asnumpy(), np.full(4, value + 1, np.float32))
        assert scheduler.timing_stats()['replanning_calls'] == 0
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('order', [[0, 1, 2], [1, 0, 2]])
@pytest.mark.parametrize('dispatch', ['queued', 'streamed'])
def test_explicit_search_order_preserves_actual_candidate(order, dispatch):
    """
    Feature: Dependency-checked external schedule search.
    Description: A caller requests identity or an independent swap, even outside the cost-ranking window.
    Expectation: Replay executes exactly that candidate with fresh data and unchanged dispatch machinery.
    """
    initialize_costs()
    x, y = [Tensor(np.full(4, value, np.float32)).to('Ascend') for value in (2., 3.)]
    calls = [0]
    def workload(a, b):
        calls[0] += 1
        return mint.add(mint.add(a, b), mint.mul(a, b))
    try:
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=True, window_size=1, reorder_order=order,
                                              dynamic_shape_policy='specialize', retain_device_buffers=True,
                                              device_dispatch=dispatch)
        scheduler.capture(workload, x, y)
        for value in (1., -2., 5.):
            x.copy_(Tensor(np.full(4, value, np.float32)).to('Ascend'))
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full(4, 4 * value + 3, np.float32))
        plan = scheduler.capture_report()['plan']
        assert plan['reorder_policy'] == 'explicit_validated_order'
        assert plan['reorder_execution_order'] == plan['reorder_order'] == order
        assert plan['device_batch_eligible']
        assert plan['streamed_device_dispatch_active'] == (dispatch == 'streamed')
        assert calls[0] == 1
        with pytest.raises(ValueError, match='fresh capture handle'):
            scheduler._replay_handle.set_replay_order_override([0, 1, 2])
        invalid = ms.runtime.lazy_scheduler(enable_reorder=True, reorder_order=[0, 2, 1],
                                            dynamic_shape_policy='specialize')
        with pytest.raises((ValueError, RuntimeError), match='dependency DAG'):
            invalid.capture(workload, x, y)
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
