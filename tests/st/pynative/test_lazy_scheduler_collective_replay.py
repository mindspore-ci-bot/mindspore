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
"""Run under msrun with at least two Ascend ranks; no model weights required."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import gc
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore.communication import get_group_size, get_rank, init
from mindspore.communication.comm_func import all_gather_into_tensor, all_reduce, reduce_scatter_tensor
from tests.mark_utils import arg_mark


@pytest.fixture(scope="module", name="collective_group")
def setup_collective_group():
    """Initialize the ranks created by msrun, without silently testing TP=1."""
    if int(os.environ.get("MS_WORKER_NUM", os.environ.get("RANK_SIZE", "1"))) < 2:
        pytest.skip("Requires msrun with at least two Ascend workers")
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"},
                   device_id=int(os.environ.get("DEVICE_ID", "0")))
    init()
    return get_rank(), get_group_size()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='allcards', essential_mark='essential')
@pytest.mark.parametrize("async_op", [False, True])
@pytest.mark.parametrize("reorder", [False, True])
def test_collective_wait_backend_replay(collective_group, async_op, reorder):
    """
    Feature: Backend replay of a collective and its explicit stream wait.
    Description: Change inputs and enqueue repeated replay without per-request synchronization.
    Expectation: Collective results remain correct, waits are retained, and Python is not re-entered.
    """
    rank, size = collective_group
    shape = (512, 1024)
    value = ms.Tensor(np.full(shape, rank + 1, np.float32)).to("Ascend")
    calls = [0]

    def workload(data):
        calls[0] += 1
        reduced, handle = all_reduce(ms.mint.mul(data, 2.0), async_op=async_op)
        independent = ms.mint.mul(data, 4.0)
        if handle is not None:
            handle.wait()
            handle.wait()  # Duplicate waits on one stream remain idempotent.
        return ms.mint.add(reduced, independent)

    eager = workload(value)
    ms.runtime.synchronize()
    expected = 2 * sum(range(1, size + 1)) + 4 * (rank + 1)
    np.testing.assert_array_equal(eager.asnumpy(), np.full(shape, expected, np.float32))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=reorder, enable_aclgraph=False)
    captured = scheduler.capture(workload, value)
    np.testing.assert_array_equal(captured.asnumpy(), eager.asnumpy())
    before_calls = calls[0]
    for offset in (0, 3, 1):
        value.copy_(ms.Tensor(np.full(shape, rank + 1 + offset, np.float32)))
        ms.runtime.synchronize()
        for _ in range(8):
            result = scheduler.replay()
        ms.runtime.synchronize()
        expected = 2 * (sum(range(1, size + 1)) + size * offset) + 4 * (rank + 1 + offset)
        np.testing.assert_array_equal(result.asnumpy(), np.full(shape, expected, np.float32))
    assert calls[0] == before_calls
    plan = scheduler._replay_handle.plan_stats()
    assert plan['selected_device_entries'] == plan['operator_entries']
    assert scheduler.timing_stats()['frontend_replay_entries'] == 0
    assert scheduler.timing_stats()['fallback_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='allcards', essential_mark='essential')
@pytest.mark.parametrize("async_op", [False, True])
def test_all_gather_wait_backend_replay(collective_group, async_op):
    """
    Feature: Backend replay of AllGather and its stream wait.
    Description: Gather distinguishable rank-local values, then consume them, across repeated changed inputs.
    Expectation: Rank order, synchronization and all-backend coverage are preserved without Python re-entry.
    """
    rank, size = collective_group
    shape = (4, 8)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    value = ms.Tensor(base + 100 * rank).to("Ascend")
    calls = [0]

    def workload(data):
        calls[0] += 1
        gathered, handle = all_gather_into_tensor(ms.mint.mul(data, 2.0), async_op=async_op)
        if handle is not None:
            handle.wait()
        return ms.mint.add(gathered, 3.0)

    def expected(offset):
        return np.concatenate([(base + 100 * other + offset) * 2 + 3 for other in range(size)], axis=0)

    result = workload(value)
    ms.runtime.synchronize()
    np.testing.assert_array_equal(result.asnumpy(), expected(0))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False)
    np.testing.assert_array_equal(scheduler.capture(workload, value).asnumpy(), expected(0))
    before_calls = calls[0]
    for offset in (0, 7, 2):
        value.copy_(ms.Tensor(base + 100 * rank + offset))
        ms.runtime.synchronize()
        for _ in range(8):
            result = scheduler.replay()
        ms.runtime.synchronize()
        np.testing.assert_array_equal(result.asnumpy(), expected(offset))
    assert calls[0] == before_calls
    plan = scheduler._replay_handle.plan_stats()
    assert plan['selected_device_entries'] == plan['operator_entries']
    assert scheduler.timing_stats()['frontend_replay_entries'] == 0
    assert scheduler.timing_stats()['fallback_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='allcards', essential_mark='essential')
@pytest.mark.parametrize("async_op", [False, True])
def test_common_reduce_scatter_backend_replay(collective_group, async_op):
    """
    Feature: Shared communication capture entry, without per-operator capture branches.
    Description: Exercise another CommonCommRunTask caller with rank-specific outputs and changed inputs.
    Expectation: ReduceScatter and its wait replay from backend and agree with an analytic reference.
    """
    rank, size = collective_group
    base = np.arange(size * 32, dtype=np.float32).reshape(size * 4, 8)
    value = ms.Tensor(base + rank * 100).to("Ascend")
    calls = [0]

    def workload(data):
        calls[0] += 1
        reduced, handle = reduce_scatter_tensor(data, async_op=async_op)
        if handle is not None:
            handle.wait()
        return ms.mint.add(reduced, 3.0)

    def expected(offset):
        return size * (base[rank * 4:(rank + 1) * 4] + offset) + 100 * sum(range(size)) + 3

    result = workload(value)
    ms.runtime.synchronize()
    np.testing.assert_array_equal(result.asnumpy(), expected(0))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False)
    np.testing.assert_array_equal(scheduler.capture(workload, value).asnumpy(), expected(0))
    count = calls[0]
    for offset in (1, 4):
        value.copy_(ms.Tensor(base + rank * 100 + offset))
        ms.runtime.synchronize()
        for _ in range(4):
            result = scheduler.replay()
        ms.runtime.synchronize()
        np.testing.assert_array_equal(result.asnumpy(), expected(offset))
    assert calls[0] == count
    assert scheduler.timing_stats()['frontend_replay_entries'] == 0
    assert scheduler.timing_stats()['fallback_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='allcards', essential_mark='essential')
def test_collective_gradient_backend_replay(collective_group):
    """
    Feature: Common communication capture also records gradient-mode device tasks.
    Description: Differentiate AllReduce plus AllGather, then replay with changed inputs.
    Expectation: Analytic gradients and loss match, without falling back to Frontend collective dispatch.
    """
    rank, size = collective_group
    shape = (4, 8)
    value = ms.Tensor(np.full(shape, rank + 1, dtype=np.float32)).to('Ascend')
    calls = [0]

    def loss(data):
        calls[0] += 1
        reduced, _ = all_reduce(ms.mint.mul(data, 2.0))
        gathered, _ = all_gather_into_tensor(reduced)
        return ms.mint.sum(ms.mint.mul(gathered, gathered))

    gradient = ms.value_and_grad(loss)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False)
    try:
        scheduler.capture(gradient, value)
        captured_calls = calls[0]
        for offset in (0, 3, 1):
            value.copy_(ms.Tensor(np.full(shape, rank + 1 + offset, dtype=np.float32)))
            ms.runtime.synchronize()
            for _ in range(4):
                actual_loss, actual_gradient = scheduler.replay()
            total = sum(range(1, size + 1)) + size * offset
            # General collective adjoints differentiate the sum of rank-local losses.
            expected_loss = size * np.prod(shape) * (2 * total) ** 2
            expected_gradient = np.full(shape, 8 * size * size * total, dtype=np.float32)
            np.testing.assert_array_equal(actual_loss.asnumpy(), expected_loss)
            np.testing.assert_array_equal(actual_gradient.asnumpy(), expected_gradient)
        assert calls[0] == captured_calls
        report = scheduler.capture_report()['plan']
        assert report['selected_frontend_entries'] == 0, report
        assert report['selected_device_entries'] == report['operator_entries']
        assert scheduler.timing_stats()['fallback_calls'] == 0
    finally:
        del scheduler
        gc.collect()
        ms.runtime.synchronize()
