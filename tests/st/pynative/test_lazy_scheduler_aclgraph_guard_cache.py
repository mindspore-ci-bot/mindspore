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
"""Lowering cost coverage must not introduce false graph boundaries."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('profile_available', [False, True])
@pytest.mark.parametrize('retain_buffers', [False, True])
def test_unknown_connector_and_cached_footprint(profile_available, retain_buffers):
    """
    Feature: Conservative unknown-cost connectors and immutable footprint cache.
    Description: An unprofiled sigmoid joins two profiled ReLU operators.
    Expectation: A profitable region stays whole, but unknown-only regions do not lower.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    x = Tensor(np.linspace(-2., 2., 32, dtype=np.float32)).to('Ascend')
    ms.runtime.clear_lazy_scheduler_op_costs()
    if profile_available:
        ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[32]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(5., 0., 2, 1.)
    calls = [0]

    def workload(value):
        calls[0] += 1
        return mint.nn.functional.relu(mint.sigmoid(mint.nn.functional.relu(value)))

    try:
        expected = workload(x).asnumpy().copy()
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                              dynamic_shape_policy='specialize', retain_device_buffers=retain_buffers)
        scheduler.capture(workload, x)
        for _ in range(4):
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
        assert calls[0] == 2
        handle = scheduler._replay_handle
        plan_bytes = handle.estimated_plan_bytes()
        pinned = handle.estimated_pinned_device_bytes()
        report = scheduler.capture_report()
        assert report['plan']['exact_dtype_device_regions'] == int(retain_buffers)
        assert report['aclgraph']['lowered_regions'] == int(profile_available)
        assert report['plan']['aclgraph_fast_replay_ready'] == (profile_available and retain_buffers)
        before = scheduler.timing_stats()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
        after = scheduler.timing_stats()
        assert after['aclgraph_fast_replay_calls'] - before['aclgraph_fast_replay_calls'] == \
               int(profile_available and retain_buffers)
        if profile_available:
            assert after['storage_protection_builds'] == before['storage_protection_builds']
        if profile_available:
            assert report['aclgraph']['lowered_ops'] == 3
            assert report['aclgraph']['conservative_connector_entries'] == 1
            assert report['aclgraph']['predicted_device_host_us'] == pytest.approx(40.)
            assert report['plan']['plan_structure_bytes_cached']
            assert pinned > 0
        else:
            assert pinned == 0
        changed = np.linspace(3., -3., 32, dtype=np.float32)
        x.copy_(Tensor(changed).to('Ascend'))
        expected_changed = workload(x).asnumpy().copy()
        assert not np.array_equal(expected, expected_changed)
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected_changed)
        assert calls[0] == 3
        assert handle.estimated_pinned_device_bytes() == pinned
        assert handle.estimated_plan_bytes() == plan_bytes
        assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 0

        # A different allocation with unchanged shape must not launch a graph
        # recorded against the old pointer. Exercise the existing safe Device
        # fallback while the cached footprint still counts its pinned memory.
        x.assign_value(Tensor(changed * 0.5).to('Ascend'))
        expected_replaced = workload(x).asnumpy().copy()
        before_fallback = scheduler.timing_stats()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected_replaced)
        assert calls[0] == 4
        assert handle.estimated_pinned_device_bytes() == pinned
        if profile_available:
            assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 1
            assert not scheduler.capture_report()['plan']['aclgraph_fast_replay_ready']
            assert scheduler.timing_stats()['storage_protection_builds'] == \
                   before_fallback['storage_protection_builds'] + 1
        x.assign_value(Tensor(changed.astype(np.float16)).to('Ascend'))
        expected_dtype_change = workload(x).asnumpy().copy()
        changed_output = scheduler.replay()
        assert changed_output.dtype == ms.float16
        np.testing.assert_array_equal(changed_output.asnumpy(), expected_dtype_change)
        scheduler.clear_plan_cache()
        assert scheduler.timing_stats()['plan_cache_size'] == 0
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('change', ['values', 'allocation', 'dtype', 'shape', 'host'])
def test_whole_aclgraph_guard_preserves_input_mutation_checks(change):
    """
    Feature: Compiled whole-graph replay checks descriptors before graph execution.
    Description: A captured view/compute chain receives in-place data or replaced input storage.
    Expectation: Values reuse the graph; changed descriptors safely fall back/replan without stale output.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    calls = [0]

    def workload(value):
        calls[0] += 1
        first = mint.nn.functional.relu(value).reshape((-1, 4))
        return mint.nn.functional.relu(first + 1.)

    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[8]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True)
    try:
        scheduler.capture(workload, x)
        for _ in range(4):
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), (np.arange(8) + 1).reshape(2, 4))
        assert scheduler.capture_report()['plan']['aclgraph_fast_replay_ready']
        before = scheduler.timing_stats()
        dtype = np.float16 if change == 'dtype' else np.float32
        size = 12 if change == 'shape' else 8
        data = np.arange(size, dtype=dtype) + 2
        replacement = Tensor(data)
        if change != 'host':
            replacement = replacement.to('Ascend')
        if change == 'values':
            x.copy_(replacement)
        else:
            x.assign_value(replacement)
        result = scheduler.replay().asnumpy()
        np.testing.assert_array_equal(result, (data + 1).reshape(-1, 4))
        after = scheduler.timing_stats()
        if change == 'values':
            assert after['aclgraph_fast_replay_calls'] == before['aclgraph_fast_replay_calls'] + 1
            assert after['replanning_calls'] == before['replanning_calls']
            assert calls[0] == 1
        elif change == 'allocation':
            assert after['aclgraph_fast_guard_misses'] == before['aclgraph_fast_guard_misses'] + 1
            assert after['aclgraph_execute_calls'] == before['aclgraph_execute_calls']
            assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 1
        else:
            assert after['replanning_calls'] == before['replanning_calls'] + 1
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), (data + 1).reshape(-1, 4))
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_whole_aclgraph_private_views_and_parameter_replacement():
    """
    Feature: Fast whole-graph replay covers composite-op private views and parameters.
    Description: Dense creates an internal weight transpose; parameter values and then storage change.
    Expectation: In-place changes stay fast, replaced storage falls back, and outputs always use new weights.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    layer = mint.nn.Linear(8, 4, bias=False)
    layer.weight.set_data(Tensor(np.full((4, 8), .125, np.float32)))
    x = Tensor(np.ones((2, 8), np.float32)).to('Ascend')
    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[2, 8]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True)
    try:
        scheduler.capture(lambda value: mint.nn.functional.relu(layer(mint.nn.functional.relu(value))), x)
        for _ in range(4):
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.ones((2, 4), np.float32))
        assert scheduler.capture_report()['plan']['aclgraph_fast_replay_ready']
        before = scheduler.timing_stats()
        layer.weight.copy_(Tensor(np.full((4, 8), .25, np.float32)).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((2, 4), 2., np.float32))
        assert scheduler.timing_stats()['aclgraph_fast_replay_calls'] == before['aclgraph_fast_replay_calls'] + 1
        layer.weight.set_data(Tensor(np.full((4, 8), .5, np.float32)).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((2, 4), 4., np.float32))
        assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 1
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_whole_aclgraph_same_capture_diagnostic_toggle(monkeypatch):
    """
    Feature: Same-graph fast/conservative replay A/B diagnostics.
    Description: Alternate the diagnostic switch without recapture or replacement allocations.
    Expectation: Only the host path changes; graph launches and numerical results remain identical.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[8]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True)
    try:
        scheduler.capture(lambda value: mint.nn.functional.relu(mint.nn.functional.relu(value)), x)
        for _ in range(4):
            scheduler.replay().asnumpy()
        for enabled in ('0', '1', '0', '1'):
            monkeypatch.setenv('MS_DEV_LAZY_ACLGRAPH_FAST_REPLAY', enabled)
            before = scheduler.timing_stats()
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.arange(8, dtype=np.float32))
            after = scheduler.timing_stats()
            assert after['aclgraph_fast_replay_calls'] - before['aclgraph_fast_replay_calls'] == int(enabled)
            assert after['aclgraph_execute_calls'] - before['aclgraph_execute_calls'] == 1
            assert after['replanning_calls'] == before['replanning_calls']
            assert scheduler.capture_report()['plan']['aclgraph_fast_replay_ready']
            assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 0
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_whole_aclgraph_rejects_changed_view_layout():
    """
    Feature: Same-shape view layout changes cannot reuse stale captured kernel arguments.
    Description: Replace a square root tensor with its transpose after the fast plan is recorded.
    Expectation: Descriptor guards reject the graph before launch and replay computes the transposed values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    data = np.arange(16, dtype=np.float32).reshape(4, 4) - 5
    x = Tensor(data).to('Ascend')
    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[4, 4]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True)
    try:
        scheduler.capture(lambda value: mint.nn.functional.relu(mint.nn.functional.relu(value)), x)
        for _ in range(4):
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.maximum(data, 0))
        assert scheduler.capture_report()['plan']['aclgraph_fast_replay_ready']
        before = scheduler.timing_stats()
        x.assign_value(x.transpose((1, 0)))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.maximum(data.T, 0))
        after = scheduler.timing_stats()
        assert after['aclgraph_fast_guard_misses'] == before['aclgraph_fast_guard_misses'] + 1
        assert after['aclgraph_execute_calls'] == before['aclgraph_execute_calls']
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.maximum(data.T, 0))
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('fast_replay', ['0', '1'])
def test_aclgraph_private_memory_reuse_and_pointer_fallback(monkeypatch, fast_replay):
    """
    Feature: Private last-use buffers share graph-owned storage without changing values.
    Description: A pure chain replays changed data, replaces its root allocation, then changes shape.
    Expectation: Reuse saves storage; pointer failure restores independent buffers before safe fallback.
    """
    monkeypatch.setenv('MS_DEV_LAZY_ACLGRAPH_MEMORY_REUSE', '1')
    monkeypatch.setenv('MS_DEV_LAZY_ACLGRAPH_FAST_REPLAY', fast_replay)
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    data = np.arange(1024, dtype=np.float32) - 500
    x = Tensor(data).to('Ascend')
    calls = [0]

    def workload(value):
        calls[0] += 1
        a = mint.nn.functional.relu(value)
        b = mint.add(a, 1.)
        c = mint.mul(b, 2.)
        return mint.nn.functional.relu(c)

    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[1024]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True)
    try:
        scheduler.capture(workload, x)
        for _ in range(4):
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), (np.maximum(data, 0) + 1) * 2)
        region = scheduler.capture_report()['aclgraph']['regions'][0]
        assert region['memory_reuse_buffers'] > region['memory_reuse_slots'] > 0, region
        assert region['memory_reuse_arena_bytes'] < region['memory_reuse_original_bytes']
        assert 'contiguous slots' in region['memory_reuse_reason']
        assert region['memory_reuse_pool_stream'] != 0
        for replacement in (False, True):
            data = data + 10
            value = Tensor(data).to('Ascend')
            if replacement:
                x.assign_value(value)
            else:
                x.copy_(value)
            np.testing.assert_array_equal(scheduler.replay().asnumpy(), (np.maximum(data, 0) + 1) * 2)
        assert calls[0] == 1
        assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 1
        assert scheduler.capture_report()['aclgraph']['regions'][0]['memory_reuse_slots'] == 0
        data = np.arange(2048, dtype=np.float32)
        x.assign_value(Tensor(data).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), (data + 1) * 2)
        assert scheduler.timing_stats()['replanning_calls'] == 1
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_large_private_aclgraph_buffers_use_automatic_policy(monkeypatch):
    """
    Feature: Automatic reuse is limited to large, sufficiently reusable static regions.
    Description: Four64MiB private intermediates need only two non-overlapping slots.
    Expectation: The default path reuses buffers and preserves every output element without a diagnostic flag.
    """
    monkeypatch.delenv('MS_DEV_LAZY_ACLGRAPH_MEMORY_REUSE', raising=False)
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    size = 16 * 1024 * 1024
    data = np.linspace(-1., 1., size, dtype=np.float32)
    x = Tensor(data).to('Ascend')
    ms.runtime.clear_lazy_scheduler_op_costs()
    ms.runtime.register_lazy_scheduler_op_cost('ReLU', [[size]], ['Float32'], 20., 2.)
    ms.runtime.register_lazy_scheduler_aclgraph_cost(1., 0., 2, 0.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=True,
                                          dynamic_shape_policy='specialize', retain_device_buffers=True,
                                          plan_cache_budget_mb=1024)
    try:
        def workload(value):
            a = mint.nn.functional.relu(value)
            b = mint.nn.functional.relu(a)
            c = mint.nn.functional.relu(b)
            d = mint.nn.functional.relu(c)
            return mint.nn.functional.relu(d)
        scheduler.capture(workload, x)
        for _ in range(3):
            actual = scheduler.replay()
        np.testing.assert_array_equal(actual.asnumpy(), np.maximum(data, 0))
        region = scheduler.capture_report()['aclgraph']['regions'][0]
        assert region['memory_reuse_buffers'] == 4
        assert region['memory_reuse_slots'] == 2
        assert region['memory_reuse_arena_bytes'] == region['memory_reuse_original_bytes'] // 2
        assert scheduler.capture_report()['aclgraph']['runtime_fallbacks'] == 0
    finally:
        scheduler.clear_plan_cache()
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()
