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
"""Static buffer reuse is bounded, optional and independent of reordering."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


def setup_device():
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('enabled,dispatch',
                         [(False, 'queued'), (True, 'queued'), (True, 'inline'), (True, 'streamed')])
def test_static_retention_views_and_replaced_inputs(enabled, dispatch):
    """
    Feature: Optional budgeted intermediate Device allocation retention.
    Description: A retained producer feeds a view and a consumer across changing root data/allocations.
    Expectation: Results stay exact without Python reruns; only the enabled plan reports pinned intermediates.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    calls = [0]
    def workload(value):
        calls[0] += 1
        value = mint.reshape(mint.add(value, 1.), (2, 4))
        return mint.mul(value, value)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=enabled, device_dispatch=dispatch)
    scheduler.capture(workload, x)
    for index in range(5):
        data = np.arange(8, dtype=np.float32) + index
        if index % 2:
            x.assign_value(Tensor(data).to('Ascend'))
        else:
            x.copy_(Tensor(data).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), ((data + 1.) ** 2).reshape(2, 4))
    plan = scheduler.capture_report()['plan']
    assert plan['retained_device_buffers_active'] is enabled, plan['retained_device_buffer_reason']
    assert scheduler._replay_handle.estimated_pinned_device_bytes() == (32 if enabled else 0)
    assert calls[0] == 1
    assert scheduler.timing_stats()['replanning_calls'] == 0
    assert scheduler.timing_stats()['retained_buffer_replay_calls'] == (5 if enabled else 0)
    assert scheduler._replay_handle.has_stable_replay_footprint() is enabled
    assert all(plan['footprint_stable'] is enabled for plan in scheduler._plan_cache.values())
    assert plan['inline_device_dispatch_active'] == (dispatch == 'inline')
    assert plan['streamed_device_dispatch_active'] == (dispatch == 'streamed')
    assert scheduler.timing_stats()['inline_device_replay_calls'] == (5 if dispatch == 'inline' else 0)
    assert scheduler.timing_stats()['backend_batch_submissions'] == {'inline': 0, 'queued': 5, 'streamed': 10}[dispatch]
    scheduler.clear_plan_cache()
    assert scheduler.timing_stats()['plan_cache_size'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_oversized_static_retention_keeps_ordinary_device_replay():
    """
    Feature: Intermediate retention obeys the estimated plan-cache budget.
    Description: Large intermediates feed a scalar output under a small cache budget.
    Expectation: Retention is declined without disabling correct ordinary replay.
    """
    setup_device()
    x = Tensor(np.ones(262144, np.float32)).to('Ascend')
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True, device_dispatch='inline',
                                          plan_cache_budget_mb=0.25)
    scheduler.capture(lambda value: mint.sum(mint.mul(mint.add(value, 1.), 2.)), x)
    assert scheduler.replay().asnumpy() == 1048576.
    plan = scheduler.capture_report()['plan']
    assert not plan['retained_device_buffers_active']
    assert 'budget' in plan['retained_device_buffer_reason']
    assert scheduler._replay_handle.estimated_pinned_device_bytes() == 0
    assert not plan['inline_device_dispatch_active']
    assert scheduler.timing_stats()['plan_cache_size'] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_retention_does_not_enable_on_mutating_plan():
    """
    Feature: Retention eligibility does not weaken effect restrictions.
    Description: An in-place root update precedes a normal operator.
    Expectation: Retention remains off, and each replay applies exactly one update.
    """
    setup_device()
    x = Tensor(np.zeros(4, np.float32)).to('Ascend')
    def workload(value):
        value.add_(1.)
        return mint.mul(value, 2.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True)
    scheduler.capture(workload, x)
    for index in range(3):
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full(4, (index + 2) * 2., np.float32))
    assert not scheduler.capture_report()['plan']['retained_device_buffers_active']


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_retained_shape_plans_remain_independent():
    """
    Feature: Buffer retention belongs to individual exact-shape plans.
    Description: One input wrapper alternates between two shapes and allocations.
    Expectation: Each shape captures once, then safely reuses its own retained buffers.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    calls = [0]
    def workload(value):
        calls[0] += 1
        return mint.mul(mint.add(value, 1.), 2.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True, plan_cache_size=2)
    scheduler.capture(workload, x)
    for size in (12, 8, 12, 8):
        data = np.arange(size, dtype=np.float32)
        x.assign_value(Tensor(data).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), (data + 1.) * 2.)
        assert scheduler.capture_report()['plan']['retained_device_buffers_active']
    assert calls[0] == 2
    assert scheduler.timing_stats()['plan_cache_size'] == 2
    assert scheduler.timing_stats()['replanning_calls'] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_compiled_dtype_guard_rejects_changed_closure_root():
    """
    Feature: Compiled exact dtype guards retain their original semantics.
    Description: A closure root changes dtype without changing its shape or Python identity.
    Expectation: Direct replay rejects the old plan, and the controller replans before execution.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    def workload():
        return mint.mul(mint.add(x, 1.), 2.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True, device_dispatch='inline')
    scheduler.capture(workload)
    scheduler.replay().asnumpy()
    x.assign_value(Tensor(np.arange(8, dtype=np.float16)).to('Ascend'))
    assert not scheduler._replay_handle.replay()
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), (np.arange(8, dtype=np.float16) + 1.) * 2.)
    assert scheduler.timing_stats()['replanning_calls'] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('budget_mb', [0.5, 8.0])
def test_dense_private_temporary_is_not_an_external_weight(budget_mb):
    """
    Feature: Composite-operator view temporaries have correct root classification and alias budgets.
    Description: Dense transposes a large weight internally; the weight changes between replays.
    Expectation: A private weight view is not an external constant or an additional full-size allocation.
    """
    setup_device()
    layer = mint.nn.Linear(256, 1024)
    layer.weight.set_data(Tensor(np.full((1024, 256), 0.0625, np.float32)))
    layer.bias.set_data(Tensor(np.full(1024, 0.125, np.float32)))
    x = Tensor(np.ones((2, 256), np.float32)).to('Ascend')
    calls = [0]
    def workload(value):
        calls[0] += 1
        return mint.nn.functional.relu(layer(value))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True, plan_cache_budget_mb=budget_mb)
    scheduler.capture(workload, x)
    for index, value in enumerate((0.03125, 0.125, -0.0625)):
        changed = Tensor(np.full((1024, 256), value, np.float32)).to('Ascend')
        if index == 1:
            layer.weight.set_data(changed)
        else:
            layer.weight.copy_(changed)
        expected = np.full((2, 1024), max(256 * value + .125, 0.), np.float32)
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    report = scheduler.capture_report()
    assert not [entry for entry in report['plan']['large_external_tensors'] if entry['has_captured_producer']]
    assert report['plan']['retained_device_buffers_active']
    # The large private transpose aliases the external parameter. Only the
    # Dense activation, consumed by ReLU, is a new retained allocation.
    assert scheduler._replay_handle.estimated_pinned_device_bytes() == 2 * 1024 * 4
    assert calls[0] == 1
    assert scheduler.timing_stats()['replanning_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_requested_retention_keeps_gradient_capture_on_its_existing_path():
    """
    Feature: Inference temporary classification does not change gradient capture.
    Description: A gradient-producing workload requests the inference-only retention option.
    Expectation: Retention is declined and the existing backend gradient path remains correct.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    gradient = ms.grad(lambda value: mint.sum(mint.mul(value, value)))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True)
    scheduler.capture(gradient, x)
    for value in (1., 2., 3.):
        x.copy_(Tensor(np.full(8, value, np.float32)).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full(8, 2. * value, np.float32))
    assert not scheduler.capture_report()['plan']['retained_device_buffers_active']


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.int32])
def test_retained_output_dtype_guards_preserve_numeric_types(dtype):
    """
    Feature: Compiled output dtype checks for retained Device plans.
    Description: Floating and integer outputs replay after changing input values.
    Expectation: Values and dtype remain exact, with no Python reruns or replanning.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=dtype)).to('Ascend')
    calls = [0]
    def workload(value):
        calls[0] += 1
        return mint.mul(mint.add(value, 1), 2)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True)
    scheduler.capture(workload, x)
    for offset in (1, 2, 3):
        data = np.arange(8, dtype=dtype) + offset
        x.copy_(Tensor(data).to('Ascend'))
        actual = scheduler.replay().asnumpy()
        assert actual.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(actual, (data + 1) * 2)
    assert scheduler.capture_report()['plan']['retained_device_buffers_active']
    assert scheduler.timing_stats()['replanning_calls'] == 0
    assert scheduler.timing_stats()['storage_protection_builds'] == 0
    assert calls[0] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_retained_descriptors_ignore_replaced_capture_wrapper():
    """
    Feature: Retained Device descriptors remain independently owned by their plan.
    Description: A caller replaces the Python capture wrapper for an intermediate with a different dtype.
    Expectation: Replay keeps its validated descriptor and returns the original correct dtype without recapture.
    """
    setup_device()
    x = Tensor(np.arange(8, dtype=np.float32)).to('Ascend')
    intermediates = []
    def workload(value):
        intermediate = mint.add(value, 1.)
        intermediates.append(intermediate)
        return mint.mul(intermediate, 2.)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True)
    scheduler.capture(workload, x)
    scheduler.replay().asnumpy()
    intermediate = intermediates[0]
    if hasattr(intermediate, 'stub_sync'):
        intermediate = intermediate.stub_sync()
    intermediate.assign_value(Tensor(np.ones(8, dtype=np.float16)).to('Ascend'))
    assert intermediate.dtype == ms.float16
    actual = scheduler.replay()
    assert actual.dtype == ms.float32
    np.testing.assert_array_equal(actual.asnumpy(), (np.arange(8, dtype=np.float32) + 1.) * 2.)
    assert scheduler.timing_stats()['replanning_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch', [4, 8, 16])
def test_selection_view_replays_when_batch_matches_selected_axis_size(batch):
    """
    Feature: Rank-changing selection views have valid exact-shape Device guards.
    Description: Select from an [N,8,100] tensor, including the ambiguous N=8 case.
    Expectation: Every operator stays on Device with correct changed values and no recapture.
    """
    setup_device()
    data = np.arange(batch * 8 * 100, dtype=np.int32).reshape(batch, 8, 100)
    x = Tensor(data).to('Ascend')
    calls = [0]
    def workload(value):
        calls[0] += 1
        return mint.mul(mint.add(value[:, 3, :], 1), 2)
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=True)
    scheduler.capture(workload, x)
    for offset in (1, 2, 3):
        changed = data + offset
        x.copy_(Tensor(changed).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), (changed[:, 3, :] + 1) * 2)
    plan = scheduler.capture_report()['plan']
    stats = scheduler.timing_stats()
    assert plan['selected_device_entries'] == plan['operator_entries']
    assert plan['retained_device_buffers_active']
    assert stats['frontend_replay_entries'] == 0
    assert stats['device_replay_entries'] == 3 * plan['operator_entries']
    assert stats['replanning_calls'] == 0
    assert calls[0] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('retained', [False, True])
def test_cached_view_inputs_follow_replaced_host_and_device_storage(retained):
    """
    Feature: Capture-time view input lists retain live descriptors, not frozen addresses.
    Description: Replace a view's root with host and device tensors between replays.
    Expectation: Allocation/copy checks remain active and every returned view has fresh values.
    """
    setup_device()
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    x = Tensor(data).to('Ascend')
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, dynamic_shape_policy='specialize',
                                          retain_device_buffers=retained)
    scheduler.capture(lambda value: value.transpose((1, 0)), x)
    for index in range(4):
        changed = data + index + 1
        replacement = Tensor(changed)
        if index % 2:
            replacement = replacement.to('Ascend')
        x.assign_value(replacement)
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), changed.T)
    assert scheduler.timing_stats()['replanning_calls'] == 2


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_training_capture_releases_consumed_device_inputs():
    """
    Feature: Device memory lifetime while recording a PyNative training plan.
    Description: Run a gradient followed by a synchronized chain of alternating custom and generated kernels.
    Expectation: Capture keeps a bounded number of intermediates and backend replay reads the new input.
    """
    setup_device()
    x = Tensor(np.ones((512, 512), np.float32)).to('Ascend')
    grad = ms.value_and_grad(lambda data: mint.mean(mint.square(data)))
    chain_length = 32
    live_bytes = []

    def step(data):
        loss, derivative = grad(data)
        ms.runtime.synchronize()
        before = ms.runtime.memory_allocated()
        value = data
        for _ in range(chain_length):
            value = mint.mul(mint.add(value, 1), data)
            ms.runtime.synchronize()
        live_bytes.append(ms.runtime.memory_allocated() - before)
        return loss, derivative, value

    scheduler = ms.runtime.lazy_scheduler(dynamic_shape_policy='specialize', enable_aclgraph=False,
                                          enable_reorder=False)
    loss, derivative, value = scheduler.capture(step, x)
    np.testing.assert_array_equal(value.asnumpy(), np.full(x.shape, chain_length + 1, np.float32))
    assert live_bytes[0] < 8 * x.nbytes
    x.copy_(mint.full_like(x, 0.5))
    eager_loss, eager_derivative = grad(x)
    loss, derivative, value = scheduler.replay()
    assert loss.item() == eager_loss.item() == 0.25
    np.testing.assert_array_equal(derivative.asnumpy(), eager_derivative.asnumpy())
    expected = np.float32(0.5)
    for _ in range(chain_length):
        expected = (expected + np.float32(1)) * np.float32(0.5)
    np.testing.assert_array_equal(value.asnumpy(), np.full(x.shape, expected, np.float32))
    assert len(live_bytes) == 1
    report = scheduler.capture_report()['plan']
    assert report['selected_device_entries'] == report['operator_entries'] > 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_training_replay_preserves_detached_activation():
    """
    Feature: Aliased outputs of compact training tasks.
    Description: A detached cast result supplies values for the forward loss and its input gradient.
    Expectation: Each replay uses the current activation through both aliases.
    """
    setup_device()
    rng = np.random.default_rng(123)
    weight = Tensor(rng.normal(0, 0.2, (32, 32)).astype(np.float32), ms.bfloat16).to('Ascend')

    def loss_fn(batch):
        activation = mint.nn.functional.linear(batch, weight).float()
        return mint.mean(ms.ops.stop_gradient(activation) * activation)

    gradient = ms.value_and_grad(loss_fn)
    batch = Tensor(rng.normal(size=(2, 16, 32)).astype(np.float32), ms.bfloat16).to('Ascend')
    scheduler = ms.runtime.lazy_scheduler(dynamic_shape_policy='specialize', enable_aclgraph=False,
                                          enable_reorder=False)
    for index in range(4):
        batch.copy_(Tensor(rng.normal(size=batch.shape).astype(np.float32), ms.bfloat16).to('Ascend'))
        eager_loss, eager_grad = gradient(batch)
        ms.runtime.synchronize()
        loss, grad = scheduler.capture(gradient, batch) if index == 0 else scheduler.replay()
        assert loss.item() == eager_loss.item()
        assert mint.all(grad == eager_grad).item()
    assert scheduler.timing_stats()['replay_calls'] == 3
