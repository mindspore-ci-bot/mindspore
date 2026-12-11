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
"""Actual Python shape reads and operator consumers through SymInt replay."""

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint, ops
from mindspore.common._symint import GuardError, ShapeEnv, SymInt
from tests.mark_utils import arg_mark


def controller():
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    return ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                     dynamic_shape_policy="frontend", replay_level="frontend", enable_symint=True)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_frontend_replay_native_shape_reshape_arange():
    """
    Feature: Python-visible symbolic extents consumed by actual operators.
    Description: Unchanged workload reads x.shape and passes expressions to reshape and arange.
    Expectation: New lengths reuse one Frontend capture and compute fresh values/shapes.
    """
    scheduler = controller()
    root = Tensor(np.ones((1, 3, 4), np.float32)).to("Ascend")
    calls = []

    def workload(value):
        batch, length, hidden = value.shape
        calls.append(isinstance(length, SymInt))
        flat = value.reshape(batch, length * hidden)
        positions = mint.arange(0, length, 1).to(ms.float32).reshape(batch, length, 1)
        return flat.reshape(batch, length, hidden) + positions

    scheduler.capture(workload, root)
    for length in (7, 2, 11, 3):
        data = np.arange(length * 4, dtype=np.float32).reshape(1, length, 4)
        root.assign_value(Tensor(data).to("Ascend"))
        actual = scheduler.replay().asnumpy()
        expected = data + np.arange(length, dtype=np.float32).reshape(1, length, 1)
        np.testing.assert_array_equal(actual, expected)
    assert calls == [True]
    stats = scheduler.timing_stats()
    assert stats['initial_capture_calls'] == 1 and stats['replanning_calls'] == 0
    assert stats['replay_calls'] == 4 and stats['device_replay_entries'] == 0
    assert scheduler.capture_report()['plan']['symint_frontend_entries'] >= 3
    assert all(type(dim) is int for dim in root.shape)  # pylint: disable=unidiomatic-typecheck


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_python_branch_guard_reuses_then_replans():
    """
    Feature: Symbolic predicate guards preserve Python branches.
    Description: Different lengths on the same side of a branch reuse the trace; changing branch recaptures.
    Expectation: Correct values with one initial capture and one actual replan.
    """
    scheduler = controller()
    root = Tensor(np.ones((2, 4), np.float32)).to("Ascend")
    calls = []

    def workload(value):
        calls.append(1)
        return mint.add(value, 10.0 if value.shape[0] > 1 else -10.0)

    scheduler.capture(workload, root)
    for rows, expected in ((5, 11.0), (1, -9.0)):
        root.assign_value(Tensor(np.ones((rows, 4), np.float32)).to("Ascend"))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((rows, 4), expected, np.float32))
    assert len(calls) == 2
    assert scheduler.timing_stats()['replanning_calls'] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_basic_slices_and_private_mask_assignment():
    """
    Feature: Preserve dynamic slice bounds without Python integer specialization.
    Description: Read the extent of an intermediate and use native [] get/set syntax on a private mask.
    Expectation: One capture produces correct values at new lengths, including retained shape-only producers.
    """
    scheduler = controller()
    root = Tensor(np.ones((1, 3, 4), np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        hidden = mint.add(value, 2.0)
        length = hidden.shape[1]
        mask = ops.full((length, length), fill_value=Tensor(1.0, ms.float32), dtype=ms.float32)
        mask = mask[None, None, :, :].clone()
        mask[:, :, :, :length] = -mask[:, :, :, :length]
        return hidden[..., :hidden.shape[-1] // 2], mask

    scheduler.capture(workload, root)
    for length in (7, 2, 5):
        root.assign_value(Tensor(np.full((1, length, 4), 4.0, np.float32)).to('Ascend'))
        data, mask = scheduler.replay()
        np.testing.assert_array_equal(data.asnumpy(), np.full((1, length, 2), 6.0, np.float32))
        np.testing.assert_array_equal(mask.asnumpy(), -np.ones((1, 1, length, length), np.float32))
    assert len(calls) == 1
    assert scheduler.timing_stats()['replanning_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_common_parser_preserves_scalar_and_sequence_arguments():
    """
    Feature: Common integer parsing across primitive and Tensor/mint entry points.
    Description: Mix list/tuple shapes with integer and number scalar arguments.
    Expectation: Every symbolic argument rebinds without a Python recapture.
    """
    scheduler = controller()
    root = Tensor(np.ones((3, 4), np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        length, width = value.shape
        reshaped = ops.reshape(value, (length, width))
        reshaped = reshaped.reshape([length, width])
        return mint.add(reshaped.narrow(0, 0, length), length)

    scheduler.capture(workload, root)
    for length in (7, 2, 5):
        root.assign_value(Tensor(np.full((length, 4), 2.0, np.float32)).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((length, 4), length + 2, np.float32))
    assert calls == [1]
    assert scheduler.timing_stats()['replanning_calls'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_common_parser_outside_capture_records_exact_guard():
    """
    Feature: SymInt conversion without a captured expression must guard its hint.
    Description: A registered symbolic integer reaches an eager Tensor parser.
    Expectation: Eager conversion works but records the exact-size constraint.
    """
    from mindspore._c_expression import register_replay_symint_type

    controller()
    register_replay_symint_type(SymInt)
    env = ShapeEnv()
    length, = env.shape(1, (3,))
    root = Tensor(np.ones((3, 4), np.float32)).to('Ascend')
    np.testing.assert_array_equal(root.reshape(length, 4).asnumpy(), np.ones((3, 4), np.float32))
    assert env.guard_count == 1
    env.check_guards({1: (3,)})
    with pytest.raises(GuardError):
        env.check_guards({1: (5,)})


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_primitive_attributes_are_isolated_between_warm_backend_plans():
    """
    Feature: Primitive attributes cannot retain another capture's shape sources.
    Description: FlashAttention reads its head count from a fresh intermediate in each shape plan.
    Expectation: Both prepared plans hit the cache and preserve fresh full outputs.
    """
    controller()
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                         replay_level='auto', dynamic_shape_policy='specialize')
    root = Tensor(np.ones((1, 2, 3, 64), np.float16)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        query = mint.add(value, 0.0)
        return ops.flash_attention_score(query, query, query, query.shape[1], input_layout='BNSD')

    scheduler.capture(workload, root)
    root.assign_value(Tensor(np.ones((1, 2, 5, 64), np.float16)).to('Ascend'))
    scheduler.replay()
    ms.runtime.synchronize()
    before = scheduler.timing_stats()
    for length in (3, 5, 3):
        data = (np.arange(2 * length * 64, dtype=np.float32).reshape(1, 2, length, 64) / 512).astype(np.float16)
        root.assign_value(Tensor(data).to('Ascend'))
        expected = ops.flash_attention_score(root, root, root, 2, input_layout='BNSD').asnumpy()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    after = scheduler.timing_stats()
    assert calls == [1, 1]
    assert after['plan_cache_size'] == 2
    assert after['replanning_calls'] == before['replanning_calls']
    assert after['cache_hits'] - before['cache_hits'] == 3


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
@pytest.mark.parametrize('axis,keep_dims', [(-1, True), (1, False), ((), False)])
def test_symint_legacy_reduce_mean_frontend_uses_original_operator(dtype, axis, keep_dims):
    """
    Feature: Legacy single-Tensor operators retain an actual Frontend replay boundary.
    Description: Mix generated PyBoost producers/consumers with unchanged ops.mean.
    Expectation: Shape/value changes agree exactly with eager after one Python capture.
    """
    scheduler = controller()
    root = Tensor(np.ones((1, 3, 64), dtype)).to('Ascend')
    calls = []

    def body(value):
        squared = mint.mul(value, value)
        reduced = ops.mean(squared, axis=axis, keep_dims=keep_dims)
        # The legacy result is materialized, but its shape must still refer to
        # the fresh replay producer, including when it is only used as a shape.
        return mint.add(reduced.reshape(reduced.shape), 1.0)

    def workload(value):
        calls.append(1)
        return body(value)

    scheduler.capture(workload, root)
    for length in (7, 2, 11, 3):
        data = (np.arange(length * 64).reshape(1, length, 64) / 128).astype(dtype)
        root.assign_value(Tensor(data).to('Ascend'))
        expected = body(root).asnumpy().copy()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    assert calls == [1]
    stats = scheduler.timing_stats()
    assert stats['replanning_calls'] == stats['device_replay_entries'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_legacy_reduce_mean_warm_backend_reuses_both_shape_plans():
    """
    Feature: Legacy Frontend capture remains compatible with cached Backend execution.
    Description: Prepare two lengths, then change input values and alternate cache hits.
    Expectation: Original ReduceMean outputs match eager without further Python calls.
    """
    controller()
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                         replay_level='auto', dynamic_shape_policy='specialize')
    root = Tensor(np.ones((1, 3, 64), np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        return ops.mean(mint.mul(value, value), axis=-1, keep_dims=True)

    scheduler.capture(workload, root)
    root.assign_value(Tensor(np.ones((1, 7, 64), np.float32)).to('Ascend'))
    scheduler.replay()
    ms.runtime.synchronize()
    before = scheduler.timing_stats()
    for length in (3, 7, 3):
        data = (np.arange(length * 64).reshape(1, length, 64) / 128).astype(np.float32)
        root.assign_value(Tensor(data).to('Ascend'))
        expected = ops.mean(mint.mul(root, root), axis=-1, keep_dims=True).asnumpy().copy()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    after = scheduler.timing_stats()
    assert calls == [1, 1]
    assert after['plan_cache_size'] == 2
    assert after['replanning_calls'] == before['replanning_calls']
    assert after['cache_hits'] - before['cache_hits'] == 3
    assert after['device_replay_entries'] > before['device_replay_entries']


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('setup', ['frontend', 'backend_warm'])
def test_symint_legacy_stop_gradient_preserves_fresh_producer(setup):
    """
    Feature: Legacy VM aliases remain connected to their producer during replay.
    Description: A RoPE-style cosine is stopped, expanded and used at a different length.
    Expectation: No capture-time extent or value survives in the stop_gradient result.
    """
    scheduler = controller()
    if setup == 'backend_warm':
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                             replay_level='auto', dynamic_shape_policy='specialize')
    root = Tensor(np.ones((1, 3, 8), np.float32)).to('Ascend')
    calls = []

    def body(value):
        frozen = ops.stop_gradient(mint.cos(value))
        frozen = frozen.reshape(frozen.shape)
        return frozen.unsqueeze(1) * value.unsqueeze(1)

    def workload(value):
        calls.append(1)
        return body(value)

    scheduler.capture(workload, root)
    if setup == 'backend_warm':
        for length in (7, 2):
            root.assign_value(Tensor(np.ones((1, length, 8), np.float32)).to('Ascend'))
            scheduler.replay()
    before = scheduler.timing_stats()
    for length in (7, 2, 3):
        root.assign_value(Tensor(np.full((1, length, 8), 2.0, np.float32)).to('Ascend'))
        expected = body(root).asnumpy().copy()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    assert calls == ([1] if setup == 'frontend' else [1, 1, 1])
    assert scheduler.timing_stats()['replanning_calls'] == before['replanning_calls']


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_cached_slices_do_not_pin_one_mask_per_consumer():
    """
    Feature: Frontend-produced slice resources are intermediates, not external constants.
    Description: Twenty-four float32 consumers slice one private float16 causal-mask-like allocation.
    Expectation: Capturing a scalar result does not retain twenty-four mask copies.
    """
    controller()
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                         replay_level='auto', dynamic_shape_policy='specialize')
    width = 256
    root = Tensor(np.zeros((1, 16, width, width), np.float32)).to('Ascend')
    ms.runtime.synchronize()
    before = ms.runtime.memory_allocated()

    def workload(value):
        length = value.shape[-1]
        mask = mint.ones((length, length), dtype=ms.float16)
        mask = mint.mul(mask, ops.mean(value).to(ms.float16))
        mask = mask[None, None, :, :].broadcast_to((1, 1, -1, -1)).clone()
        mask[:, :, :, :length] = -mask[:, :, :, :length]
        result = value
        for _ in range(24):
            result = mint.add(result, mask[:, :, :, :length])
        return ops.mean(result)

    actual = scheduler.capture(workload, root)
    np.testing.assert_array_equal(actual.asnumpy(), np.float32(0))
    extra = ms.runtime.memory_allocated() - before
    assert extra < 8 * width * width * 4, f'Unexpected pinned intermediate bytes: {extra}'
    root.assign_value(Tensor(np.ones((1, 16, width, width), np.float32)).to('Ascend'))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.float32(-23))
    assert ms.runtime.memory_allocated() - before < 8 * width * width * 4


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('probability,training', [(0.0, True), (0.5, False)])
@pytest.mark.parametrize('setup', ['frontend', 'backend_warm'])
def test_symint_dropout_identity_and_legacy_results_use_frontend_promises(probability, training, setup):
    """
    Feature: Proven identity branches and legacy outputs keep the Frontend fast path.
    Description: A legacy reduction flows through dropout and stop_gradient at changing lengths.
    Expectation: One capture, fresh exact results, and no materialized intermediate rebinding.
    """
    scheduler = controller()
    if setup == 'backend_warm':
        scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                             replay_level='auto', dynamic_shape_policy='specialize')
    root = Tensor(np.ones((1, 3, 8), np.float32)).to('Ascend')
    calls = []

    def body(value):
        reduced = ops.mean(mint.mul(value, value), axis=-1, keep_dims=True)
        unchanged = mint.nn.functional.dropout(reduced, p=probability, training=training)
        return ops.stop_gradient(unchanged) + value

    def workload(value):
        calls.append(1)
        return body(value)

    scheduler.capture(workload, root)
    plan = scheduler.capture_report()['plan']
    assert plan['shape_invariant_identity_entries'] >= 1
    if setup == 'frontend':
        assert plan['frontend_stub_replay'], plan['frontend_stub_replay_reject_reason']
        assert plan['frontend_materialized_replay_bindings'] == 0
    else:
        for length in (7, 2, 11):
            root.assign_value(Tensor(np.ones((1, length, 8), np.float32)).to('Ascend'))
            scheduler.replay()
        ms.runtime.synchronize()
    before = scheduler.timing_stats()
    for length in (7, 2, 11, 3):
        values = (np.arange(length * 8).reshape(1, length, 8) / 16).astype(np.float32)
        root.assign_value(Tensor(values).to('Ascend'))
        expected = body(root).asnumpy().copy()
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), expected)
    assert calls == ([1] if setup == 'frontend' else [1, 1, 1, 1])
    after = scheduler.timing_stats()
    assert after['replanning_calls'] == before['replanning_calls']
    if setup == 'backend_warm':
        assert after['cache_hits'] - before['cache_hits'] == 4
        assert after['device_replay_entries'] > before['device_replay_entries']


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_empty_dropout_is_not_a_shape_invariant_identity():
    """
    Feature: Empty-input shortcut must not be generalized to nonempty input.
    Description: Dropout with p=1 and training=True is an identity only for the empty capture input.
    Expectation: No identity proof and correct zeros after the input becomes nonempty.
    """
    scheduler = controller()
    root = Tensor(np.empty((0, 4), np.float32)).to('Ascend')

    def workload(value):
        dropped = mint.nn.functional.dropout(value, p=1.0, training=True)
        return mint.add(dropped, 1.0)

    scheduler.capture(workload, root)
    assert scheduler.capture_report()['plan']['shape_invariant_identity_entries'] == 0
    root.assign_value(Tensor(np.full((3, 4), 2.0, np.float32)).to('Ascend'))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.ones((3, 4), np.float32))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_inferred_shape_guards_keep_frontend_pipelined():
    """
    Feature: Inferred output shape guards do not drain backend work unnecessarily.
    Description: Read a produced tensor shape and use it in another operator at changing lengths.
    Expectation: Guards remain active and current output shapes are used without full barriers.
    """
    scheduler = controller()
    root = Tensor(np.ones((3, 4), np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        produced = mint.add(value, 2.0)
        return mint.reshape(produced, (produced.shape[0] * produced.shape[1],))

    scheduler.capture(workload, root)
    plan = scheduler.capture_report()['plan']
    assert plan['frontend_stub_replay'], plan['frontend_stub_replay_reject_reason']
    assert plan['frontend_shape_guard_inferred_entries'] >= 1
    for rows in (7, 2, 11, 3):
        values = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
        root.assign_value(Tensor(values).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), (values + 2).reshape(-1))
    assert calls == [1]


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_value_dependent_shape_guards_retain_synchronization():
    """
    Feature: Value-dependent output guards keep their synchronization and branch checks.
    Description: NonZero keeps the same input shape while its output extent and Python branch change.
    Expectation: Same-branch replay observes fresh extents, and a branch change replans exactly once.
    """
    scheduler = controller()
    root = Tensor(np.array([1, 0, 0, 0], np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        indices = mint.nonzero(value)
        if indices.shape[0] < 3:
            return mint.add(indices, 10)
        return mint.add(indices, 20)

    scheduler.capture(workload, root)
    plan = scheduler.capture_report()['plan']
    assert plan['frontend_stub_replay'], plan['frontend_stub_replay_reject_reason']
    assert plan['frontend_shape_guard_sync_entries'] >= 1
    for values, bias in (([1, 0, 2, 0], 10), ([1, 2, 3, 4], 20)):
        array = np.array(values, np.float32)
        root.assign_value(Tensor(array).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.argwhere(array) + bias)
    assert calls == [1, 1]
    assert scheduler.timing_stats()['replanning_calls'] == 1


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_symint_warm_backend_guards_scalar_arguments_not_just_tensor_shapes():
    """
    Feature: Warm Backend can reuse SymInt arguments only when their values still match.
    Description: NonZero extent chooses a narrow offset; all root and consumer tensor shapes stay unchanged.
    Expectation: A matching argument uses Backend, but a changed offset resolves again through Frontend.
    """
    controller()
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False, enable_symint=True,
                                         replay_level='auto', dynamic_shape_policy='specialize')
    root = Tensor(np.array([1, 0, 2, 0], np.float32)).to('Ascend')
    table = Tensor(np.arange(100, 104, dtype=np.float32)).to('Ascend')
    calls = []

    def workload(value):
        calls.append(1)
        indices = mint.nonzero(value)
        return mint.narrow(table, 0, indices.shape[0] - 1, 1) + 0.0

    scheduler.capture(workload, root)
    root.assign_value(Tensor(np.array([2, 3, 0, 0], np.float32)).to('Ascend'))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.array([101.0], np.float32))
    assert scheduler.capture_report()['plan']['symint_guarded_device_entries'] >= 1
    for values, expected in (([0, 0, 0, 1], 100.0), ([1, 2, 3, 0], 102.0), ([1, 0, 2, 0], 101.0)):
        root.assign_value(Tensor(np.array(values, np.float32)).to('Ascend'))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.array([expected], np.float32))
    assert calls == [1]
    assert scheduler.timing_stats()['replanning_calls'] == 0
