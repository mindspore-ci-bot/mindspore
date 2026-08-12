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
"""System tests for explicit LazyScheduler capture/replay."""

import gc
import threading

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, _lazy_scheduler_state, mint, ops
from mindspore._c_expression import pyboost_detach
from mindspore.common.api import _pynative_executor
from tests.mark_utils import arg_mark


pytestmark = pytest.mark.skipif(
    not _lazy_scheduler_state.is_lazy_scheduler_available(),
    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON",
)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_capture_exception_releases_owner():
    """
    Feature: LazyScheduler explicit capture cleanup.
    Description: A workload raises after submitting asynchronous device work during capture.
    Expectation: Capture cleanup preserves the original error and a subsequent plan can capture and replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")

    def failing_workload(value):
        mint.add(value, 1.0)
        raise RuntimeError("intentional capture failure")

    def healthy_workload(value):
        return mint.mul(value, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    with pytest.raises(RuntimeError, match="intentional capture failure"):
        scheduler.capture(failing_workload, x)

    captured = scheduler.capture(healthy_workload, x)
    expected = np.arange(8, dtype=np.float32) * 2.0
    assert np.array_equal(captured.asnumpy(), expected)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_replay_releases_intermediate_memory():
    """
    Feature: LazyScheduler explicit capture/replay.
    Description: Replay closures retain descriptors but release intermediate device allocations.
    Expectation: Results are stable and live allocation does not grow with the captured chain length.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    tensor_shape = (1024, 1024)
    tensor_bytes = int(np.prod(tensor_shape)) * np.dtype(np.float32).itemsize
    chain_length = 64
    x = Tensor(np.ones(tensor_shape, np.float32)).to("Ascend")
    ms.runtime.synchronize()
    baseline = ms.runtime.memory_allocated()

    def workload(value):
        result = mint.add(value, 1.0)
        for _ in range(chain_length):
            result = mint.mul(result, 1.001)
        return mint.add(result, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    ms.runtime.synchronize()
    capture_allocated = ms.runtime.memory_allocated()
    expected = 2.0 * (1.001 ** chain_length) + 2.0
    assert np.allclose(captured.asnumpy(), expected, rtol=1e-5, atol=1e-5)
    # The final output and small runtime metadata may remain live. The long
    # chain of same-sized intermediates must not remain allocated through
    # replay closures.
    assert capture_allocated - baseline < 3 * tensor_bytes

    for index in range(3):
        input_value = float(index + 2)
        x.assign_value(Tensor(np.full(tensor_shape, input_value, np.float32)).to("Ascend"))
        ms.runtime.synchronize()
        replay_baseline = ms.runtime.memory_allocated()
        ms.runtime.reset_max_memory_allocated()
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        replay_peak_delta = ms.runtime.max_memory_allocated() - replay_baseline
        replay_expected = (input_value + 1.0) * (1.001 ** chain_length) + 2.0
        assert np.allclose(replayed.asnumpy(), replay_expected, rtol=1e-5, atol=1e-5)
        assert ms.runtime.memory_allocated() - baseline < 3 * tensor_bytes
        # Replay need not match eager's instantaneous allocation frontier.
        # It may enqueue the complete eager-sized chain before the device
        # frees intermediates, but it must not amplify that footprint beyond
        # one same-sized allocation for each operator output.
        assert replay_peak_delta < (chain_length + 2) * tensor_bytes

    del replayed, captured, scheduler, x
    gc.collect()
    ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_value_dependent_shape_uses_frontend_replay():
    """
    Feature: LazyScheduler symbolic-shape replay boundary selection.
    Description: A value-dependent NonZero output cannot use a captured Device shape and falls back to Frontend.
    Expectation: Replay observes changed input values and publishes a differently shaped result through the same stub.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([[1, 0], [0, 2]], np.float32)).to("Ascend")

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(mint.nonzero, x)
    ms.runtime.synchronize()
    assert np.array_equal(captured.asnumpy(), np.array([[0, 0], [1, 1]], np.int64))

    x.assign_value(Tensor(np.array([[0, 3], [4, 5]], np.float32)).to("Ascend"))
    replayed = scheduler.replay()
    ms.runtime.synchronize()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array([[0, 1], [1, 0], [1, 1]], np.int64))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_python_len_guard_replans_dynamic_control_flow():
    """
    Feature: LazyScheduler guards shapes observed by Python control flow.
    Description: Python len() branches on a value-dependent NonZero extent.
    Expectation: A changed extent rejects the unrolled trace and replans before publishing a result.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        if len(indices) < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))

    x.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1

    same_path = scheduler.replay()
    assert np.array_equal(same_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1
    assert stats["cache_hits"] == 2


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_view_bridge_rebinds_tensor():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: A backend-only view bridge consumes a fresh Frontend tensor and feeds a Frontend suffix.
    Expectation: The view address follows the replay tensor rather than retaining the captured allocation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([[1, 0], [0, 2]], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        return mint.add(indices[:, :1], 1)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [2]], np.int64))

    # Keep the value-dependent output shape unchanged while changing its data,
    # so SliceExtView remains a legal Device bridge after Frontend replay.
    x.assign_value(Tensor(np.array([[0, 0], [3, 4]], np.float32)).to("Ascend"))
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array([[2], [2]], np.int64))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_identity_consumes_compact_device_output():
    """
    Feature: LazyScheduler mixed Device and Frontend replay.
    Description: A same-dtype ToDtype Frontend boundary consumes a compact FlashAttention output.
    Expectation: Its surviving input stub is rebound to the current Device descriptor before downstream replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    rng = np.random.default_rng(11)
    query = Tensor(rng.normal(size=(1, 1, 2, 16)).astype(np.float16)).to("Ascend")
    key = Tensor(rng.normal(size=(1, 1, 1, 16)).astype(np.float16)).to("Ascend")
    value = Tensor(rng.normal(size=(1, 1, 1, 16)).astype(np.float16)).to("Ascend")
    attention_mask = Tensor(np.zeros((1, 1, 1, 1), np.bool_)).to("Ascend")
    weight = Tensor(rng.normal(size=(32, 8)).astype(np.float16)).to("Ascend")

    def workload(q, k, v, mask, projection):
        attention = ops.flash_attention_score(
            q,
            k,
            v,
            head_num=2,
            attn_mask=mask,
            keep_prob=1.0,
            scalar_value=16 ** -0.5,
            input_layout="BSND",
        )
        converted = attention.to(attention.dtype)
        return mint.matmul(converted.reshape((1, 1, 32)).contiguous(), projection)

    expected = workload(query, key, value, attention_mask, weight).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, query, key, value, attention_mask, weight)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_legacy_backend_consumes_compact_device_output():
    """
    Feature: LazyScheduler mixed backend replay.
    Description: Legacy ReduceMean consumes a compact PyBoost PowTensorScalar output, as in Llama RMSNorm.
    Expectation: The legacy task is rebound to each replay descriptor instead of reading its released capture tensor.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    rng = np.random.default_rng(17)
    input_array = (rng.normal(size=(1, 16, 64)) * 0.01).astype(np.float16)
    x = Tensor(input_array).to("Ascend")

    def workload(value):
        value_fp32 = value.to(ms.float32)
        variance = value_fp32.pow(2).mean(-1, keep_dims=True)
        return value_fp32 * ops.rsqrt(variance + 1e-6)

    expected = workload(x).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), expected)

    for offset in (0.0, 0.01, -0.02):
        changed = (input_array + np.float16(offset)).astype(np.float16)
        x.assign_value(Tensor(changed).to("Ascend"))
        expected = workload(x).asnumpy().copy()
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_legacy_static_backend_replans_changed_input_shape():
    """
    Feature: LazyScheduler legacy static backend replay guards.
    Description: A closure-owned ReduceMean input changes only along its reduced dimension.
    Expectation: The static compiled task is rejected and eagerly replanned even though its output shape is unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    closure_input = Tensor(np.arange(64, dtype=np.float32).reshape(2, 32)).to("Ascend")

    def workload():
        return closure_input.mean(-1, keep_dims=True)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload)
    assert np.array_equal(captured.asnumpy(), np.arange(64, dtype=np.float32).reshape(2, 32).mean(-1, keepdims=True))

    changed = np.arange(32, dtype=np.float32).reshape(2, 16)
    closure_input.assign_value(Tensor(changed).to("Ascend"))
    replayed = scheduler.replay()
    assert np.array_equal(replayed.asnumpy(), changed.mean(-1, keepdims=True))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_scalar_output_uses_frontend_for_changed_input_shape():
    """
    Feature: LazyScheduler scalar-output Device guards and Frontend fallback.
    Description: A closure-owned reduction input changes shape while its output remains scalar.
    Expectation: Replay rejects the capture-shaped Device descriptor and rebuilds it without Python replanning.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    closure_input = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(lambda: mint.sum(closure_input))
    assert np.array_equal(captured.asnumpy(), np.array(28.0, np.float32))

    changed = (np.arange(12, dtype=np.float32) + 10.0).reshape(3, 4)
    closure_input.assign_value(Tensor(changed).to("Ascend"))
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array(changed.sum(), np.float32))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 0
    assert stats["replanning_calls"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_nested_offset_views_keep_storage_metadata():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: Two offset slices consume a reshaped value-dependent Frontend tensor.
    Expectation: Rebinding one child view does not overwrite its base or sibling view metadata.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.ones((4, 2), np.float32)).to("Ascend")

    def workload(value):
        reshaped = mint.nonzero(value).to(ms.float32).reshape(1, 2, 2, 4)
        left = reshaped[..., :2]
        right = reshaped[..., 2:]
        return mint.cat((-right, left), dim=-1)

    expected = workload(x).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_inplace_slice_rebinds_released_alias():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: An InplaceCopy destination is a synchronous slice alias whose captured allocation was released.
    Expectation: Replay reconnects the slice to the fresh Frontend base tensor, including after input data changes.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(4, dtype=np.float32).reshape(2, 2)).to("Ascend")

    def workload(value):
        target = mint.zeros_like(value)
        target[:, :] = mint.add(value, 1)
        return mint.mul(target, 2)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[2, 4], [6, 8]], np.float32))

    for input_value in (3, 4, 5):
        x.assign_value(Tensor(np.full((2, 2), input_value, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), np.full((2, 2), 2 * (input_value + 1), np.float32))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_preserves_closure_owned_view_storage():
    """
    Feature: LazyScheduler external input lifetime across a view.
    Description: A view of a closure-owned Tensor feeds a Frontend matmul while intermediates are released.
    Expectation: Replay preserves the externally owned base storage and reproduces eager results.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    inv_freq_storage = Tensor(np.linspace(2.0, 0.01, 65, dtype=np.float32)).to("Ascend")

    def workload():
        position_ids = mint.arange(8).unsqueeze(0)
        inv_freq = inv_freq_storage[1:]
        inv_freq_expanded = inv_freq[None, :, None].float().broadcast_to((position_ids.shape[0], -1, 1))
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).swapaxes(1, 2)
        embedding = mint.cat((freqs, freqs), dim=-1)
        return embedding.cos().to(ms.float16)

    expected = workload().asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_preserves_gradient_outputs():
    """
    Feature: LazyScheduler final-output lifetime for gradient replay.
    Description: A value-and-grad call returns a scalar loss and a Tensor gradient through different wrappers.
    Expectation: Capture and replay keep both final allocations live while releasing intermediates.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).to("Ascend")

    def loss_fn(value):
        return mint.sum(mint.mul(value, value))

    grad_fn = ms.value_and_grad(loss_fn, grad_position=0)
    expected_loss, expected_grad = grad_fn(x)
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured_loss, captured_grad = scheduler.capture(grad_fn, x)
    assert np.array_equal(captured_loss.asnumpy(), expected_loss.asnumpy())
    assert np.array_equal(captured_grad.asnumpy(), expected_grad.asnumpy())

    replayed_loss, replayed_grad = scheduler.replay()
    assert replayed_loss is captured_loss
    assert replayed_grad is captured_grad
    assert np.array_equal(replayed_loss.asnumpy(), expected_loss.asnumpy())
    assert np.array_equal(replayed_grad.asnumpy(), expected_grad.asnumpy())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_select_view_uses_rebound_input():
    """
    Feature: LazyScheduler Device-only view bridge after Frontend replay.
    Description: A SelectExtView consumes a fresh Frontend Tensor whose capture-time wrapper can expire.
    Expectation: Replay derives the view address from the current logical input and preserves input updates.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    def workload(value):
        base = mint.mul(value, 2)
        selected = base[1]
        return mint.add(selected, 3)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([11, 13, 15, 17], np.float32))

    for input_value in (2, 4, 6):
        x.assign_value(Tensor(np.full((2, 4), input_value, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), np.full((4,), 2 * input_value + 3, np.float32))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_inplace_copy_preserves_full_slice_base():
    """
    Feature: LazyScheduler alias lifetime across synchronous in-place assignment.
    Description: A full slice is filled and copied back through same-dtype view wrappers, as in Qwen's causal mask.
    Expectation: Replay updates the logical base allocation instead of an expired capture-time alias.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    sequence_length = 8
    attention_mask = Tensor(np.ones((1, sequence_length), np.bool_)).to("Ascend")
    cache_position = mint.arange(sequence_length)
    min_value = Tensor(np.finfo(np.float32).min, ms.float32).to("Ascend")

    def workload(mask):
        causal_mask = mint.ones((sequence_length, sequence_length), dtype=ms.float32) * min_value
        diagonal_attend_mask = mint.arange(sequence_length) > cache_position.reshape(-1, 1)
        causal_mask *= diagonal_attend_mask
        causal_mask = causal_mask[None, None, :, :].broadcast_to((1, 1, -1, -1)).clone()

        padding_mask = causal_mask[:, :, :, :sequence_length] + mask[:, None, None, :]
        padding_mask = padding_mask == 0
        causal_mask = causal_mask.to(ms.float32)
        causal_mask[:, :, :, :sequence_length] = causal_mask[:, :, :, :sequence_length].masked_fill(
            padding_mask, min_value.to(ms.float32)
        )
        causal_mask = causal_mask.to(ms.float32)
        return mint.add(causal_mask, 7.0)

    expected = workload(attention_mask).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, attention_mask)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_overhead_stats_and_cache_miss_replanning():
    """
    Feature: LazyScheduler overhead accounting and explicit replay plan cache.
    Description: Replays hit the cached plan; clearing the cache triggers eager recapture and replanning.
    Expectation: Timings and hit/miss counters are populated and both plans produce correct results.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).to("Ascend")

    def workload(value):
        return mint.add(mint.mul(value, 2.0), 3.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=1, verbose=False)
    captured = scheduler.capture(workload, x)
    expected = np.arange(16, dtype=np.float32).reshape(4, 4) * 2.0 + 3.0
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert np.array_equal(replayed.asnumpy(), expected)

    stats = scheduler.timing_stats()
    assert stats["planning_calls"] == 1
    assert stats["planning_total_us"] > 0
    assert stats["cache_hits"] == 3
    assert stats["cache_misses"] == 0
    assert stats["static_guard_calls"] == 3
    assert stats["symbolic_guard_calls"] >= 3
    assert stats["device_region_guard_calls"] >= 3
    assert stats["device_regions_avg_per_replay"] >= 1.0
    assert stats["guard_validation_total_us"] >= stats["static_guard_total_us"]
    assert stats["guard_validation_total_us"] <= (
        stats["static_guard_total_us"] + stats["symbolic_guard_total_us"]
    )

    scheduler.clear_plan_cache()
    replanned = scheduler.replay()
    assert np.array_equal(replanned.asnumpy(), expected)
    stats = scheduler.timing_stats(log_summary=True)
    assert stats["cache_misses"] == 1
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1
    assert stats["replanning_total_us"] > 0
    assert stats["plan_cache_size"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_cached_reorder_respects_forced_flush_fence():
    """
    Feature: LazyScheduler replay-order semantic fences.
    Description: Python waits for the first of two independent operators before the second is submitted.
    Expectation: The cached plan never waits for that future task and both invocations complete correctly.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    shape = (32, 32)
    x = Tensor(np.full(shape, 3.0, np.float32)).to("Ascend")
    y = Tensor(np.full(shape, 5.0, np.float32)).to("Ascend")
    z = Tensor(np.full(shape, 2.0, np.float32)).to("Ascend")
    signature_shapes = [list(shape), list(shape)]
    signature_dtypes = ["Float32", "Float32"]
    records = [
        {"op_name": name, "input_shapes": signature_shapes, "input_dtypes": signature_dtypes,
         "cpu_us": cpu_us, "npu_us": 1.0}
        for name, cpu_us in (("AddExt", 100.0), ("Add", 100.0), ("Mul", 1.0))
    ]

    ms.runtime.register_lazy_scheduler_op_costs(records, clear=True)
    try:
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
        for _ in range(2):
            with scheduler:
                waited = mint.add(x, z)
                assert np.array_equal(waited.asnumpy(), np.full(shape, 5.0, np.float32))
                independent = mint.mul(y, z)
                output = mint.add(waited, independent)
            ms.runtime.synchronize()
            assert np.array_equal(output.asnumpy(), np.full(shape, 15.0, np.float32))
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_unsupported_capture_restores_uncaptured_state():
    """
    Feature: LazyScheduler explicit capture cleanup.
    Description: A workload with no replayable tasks is rejected by strict capture.
    Expectation: Replay remains unavailable and a subsequent valid capture succeeds.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

    with pytest.raises(RuntimeError, match="did not produce a reusable replay plan"):
        scheduler.capture(lambda value: value, x)
    with pytest.raises(RuntimeError, match="only be called after 'capture'"):
        scheduler.replay()

    captured = scheduler.capture(lambda value: mint.add(value, 2.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) + 2.0)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_rejects_unrecorded_frontend_task():
    """
    Feature: LazyScheduler explicit capture completeness.
    Description: Detach, raw storage copy, and compiled graphs enqueue work with no replay representation.
    Expectation: Capture rejects each incomplete queue instead of replaying capture-time state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

    def workload(value):
        return mint.add(pyboost_detach(value), 1.0)

    with pytest.raises(RuntimeError, match="passthrough frontend tasks are not represented"):
        scheduler.capture(workload, x)

    storage_target = Tensor(np.zeros(8, dtype=np.float32)).to("Ascend")

    def storage_workload(value):
        storage_target.untyped_storage().copy_(value.untyped_storage())
        return mint.add(storage_target, 1.0)

    with pytest.raises(RuntimeError, match="storage copy frontend tasks are not represented"):
        scheduler.capture(storage_workload, x)

    @ms.jit
    def graph_stage(value):
        return value * 2.0

    assert np.array_equal(graph_stage(x).asnumpy(), np.arange(8, dtype=np.float32) * 2.0)
    with pytest.raises(RuntimeError, match="compiled graph execution is not represented"):
        scheduler.capture(lambda value: mint.add(graph_stage(value), 1.0), x)

    captured = scheduler.capture(lambda value: mint.mul(value, 2.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) * 2.0)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_rejects_python_generator_state_capture():
    """
    Feature: LazyScheduler explicit capture and random-generator state.
    Description: mint.rand advances its Python Generator before submitting the random operator.
    Expectation: Strict capture rejects a plan that would reuse the capture-time random offset.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

    with pytest.raises(RuntimeError, match="Generator state advancement cannot be replayed"):
        scheduler.capture(lambda: mint.rand(8))

    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    with pytest.raises(RuntimeError, match="Generator state advancement cannot be replayed"):
        scheduler.capture(lambda value: mint.nn.functional.dropout(value, p=0.5, training=True), x)

    for p, training in ((0.0, True), (0.5, False)):
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
        captured = scheduler.capture(
            lambda value: mint.add(mint.nn.functional.dropout(value, p=p, training=training), 1.0), x
        )
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) + 1.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(lambda value: mint.add(value, 1.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) + 1.0)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_rejects_python_tensor_value_control_flow():
    """
    Feature: LazyScheduler explicit capture and Python Tensor value observation.
    Description: A workload selects an operator by materializing a Tensor scalar with item().
    Expectation: Capture rejects the data-dependent trace instead of replaying a stale branch.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array(1.0, np.float32)).to("Ascend")
    observers = ((lambda value: value.item(), "item"),
                 (lambda value: value.asnumpy().item(), "asnumpy"),
                 (lambda value: len(value.stride()), "stride"),
                 (lambda value: len(repr(value)), "__repr__"),
                 (lambda value: value.data_ptr(), "data_ptr"))
    for observer, operation in observers:
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

        def workload(value):
            if observer(value) > 0:
                return mint.add(value, 1.0)
            return mint.mul(value, 2.0)

        with pytest.raises(RuntimeError, match=rf"Tensor\.{operation} value observation cannot be replayed"):
            scheduler.capture(workload, x)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(lambda value: mint.add(value, 2.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array(3.0, np.float32))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_replay_guards_layout_changes():
    """
    Feature: LazyScheduler Device replay layout guards.
    Description: Inputs change between contiguous and transposed storage, including a changed-shape closure input.
    Expectation: Replay selects a compatible tier, preserves values, and does not require Python replanning.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3)).to("Ascend")
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(lambda value: mint.add(value, 1.0), x)
    assert np.array_equal(captured.asnumpy(), np.arange(6, dtype=np.float32).reshape(2, 3) + 1.0)

    transposed = ops.transpose(
        Tensor(np.arange(6, dtype=np.float32).reshape(3, 2)).to("Ascend"), (1, 0)
    )
    transposed_expected = transposed.asnumpy().copy() + 1.0
    assert not transposed.is_contiguous()
    x.assign_value(transposed)
    assert not x.is_contiguous()
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), transposed_expected)
    assert scheduler.timing_stats()["fallback_calls"] == 0

    contiguous = Tensor(np.full((2, 3), 7.0, np.float32)).to("Ascend")
    x.assign_value(contiguous)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.full((2, 3), 8.0, np.float32))
    assert scheduler.timing_stats()["fallback_calls"] == 0

    closure_input = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3)).to("Ascend")
    closure_scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    closure_output = closure_scheduler.capture(lambda: mint.add(closure_input, 1.0))
    changed_shape_view = ops.transpose(
        Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend"), (1, 0)
    )
    changed_shape_expected = changed_shape_view.asnumpy().copy() + 1.0
    assert not changed_shape_view.is_contiguous()
    closure_input.assign_value(changed_shape_view)
    assert not closure_input.is_contiguous()
    replayed = closure_scheduler.replay()
    assert replayed is closure_output
    assert np.array_equal(replayed.asnumpy(), changed_shape_expected)
    assert closure_scheduler.timing_stats()["fallback_calls"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_replans_changed_closure_tensor_dtype():
    """
    Feature: LazyScheduler replay-root guards.
    Description: Python control flow selects an operation from the dtype of a closure-owned Tensor.
    Expectation: Changing that Tensor's dtype invalidates the trace before dispatch and eagerly replans the branch.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    closure_input = Tensor(np.arange(4, dtype=np.float32)).to("Ascend")

    def workload():
        if closure_input.dtype == ms.float32:
            return mint.add(closure_input, 1.0)
        return mint.mul(closure_input, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload)
    assert np.array_equal(captured.asnumpy(), np.arange(4, dtype=np.float32) + 1.0)

    closure_input.assign_value(Tensor(np.arange(4, dtype=np.float16)).to("Ascend"))
    replayed = scheduler.replay()
    assert np.array_equal(replayed.asnumpy(), np.arange(4, dtype=np.float16) * 2.0)
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_rejects_non_tensor_output_leaves():
    """
    Feature: LazyScheduler output publication.
    Description: A captured workload returns a Tensor together with a Python scalar.
    Expectation: Capture rejects the scalar instead of returning its stale capture-time value on replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

    with pytest.raises(RuntimeError, match="only supports Tensor leaves"):
        scheduler.capture(lambda value: (mint.add(value, 1.0), 1), x)

    captured = scheduler.capture(lambda value: mint.mul(value, 2.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) * 2.0)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_replans_after_executor_resource_reset():
    """
    Feature: LazyScheduler replay-plan lifetime.
    Description: PyNative executor resources and compiler caches are cleared after capture.
    Expectation: The stale queue is not reused and replay installs a freshly captured plan.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    scheduler.capture(lambda value: mint.add(value, 3.0), x)
    _pynative_executor.clear_res()

    replayed = scheduler.replay()
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) + 3.0)
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_capture_excludes_unrelated_thread_work():
    """
    Feature: LazyScheduler capture provenance across asynchronous stages.
    Description: Another Python thread submits and completes a disjoint mint operation while capture is open.
    Expectation: Replay executes only capture-originated work and does not update the unrelated result.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    unrelated_input = Tensor(np.full(8, 3.0, np.float32)).to("Ascend")
    start_unrelated = threading.Event()
    unrelated_done = threading.Event()
    holder = {}

    def unrelated_worker():
        try:
            if not start_unrelated.wait(timeout=30):
                raise TimeoutError("capture did not release the unrelated worker")
            holder["output"] = mint.mul(unrelated_input, 5.0)
            holder["captured_value"] = holder["output"].asnumpy().copy()
        except BaseException as error:  # Propagate worker failures to the test thread.
            holder["error"] = error
        finally:
            unrelated_done.set()

    worker = threading.Thread(target=unrelated_worker)
    worker.start()

    def workload(value):
        result = mint.add(value, 1.0)
        start_unrelated.set()
        assert unrelated_done.wait(timeout=30)
        if "error" in holder:
            raise holder["error"]
        return mint.mul(result, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    try:
        captured = scheduler.capture(workload, x)
        assert np.array_equal(captured.asnumpy(), (np.arange(8, dtype=np.float32) + 1.0) * 2.0)
        unrelated_input.assign_value(Tensor(np.full(8, 7.0, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        assert replayed is captured
        assert np.array_equal(holder["output"].asnumpy(), holder["captured_value"])
    finally:
        start_unrelated.set()
        worker.join(timeout=30)
    assert not worker.is_alive()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_python_shape_property_replans_dynamic_control_flow():
    """
    Feature: LazyScheduler guards Tensor.shape values observed by Python control flow.
    Description: A branch reads a value-dependent NonZero output extent through Tensor.shape.
    Expectation: A changed extent rejects the captured trace and eagerly replans it.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        if indices.shape[0] < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))

    x.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_shape_replan_does_not_repeat_external_inplace_update():
    """
    Feature: LazyScheduler guard failure is atomic with respect to observable mutation.
    Description: An external in-place update precedes a value-dependent Python shape guard that changes.
    Expectation: The invalid replay prefix is rejected before dispatch and eager replanning updates state once.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")
    counter = Tensor(np.array([0.0], np.float32)).to("Ascend")
    increment = Tensor(np.array([1.0], np.float32)).to("Ascend")

    def workload(data, state):
        state.add_(increment)
        indices = mint.nonzero(data)
        if indices.shape[0] < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, value, counter)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))
    assert np.array_equal(counter.asnumpy(), np.array([1.0], np.float32))

    value.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    assert np.array_equal(counter.asnumpy(), np.array([2.0], np.float32))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_cached_reorder_revalidates_dependency_topology():
    """
    Feature: LazyScheduler cached-plan validation.
    Description: Identical operator signatures acquire an additional producer edge on the second invocation.
    Expectation: Buffered work is safely dispatched and the changed dependency trace is recaptured.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    shape = (32, 32)
    x = Tensor(np.full(shape, 7.0, np.float32)).to("Ascend")
    y = Tensor(np.full(shape, 5.0, np.float32)).to("Ascend")
    z = Tensor(np.full(shape, 2.0, np.float32)).to("Ascend")
    signature_shapes = [list(shape), list(shape)]
    signature_dtypes = ["Float32", "Float32"]
    records = [
        {"op_name": name, "input_shapes": signature_shapes, "input_dtypes": signature_dtypes,
         "cpu_us": cpu_us, "npu_us": 1.0}
        for name, cpu_us in (("SubExt", 1.0), ("Sub", 1.0), ("Mul", 100.0),
                             ("AddExt", 1.0), ("Add", 1.0))
    ]

    ms.runtime.register_lazy_scheduler_op_costs(records, clear=True)
    try:
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
        for use_right in (False, True):
            with scheduler:
                left = mint.sub(x, z)
                right = mint.mul(y, z)
                output = mint.add(left, right if use_right else left)
            ms.runtime.synchronize()
            expected = 15.0 if use_right else 10.0
            assert np.array_equal(output.asnumpy(), np.full(shape, expected, np.float32))
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
