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

import numpy as np

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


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
    x = Tensor(np.ones(tensor_shape, np.float32)).to("Ascend")
    ms.runtime.synchronize()
    baseline = ms.runtime.memory_allocated()

    def workload(value):
        result = mint.add(value, 1.0)
        for _ in range(10):
            result = mint.mul(result, 1.01)
        return mint.add(result, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    ms.runtime.synchronize()
    capture_allocated = ms.runtime.memory_allocated()
    expected = 2.0 * (1.01 ** 10) + 2.0
    assert np.allclose(captured.asnumpy(), expected, rtol=1e-5, atol=1e-5)
    # The final output and small runtime metadata may remain live. The ten
    # same-sized intermediates must not remain allocated through closures.
    assert capture_allocated - baseline < 3 * tensor_bytes

    for index in range(3):
        input_value = float(index + 2)
        x.assign_value(Tensor(np.full(tensor_shape, input_value, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        replay_expected = (input_value + 1.0) * (1.01 ** 10) + 2.0
        assert np.allclose(replayed.asnumpy(), replay_expected, rtol=1e-5, atol=1e-5)
        assert ms.runtime.memory_allocated() - baseline < 3 * tensor_bytes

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
