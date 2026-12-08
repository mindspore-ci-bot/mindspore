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
"""RNG transfers and inplace sampling with Adapter's strict device dispatch."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


@pytest.mark.parametrize("offset", [12, 258])
def test_rng_state_slice_preserves_seed(offset):
    """Updating the last eight state bytes must preserve the seed and storage alias."""
    with ms.DeviceCtx("CPU", 0):
        seed = 0x102030405060708
        initial = np.array([seed, 0], dtype=np.uint64).view(np.uint8)
        state = msa.tensor(initial.copy())
        update = msa.tensor([offset], dtype=msa.uint64).view(msa.uint8)
        state[8:] = update
        expected = np.array([seed, offset], dtype=np.uint64).view(np.uint8)
        np.testing.assert_array_equal(state.asnumpy(), expected)
        assert state[8:].view(msa.int64).item() == offset


@pytest.mark.parametrize("source_view", [False, True])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_cpu_slice_assignment_uses_logical_elements(source_view):
    """Native assignment to a CPU RNG byte slice retains its offset and alias."""
    with ms.DeviceCtx("Ascend", 0):
        base = msa.tensor(np.arange(16, dtype=np.uint8), device="cpu")
        original = base.asnumpy().copy()
        indices = slice(8, None)
        alias = base[indices]
        values = np.arange(20, 28, dtype=np.uint8)
        if source_view:
            src_base = msa.tensor(np.repeat(values, 2), device="cpu")
            src = src_base[1::2]
        else:
            src = msa.tensor(values, device="cpu")
        base[indices] = src
        original[indices] = values
        np.testing.assert_array_equal(base.asnumpy(), original)
        np.testing.assert_array_equal(alias.asnumpy(), values)


def test_cpu_copy_from_a_view_into_fresh_storage():
    """A copy into fresh CPU storage reads the source slice's offset and stride."""
    with ms.DeviceCtx("CPU", 0):
        values = np.arange(16, dtype=np.uint8)
        source = msa.tensor(values)[1::2]
        target = msa.empty((8,), dtype=msa.uint8, device="cpu")
        target.copy_(source)
        np.testing.assert_array_equal(target.asnumpy(), values[1::2])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_cpu_bfloat16_view_copy():
    """View copies retain the existing bfloat16 copy support without conversion."""
    with ms.DeviceCtx("Ascend", 0):
        values = np.arange(16, dtype=np.float32)
        base = msa.tensor(values, dtype=msa.bfloat16, device="cpu")
        source = msa.tensor(np.arange(20, 28, dtype=np.float32), dtype=msa.bfloat16, device="cpu")
        base[8:] = source
        values[8:] = np.arange(20, 28, dtype=np.float32)
        np.testing.assert_array_equal(base.float().asnumpy(), values)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("non_blocking", [False, True])
def test_rng_state_roundtrip_across_devices(non_blocking):
    """Explicit H2D/D2H copies accept different input devices in strict mode."""
    with ms.DeviceCtx("Ascend", 0):
        state = msa.npu.get_rng_state()
        expected = state.asnumpy().copy()
        device_state = state.to("npu", non_blocking=non_blocking)
        host_state = device_state.to("cpu", non_blocking=non_blocking)
        ms.runtime.synchronize()
        assert device_state.device.type == "npu" and host_state.device.type == "cpu"
        np.testing.assert_array_equal(device_state.asnumpy(), expected)
        np.testing.assert_array_equal(host_state.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("operation", ["normal", "init_uniform", "uniform", "kaiming_uniform"])
@pytest.mark.parametrize("custom_generator", [False, True])
@pytest.mark.parametrize("dtype", [msa.float32, msa.float16])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_npu_random_initialization_replays_host_rng(operation, custom_generator, dtype, requires_grad):
    """N35/N38/N40 consume CPU generator state while sampling the NPU destination."""
    with ms.DeviceCtx("Ascend", 0), msa.no_grad():
        generator = msa.Generator() if custom_generator else msa.default_generator
        saved_state = generator.get_state()
        try:
            generator.manual_seed(1234)
            state = generator.get_state()
            tensor = msa.empty((64, 64), device="npu", dtype=dtype, requires_grad=requires_grad)

            def initialize():
                if operation == "normal":
                    return msa.nn.init.normal_(tensor, 2., .5, generator=generator)
                if operation == "init_uniform":
                    return msa.nn.init.uniform_(tensor, 1., 2., generator=generator)
                if operation == "kaiming_uniform":
                    return msa.nn.init.kaiming_uniform_(tensor, a=5**.5, generator=generator)
                return tensor.uniform_(1., 2., generator=generator)

            assert initialize() is tensor
            ms.runtime.synchronize()
            values = tensor.asnumpy().copy()
            after = generator.get_state().asnumpy().copy()
            assert not np.array_equal(after, state.asnumpy())
            generator.set_state(state)
            assert initialize() is tensor
            ms.runtime.synchronize()
            np.testing.assert_array_equal(tensor.asnumpy(), values)
            np.testing.assert_array_equal(generator.get_state().asnumpy(), after)
            assert tensor.dtype == dtype and tensor.device.type == "npu"
            assert tensor.requires_grad == requires_grad and tensor.is_leaf
            assert np.std(values.astype(np.float32)) > .01
            if operation == "normal":
                assert abs(np.mean(values.astype(np.float32)) - 2.) < .05
            elif operation == "kaiming_uniform":
                assert ((values >= -.125) & (values <= .125)).all()
            else:
                assert ((values >= 1.) & (values <= 2.)).all()
        finally:
            generator.set_state(saved_state)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_npu_random_mutation_backward_keeps_device(name):
    """Random mutation has a zero derivative on the same device as its input."""
    with ms.DeviceCtx("Ascend", 0), msa.enable_grad():
        source = msa.ones((2, 3), device="npu", requires_grad=True)
        value = source * 2
        assert getattr(value, name)() is value
        ms.runtime.synchronize()
        (gradient,) = msa.autograd.grad(value, source, msa.ones((2, 3), device="npu"))
        assert gradient.device.type == "npu"
        np.testing.assert_array_equal(gradient.asnumpy(), np.zeros((2, 3), dtype=np.float32))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard')
def test_mixed_device_computation_still_rejected():
    """Allowing explicit transfers must keep ordinary mixed-device ops invalid."""
    with ms.DeviceCtx("Ascend", 0):
        host = msa.ones((2,), device="cpu")
        accelerator = msa.ones((2,), device="npu")
        with pytest.raises(RuntimeError, match="Found multiple device types"):
            result = host + accelerator
            result.asnumpy()
