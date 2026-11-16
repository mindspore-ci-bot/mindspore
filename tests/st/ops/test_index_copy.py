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
"""Ascend PyNative tests for mint.index_copy."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


def _index_copy(input_x, dim, index, source):
    return mint.index_copy(input_x, dim, index, source)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_forward_and_input_preservation():
    """The result uses source slices and retains unselected input slices."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([[1., 2., 3.], [4., 5., 6.]], ms.float32)
    index = Tensor([2, 0], ms.int64)
    source = Tensor([[8., 7.], [10., 9.]], ms.float32)

    result = mint.index_copy(input_x, -1, index, source)
    np.testing.assert_array_equal(result.asnumpy(), [[7., 2., 8.], [9., 5., 10.]])
    np.testing.assert_array_equal(input_x.asnumpy(), [[1., 2., 3.], [4., 5., 6.]])
    assert result.data_ptr() != input_x.data_ptr()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_empty_index_returns_input_copy():
    """An empty selection keeps all input elements in independent output storage."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    for index_dtype in (ms.int32, ms.int64):
        input_x = Tensor([1., 2., 3.], ms.float32)
        result = mint.index_copy(input_x, 0, Tensor([], index_dtype), Tensor([], ms.float32))
        np.testing.assert_array_equal(result.asnumpy(), [1., 2., 3.])
        np.testing.assert_array_equal(input_x.asnumpy(), [1., 2., 3.])
        assert result.data_ptr() != input_x.data_ptr()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_input_and_source_grad():
    """Input gradients vanish at selected positions; source gradients gather output gradients."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([[1., 2., 3.], [4., 5., 6.]], ms.float32)
    source = Tensor([[8., 7.], [10., 9.]], ms.float32)

    for index_dtype in (ms.int32, ms.int64):
        index = Tensor([2, 0], index_dtype)
        input_grad, source_grad = ms.grad(_index_copy, grad_position=(0, 3))(input_x, 1, index, source)
        np.testing.assert_array_equal(input_grad.asnumpy(), [[0., 1., 0.], [0., 1., 0.]])
        np.testing.assert_array_equal(source_grad.asnumpy(), [[1., 1.], [1., 1.]])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_single_target_grad():
    """A single requested gradient retains the complete target shape."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([1., 2., 3.], ms.float32)
    index = Tensor([1], ms.int64)
    source = Tensor([9.], ms.float32)

    input_grad = ms.grad(_index_copy, grad_position=0)(input_x, 0, index, source)
    source_grad = ms.grad(_index_copy, grad_position=3)(input_x, 0, index, source)
    assert input_grad.shape == input_x.shape
    assert source_grad.shape == source.shape
    assert input_grad.dtype == input_x.dtype
    assert source_grad.dtype == source.dtype
    np.testing.assert_array_equal(input_grad.asnumpy(), [1., 0., 1.])
    np.testing.assert_array_equal(source_grad.asnumpy(), [1.])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_scalar_index():
    """A scalar index selects one source slice."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([1., 2., 3.], ms.float32)
    index = Tensor(1, ms.int64)
    source = Tensor([9.], ms.float32)

    result = mint.index_copy(input_x, 0, index, source)
    np.testing.assert_array_equal(result.asnumpy(), [1., 9., 3.])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_scalar_source():
    """A scalar source retains scalar gradients for vector and scalar inputs."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    cases = (([1., 2., 3.], [1], [1., 9., 3.], [1., 0., 1.]), (1., [0], 9., 0.))
    dynamic_grad = test_utils.to_cell_obj(ms.grad(_index_copy, grad_position=(0, 3)))
    dynamic_grad.set_inputs(Tensor(shape=None, dtype=ms.float32), 0,
                            Tensor(shape=[1], dtype=ms.int64), Tensor(shape=None, dtype=ms.float32))
    for input_value, index_value, expected_output, expected_input_grad in cases:
        input_x = Tensor(input_value, ms.float32)
        index = Tensor(index_value, ms.int64)
        source = Tensor(9., ms.float32)

        result = mint.index_copy(input_x, 0, index, source)
        np.testing.assert_array_equal(result.asnumpy(), expected_output)
        for grad_fn in (ms.grad(_index_copy, grad_position=(0, 3)), dynamic_grad):
            input_grad, source_grad = grad_fn(input_x, 0, index, source)
            assert input_grad.shape == input_x.shape
            assert source_grad.shape == source.shape == ()
            assert input_grad.dtype == input_x.dtype
            assert source_grad.dtype == source.dtype
            np.testing.assert_array_equal(input_grad.asnumpy(), expected_input_grad)
            np.testing.assert_array_equal(source_grad.asnumpy(), np.array(1., dtype=np.float32))
            np.testing.assert_array_equal(input_x.asnumpy(), input_value)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_repeated_index_grad():
    """Repeated indices gather the output gradient for each source element."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([1., 2., 3.], ms.float32)
    index = Tensor([1, 1], ms.int64)
    source = Tensor([8., 9.], ms.float32)

    input_grad, source_grad = ms.grad(_index_copy, grad_position=(0, 3))(input_x, 0, index, source)
    np.testing.assert_array_equal(input_grad.asnumpy(), [1., 0., 1.])
    np.testing.assert_array_equal(source_grad.asnumpy(), [1., 1.])


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.01)
def test_index_copy_index_dtype_and_source_mismatch():
    """int32 and int64 indices work; unsupported indices and source dtype fail."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    input_x = Tensor([1., 2., 3.], ms.float32)
    for index_dtype in (ms.int32, ms.int64):
        result = mint.index_copy(input_x, 0, Tensor([1], index_dtype), Tensor([9.], ms.float32))
        np.testing.assert_array_equal(result.asnumpy(), [1., 9., 3.])
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        mint.index_copy(input_x, 0, Tensor([1], ms.int16), Tensor([9.], ms.float32))
        ms.hal.synchronize()
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        mint.index_copy(input_x, 0, Tensor([1], ms.int64), Tensor([9], ms.int32))
        ms.hal.synchronize()
