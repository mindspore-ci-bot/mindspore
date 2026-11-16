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
"""Ascend PyNative contract tests for mint.view_as_complex."""

import numpy as np
import pytest

import mindspore as ms
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('real_dtype,complex_dtype', [(ms.float32, ms.complex64),
                                                       (ms.float64, ms.complex128)])
def test_view_as_complex_value_alias_and_gradient(real_dtype, complex_dtype):
    """The real/imaginary pairs are reinterpreted without copying storage."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    values = np.array([[1, 2], [3, 4]], dtype=np.float32 if real_dtype == ms.float32 else np.float64)
    x = ms.Tensor(values, real_dtype)
    y = ms.mint.view_as_complex(input=x)
    assert y.dtype == complex_dtype
    assert y.shape == (2,)
    assert tuple(y.stride()) == (1,)
    assert y.storage_offset() == 0
    assert y.data_ptr() == x.data_ptr()
    np.testing.assert_array_equal(y.asnumpy(), values[:, 0] + 1j * values[:, 1])

    real_grad = ms.grad(lambda data: ms.mint.real(ms.mint.view_as_complex(data)).sum())(x)
    imag_grad = ms.grad(lambda data: ms.mint.imag(ms.mint.view_as_complex(data)).sum())(x)
    np.testing.assert_array_equal(real_grad.asnumpy(), np.array([[1, 0], [1, 0]], dtype=values.dtype))
    np.testing.assert_array_equal(imag_grad.asnumpy(), np.array([[0, 1], [0, 1]], dtype=values.dtype))

    def real_square(data):
        real = ms.mint.real(ms.mint.view_as_complex(data))
        return (real * real).sum()

    first_grad = ms.grad(real_square)(x)
    np.testing.assert_array_equal(first_grad.asnumpy(),
                                  np.array([[2, 0], [6, 0]], dtype=values.dtype))
    second_grad = ms.grad(ms.grad(real_square))(x)
    np.testing.assert_array_equal(second_grad.asnumpy(), np.array([[2, 0], [2, 0]], dtype=values.dtype))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('real_dtype', [ms.float32, ms.float64])
def test_view_as_complex_second_order_controls(real_dtype):
    """Separate the bprop's component stack from the dtype-changing view."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    values = np.array([[1, 2], [3, 4]], dtype=np.float32 if real_dtype == ms.float32 else np.float64)
    x = ms.Tensor(values, real_dtype)
    expected = np.array([[2, 0], [2, 0]], dtype=values.dtype)

    def direct_real_square(data):
        real = data[:, 0]
        return (real * real).sum()

    def constructed_complex_real_square(data):
        complex_value = ms.ops.Complex()(data[:, 0], data[:, 1])
        real = ms.mint.real(complex_value)
        return (real * real).sum()

    def stacked_complex_components(data):
        complex_value = ms.ops.Complex()(data[:, 0], data[:, 1])
        components = ms.ops.stack((ms.mint.real(complex_value), ms.mint.imag(complex_value)), axis=-1)
        real = components[:, 0]
        return (real * real).sum()

    def nonleaf_complex_view(data):
        complex_value = ms.mint.view_as_complex(data + ms.ops.zeros_like(data))
        real = ms.mint.real(complex_value)
        return (real * real).sum()

    np.testing.assert_array_equal(ms.grad(ms.grad(direct_real_square))(x).asnumpy(), expected)
    np.testing.assert_array_equal(ms.grad(ms.grad(constructed_complex_real_square))(x).asnumpy(), expected)
    np.testing.assert_array_equal(ms.grad(ms.grad(stacked_complex_components))(x).asnumpy(), expected)
    np.testing.assert_array_equal(ms.grad(ms.grad(nonleaf_complex_view))(x).asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
def test_view_as_complex_transposed_view_and_empty():
    """A legal noncontiguous view keeps its logical strides and storage alias."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    values = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    x = ms.Tensor(values)
    transposed = ms.mint.transpose(x, 0, 1)
    output = ms.mint.view_as_complex(transposed)
    assert output.shape == (3, 2)
    assert tuple(output.stride()) == (1, 3)
    assert output.data_ptr() == x.data_ptr()
    np.testing.assert_array_equal(output.asnumpy(),
                                  (values[:, :, 0] + 1j * values[:, :, 1]).transpose(1, 0))

    empty = ms.Tensor(np.empty((0, 2), dtype=np.float32))
    empty_output = ms.mint.view_as_complex(empty)
    assert empty_output.shape == (0,)
    assert empty_output.dtype == ms.complex64


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('real_dtype', [ms.float32, ms.float64])
def test_view_as_complex_singleton_stride_and_even_offset(real_dtype):
    """Singleton odd strides are legal; offsets are measured in complex elements."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    np_dtype = np.float32 if real_dtype == ms.float32 else np.float64
    base = ms.Tensor(np.arange(3, dtype=np_dtype).reshape(1, 3))
    singleton = ms.mint.narrow(base, 1, 0, 2)
    assert singleton.shape == (1, 2)
    assert tuple(singleton.stride()) == (3, 1)
    output = ms.mint.view_as_complex(singleton)
    assert output.shape == (1,)
    assert tuple(output.stride()) == (1,)
    assert output.data_ptr() == base.data_ptr()
    np.testing.assert_array_equal(output.asnumpy(), np.array([1j]))

    storage = ms.Tensor(np.arange(7, dtype=np_dtype))
    pairs = ms.mint.reshape(ms.mint.narrow(storage, 0, 2, 4), (2, 2))
    assert pairs.storage_offset() == 2
    offset_output = ms.mint.view_as_complex(pairs)
    assert offset_output.storage_offset() == 1
    assert offset_output.data_ptr() == pairs.data_ptr()
    np.testing.assert_array_equal(offset_output.asnumpy(), np.array([2 + 3j, 4 + 5j]))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
def test_view_as_complex_rejects_invalid_inputs():
    """Invalid dtype, rank, pair size and last stride fail before output creation."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')

    def assert_invalid(input_tensor, error_type, message):
        ms.runtime.synchronize()
        with pytest.raises(error_type, match=message):
            ms.mint.view_as_complex(input_tensor)
            ms.runtime.synchronize()

    for dtype in (ms.int32, ms.float16, ms.complex64):
        invalid = ms.Tensor([[1, 2]], dtype)
        assert invalid.dtype == dtype
        assert_invalid(invalid, TypeError, 'float32 or float64')
    assert_invalid(ms.Tensor(1.0, ms.float32), ValueError, 'at least one dimension')
    assert_invalid(ms.Tensor(np.ones((2, 3), dtype=np.float32)), ValueError, 'last dimension must have size 2')
    x = ms.Tensor(np.ones((2, 2, 2), dtype=np.float32))
    wrong_last_stride = ms.mint.transpose(x, 1, 2)
    assert wrong_last_stride.stride()[-1] == 2
    assert_invalid(wrong_last_stride, ValueError, 'last dimension must have stride 1')
    odd_stride = ms.mint.narrow(ms.Tensor(np.ones((2, 3), dtype=np.float32)), 1, 0, 2)
    assert odd_stride.stride()[0] == 3
    assert_invalid(odd_stride, ValueError, 'every stride except the last')
    odd_offset = ms.mint.narrow(ms.Tensor(np.ones((4,), dtype=np.float32)), 0, 1, 2)
    assert odd_offset.storage_offset() == 1
    assert_invalid(odd_offset, ValueError, 'storage offset must be divisible by 2')
