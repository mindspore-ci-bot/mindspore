# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Adaptive maximum pooling public interface and saved-index gradient checks."""
import numpy as np
import pytest
import mindspore as ms
from mindspore._c_expression import MSContext
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
@pytest.mark.parametrize('shape', [(1, 2, 3, 4), (1, 1, 2, 3, 4)])
def test_adaptive_max_pool3d_forward_backward(dtype, shape):
    """Feature: adaptive_max_pool3d. Description: saved maximum. Expectation: exact values and gradient."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape(shape), dtype)
    y, indices = ms.mint.nn.functional.adaptive_max_pool3d(x, 1, return_indices=True)
    assert y.dtype == dtype
    soc = MSContext.get_instance().get_ascend_soc_version()
    assert indices.dtype == (ms.int64 if soc == 'ascend950' else ms.int32)
    np.testing.assert_array_equal(y.float().asnumpy(), np.full(shape[:-3] + (1, 1, 1), 23))
    np.testing.assert_array_equal(indices.asnumpy(), np.full(y.shape, 23))

    def forward(value):
        return ms.mint.nn.functional.adaptive_max_pool3d(value, output_size=(1, 1, 1))

    dx = ms.grad(forward)(x)
    expected = np.zeros(shape)
    expected.reshape(-1)[-1] = 1
    assert dx.dtype == dtype
    np.testing.assert_array_equal(dx.float().asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
def test_adaptive_max_pool3d_retained_dimensions():
    """Feature: adaptive_max_pool3d. Description: None entries. Expectation: retain spatial axes."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((1, 1, 2, 3, 4)), ms.float32)
    y = ms.mint.nn.functional.adaptive_max_pool3d(x, (None, 1, None))
    assert y.shape == (1, 1, 2, 1, 4)
    np.testing.assert_array_equal(y.asnumpy(), np.array([8, 9, 10, 11, 20, 21, 22, 23]).reshape(y.shape))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('output_size', [[1, 2, 3], (1, 2, 3)])
def test_adaptive_max_pool3d_size_forms(output_size):
    """Feature: size forms. Description: unequal bins. Expectation: spatial indices and weighted gradient."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((1, 1, 2, 3, 4)), ms.float32)
    y, indices = ms.mint.nn.functional.adaptive_max_pool3d(x, output_size, True)
    expected = np.array([17, 18, 19, 21, 22, 23]).reshape((1, 1, 1, 2, 3))
    np.testing.assert_array_equal(y.asnumpy(), expected)
    np.testing.assert_array_equal(indices.asnumpy(), expected)
    weights = ms.Tensor(np.arange(1, 7).reshape(y.shape), ms.float32)

    def weighted_pool(value):
        return (ms.mint.nn.functional.adaptive_max_pool3d(value, output_size) * weights).sum()

    dx = ms.grad(weighted_pool)(x)
    expected_dx = np.zeros(x.shape)
    expected_dx.reshape(-1)[expected.reshape(-1)] = np.arange(1, 7)
    np.testing.assert_array_equal(dx.asnumpy(), expected_dx)
    identity = ms.mint.nn.functional.adaptive_max_pool3d(input=x, output_size=(None, None, None))
    np.testing.assert_array_equal(identity.asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
def test_adaptive_max_pool3d_grad_output_second_order(dtype):
    """Feature: second order. Description: differentiate sensitivity. Expectation: gather saved spatial indices."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((1, 1, 2, 3, 4)), dtype)
    weights = ms.Tensor(np.arange(1, 25).reshape(x.shape), dtype)
    sensitivity = ms.Tensor(np.ones((1, 1, 1, 2, 3)), dtype)

    def weighted_backward(sens):
        def forward(value):
            return (ms.mint.nn.functional.adaptive_max_pool3d(value, (1, 2, 3)) * sens).sum()

        return (ms.grad(forward)(x) * weights).sum()

    dgrad = ms.grad(weighted_backward)(sensitivity)
    assert dgrad.dtype == dtype
    expected = np.array([18, 19, 20, 22, 23, 24]).reshape(sensitivity.shape)
    np.testing.assert_array_equal(dgrad.float().asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('dtype', [ms.float32])
def test_adaptive_max_pool3d_second_order(dtype):
    """Feature: adaptive_max_pool3d. Description: differentiated backward. Expectation: zero Hessian off ties."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((1, 1, 2, 3, 4)), dtype)

    def forward(value):
        return ms.mint.nn.functional.adaptive_max_pool3d(value, 1).sum()

    def first_derivative_sum(value):
        return ms.grad(forward)(value).sum()

    second = ms.grad(first_derivative_sum)(x)
    assert second.dtype == dtype
    np.testing.assert_array_equal(second.asnumpy(), np.zeros(x.shape))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
def test_adaptive_max_pool3d_float64_infer_rejection():
    """Feature: dtype support. Description: FP64 infer. Expectation: reject without CPU fallback."""
    from mindspore.ops.auto_generate import adaptive_max_pool3d_ext, adaptive_max_pool3d_grad_ext

    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(24).reshape((1, 1, 2, 3, 4)), ms.float64)
    indices = ms.Tensor(np.array([[[[[23]]]]]), ms.int32)
    grad_output = ms.Tensor(np.ones((1, 1, 1, 1, 1)), ms.float64)
    message = 'float64 is not supported; CPU fallback is not performed'
    with pytest.raises(TypeError, match=message):
        ms.mint.nn.functional.adaptive_max_pool3d(x, 1)
        ms.runtime.synchronize()
    with pytest.raises(TypeError, match=message):
        adaptive_max_pool3d_ext(x, (1, 1, 1))
        ms.runtime.synchronize()
    with pytest.raises(TypeError, match=message):
        adaptive_max_pool3d_grad_ext(grad_output, x, indices)
        ms.runtime.synchronize()
