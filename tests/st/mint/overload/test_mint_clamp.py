# Copyright 2024 Huawei Technologies Co., Ltd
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

"""test mint.clamp"""

import numpy as np
import pytest
from tests.mark_utils import arg_mark

import mindspore as ms
from mindspore import nn
from mindspore import Tensor, mint
from mindspore.graph.api import _pynative_executor


class ClampNet(nn.Cell):
    def construct(self, x, min_value, max_value):
        return mint.clamp(x, min_value, max_value)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.02)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp(mode):
    """
    Feature: test mint.clamp
    Description: Verify the result of mint.clamp
    Expectation: expect correct forward result
    """
    ms.set_context(mode=mode)
    x_np = np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]).astype(np.float32)
    x = Tensor(x_np, ms.float32)
    net = ClampNet()
    output_ms_case_1 = net(x, 5, 20)
    expect_output_case_1 = np.clip(x_np, 5, 20)
    output_ms_case_2 = net(x, 20, 5)
    expect_output_case_2 = np.clip(x_np, 20, 5)
    assert np.allclose(output_ms_case_1.asnumpy(), expect_output_case_1)
    assert np.allclose(output_ms_case_2.asnumpy(), expect_output_case_2)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos', 'platform_gpu', 'platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_with_input_type_error(mode):
    """
    Feature: test mint.clamp
    Description: Verify the result of mint.clamp with input type error
    Expectation: expect correct forward result
    """
    ms.set_context(mode=mode)
    x_np = np.array([[1., 25., 5., 7.], [4., 11., 6., 21.]]).astype(np.float32)
    x = Tensor(x_np, ms.float32)
    net = ClampNet()
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        net(x, Tensor([5, 5], ms.float32), 20)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_with_bool_output_runtime_error(mode):
    """
    Feature: test mint.clamp
    Description: Verify that a bool-only promoted output is rejected.
    Expectation: RuntimeError before execution, matching PTA's rejection category.
    """
    ms.set_context(mode=mode)
    x = Tensor([True, False], ms.bool_)
    net = ClampNet()
    with pytest.raises(RuntimeError) as error_info:
        net(x, False, True)
        _pynative_executor.sync()
    assert "promoted output dtype must not be bool" in str(error_info.value)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_bool_float_type_promotion(mode):
    """Check scalar and Tensor bounds promote bool, float32 and float64 in both modes."""
    ms.set_context(mode=mode)
    net = ClampNet()
    values = np.array([-1., 0.5, 2.])
    for dtype in (ms.float32, ms.float64):
        x = Tensor(values, dtype)
        result = net(x, False, True)
        assert result.dtype == dtype
        np.testing.assert_allclose(result.asnumpy(), [0., 0.5, 1.])

        result = net(x, Tensor([False, False, True], ms.bool_), Tensor([True, True, True], ms.bool_))
        assert result.dtype == dtype
        np.testing.assert_allclose(result.asnumpy(), [0., 0.5, 1.])

    x = Tensor(values, ms.float32)
    result = net(x, Tensor([False, False, False], ms.bool_), Tensor([1., 1., 1.], ms.float64))
    assert result.dtype == ms.float64
    np.testing.assert_allclose(result.asnumpy(), [0., 0.5, 1.])

    result = net(x, Tensor(0., ms.float64), Tensor([True, True, True], ms.bool_))
    assert result.dtype == ms.float32
    np.testing.assert_allclose(result.asnumpy(), [0., 0.5, 1.])


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_without_bounds_raises_runtime_error(mode):
    """Match the original PTA assertion for omitted min and max."""
    ms.set_context(mode=mode)
    x = Tensor([-1., 0.5, 2.], ms.float32)
    with pytest.raises(RuntimeError, match="At least one of 'min' or 'max' must not be None"):
        mint.clamp(x)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('bounds', ['min', 'max', 'both', 'after_min'])
def test_clamp_nonbroadcast_raises_runtime_error(mode, bounds):
    """Reject incompatible Tensor bounds with clamp's RuntimeError contract."""
    ms.set_context(mode=mode)
    x = Tensor([[1., 2., 3.], [4., 5., 6.]], ms.float32)
    incompatible = Tensor([0., 0., 0., 0.], ms.float32)
    lower = Tensor([0., 0., 0.], ms.float32) if bounds == 'after_min' else incompatible
    lower = None if bounds == 'max' else lower
    upper = Tensor([1., 1., 1.], ms.float32) if bounds == 'both' else incompatible
    upper = None if bounds == 'min' else upper
    with pytest.raises(RuntimeError, match='cannot broadcast'):
        ClampNet()(x, lower, upper)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_bool_input_rejected_by_aclnn(mode):
    """A2 ACLNN rejects bool input even when floating bounds promote the output."""
    ms.set_context(mode=mode)
    x = Tensor([False, True], ms.bool_)
    lower = Tensor([0., 0.], ms.float32)
    upper = Tensor([0.5, 0.5], ms.float64)
    with pytest.raises(RuntimeError, match="Tensor self not implemented for DT_BOOL"):
        mint.clamp(x, lower, upper)
        _pynative_executor.sync()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_tensor_bounds_expand_input(mode):
    """Tensor bounds can expand the input shape in both execution modes."""
    ms.set_context(mode=mode)
    net = ClampNet()
    x = Tensor([[-1.], [2.]], ms.float32)
    lower = Tensor([[0., 1., 2.]], ms.float32)
    upper = Tensor([[1., 2., 3.], [2., 3., 4.]], ms.float32)
    for low, high in ((lower, upper), (lower, None), (None, upper)):
        result = net(x, low, high)
        assert result.shape == (2, 3)
        if high is None:
            expected = np.maximum(x.asnumpy(), lower.asnumpy())
        elif low is None:
            expected = np.minimum(x.asnumpy(), upper.asnumpy())
        else:
            expected = np.clip(x.asnumpy(), lower.asnumpy(), upper.asnumpy())
        np.testing.assert_allclose(result.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_zero_dimensional_type_promotion(mode):
    """Verify input and bounds use the same dimensional type promotion rules."""
    ms.set_context(mode=mode)
    net = ClampNet()
    result = net(Tensor(0.5, ms.float64), Tensor([0., 0., 0.], ms.float32),
                 Tensor([1., 1., 1.], ms.float32))
    assert result.dtype == ms.float32
    np.testing.assert_allclose(result.asnumpy(), [0.5, 0.5, 0.5])
    result = net(Tensor(0.5, ms.float32), Tensor(0., ms.float64), Tensor(1., ms.float32))
    assert result.dtype == ms.float64
    assert result.shape == ()
    np.testing.assert_allclose(result.asnumpy(), 0.5)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('bounds', ['both', 'min', 'max'])
def test_clamp_tensor_broadcast_backward(mode, bounds):
    """All three gradients reduce the full broadcast output to their input shapes."""
    ms.set_context(mode=mode)
    net = ClampNet()
    x_np = np.array([[-1.], [2.]], np.float32)
    lower_np = np.array([[0., 1., 2.]], np.float64)
    upper_np = np.array([[1., 2., 3.], [2., 3., 4.]], np.float64)
    x = Tensor(x_np)
    lower = Tensor(lower_np) if bounds != 'max' else None
    upper = Tensor(upper_np) if bounds != 'min' else None
    positions = (0, 1, 2) if bounds == 'both' else (0, 1) if bounds == 'min' else (0, 2)
    grads = ms.grad(net, grad_position=positions)(x, lower, upper)
    x_full = np.broadcast_to(x_np, (2, 3))
    lower_full = np.broadcast_to(lower_np, (2, 3))
    mask_x = np.ones((2, 3), dtype=bool)
    if lower is not None:
        mask_x &= x_full >= lower_full
    if upper is not None:
        mask_x &= x_full <= upper_np
    assert grads[0].shape == x.shape
    assert grads[0].dtype == x.dtype
    np.testing.assert_allclose(grads[0].asnumpy(), mask_x.sum(axis=1, keepdims=True))
    if lower is not None:
        mask_lower = x_full < lower_full
        if upper is not None:
            mask_lower &= lower_full < upper_np
        np.testing.assert_allclose(grads[1].asnumpy(), mask_lower.sum(axis=0, keepdims=True))
    if upper is not None:
        mask_upper = x_full > upper_np
        if lower is not None:
            mask_upper |= upper_np < lower_full
        np.testing.assert_allclose(grads[-1].asnumpy(), mask_upper)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_clamp_backward_preserves_bound_precision(mode):
    """Promoted comparisons must retain a float64 boundary close to float32 input."""
    ms.set_context(mode=mode)
    x = Tensor([0.5], ms.float32)
    lower = Tensor([0.50000001], ms.float64)
    grad_x, grad_lower = ms.grad(ClampNet(), grad_position=(0, 1))(x, lower, None)
    np.testing.assert_allclose(grad_x.asnumpy(), [0.])
    np.testing.assert_allclose(grad_lower.asnumpy(), [1.])
    grad_x = ms.grad(ClampNet(), grad_position=0)(Tensor([-1., 0.5, 2.], ms.float32), None, 1.)
    assert isinstance(grad_x, Tensor)
    assert grad_x.shape == (3,)
    assert grad_x.dtype == ms.float32
    np.testing.assert_allclose(grad_x.asnumpy(), [1., 1., 0.])
