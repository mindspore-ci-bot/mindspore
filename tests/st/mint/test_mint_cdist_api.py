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
"""Tests for mint.cdist API coverage on CPU, GPU and Ascend."""

import numpy as np
import pytest
import torch

import mindspore as ms
from mindspore import Tensor, mint
from mindspore.ops.functional import vmap

from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


@test_utils.run_with_cell
def mint_cdist_forward(x1, x2, p):
    return mint.cdist(x1, x2, p)


@test_utils.run_with_cell
def mint_cdist_forward_vmap(x1, x2):
    return mint.cdist(x1, x2)


@test_utils.run_with_cell
def mint_cdist_backward(x1, x2, p):
    grad_fn = ms.grad(mint_cdist_forward, grad_position=(0, 1))
    return grad_fn(x1, x2, p)


def set_context_mode(mode, device_target):
    ms.set_context(mode=mode, device_target=device_target)


def get_torch_forward_and_grads(x1_np, x2_np, p):
    x1 = torch.tensor(x1_np, dtype=torch.float32, requires_grad=True)
    x2 = torch.tensor(x2_np, dtype=torch.float32, requires_grad=True)
    out = torch.cdist(x1, x2, p=p)
    out.sum().backward()
    return out.detach().numpy(), x1.grad.detach().numpy(), x2.grad.detach().numpy()


def run_mint_cdist_api_forward_backward(device_target, mode):
    set_context_mode(mode, device_target)
    x1_np = np.array(
        [[[1.0, 1.0], [2.0, 2.0]],
         [[0.0, 1.0], [1.0, 0.0]]],
        dtype=np.float32,
    )
    x2_np = np.array(
        [[[3.0, 3.0], [3.0, 3.0]],
         [[2.0, 1.0], [1.0, 2.0]]],
        dtype=np.float32,
    )
    expect_out, expect_dx, expect_dy = get_torch_forward_and_grads(x1_np, x2_np, 2.0)
    output = mint_cdist_forward(Tensor(x1_np), Tensor(x2_np), 2.0)
    grads = mint_cdist_backward(Tensor(x1_np), Tensor(x2_np), 2.0)
    np.testing.assert_allclose(output.asnumpy(), expect_out, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(grads[0].asnumpy(), expect_dx, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(grads[1].asnumpy(), expect_dy, rtol=1e-4, atol=1e-4)


def run_mint_cdist_api_vmap(device_target, mode):
    set_context_mode(mode, device_target)
    x1_np = np.array(
        [[[[1.0, 1.0], [2.0, 2.0]],
          [[1.0, 1.0], [2.0, 2.0]]],
         [[[0.0, 1.0], [1.0, 0.0]],
          [[0.0, 1.0], [1.0, 0.0]]]],
        dtype=np.float32,
    )
    x2_np = np.array(
        [[[[3.0, 3.0], [3.0, 3.0]],
          [[3.0, 3.0], [3.0, 3.0]]],
         [[[2.0, 1.0], [1.0, 2.0]],
          [[2.0, 1.0], [1.0, 2.0]]]],
        dtype=np.float32,
    )
    expect = np.stack([torch.cdist(torch.tensor(x1_np[i]), torch.tensor(x2_np[i])).numpy() for i in range(2)])
    output = vmap(mint_cdist_forward_vmap, in_axes=(0, 0), out_axes=0)(Tensor(x1_np), Tensor(x2_np))
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-4, atol=1e-4)


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'],
    level_mark='level1',
    card_mark='onecard'
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cdist_api_forward_backward_cpu(mode):
    """
    Feature: mint.cdist API.
    Description: Verify forward and backward on CPU API path.
    Expectation: MindSpore matches torch.
    """
    run_mint_cdist_api_forward_backward('CPU', mode)


@arg_mark(
    plat_marks=['platform_gpu'],
    level_mark='level1',
    card_mark='onecard'
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cdist_api_forward_backward_gpu(mode):
    """
    Feature: mint.cdist API.
    Description: Verify forward and backward on GPU API path.
    Expectation: MindSpore matches torch.
    """
    run_mint_cdist_api_forward_backward('GPU', mode)


@arg_mark(
    plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'],
    level_mark='level1',
    card_mark='onecard'
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cdist_api_vmap_cpu(mode):
    """
    Feature: mint.cdist API.
    Description: Verify vmap on CPU API path.
    Expectation: MindSpore matches expected output.
    """
    run_mint_cdist_api_vmap('CPU', mode)


@arg_mark(
    plat_marks=['platform_gpu'],
    level_mark='level1',
    card_mark='onecard'
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
def test_mint_cdist_api_vmap_gpu(mode):
    """
    Feature: mint.cdist API.
    Description: Verify vmap on GPU API path.
    Expectation: MindSpore matches expected output.
    """
    run_mint_cdist_api_vmap('GPU', mode)


@arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='onecard',
    mem_peak=4.01
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('shape_x,shape_y,p,dtype', [
    ((3, 5, 500), (4, 500), 2.0, np.float16),
    ((5, 100), (3, 4, 100), 2.5, np.float32),
    ((5, 100), (3, 4, 100), 0.5, np.float32),
    ((2, 1, 3, 4, 5), (1, 2, 3, 6, 5), 2.0, np.float32),
    ((1, 2, 1, 2, 1, 3, 4, 5), (2, 1, 2, 1, 2, 3, 6, 5), 2.0, np.float32),
    ((3, 4, 5), (2, 1, 3, 6, 5), 2.5, np.float32),
])
def test_mint_cdist_api_mixed_rank_forward_ascend(mode, shape_x, shape_y, p, dtype):
    """Check leading batch broadcast, including high rank and mixed rank."""
    set_context_mode(mode, 'Ascend')
    rng = np.random.default_rng(10086)
    x_np = rng.uniform(-0.1, 0.1, shape_x).astype(dtype)
    y_np = rng.uniform(-0.1, 0.1, shape_y).astype(dtype)
    for left, right in ((x_np, y_np), (y_np, x_np)):
        expected = torch.cdist(torch.tensor(left.astype(np.float32)),
                               torch.tensor(right.astype(np.float32)), p=p).numpy().astype(dtype)
        actual = mint_cdist_forward(Tensor(left), Tensor(right), p)
        assert actual.shape == expected.shape
        assert actual.dtype == (ms.float16 if dtype == np.float16 else ms.float32)
        tolerance = 1e-2 if dtype == np.float16 else 1e-3
        np.testing.assert_allclose(actual.asnumpy(), expected, rtol=tolerance, atol=tolerance)


@arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='onecard',
    mem_peak=4.01
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('p', [pytest.param(0.5, id='p05'), pytest.param(2.0, id='p2'),
                               pytest.param(2.5, id='p25')])
@pytest.mark.parametrize('shape_x,shape_y', [
    pytest.param((3, 5, 10), (4, 10), id='mixed-3d'),
    pytest.param((2, 1, 3, 4, 5), (1, 2, 3, 6, 5), id='broadcast-5d'),
])
@pytest.mark.parametrize('reverse', [False, True], ids=['original-order', 'reverse-order'])
def test_mint_cdist_api_mixed_rank_backward_ascend(mode, p, shape_x, shape_y, reverse):
    """Check broadcast reduction returns gradients in each original input shape."""
    set_context_mode(mode, 'Ascend')
    rng = np.random.default_rng(10086)
    x_np = rng.uniform(-0.1, 0.1, shape_x).astype(np.float32)
    y_np = rng.uniform(-0.1, 0.1, shape_y).astype(np.float32)
    left, right = (y_np, x_np) if reverse else (x_np, y_np)
    _, expected_dx, expected_dy = get_torch_forward_and_grads(left, right, p)
    actual_dx, actual_dy = mint_cdist_backward(Tensor(left), Tensor(right), p)
    assert actual_dx.shape == left.shape
    assert actual_dy.shape == right.shape
    np.testing.assert_allclose(actual_dx.asnumpy(), expected_dx, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_dy.asnumpy(), expected_dy, rtol=1e-3, atol=1e-3)


@arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='onecard',
    mem_peak=4.01
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('point_count', [3, 4])
def test_mint_cdist_api_equal_points_backward_ascend(mode, point_count):
    """Check the Ascend rank-3 equal-point cdist backward route in both modes."""
    set_context_mode(mode, 'Ascend')
    rng = np.random.default_rng(10086)
    x_np = rng.uniform(-0.1, 0.1, (4, point_count, 32)).astype(np.float32)
    y_np = rng.uniform(-0.1, 0.1, (4, point_count, 32)).astype(np.float32)
    _, expected_dx, expected_dy = get_torch_forward_and_grads(x_np, y_np, 2.0)
    actual_dx, actual_dy = mint_cdist_backward(Tensor(x_np), Tensor(y_np), 2.0)
    assert actual_dx.shape == x_np.shape
    assert actual_dy.shape == y_np.shape
    np.testing.assert_allclose(actual_dx.asnumpy(), expected_dx, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_dy.asnumpy(), expected_dy, rtol=1e-3, atol=1e-3)


@arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='onecard',
    mem_peak=4.01
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('p', [0.0, float('inf')])
@pytest.mark.parametrize('shape_x,shape_y', [
    ((5, 10), (4, 10)),
    ((2, 5, 10), (2, 4, 10)),
])
def test_mint_cdist_api_zero_inf_backward_ascend(mode, p, shape_x, shape_y):
    """Check both input gradients for zero and maximum distance branches."""
    set_context_mode(mode, 'Ascend')
    rng = np.random.default_rng(10086)
    x_np = rng.uniform(-1, 1, shape_x).astype(np.float32)
    y_np = rng.uniform(-1, 1, shape_y).astype(np.float32)
    _, expected_dx, expected_dy = get_torch_forward_and_grads(x_np, y_np, p)
    actual_dx, actual_dy = mint_cdist_backward(Tensor(x_np), Tensor(y_np), p)
    assert actual_dx.shape == shape_x
    assert actual_dy.shape == shape_y
    np.testing.assert_allclose(actual_dx.asnumpy(), expected_dx, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(actual_dy.asnumpy(), expected_dy, rtol=1e-3, atol=1e-3)


@arg_mark(
    plat_marks=['platform_ascend910b'],
    level_mark='level1',
    card_mark='onecard',
    mem_peak=4.01
)
@pytest.mark.parametrize('mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@pytest.mark.parametrize('dtype_x,dtype_y,rejected_input', [
    (np.float32, np.int32, 'X2'),
    (np.int32, np.float32, 'X1'),
    (np.int32, np.int32, 'X1'),
])
def test_mint_cdist_api_non_float_ascend(mode, dtype_x, dtype_y, rejected_input):
    """Reject non-floating inputs in the same order as the PTA cdist source."""
    set_context_mode(mode, 'Ascend')
    x1 = Tensor(np.ones((3, 4), dtype=dtype_x))
    x2 = Tensor(np.ones((5, 4), dtype=dtype_y))
    error_message = f'cdist only supports floating-point dtypes, {rejected_input} got:'
    with pytest.raises(RuntimeError, match=error_message):
        mint_cdist_forward(x1, x2, 2.0)
        ms.runtime.synchronize()
