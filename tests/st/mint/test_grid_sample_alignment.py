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
"""Public grid_sample dtype, interpolation and gradient contracts."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('mode', ['bilinear', 'nearest'])
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32])
@pytest.mark.parametrize('rank', [4, 5])
@pytest.mark.parametrize('execution', ['pynative', 'kbk'])
def test_grid_sample_float16_forward_backward(mode, dtype, rank, execution):
    """Feature: grid_sample. Description: preserve dtype. Expectation: analytic values and gradients."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    spatial_rank = rank - 2
    x = ms.Tensor(np.arange(2 ** spatial_rank).reshape((1, 1) + (2,) * spatial_rank), dtype)
    coords = [0.0 if mode == 'bilinear' else -0.7] * spatial_rank
    grid = ms.Tensor(np.array(coords).reshape((1,) * (rank - 1) + (spatial_rank,)), dtype)

    def forward(a, b):
        return ms.mint.nn.functional.grid_sample(a, b, mode=mode, align_corners=True)

    backward = ms.grad(forward, (0, 1))
    if execution == 'kbk':
        forward = ms.jit(forward, backend='ms_backend', jit_level='O0')
        backward = ms.jit(backward, backend='ms_backend', jit_level='O0')
    y = forward(x, grid)
    dx, dg = backward(x, grid)
    for value in (y, dx, dg):
        assert value.dtype == dtype
    expected_dx = np.full(x.shape, 1 / x.size) if mode == 'bilinear' else np.zeros(x.shape)
    if mode == 'nearest':
        expected_dx.flat[0] = 1
    expected_dg = [0.5 * 2 ** i for i in range(spatial_rank)] if mode == 'bilinear' else [0.0] * spatial_rank
    expected_y = np.full((1,) * rank, (x.size - 1) / 2 if mode == 'bilinear' else 0)
    np.testing.assert_array_equal(y.asnumpy(), expected_y)
    np.testing.assert_array_equal(dx.asnumpy(), expected_dx)
    np.testing.assert_array_equal(dg.asnumpy(), np.array(expected_dg).reshape(grid.shape))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=4096)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32])
@pytest.mark.parametrize('padding', ['zeros', 'border', 'reflection'])
@pytest.mark.parametrize('execution', ['pynative', 'kbk'])
def test_grid_sample_bicubic_forward(dtype, padding, execution):
    """Feature: grid_sample. Description: public bicubic spelling. Expectation: exact corner samples."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = ms.Tensor(np.arange(4).reshape((1, 1, 2, 2)), dtype)
    grid = ms.Tensor([[[[-1.0, -1.0], [1.0, 1.0]]]], dtype)

    def forward(a, b):
        return ms.mint.nn.functional.grid_sample(a, b, mode='bicubic', padding_mode=padding, align_corners=True)

    if execution == 'kbk':
        forward = ms.jit(forward, backend='ms_backend', jit_level='O0')
    y = forward(x, grid)
    assert y.dtype == dtype
    np.testing.assert_array_equal(y.asnumpy(), [[[[0.0, 3.0]]]])
