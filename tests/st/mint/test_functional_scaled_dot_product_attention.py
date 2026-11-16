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
"""Public SDPA forward, first-order gradients, masks and random-state checks."""

import numpy as np
import pytest
import torch
import torch.nn.functional as torch_functional
import torch_npu  # pylint: disable=unused-import

import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


def _compare(q, k, v, mask=None, **kwargs):
    """Use identical input bytes and dtypes on both Ascend implementations."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    arrays = (q, k, v)
    inputs = tuple(Tensor(x) for x in arrays)
    torch_inputs = tuple(torch.tensor(x, device='npu', requires_grad=True) for x in arrays)
    ms_mask = None if mask is None else Tensor(mask)
    torch_mask = None if mask is None else torch.tensor(mask, device='npu')
    result = mint.nn.functional.scaled_dot_product_attention(*inputs, attn_mask=ms_mask, **kwargs)
    expected = torch_functional.scaled_dot_product_attention(*torch_inputs, attn_mask=torch_mask, **kwargs)
    torch.npu.synchronize()
    np.testing.assert_allclose(result.asnumpy(), expected.detach().cpu().numpy(), rtol=3e-2, atol=3e-2)
    grads = ms.grad(lambda x, y, z: mint.nn.functional.scaled_dot_product_attention(
        x, y, z, attn_mask=ms_mask, **kwargs).sum(), (0, 1, 2))(*inputs)
    expected.sum().backward()
    torch.npu.synchronize()
    for actual, reference in zip(grads, torch_inputs):
        np.testing.assert_allclose(actual.asnumpy(), reference.grad.cpu().numpy(), rtol=5e-2, atol=5e-2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('mask_kind,is_causal', [('none', False), ('bool2d', False), ('bool3d', False),
                                               ('bool4d', False), ('none', True)])
@pytest.mark.parametrize('scale', [None, 0.0, -0.25])
@pytest.mark.parametrize('enable_gqa', [False, True])
def test_sdpa_fused_forward_backward(mask_kind, is_causal, scale, enable_gqa):
    """BNSD, grouped heads, rectangular causal attention and explicit scale."""
    rng = np.random.default_rng(17)
    q = rng.normal(size=(1, 4, 3, 16)).astype(np.float16)
    k = rng.normal(size=(1, 2, 5, 16)).astype(np.float16)
    v = rng.normal(size=(1, 2, 5, 16)).astype(np.float16)
    mask = None
    if mask_kind != 'none':
        shapes = {'bool2d': (3, 5), 'bool3d': (1, 3, 5), 'bool4d': (1, 1, 3, 5)}
        mask = np.ones(shapes[mask_kind], dtype=np.bool_)
        mask[..., 0, -1] = False
    _compare(q, k, v, mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('shape', [(3, 7), (2, 3, 7), (1, 2, 2, 3, 7)])
@pytest.mark.parametrize('mask_kind', ['none', 'bool', 'additive', 'fully_masked'])
def test_sdpa_math_ranks_masks_and_gradients(shape, mask_kind):
    """Math routing, unequal value dimension and the safe softmax boundary."""
    rng = np.random.default_rng(23)
    q = rng.normal(size=shape).astype(np.float32)
    k = rng.normal(size=shape[:-2] + (4, 7)).astype(np.float32)
    v = rng.normal(size=shape[:-2] + (4, 5)).astype(np.float32)
    mask = None
    if mask_kind == 'additive':
        mask = rng.normal(size=(3, 4)).astype(np.float32) * 0.1
    elif mask_kind != 'none':
        mask = np.ones((3, 4), dtype=np.bool_)
        mask[0] = mask_kind != 'fully_masked'
    _compare(q, k, v, mask)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=2048.0)
def test_sdpa_math_additive_mask_and_gqa_gradients():
    """Math GQA reduces K/V gradients and the broadcast floating mask gradient."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    rng = np.random.default_rng(29)
    arrays = [rng.normal(size=shape).astype(np.float32) for shape in
              [(1, 4, 3, 7), (1, 2, 4, 7), (1, 2, 4, 5), (3, 4)]]
    inputs = tuple(Tensor(x) for x in arrays)
    refs = tuple(torch.tensor(x, device='npu', requires_grad=True) for x in arrays)
    result = mint.nn.functional.scaled_dot_product_attention(*inputs, enable_gqa=True)
    expected = torch_functional.scaled_dot_product_attention(*refs, enable_gqa=True)
    grads = ms.grad(lambda q, k, v, m: mint.nn.functional.scaled_dot_product_attention(
        q, k, v, m, enable_gqa=True).sum(), (0, 1, 2, 3))(*inputs)
    expected.sum().backward()
    torch.npu.synchronize()
    np.testing.assert_allclose(result.asnumpy(), expected.detach().cpu().numpy(), rtol=2e-4, atol=2e-4)
    for actual, reference in zip(grads, refs):
        np.testing.assert_allclose(actual.asnumpy(), reference.grad.cpu().numpy(), rtol=3e-4, atol=3e-4)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.float32])
@pytest.mark.parametrize('dropout_p,path', [(0.0, 'flash'), (0.25, 'flash'), (0.0, 'math'),
                                            (0.25, 'math'), (1.0, 'math')])
def test_sdpa_dropout_forward_backward(dtype, dropout_p, path):
    """Dropout state is replayed within MS; independently seeded streams are not compared elementwise."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    shape = (2, 8, 16) if path == 'math' else (1, 2, 8, 16)
    q = Tensor(np.ones(shape, dtype=np.float32), dtype)
    ms.manual_seed(41)
    result = mint.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=dropout_p)
    ms.manual_seed(41)
    replay = mint.nn.functional.scaled_dot_product_attention(q, q, q, dropout_p=dropout_p)
    np.testing.assert_array_equal(result.asnumpy(), replay.asnumpy())
    grads = ms.grad(lambda x, y, z: mint.nn.functional.scaled_dot_product_attention(
        x, y, z, dropout_p=dropout_p).sum(), (0, 1, 2))(q, q, q)
    assert result.shape == q.shape and result.dtype == q.dtype
    assert np.isfinite(result.float().asnumpy()).all()
    for grad in grads:
        assert grad.shape == q.shape and grad.dtype == q.dtype
        assert np.isfinite(grad.float().asnumpy()).all()
    if dropout_p == 1.0:
        np.testing.assert_array_equal(result.float().asnumpy(), 0)
        for grad in grads:
            np.testing.assert_array_equal(grad.float().asnumpy(), 0)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1',
          card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('missing_head', [0, 1, 2])
def test_sdpa_gqa_requires_head_dimension(missing_head):
    """GQA reads axis -3 for query, key and value; a rank-two input has no head axis."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='Ascend')
    arrays = [np.ones((2, 3, 7), np.float32) for _ in range(3)]
    arrays[missing_head] = np.ones((3, 7), np.float32)
    pta_inputs = [torch.tensor(x, device='npu') for x in arrays]
    ms_inputs = [Tensor(x) for x in arrays]
    with pytest.raises(IndexError, match='Dimension out of range'):
        torch_functional.scaled_dot_product_attention(*pta_inputs, enable_gqa=True)
        torch.npu.synchronize()
    with pytest.raises(IndexError, match='Dimension out of range'):
        mint.nn.functional.scaled_dot_product_attention(*ms_inputs, enable_gqa=True)
        ms.runtime.synchronize()
