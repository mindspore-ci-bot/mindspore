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
"""Check AddcdivExt output promotion before allocation."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


class AddcdivNet(ms.nn.Cell):
    """Exercise the public mint entry inside a Cell."""

    def construct(self, input_tensor, tensor1, tensor2):
        return ms.mint.addcdiv(input_tensor, tensor1, tensor2, value=0.5)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('types,shapes,output_type', [
    ((np.float16, np.float16, np.float16), ((2, 3), (2, 3), (2, 3)), ms.float16),
    ((np.float32, np.float32, np.float32), ((2, 3), (2, 3), (2, 3)), ms.float32),
    ((np.float16, np.float32, np.float16), ((2, 3), (2, 3), (2, 3)), ms.float32),
    ((np.float16, np.float16, np.float32), ((2, 3), (2, 3), (2, 3)), ms.float32),
    ((np.float32, np.float16, np.float16), ((2, 3), (2, 3), (2, 3)), ms.float32),
    ((np.float16, np.float32, np.float16), ((2, 1), (1, 3), (1, 3)), ms.float32),
    ((np.float16, np.float32, np.float16), ((2, 3), (), (2, 3)), ms.float16),
    ((np.float64, np.float32, np.float16), ((), (2, 3), (2, 3)), ms.float32),
    ((np.float16, np.float32, np.float16), ((), (), ()), ms.float32),
])
def test_mint_addcdiv_output_promotion(mode, types, shapes, output_type):
    """
    Feature: AddcdivExt output promotion.
    Description: Cover mixed dtypes, broadcasting and zero-dimensional tensors.
    Expectation: The output dtype follows TensorList promotion without value.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    arrays = [((np.arange(np.prod(shape, dtype=int)).reshape(shape) + 1) * 0.25 + 1).astype(dtype)
              for shape, dtype in zip(shapes, types)]
    inputs = [ms.Tensor(array) for array in arrays]
    expected = arrays[0].astype(np.float64) + 0.5 * arrays[1].astype(np.float64) / arrays[2].astype(np.float64)
    forward = AddcdivNet()
    if mode == 'KBK':
        forward = ms.jit(forward, backend="ms_backend", jit_config=ms.JitConfig(jit_level="O0"))
    outputs = [forward(*inputs)]
    if mode == 'pynative':
        outputs.extend([ms.mint.addcdiv(*inputs, value=0.5),
                        ms.mint.addcdiv(input=inputs[0], tensor1=inputs[1], tensor2=inputs[2], value=0.5)])
    for output in outputs:
        assert output.dtype == output_type
        assert output.shape == expected.shape
        np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('types,shapes', [
    ((np.float32, np.float32, np.float32), ((2, 3), (2, 3), (2, 3))),
    ((np.float16, np.float32, np.float16), ((2, 3), (2, 3), (2, 3))),
    ((np.float16, np.float32, np.float16), ((2, 1), (1, 3), (1, 3))),
    ((np.float16, np.float32, np.float16), ((2, 3), (), (2, 3))),
])
def test_mint_addcdiv_gradient_dtype(mode, types, shapes):
    """
    Feature: AddcdivExt gradient dtype.
    Description: Check each gradient after broadcast reduction for mixed inputs.
    Expectation: Gradient values and dtypes agree with each original input.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    arrays = [np.asarray((np.arange(np.prod(shape, dtype=int)).reshape(shape) + 1) * 0.25 + 1, dtype=dtype)
              for shape, dtype in zip(shapes, types)]
    inputs = [ms.Tensor(array) for array in arrays]
    backward = ms.grad(AddcdivNet(), grad_position=(0, 1, 2))
    if mode == 'KBK':
        backward = ms.jit(backward, backend="ms_backend", jit_config=ms.JitConfig(jit_level="O0"))
    grads = backward(*inputs)
    a, b, c = [array.astype(np.float64) for array in arrays]
    expected = [np.ones(np.broadcast_shapes(a.shape, b.shape, c.shape)),
                0.5 / c + np.zeros_like(a), -0.5 * b / (c * c) + np.zeros_like(a)]
    for input_tensor, grad, reference in zip(inputs, grads, expected):
        while reference.ndim > input_tensor.ndim:
            reference = reference.sum(axis=0)
        for axis, size in enumerate(input_tensor.shape):
            if size == 1:
                reference = reference.sum(axis=axis, keepdims=True)
        assert grad.dtype == input_tensor.dtype
        assert grad.shape == input_tensor.shape
        np.testing.assert_allclose(grad.asnumpy(), reference, rtol=1e-3, atol=1e-3)


def addcdiv_default(input_tensor, tensor1, tensor2):
    """Use the public default scalar multiplier."""
    return ms.mint.addcdiv(input_tensor, tensor1, tensor2)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('value', [None, 1, 0.5, 2.0])
def test_mint_addcdiv_scalar_multiplier(mode, value):
    """
    Feature: AddcdivExt scalar multiplier.
    Description: Check omitted, integer and floating value without dtype promotion.
    Expectation: The half tensor output keeps its dtype for each multiplier.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    array = ((np.arange(6).reshape(2, 3) + 1) * 0.25 + 1).astype(np.float16)
    inputs = [ms.Tensor(array) for _ in range(3)]
    forward = addcdiv_default if value is None else ms.mint.addcdiv
    if mode == 'KBK':
        forward = ms.jit(forward, backend="ms_backend", jit_config=ms.JitConfig(jit_level="O0"))
    output = forward(*inputs) if value is None else forward(*inputs, value=value)
    expected = array.astype(np.float64) + (1 if value is None else value)
    assert output.dtype == ms.float16
    assert output.shape == array.shape
    np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-3, atol=1e-3)
