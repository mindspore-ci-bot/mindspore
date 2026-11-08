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
"""Check the mint.all dtype contract independently of its Boolean values."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


class AllNet(ms.nn.Cell):
    def construct(self, input_x, dim, keepdim):
        return ms.mint.all(input_x, dim, keepdim)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('dtype', [np.uint8, np.bool_, np.int32, np.float32])
@pytest.mark.parametrize('data,dim,keepdim', [
    ([[1, 2, 0], [3, 4, 5]], None, False),
    ([[1, 2, 0], [3, 4, 5]], 0, False),
    ([[1, 2, 0], [3, 4, 5]], 1, True),
    ([[1, 2, 0], [3, 4, 5]], (0, 1), True),
    ([[1, 2, 0], [3, 4, 5]], [0, 1], False),
    ([[1, 2, 0], [3, 4, 5]], -1, False),
    ([[1, 2, 0], [3, 4, 5]], (), False),
    ([[1, 2, 0], [3, 4, 5]], (), True),
    ([[1, 2, 0], [3, 4, 5]], [], False),
    ([[1, 2, 0], [3, 4, 5]], [], True),
    (2, None, False),
    (2, (), True),
    (0, [], False),
    (0, -1, True),
    ([], None, False),
    ([[], []], 1, True),
    ([[], []], (), True),
    ([], [], False),
])
def test_mint_all_output_dtype(mode, dtype, data, dim, keepdim):
    """
    Feature: mint.all output dtype.
    Description: Check uint8 preservation and bool output for other inputs.
    Expectation: Reduction values, shape and dtype match the public contract.
    """
    ms.set_context(mode=mode)
    array = np.asarray(data, dtype=dtype)
    tensor = ms.Tensor(array)
    expected_dtype = ms.uint8 if dtype == np.uint8 else ms.bool_
    expected_axis = tuple(dim) if isinstance(dim, list) else dim
    expected = np.all(array, axis=expected_axis, keepdims=keepdim)
    positional = ms.mint.all(tensor, dim, keepdim)
    keyword = ms.mint.all(input=tensor, dim=dim, keepdim=keepdim)
    compiled = AllNet()(tensor, dim, keepdim)
    for output in (positional, keyword, compiled):
        assert output.dtype == expected_dtype
        assert output.shape == expected.shape
        np.testing.assert_array_equal(output.asnumpy(), expected)
    # Both public APIs share the corrected ReduceAll output inference.
    ops_output = ms.ops.all(tensor, dim, keepdim)
    assert ops_output.dtype == expected_dtype
    np.testing.assert_array_equal(ops_output.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('dtype', [np.uint8, np.bool_, np.int32, np.float32])
@pytest.mark.parametrize('dim', [(), []])
@pytest.mark.parametrize('keepdim', [False, True])
def test_mint_all_empty_dim_constant(dtype, dim, keepdim):
    """
    Feature: ReduceAll constant inference with empty dimensions.
    Description: Check that explicit empty axes preserve shape and normalize truth values.
    Expectation: The folded result is elementwise input != 0 with the public dtype.
    """
    from mindspore.ops.operations.manually_defined.ops_def import infer_value_for_ReduceAll

    array = np.asarray([[2, 0], [3, 4]], dtype=dtype)
    output = infer_value_for_ReduceAll(ms.Tensor(array), dim, keepdim)
    assert output.dtype == (ms.uint8 if dtype == np.uint8 else ms.bool_)
    assert output.shape == array.shape
    np.testing.assert_array_equal(output.asnumpy(), array != 0)


class ConstantAllNet(ms.nn.Cell):
    def __init__(self):
        super().__init__()
        self.input = ms.Tensor([[2, 0], [3, 4]], ms.uint8)

    def construct(self):
        return ms.mint.all(self.input, dim=0)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
def test_mint_all_constant_output_dtype():
    """
    Feature: ReduceAll constant inference.
    Description: Check that constant folding preserves the uint8 output type.
    Expectation: The folded result has the same dtype and values as runtime all.
    """
    from mindspore.ops.operations.manually_defined.ops_def import infer_value_for_ReduceAll

    ms.set_context(mode=ms.GRAPH_MODE)
    expected = np.array([1, 0], dtype=np.uint8)
    net = ConstantAllNet()
    for output in (infer_value_for_ReduceAll(net.input, 0, False), net()):
        assert output.dtype == ms.uint8
        np.testing.assert_array_equal(output.asnumpy(), expected)
