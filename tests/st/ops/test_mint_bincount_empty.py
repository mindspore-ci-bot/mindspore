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
"""Check the empty-input dtype branch before BincountExt output allocation."""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark


class BincountNet(ms.nn.Cell):
    """Exercise the public mint entry through a compiled cell."""

    def construct(self, inputs, weights, minlength):
        return ms.mint.bincount(inputs, weights, minlength)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('input_type', [np.uint8, np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize('weight_type', [None, np.int8, np.int16, np.int32, np.int64,
                                        np.float16, np.float32, np.float64])
@pytest.mark.parametrize('empty', [True, False])
@pytest.mark.parametrize('minlength', [0, 5])
def test_mint_bincount_empty_dtype(mode, input_type, weight_type, empty, minlength):
    """
    Feature: BincountExt output dtype.
    Description: Exercise empty and nonempty weighted input with both minlength branches.
    Expectation: Empty input returns int64; nonempty input keeps its existing weighted dtype.
    """
    ms.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': 'O0'})
    array = np.array([] if empty else [0, 1, 1, 2], dtype=input_type)
    weight_array = None if weight_type is None else np.array([] if empty else [1, 2, 3, 4], dtype=weight_type)
    input_tensor = ms.Tensor(array)
    weights = None if weight_array is None else ms.Tensor(weight_array)
    expected = np.bincount(array, weights=weight_array, minlength=minlength)
    expected_dtype = ms.int64 if empty or weights is None else ms.float32 if weight_type == np.float32 else ms.float64
    outputs = [ms.mint.bincount(input_tensor, weights, minlength),
               ms.mint.bincount(input=input_tensor, weights=weights, minlength=minlength),
               BincountNet()(input_tensor, weights, minlength)]
    for output in outputs:
        assert output.dtype == expected_dtype
        assert output.shape == expected.shape
        np.testing.assert_allclose(output.asnumpy(), expected, rtol=1e-6, atol=1e-6)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('input_type', [np.int64, np.bool_, np.float16, np.float32, np.float64,
                                       np.complex64, np.complex128])
@pytest.mark.parametrize('weighted', [False, True])
@pytest.mark.parametrize('minlength', [-1, 0])
def test_mint_bincount_empty_fast_path(mode, input_type, weighted, minlength):
    """
    Feature: BincountExt empty-output fast path.
    Description: Empty inputs return before reductions and ACLNN for nonpositive minlength.
    Expectation: A zero-length int64 tensor, independently of input and weight dtype.
    """
    ms.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': 'O0'})
    inputs = ms.Tensor(np.array([], dtype=input_type))
    weights = ms.Tensor(np.array([], dtype=np.float32)) if weighted else None
    output = BincountNet()(inputs, weights, minlength)
    assert output.dtype == ms.int64
    assert output.shape == (0,)
    assert output.asnumpy().size == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048)
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('input_type', [np.int32, np.int64])
@pytest.mark.parametrize('weight_type', [np.int32, np.float32, np.float64])
@pytest.mark.parametrize('minlength', [-1, 0])
def test_mint_bincount_empty_input_nonempty_weights(mode, input_type, weight_type, minlength):
    """
    Feature: BincountExt empty-output fast path with non-empty weights.
    Description: PTA returns an empty int64 tensor without checking the weight length for nonpositive minlength.
    Expectation: The same empty int64 result, in both eager and compiled calls.
    """
    ms.set_context(mode=mode)
    if mode == ms.GRAPH_MODE:
        ms.set_context(jit_config={'jit_level': 'O0'})
    input_tensor = ms.Tensor(np.array([], dtype=input_type))
    weights = ms.Tensor(np.array([1, 2, 3], dtype=weight_type))
    outputs = [ms.mint.bincount(input_tensor, weights, minlength),
               BincountNet()(input_tensor, weights, minlength)]
    for output in outputs:
        assert output.dtype == ms.int64
        assert output.shape == (0,)
        assert output.asnumpy().size == 0
