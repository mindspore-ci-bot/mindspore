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
"""Single-operator coverage for mint.isin."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, context, mint
from tests.mark_utils import arg_mark
from tests.st.utils import test_utils


@test_utils.run_with_cell
def isin_forward(elements, test_elements, assume_unique=False, invert=False):
    return mint.isin(elements, test_elements, assume_unique=assume_unique, invert=invert)


@test_utils.run_with_cell
def isin_scalar_first_keyword(test_elements):
    return mint.isin(element=3, test_elements=test_elements)


@test_utils.run_with_cell
def isin_scalar_second_keyword(elements):
    return mint.isin(elements=elements, test_element=3, invert=True)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('dtype_pair', [(ms.float16, ms.float32), (ms.float32, ms.float16)])
@pytest.mark.parametrize('mult', [1, 10])
@pytest.mark.parametrize('assume_unique', [False, True])
def test_isin_mixed_dtype(dtype_pair, mult, assume_unique):
    """The original mixed dtype input keeps the bool output contract in PyNative mode."""
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    elements = Tensor([1, 2, 3], dtype_pair[0])
    test_elements = Tensor([3, 4, 5] * mult, dtype_pair[1])
    result = isin_forward(elements, test_elements, assume_unique)
    assert result.dtype == ms.bool_
    assert result.shape == elements.shape
    np.testing.assert_array_equal(result.asnumpy(), [False, False, True])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_isin_shape_scalar_empty_and_invert():
    """Check both implementation branches and scalar, empty and invert inputs."""
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    elements = Tensor(np.arange(6).reshape(2, 3), ms.int32)
    tests = Tensor(np.arange(3, 30), ms.int64)
    result = isin_forward(elements, tests)
    assert result.dtype == ms.bool_
    assert result.shape == (2, 3)
    np.testing.assert_array_equal(result.asnumpy(), [[False] * 3, [True] * 3])
    np.testing.assert_array_equal(isin_forward(elements, tests, invert=True).asnumpy(),
                                  [[True] * 3, [False] * 3])
    empty = Tensor([], ms.int32).to(device='Ascend')
    np.testing.assert_array_equal(isin_forward(elements, empty).asnumpy(),
                                  np.zeros((2, 3), dtype=np.bool_))
    scalar = Tensor(3, ms.int32).to(device='Ascend')
    assert isin_forward(scalar, tests).shape == ()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_isin_different_devices():
    """Two tensor inputs on CPU and Ascend must be rejected in either order."""
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    ascend = Tensor(np.arange(6).reshape(2, 3), ms.int32).to(device='Ascend')
    cpu = Tensor(np.arange(3, 30), ms.int32).to(device='CPU')
    with pytest.raises(RuntimeError, match='same device'):
        mint.isin(ascend, cpu)
        ms.hal.synchronize()
    with pytest.raises(RuntimeError, match='same device'):
        mint.isin(cpu, ascend)
        ms.hal.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('test_size', [12, 13, 14])
@pytest.mark.parametrize('assume_unique', [False, True])
@pytest.mark.parametrize('invert', [False, True])
def test_isin_cpp_threshold(test_size, assume_unique, invert):
    """
    Feature: mint.isin native branch selection.
    Description: Exercise the integer threshold (13 for ten elements) on both sides.
    Expectation: Bool membership preserves shape for the comparison and stable-sort branches.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    elements = np.arange(10, dtype=np.int32).reshape(2, 5)
    tests = np.arange(3, 3 + test_size, dtype=np.float32)
    result = isin_forward(Tensor(elements).to(device='Ascend'), Tensor(tests).to(device='Ascend'),
                       assume_unique=assume_unique, invert=invert)
    assert result.dtype == ms.bool_ and result.shape == elements.shape
    np.testing.assert_array_equal(result.asnumpy(), np.isin(elements, tests, invert=invert))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('invert', [False, True])
def test_isin_cpp_noncontiguous_duplicates(invert):
    """
    Feature: mint.isin stable-sort order restoration.
    Description: Mix noncontiguous float16 elements, duplicates and float32 precision boundaries.
    Expectation: Unique inverse restores bool results to the original two-dimensional order.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    values = np.array([[2048, 3, 2048], [2, 7, 2]], dtype=np.float16)
    tests = np.array([2049, 2, 3] * 10, dtype=np.float32)
    elements = mint.transpose(Tensor(values).to(device='Ascend'), 0, 1)
    result = isin_forward(elements, Tensor(tests).to(device='Ascend'), invert=invert)
    assert result.dtype == ms.bool_ and result.shape == values.T.shape
    np.testing.assert_array_equal(result.asnumpy(), np.isin(values.T, tests, invert=invert))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_isin_native_scalar_overloads():
    """Native scalar overloads retain bool dtype, scalar shape and Ascend placement."""
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    tests = Tensor(np.arange(30), ms.float32).to(device='Ascend')
    result = isin_forward(3, tests)
    assert result.dtype == ms.bool_ and result.shape == ()
    assert bool(result.asnumpy()) and str(result.device).startswith('Ascend')
    elements = Tensor([2, 3, 4], ms.float16).to(device='Ascend')
    result = isin_forward(elements, 3, invert=True)
    assert result.dtype == ms.bool_ and result.shape == elements.shape
    assert str(result.device).startswith('Ascend')
    np.testing.assert_array_equal(result.asnumpy(), [True, False, True])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_isin_scalar_keywords():
    """Scalar input keyword names select the corresponding native overload."""
    context.set_context(mode=context.PYNATIVE_MODE, device_target='Ascend')
    tests = Tensor([3, 4, 5], ms.float32).to(device='Ascend')
    result = isin_scalar_first_keyword(tests)
    assert result.dtype == ms.bool_ and result.shape == ()
    assert str(result.device).startswith('Ascend')
    np.testing.assert_array_equal(result.asnumpy(), True)
    elements = Tensor([1, 2, 3], ms.float16).to(device='Ascend')
    result = isin_scalar_second_keyword(elements)
    assert result.dtype == ms.bool_ and result.shape == elements.shape
    assert str(result.device).startswith('Ascend')
    np.testing.assert_array_equal(result.asnumpy(), [True, True, False])
