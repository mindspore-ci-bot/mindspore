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
"""Regression tests for shape forwarding in Tensor.new_zeros and Tensor.new_ones."""

import numpy as np
import pytest

from mindspore import msadapter as msa


@pytest.mark.parametrize("method, fill", [("new_zeros", 0), ("new_ones", 1)])
@pytest.mark.parametrize("args, shape", [(((),), ()), (((2, 3),), (2, 3)), ((2, 3), (2, 3)), (((0, 3),), (0, 3))])
def test_new_factory_shape(method, fill, args, shape):
    """
    Feature: MSAdapter Tensor factory methods.
    Description: Pass scalar, tuple, variadic and zero-length shapes on an integer tensor.
    Expectation: The result has the requested shape and fill, preserving dtype and device.
    """
    source = msa.ones((), dtype=msa.int64)
    result = getattr(source, method)(*args)
    assert tuple(result.shape) == shape
    assert result.dtype == source.dtype
    assert result.device == source.device
    assert not result.requires_grad
    np.testing.assert_array_equal(result.asnumpy(), np.full(shape, fill, dtype=np.int64))


@pytest.mark.parametrize("method", ["new_zeros", "new_ones"])
def test_new_factory_scalar_options(method):
    """
    Feature: MSAdapter scalar Tensor creation.
    Description: Override the dtype and request gradients for an explicit empty shape.
    Expectation: The result is a trainable floating-point scalar on the selected device.
    """
    source = msa.ones(2, dtype=msa.int64)
    result = getattr(source, method)((), dtype=msa.float32, device=source.device, requires_grad=True)
    assert result.ndim == 0
    assert result.dtype == msa.float32
    assert result.device == source.device
    assert result.requires_grad
