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
"""Gradient and denominator buffers used by chunked training losses."""
import numpy as np
import pytest

from mindspore import msadapter as torch


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_write_gradient_chunks(batch_size, dtype):
    """
    Feature: Copy gradients through split views.
    Description: Write different values to both full and partial sequence chunks.
    Expectation: Writes update the original buffer, including offsets in every batch.
    """
    buf = torch.zeros((batch_size, 5, 3), dtype=dtype)
    with torch.no_grad():
        for index, chunk in enumerate(torch.split(buf, 2, dim=1)):
            chunk.copy_((torch.ones(chunk.shape) * (index + 1)).to(dtype))
    expected = np.array([1, 1, 2, 2, 3], np.float32).reshape((1, 5, 1))
    np.testing.assert_array_equal(buf.float().asnumpy(), np.broadcast_to(expected, buf.shape))


@pytest.mark.parametrize("method, expected", [("add_", 3.), ("div_", 0.5)])
def test_inplace_leaf_guard(method, expected):
    """
    Feature: Protect gradients from in-place leaf updates.
    Description: Apply the same operation with and without gradient recording.
    Expectation: Only the no_grad update changes the leaf.
    """
    leaf = torch.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError):
        getattr(leaf, method)(2.)
    np.testing.assert_array_equal(leaf.asnumpy(), [1., 1.])
    with torch.no_grad():
        getattr(leaf, method)(2.)
    np.testing.assert_array_equal(leaf.asnumpy(), [expected, expected])


def test_clamp_min_loss_denominator():
    """
    Feature: Minimum valid token count and threshold derivative.
    Description: Clamp an empty count and differentiate at the cutoff.
    Expectation: Empty counts use one and the equality case passes the gradient.
    """
    empty = torch.zeros((), dtype=torch.int64)
    assert empty.clamp_min(1).item() == 1
    x = (torch.ones(3) * 2).requires_grad_(True)
    x.clamp_min(2).sum().backward()
    np.testing.assert_array_equal(x.grad.asnumpy(), np.ones(3))
