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
"""MSAdapter CPU fallback regressions for loss accumulation and normalization."""
import numpy as np
import pytest

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_cpu_inplace_operators():
    """
    Feature: MSAdapter in-place arithmetic on CPU.
    Description: Update a tensor through += and /= while keeping an alias.
    Expectation: Both operations update the original tensor and return it.
    """
    x = torch.ones((3, 3, 3, 3))
    original = x
    x += torch.ones_like(x)
    assert x is original
    np.testing.assert_array_equal(original.asnumpy(), np.full(x.shape, 2., np.float32))
    x /= 4.
    assert x is original
    np.testing.assert_array_equal(original.asnumpy(), np.full(x.shape, 0.5, np.float32))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_cpu_inplace_slice_writeback():
    """
    Feature: CPU in-place writes through buffer views.
    Description: Update a contiguous prefix and a strided slice.
    Expectation: Only the selected elements of the original buffer change.
    """
    x = torch.ones((2, 4)) * 4.
    first_row = torch.split(x, 1, dim=0)[0]
    first_row.add_(2.)
    right_half = torch.split(x, 2, dim=1)[1]
    right_half.div_(2.)
    np.testing.assert_array_equal(x.asnumpy(), [[6., 6., 3., 3.], [4., 4., 2., 2.]])


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_cpu_loss_buffer_writeback():
    """
    Feature: CPU add_ and div_.
    Description: Accumulate through a scalar buffer and normalize a gradient through an alias.
    Expectation: In-place updates are visible without assigning the returned tensor.
    """
    loss = torch.zeros(())
    loss.add_(torch.ones(()) * 3., alpha=2)
    loss.add_(3.)
    assert loss.item() == 9.
    factors = torch.cat((torch.ones(1), torch.ones(1) * 2.))
    gradient = factors * 9.
    alias = gradient.view((1, 2))
    gradient.div_(9)
    np.testing.assert_array_equal(gradient.asnumpy(), [1., 2.])
    np.testing.assert_array_equal(alias.asnumpy(), [[1., 2.]])
    gradient.div_(factors * 2.)
    np.testing.assert_array_equal(gradient.asnumpy(), [0.5, 0.5])
    np.testing.assert_array_equal(gradient.add(1.).asnumpy(), [1.5, 1.5])
    np.testing.assert_array_equal(gradient.asnumpy(), [0.5, 0.5])


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_cpu_inplace_invalid_writeback():
    """
    Feature: In-place shape and dtype validation.
    Description: Try to resize the destination and write a floating quotient into an integer.
    Expectation: Both fail before writing the input.
    """
    x = torch.ones(2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cannot resize"):
        x.add_(torch.ones((2, 2), dtype=torch.int32))
    with pytest.raises(RuntimeError, match="cannot cast"):
        x.div_(2)
    np.testing.assert_array_equal(x.asnumpy(), [1, 1])


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_cpu_inplace_rounded_division():
    """
    Feature: Keyword-only rounding_mode in Tensor.div_.
    Description: Divide negative and positive values with scalar and Tensor divisors.
    Expectation: Both overloads write back using the requested rounding mode.
    """
    x = torch.cat((-torch.ones(1), torch.ones(1))) * 5.
    x.div_(2, rounding_mode="floor")
    np.testing.assert_array_equal(x.asnumpy(), [-3., 2.])
    x.div_(torch.ones(2) * 2., rounding_mode="trunc")
    np.testing.assert_array_equal(x.asnumpy(), [-1., 1.])
