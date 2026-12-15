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
"""Gradient transforms used inside custom autograd functions."""

import numpy as np
import pytest

from mindspore import msadapter as torch


def test_grad_and_value_custom_forward():
    """
    Feature: Gradient precomputation in a custom forward.
    Description: Differentiate two arguments, cache partials and apply an outer loss scale.
    Expectation: Both gradients have the correct scale and the outer grad mode is preserved.
    """
    class Precomputed(torch.autograd.Function):
        """Save local partial derivatives for the outer backward call."""

        @staticmethod
        def forward(ctx, x, y):
            assert not torch.is_grad_enabled()
            transform = torch.func.grad_and_value(lambda a, b, c: (a * b * c).sum(), argnums=(0, 1))
            gradients, value = transform(x, y, 3.)
            assert not torch.is_grad_enabled()
            ctx.save_for_backward(*gradients)
            return value

        @staticmethod
        def backward(ctx, scale):
            return tuple(partial * scale for partial in ctx.saved_tensors)

    x = torch.ones(3, requires_grad=True)
    y = (torch.ones(3) * 2).requires_grad_(True)
    loss = Precomputed.apply(x, y)
    assert torch.is_grad_enabled()
    assert loss.item() == 18.
    assert x.grad is None and y.grad is None
    (loss * 0.5).backward()
    np.testing.assert_array_equal(x.grad.asnumpy(), [3., 3., 3.])
    np.testing.assert_array_equal(y.grad.asnumpy(), [1.5, 1.5, 1.5])


def test_grad_and_value_aux_and_unused():
    """
    Feature: Reusable transforms with auxiliary outputs.
    Description: Use reversed and negative positions with an unused argument under no_grad.
    Expectation: Gradients follow argnums, auxiliary values are detached and inputs stay unchanged.
    """
    x = torch.ones(2)
    transform = torch.func.grad_and_value(lambda a, b: (a.sum(), a * 3), argnums=(-1, 0), has_aux=True)
    with torch.no_grad():
        (unused, grad), (value, aux) = transform(x, x)
        assert not torch.is_grad_enabled()
    assert not x.requires_grad and not value.requires_grad and not aux.requires_grad
    np.testing.assert_array_equal(x.asnumpy(), [1., 1.])
    assert value.item() == 2.
    np.testing.assert_array_equal(aux.asnumpy(), [3., 3.])
    np.testing.assert_array_equal(unused.asnumpy(), [0., 0.])
    np.testing.assert_array_equal(grad.asnumpy(), [1., 1.])


def test_grad_and_value_explicit_weights():
    """
    Feature: Differentiate both inputs and explicit weights inside no_grad.
    Description: Check a parameter tuple, weight-only gradients and invalid outputs.
    Expectation: The transform preserves grad mode and does not accumulate leaf gradients.
    """
    weight = torch.ones(2, requires_grad=True)
    x = torch.ones(2) * 3

    def loss(a):
        return (a * weight).sum()

    with torch.no_grad():
        (dx, (dw,)), value = torch.func.grad_and_value(loss, weights=(weight,))(x)
        only_dw, _ = torch.func.grad_and_value(loss, argnums=None, weights=weight)(x)
        with pytest.raises(RuntimeError, match="scalar"):
            torch.func.grad_and_value(lambda a: a * weight, weights=weight)(x)
        with pytest.raises(ValueError, match="unique"):
            torch.func.grad_and_value(loss, argnums=(0, -1), weights=weight)(x)
        assert not torch.is_grad_enabled()
    assert value.item() == 6. and not value.requires_grad
    assert weight.grad is None and not x.requires_grad
    np.testing.assert_array_equal(dx.asnumpy(), [1., 1.])
    np.testing.assert_array_equal(dw.asnumpy(), [3., 3.])
    np.testing.assert_array_equal(only_dw.asnumpy(), [3., 3.])


def test_grad_and_value_scalar_and_outer_derivative():
    """
    Feature: Single argument transform.
    Description: Differentiate the gradient of a quadratic.
    Expectation: The first derivative remains connected and .grad is untouched until backward.
    """
    x = torch.ones(2, requires_grad=True)
    grad, value = torch.func.grad_and_value(lambda a: (a * a).sum())(x)
    assert value.item() == 2. and x.grad is None
    np.testing.assert_array_equal(grad.asnumpy(), [2., 2.])
    grad.sum().backward()
    np.testing.assert_array_equal(x.grad.asnumpy(), [2., 2.])


def test_grad_and_value_invalid_inputs_restore_grad_mode():
    """
    Feature: Transform validation.
    Description: Reject a vector output and duplicate argument positions inside no_grad.
    Expectation: The caller's grad mode is restored even on failure.
    """
    x = torch.ones(2)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="scalar"):
            torch.func.grad_and_value(lambda a: a)(x)
        with pytest.raises(ValueError, match="unique"):
            torch.func.grad_and_value(lambda a: a.sum(), argnums=(0, -1))(x)
        assert not torch.is_grad_enabled()
    assert torch.is_grad_enabled()
