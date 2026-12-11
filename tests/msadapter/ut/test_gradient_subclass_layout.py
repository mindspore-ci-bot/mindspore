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
"""Regression coverage for assigned gradient subclasses and zeros_like dispatch."""
import gc
import weakref

import numpy as np
import pytest

from mindspore import msadapter as msa
from tests.mark_utils import arg_mark


class LayoutTensor(msa.Tensor):
    """A local Tensor subclass carrying the metadata required by sharded gradients."""

    def __new__(cls, data):
        result = msa.Tensor._make_subclass(cls, data)
        result.layout_tag = ("shard", 0)
        result.local_tensor = data
        return result

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if not all(issubclass(tensor_type, cls) for tensor_type in types):
            return NotImplemented
        if func is msa.zeros_like:
            result = cls(msa.zeros_like(args[0].local_tensor, **(kwargs or {})))
            result.layout_tag = args[0].layout_tag
            return result
        return NotImplemented


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_assigned_gradient_preserves_layout_and_identity():
    """Feature: Gradient subclass. Description: Assign/read. Expectation: Preserve metadata."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(msa.tensor([3., 4.]))
    owner.grad = grad
    assert owner.grad is grad
    assert owner.grad.layout_tag == ("shard", 0)
    np.testing.assert_array_equal(owner.grad.asnumpy(), [3., 4.])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_gradient_clear_and_replacement_release_subclass():
    """Feature: Gradient lifetime. Description: Replace/clear. Expectation: No retained source."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(msa.tensor([3., 4.]))
    reference = weakref.ref(grad)
    owner.grad = grad
    del grad
    gc.collect()
    assert reference() is not None
    owner.grad = msa.tensor([5., 6.])
    gc.collect()
    assert reference() is None
    assert owner.grad.__class__ is msa.Tensor
    np.testing.assert_array_equal(owner.grad.asnumpy(), [5., 6.])
    owner.grad = None
    assert owner.grad is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_native_gradient_replacement_does_not_return_stale_subclass():
    """Feature: Native writes. Description: Bypass Adapter setter. Expectation: Read actual value."""
    owner = msa.tensor([1., 2.])
    owner.grad = LayoutTensor(msa.tensor([3., 4.]))
    # Exercise the native property directly, independently of the Adapter setter.
    owner._grad = msa.tensor([7., 8.])  # pylint: disable=protected-access
    assert owner.grad.__class__ is msa.Tensor
    np.testing.assert_array_equal(owner.grad.asnumpy(), [7., 8.])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_gradient_data_replacement_updates_native_storage():
    """Feature: Storage alias. Description: Rebind gradient data. Expectation: Native reads new data."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(msa.tensor([3., 4.]))
    owner.grad = grad
    grad.data = msa.tensor([7., 8.])
    # Check the native property, not a Python-side metadata cache.
    np.testing.assert_array_equal(owner._grad.asnumpy(), [7., 8.])  # pylint: disable=protected-access
    assert owner.grad is grad


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_subclass_gradient_sharing_owner_state_is_rejected():
    """Feature: Gradient lifetime. Description: Share owner state. Expectation: Reject reference cycle."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(owner)
    with pytest.raises(ValueError, match="sharing.*autograd state"):
        owner.grad = grad
    assert owner.grad is None


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_deleting_owner_releases_gradient():
    """Feature: Gradient lifetime. Description: Delete owner. Expectation: No reference cycle."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(msa.tensor([3., 4.]))
    reference = weakref.ref(grad)
    owner.grad = grad
    del grad, owner
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize('bad', [[1.], [[1., 2.]]])
@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_gradient_shape_validation_is_preserved(bad):
    """Feature: Gradient validation. Description: Wrong shape. Expectation: Reject without replacement."""
    owner = msa.tensor([1., 2.])
    original = LayoutTensor(msa.tensor([3., 4.]))
    owner.grad = original
    bad_grad = LayoutTensor(msa.tensor(bad))
    with pytest.raises(RuntimeError, match="grad dtype and shape should be same"):
        owner.grad = bad_grad
    assert owner.grad is original


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_zeros_like_dispatch_preserves_gradient_layout():
    """Feature: State initialization. Description: zeros_like subclass. Expectation: Preserve layout."""
    gradient = LayoutTensor(msa.tensor([3., 4.]))
    gradient.layout_tag = ("shard", 1, "distinct-mesh")
    moment = msa.zeros_like(gradient)
    assert moment.__class__ is LayoutTensor
    assert moment.layout_tag == gradient.layout_tag
    assert moment.layout_tag != ("shard", 0)
    np.testing.assert_array_equal(moment.asnumpy(), [0., 0.])
    np.testing.assert_array_equal(gradient.asnumpy(), [3., 4.])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_rebound_gradient_wrapper_is_not_returned():
    """Feature: Gradient identity. Description: Reinitialize wrapper. Expectation: Read native gradient."""
    owner = msa.tensor([1., 2.])
    grad = LayoutTensor(msa.tensor([3., 4.]))
    owner.grad = grad
    grad._init_subclass_grad(False)  # pylint: disable=protected-access
    grad.data = msa.tensor([7., 8.])
    assert owner.grad is not grad
    np.testing.assert_array_equal(owner.grad.asnumpy(), [3., 4.])
    np.testing.assert_array_equal(grad.asnumpy(), [7., 8.])


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_parameter_backward_and_gradient_release():
    """Feature: Parameter gradients. Description: Repeat backward/clear. Expectation: No stale wrapper."""
    owner = msa.nn.Parameter(msa.tensor([1., 2.]))
    for _ in range(3):
        (owner * 2).sum().backward()
        np.testing.assert_array_equal(owner.grad.asnumpy(), [2., 2.])
        grad = LayoutTensor(msa.tensor([3., 4.]))
        reference = weakref.ref(grad)
        owner.grad = grad
        assert owner.grad is grad
        del grad
        owner.grad = None
        gc.collect()
        assert reference() is None
