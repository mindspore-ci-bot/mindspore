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
"""Ascend foreach copy: checkpoint packing, broadcasting and autograd."""
# The underscore-prefixed compatibility API is the interface under test.
# pylint: disable=protected-access

import os

import numpy as np
import pytest
import mindspore as ms
from mindspore import msadapter as msa
from mindspore.graph.api import _pynative_executor
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy first.
from tests.mark_utils import arg_mark


@pytest.fixture(name="ascend_device", scope="module")
def configure_ascend_device():
    """Select the assigned card before executing in-place operators."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    return f"npu:{device_id}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
@pytest.mark.parametrize("dtype", [np.float32, np.uint8, np.int32, np.int64])
@pytest.mark.parametrize("non_blocking", [False, True])
def test_foreach_copy_checkpoint_views(dtype, non_blocking, ascend_device):
    """
    Feature: Checkpoint batch packing and unpacking.
    Description: Copy nonzero checkpoint tensors into staging views and back into destination tensors.
    Expectation: Backing storage, values and tensor identities are preserved in both directions.
    """
    arrays = [np.array([[1, 2], [3, 4]], dtype=dtype), np.array([5, 6, 7], dtype=dtype)]
    sources = [msa.from_numpy(value.copy()).to(ascend_device) for value in arrays]
    staging = msa.from_numpy(np.zeros(7, dtype=dtype)).to(ascend_device)
    views = (staging[:4].reshape(2, 2), staging[4:])
    view_pointers = tuple(view.data_ptr() for view in views)
    assert torch._foreach_copy_(views, sources, non_blocking=non_blocking) is views
    ms.runtime.synchronize()
    np.testing.assert_array_equal(staging.asnumpy(), np.concatenate([value.ravel() for value in arrays]))
    assert tuple(view.data_ptr() for view in views) == view_pointers
    destinations = [msa.from_numpy(np.zeros_like(value)).to(ascend_device) for value in arrays]
    original_destinations = tuple(destinations)
    destination_pointers = tuple(destination.data_ptr() for destination in destinations)
    assert torch._foreach_copy_(destinations, views, non_blocking) is destinations
    ms.runtime.synchronize()
    assert all(actual is original for actual, original in zip(destinations, original_destinations))
    assert tuple(destination.data_ptr() for destination in destinations) == destination_pointers
    for destination, source, expected in zip(destinations, sources, arrays):
        np.testing.assert_array_equal(destination.asnumpy(), expected)
        np.testing.assert_array_equal(source.asnumpy(), expected)
        assert str(destination.device) == ascend_device


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_foreach_copy_noncontiguous_broadcast_and_cast(ascend_device):
    """
    Feature: Per-tensor copy semantics.
    Description: Copy a float row into a noncontiguous integer destination view with broadcasting.
    Expectation: The base tensor reflects cast values and the view object is not replaced.
    """
    base = msa.from_numpy(np.zeros((2, 3), dtype=np.int32)).to(ascend_device)
    view = base.transpose(0, 1)
    source = msa.from_numpy(np.array([1.5, 2.5], dtype=np.float32)).to(ascend_device)
    destinations = [view]
    assert msa._foreach_copy_(destinations, [source]) is destinations
    ms.runtime.synchronize()
    np.testing.assert_array_equal(base.asnumpy(), [[1, 1, 1], [2, 2, 2]])
    assert destinations[0] is view


@pytest.mark.env_onecard
@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=0.1)
def test_foreach_copy_gradient_and_leaf_restriction(ascend_device):
    """
    Feature: Copy autograd behavior.
    Description: Copy a differentiable source to a destination, backpropagate and attempt a leaf write.
    Expectation: Source gradients are correct and a gradient-tracked leaf write is rejected.
    """
    source = msa.from_numpy(np.array([2.0, 3.0], dtype=np.float32)).to(ascend_device).requires_grad_(True)
    destination = msa.from_numpy(np.zeros(2, dtype=np.float32)).to(ascend_device)
    msa._foreach_copy_([destination], [source])
    (destination * 2).sum().backward()
    np.testing.assert_array_equal(source.grad.asnumpy(), [2.0, 2.0])
    with pytest.raises(RuntimeError, match="[Ll]eaf"):
        msa._foreach_copy_([source], [destination])
        _pynative_executor.sync()
