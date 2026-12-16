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
"""Tests for ``DTensor.clone`` keeping the distributed layout.

These tests exercise the real DTensor construction path, which depends on the
C++ ``Tensor._make_wrapper_subclass`` implementation. They are skipped when
that implementation is not available in the current build.
"""

import numpy as np
import pytest

# ``msadapter.distributed`` depends on the top-level ``msadapter`` alias that
# ``from mindspore import msadapter`` registers, so this order must be kept.
# pylint: disable=wrong-import-order
from mindspore import msadapter
from msadapter.distributed.device_mesh import DeviceMesh
from msadapter.distributed.tensor import DTensor, Shard, distribute_tensor

# The clone contract intentionally checks the DTensor private layout fields.
# pylint: disable=protected-access

pytestmark = pytest.mark.skipif(
    not hasattr(msadapter.Tensor, "_make_wrapper_subclass"),
    reason="Tensor._make_wrapper_subclass C++ impl is not available in this build",
)


def _make_dtensor(shape, placements, requires_grad=False):
    mesh = DeviceMesh("ascend", [0])
    local_global = msadapter.ones(shape, requires_grad=requires_grad)
    return distribute_tensor(local_global, mesh, placements=placements)


@pytest.mark.env_onecard
class TestDTensorClone:
    """Verify clone returns a DTensor and preserves layout / value semantics."""

    def test_clone_returns_dtensor(self):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor.
        Expectation: the result is still a DTensor.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = dt.clone()
        assert isinstance(cloned, DTensor)

    def test_clone_preserves_spec(self):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor.
        Expectation: the distributed layout spec is preserved.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = dt.clone()
        assert cloned._spec == dt._spec
        assert cloned._spec.placements == dt._spec.placements

    def test_clone_creates_independent_local_tensor(self):
        """
        Feature: DTensor.clone.
        Description: clone a Shard(0) DTensor and compare the local tensor.
        Expectation: the local tensor owns independent storage with equal values.
        """
        dt = _make_dtensor((8,), [Shard(0)])
        cloned = dt.clone()
        assert cloned is not dt
        assert cloned._local_tensor is not dt._local_tensor
        np.testing.assert_array_equal(
            cloned._local_tensor.asnumpy(), dt._local_tensor.asnumpy()
        )

    def test_clone_follows_requires_grad(self):
        """
        Feature: DTensor.clone.
        Description: clone a DTensor built from a requires_grad tensor.
        Expectation: the clone's requires_grad matches its local tensor.
        """
        dt = _make_dtensor((8,), [Shard(0)], requires_grad=True)
        cloned = dt.clone()
        assert cloned.requires_grad is True
        assert cloned._local_tensor.requires_grad == cloned.requires_grad
