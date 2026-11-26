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
"""A5 communication regression; run pytest with two ranks through msrun."""
import numpy as np
import pytest
import mindspore as ms
from mindspore.communication import init, get_rank, get_group_size
from mindspore.ops import communication as comm


@pytest.fixture(scope="module", autouse=True)
def communication_group():
    """Initialize HCCL once; each worker must execute the same cases."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    init()
    assert get_group_size() == 2, "These regression cases require exactly two ranks."


def raw_tensor(dtype, raw):
    """Initialize native low precision storage without an arithmetic cast."""
    tensor = ms.Tensor(np.ones(len(raw), np.float32), dtype)
    tensor.asnumpy().view(np.uint8)[:] = raw
    return tensor


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [np.float64, np.uint64])
@pytest.mark.parametrize("operation", ["sum", "min", "max", "prod"])
def test_a5_wide_reduction(dtype, inplace, operation):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: A5 accepts native FP64 and UInt64 without narrowing values.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    comm.set_comm_ops_inplace(inplace, ["all_reduce"])
    values = [np.array([1.0000000000000002, 1.5], dtype), np.array([1.0000000000000004, 2.], dtype)]
    if dtype == np.uint64:
        values = [np.array([2**53 + 1, 3], dtype), np.array([2, 4], dtype)]
    tensor = ms.Tensor(values[get_rank()])
    result = comm.all_reduce(tensor, op=operation, async_op=True)
    if inplace:
        result.wait()
        output = tensor
    else:
        output, handle = result
        handle.wait()
    expected = {"sum": np.add, "min": np.minimum, "max": np.maximum, "prod": np.multiply}[operation](*values)
    assert output.dtype == tensor.dtype
    np.testing.assert_array_equal(output.asnumpy(), expected)
