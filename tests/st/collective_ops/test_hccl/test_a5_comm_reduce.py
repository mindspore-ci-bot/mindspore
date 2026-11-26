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
@pytest.mark.parametrize("async_op", [False, True])
def test_bool_sum_has_canonical_storage(inplace, async_op):
    """True + True must produce canonical True (byte 1), not int8 byte 2."""
    comm.set_comm_ops_inplace(inplace, ["all_reduce"])
    values = [np.array([True, False, True, False]), np.array([True, True, False, False])]
    tensor = ms.Tensor(values[get_rank()])
    result = comm.all_reduce(tensor, op="sum", async_op=async_op)
    if inplace:
        output, handle = tensor, result
    else:
        output, handle = result
    if handle is not None:
        handle.wait()
    np.testing.assert_array_equal(output.asnumpy().view(np.uint8), np.array([1, 1, 1, 0], np.uint8))


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("async_op", [False, True])
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.float32])
def test_avg_dtype_and_truncation(dtype, inplace, async_op):
    """Integer AVG truncates toward zero; floating AVG keeps the fractional part."""
    comm.set_comm_ops_inplace(inplace, ["all_reduce"])
    values = [np.array([-3, 3, 0], dtype), np.array([0, 0, 5], dtype)]
    if dtype == np.int64:
        values[0][2], values[1][2] = 2**54 + 1, 2
    tensor = ms.Tensor(values[get_rank()])
    result = comm.all_reduce(tensor, op="avg", async_op=async_op)
    if inplace:
        output, handle = tensor, result
    else:
        output, handle = result
    if handle is not None:
        handle.wait()
    if dtype == np.float32:
        expected = np.array([-1.5, 1.5, 2.5], dtype)
    else:
        total = [int(a) + int(b) for a, b in zip(*values)]
        expected = np.array([(1 if value >= 0 else -1) * (abs(value) // 2) for value in total], dtype)
    assert output.dtype == tensor.dtype
    np.testing.assert_array_equal(output.asnumpy(), expected)
