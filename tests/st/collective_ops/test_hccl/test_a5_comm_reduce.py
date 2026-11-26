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
    """
    Feature: A5 communication dtype and reduction parity.
    Description: True + True must produce canonical True (byte 1), not int8 byte 2.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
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
    """
    Feature: A5 communication dtype and reduction parity.
    Description: Integer AVG truncates toward zero; floating AVG keeps the fractional part.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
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


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype,operation", [(np.bool_, "sum"), (np.int64, "avg"), (np.float32, "avg")])
def test_reduce_scatter_shares_reduction_semantics(inplace, dtype, operation):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: ReduceScatter uses the same bool reduction and AVG post-processing as AllReduce.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    comm.set_comm_ops_inplace(inplace, ["reduce_scatter_tensor"])
    values = [np.array([1, 1, 0, 0], dtype), np.array([1, 0, 1, 0], dtype)]
    if operation == "avg":
        values = [np.array([-3, 3, 2**24 + 2, 7], dtype), np.array([0, 0, 0, -2], dtype)]
    tensor = ms.Tensor(values[get_rank()])
    output = ms.Tensor(np.zeros(2, dtype))
    result = comm.reduce_scatter_tensor(output, tensor, op=operation, async_op=True)
    if inplace:
        handle = result
    else:
        output, handle = result
    handle.wait()
    if operation == "sum":
        expected = np.logical_or(*values)
        actual = output.asnumpy().view(np.uint8)
    else:
        expected = (values[0] + values[1]) / 2
        if dtype == np.int64:
            expected = np.trunc(expected).astype(dtype)
        actual = output.asnumpy()
    np.testing.assert_array_equal(actual, expected[get_rank() * 2:(get_rank() + 1) * 2])


@pytest.mark.parametrize("operation,dtype", [("sum", np.bool_), ("avg", np.int64)])
def test_root_reduce_shares_reduction_semantics(operation, dtype):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: Root Reduce must use canonical bool SUM and exact integer AVG as well.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    tensor = ms.Tensor(np.array([True, False], dtype) if operation == "sum" else
                       np.array([-3, 2**54 + 1], dtype))
    if get_rank() == 1:
        tensor = ms.Tensor(np.array([True, True], dtype) if operation == "sum" else np.array([0, 2], dtype))
    handle = comm.reduce(tensor, dst=0, op=operation, async_op=True)
    handle.wait()
    if get_rank() == 0:
        actual = tensor.asnumpy()
        expected = np.array([-1, (2**54 + 3) // 2], dtype)
        if operation == "sum":
            actual, expected = actual.view(np.uint8), np.array([1, 1], np.uint8)
        np.testing.assert_array_equal(actual, expected)
