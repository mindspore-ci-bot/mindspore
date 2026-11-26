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


@pytest.mark.parametrize("dtype", [ms.float8_e4m3fn, ms.float8_e5m2, ms.hifloat8, ms.float32, ms.complex64])
def test_inner_comm_dtype_mapping(dtype):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: InnerComm P2P must accept the same storage types as the direct HCCL path.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    comm.set_comm_ops_inplace(False, ["isend", "irecv"])
    low_precision = dtype in (ms.float8_e4m3fn, ms.float8_e5m2, ms.hifloat8)
    tensor = raw_tensor(dtype, np.arange(256, dtype=np.uint8)) if low_precision else ms.Tensor(np.arange(256, dtype=np.float32), dtype)
    try:
        # Exchange in both directions, so both ranks validate received storage.
        for sender in range(2):
            if get_rank() == sender:
                handle = comm.isend(tensor, 1 - sender)
                handle.wait()
            else:
                output, handle = comm.irecv(tensor, src=sender)
                handle.wait()
                actual = output.asnumpy()
                expected = tensor.asnumpy()
                if low_precision:
                    actual, expected = actual.view(np.uint8), expected.view(np.uint8)
                np.testing.assert_array_equal(actual, expected)
    finally:
        comm.set_comm_ops_inplace(True, ["isend", "irecv"])
