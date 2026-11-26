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


@pytest.mark.parametrize("dtype", [ms.float8_e4m3fn, ms.float8_e5m2, ms.hifloat8])
@pytest.mark.parametrize("async_op", [False, True])
def test_a5_fp8_all_gather(dtype, async_op):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: Native FP8 all-gather must preserve all 256 encodings, including NaNs.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    comm.set_comm_ops_inplace(True, ["all_gather_into_tensor"])
    raw = np.roll(np.arange(256, dtype=np.uint8), get_rank())
    tensor = raw_tensor(dtype, raw)
    output = raw_tensor(dtype, np.zeros(512, np.uint8))
    handle = comm.all_gather_into_tensor(output, tensor, async_op=async_op)
    if handle is not None:
        handle.wait()
    expected = np.concatenate([np.roll(np.arange(256, dtype=np.uint8), rank) for rank in range(2)])
    np.testing.assert_array_equal(output.asnumpy().view(np.uint8), expected)


@pytest.mark.parametrize("dtype", [ms.float8_e4m3fn, ms.float8_e5m2, ms.hifloat8])
def test_fp8_reduction_still_rejected(dtype):
    """
    Feature: A5 communication dtype and reduction parity.
    Description: Admitting transport types must not admit unsupported FP8 reductions.
    Expectation: Exact dtype, storage and numerical results agree with the contract.
    """
    comm.set_comm_ops_inplace(True, ["all_reduce"])
    with pytest.raises(TypeError):
        comm.all_reduce(raw_tensor(dtype, np.ones(4, np.uint8)))
        ms.runtime.synchronize()
