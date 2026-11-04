# Copyright 2022 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark
import pytest
import numpy as np
from mindspore import Tensor, nn
import mindspore.context as context
from mindspore.ops import functional as F
from mindspore.common import dtype as mstype


def test_cholesky_inverse_functional():
    """
    Feature: test cholesky_inverse functional API.
    Description: test case for cholesky_inverse functional API.
    Expectation: the result match with expected result.
    """
    input_x = Tensor(np.array([[2, 0, 0], [4, 1, 0], [-1, 1, 2]]), mstype.float32)
    output = F.cholesky_inverse(input_x)
    expected = np.array([[5.8125, -2.625, 0.625], [-2.625, 1.25, -0.25], [0.625, -0.25, 0.25]], np.float32)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_cholesky_inverse_functional_modes():
    """
    Feature: test cholesky_inverse functional API in PyNative and Graph modes.
    Description: test case for cholesky_inverse functional API.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    test_cholesky_inverse_functional()
    context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")
    test_cholesky_inverse_functional()


class CholeskyInverseNet(nn.Cell):
    def __init__(self, upper=False):
        super().__init__()
        self.upper = upper

    def construct(self, x):  # pylint: disable=arguments-differ
        return F.cholesky_inverse(x, upper=self.upper)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
@pytest.mark.parametrize('upper', [False, True])
def test_cholesky_inverse_dtypes(mode, dtype, upper):
    """
    Feature: CholeskyInverse CPU dtype support.
    Description: Invert a two-dimensional Cholesky factor with each supported dtype.
    Expectation: The result preserves the dtype and matches NumPy.
    """
    context.set_context(mode=mode, device_target="CPU")
    lower = np.array([[2, 0, 0], [4, 1, 0], [-1, 1, 2]], dtype=dtype)
    x = lower.T.copy() if upper else lower
    result = CholeskyInverseNet(upper)(Tensor(x)).asnumpy()
    expected = np.linalg.inv(lower.astype(np.float64) @ lower.astype(np.float64).T)
    assert result.dtype == dtype
    np.testing.assert_allclose(result, expected, rtol=2e-3, atol=1e-6)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
@pytest.mark.parametrize('shape', [(1, 3, 3), (2, 3, 3), (2, 1, 3, 3), (1, 1, 1)])
def test_cholesky_inverse_rejects_batch(mode, dtype, shape):
    """
    Feature: CholeskyInverse CPU input validation.
    Description: Pass a batch of matrices to the two-dimensional CPU kernel.
    Expectation: Raise ValueError instead of returning partially computed output.
    """
    context.set_context(mode=mode, device_target="CPU")
    x = np.broadcast_to(np.eye(shape[-1], dtype=dtype), shape).copy()
    with pytest.raises(ValueError, match="2-D tensor on CPU"):
        CholeskyInverseNet()(Tensor(x)).asnumpy()


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_cholesky_inverse_dynamic_rank():
    """
    Feature: CholeskyInverse CPU dynamic rank validation.
    Description: Reuse a dynamic-rank graph for a matrix and a batch of matrices.
    Expectation: Accept the matrix and reject the batch at runtime.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")
    net = CholeskyInverseNet()
    net.set_inputs(Tensor(shape=None, dtype=mstype.float32))
    x = Tensor(np.eye(3, dtype=np.float32))
    np.testing.assert_allclose(net(x).asnumpy(), x.asnumpy())
    with pytest.raises(ValueError, match="2-D tensor on CPU"):
        net(Tensor(np.eye(3, dtype=np.float32)[None])).asnumpy()


if __name__ == '__main__':
    test_cholesky_inverse_functional_modes()
