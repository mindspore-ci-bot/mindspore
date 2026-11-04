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
"""Regression tests for string arguments from distinct enum domains."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, nn, ops
from mindspore.ops._utils.arg_handler import str_to_enum
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('op_name, arg_name, value, expected', [
    ('FFT2', 'norm', 'backward', 0),
    ('FFT2', 'norm', 'forward', 1),
    ('FFT2', 'norm', 'OrThO', 2),
    ('BinaryCrossEntropy', 'reduction', 'sum', 0),
    ('BinaryCrossEntropy', 'reduction', 'mean', 1),
    ('BinaryCrossEntropy', 'reduction', 'none', 2),
    ('Div', 'rounding_mode', 'floor', 2),
    ('BatchNorm', 'data_format', 'NCHW', 0),
    ('Conv2DPadding', 'padding', 'same', 1),
    ('LstsqV2', 'driver', 'gels', 0),
    ('FlashAttentionScore', 'input_layout', 'BSH', 0),
    ('RingAttentionUpdate', 'layout', 'BNSD', 1),
    ('LightningIndexer', 'layout_key', 'BSND', 3),
    ('SparseFlashAttention', 'layout_kv', 'TND', 4),
    ('SparseFlashAttention', 'layout_query', 'BSND', 3),
    ('MatmulReduceScatter', 'reduce_op', 'sum', 0),
    ('GridSampler2D', 'padding_mode', 'zeros', 0),
    ('GridSampler3D', 'padding_mode', 'border', 1),
    ('GridSampler2DGrad', 'padding_mode', 'reflection', 2),
    ('GridSampler3DGrad', 'padding_mode', 'zeros', 0),
    ('GridSampler2D', 'interpolation_mode', 'nearest', 1),
    ('QuantileExt', 'interpolation', 'nearest', 4),
    ('PagedAttention', 'mask_mode', 'MASK_DEFAULT', 0),
    ('Mla', 'mask_mode', 'MASK_FREE', 4),
    ('GeluExt', 'approximate', 'tanh', 1),
    ('ToDevice', 'device', 'CPU', 2),
])
def test_string_to_enum_valid(op_name, arg_name, value, expected):
    """
    Feature: String enum conversion.
    Description: Convert valid values, including aliases and overlapping names.
    Expectation: Preserve the value of the intended enum.
    """
    assert str_to_enum(op_name, arg_name, value) == expected


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('op_name, arg_name, value', [
    ('FFT2', 'norm', 'none'),
    ('FFT2', 'norm', 'mean'),
    ('FFT2', 'norm', 'sum'),
    ('FFT2', 'norm', 'tanh'),
    ('FFT2', 'norm', 'zeros'),
    ('BinaryCrossEntropy', 'reduction', 'ortho'),
    ('SmoothL1Loss', 'reduction', 'forward'),
    ('SmoothL1Loss', 'reduction', 'floor'),
    ('Div', 'rounding_mode', 'mean'),
    ('BatchNorm', 'data_format', 'sum'),
    ('GridSampler2D', 'padding_mode', 'constant'),
    ('GridSampler2D', 'interpolation_mode', 'floor'),
    ('PagedAttention', 'mask_mode', 'MASK_FREE'),
    ('Mla', 'mask_mode', 'TRAPEZOIDAL'),
    ('ToDevice', 'device', 'Cpu'),
    ('Unknown', 'unknown_argument', 'sum'),
])
def test_string_to_enum_rejects_other_enums(op_name, arg_name, value):
    """
    Feature: String enum conversion.
    Description: Pass a value belonging to another enum or an unknown argument.
    Expectation: Raise ValueError instead of returning an unrelated enum value.
    """
    with pytest.raises(ValueError):
        str_to_enum(op_name, arg_name, value)


class FFTNet(nn.Cell):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def construct(self, x):
        return ops.fft2(x, norm=self.norm)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('norm', ['backward', 'forward', 'ortho', 'none', 'mean', 'sum', 'tanh', 'zeros'])
def test_fft2_norm_enum(mode, norm):
    """
    Feature: FFT norm validation.
    Description: Exercise valid norms and values from unrelated enums.
    Expectation: Match NumPy for valid norms and reject unrelated strings.
    """
    ms.set_context(mode=mode, device_target='CPU')
    x = np.array([[1., 2.], [3., 4.]], np.float32)
    net = FFTNet(norm)
    if norm in ('backward', 'forward', 'ortho'):
        np.testing.assert_allclose(net(Tensor(x)).asnumpy(), np.fft.fft2(x, norm=norm), rtol=1e-5)
    else:
        with pytest.raises(ValueError):
            net(Tensor(x)).asnumpy()


class LossNet(nn.Cell):
    def __init__(self, loss, reduction):
        super().__init__()
        self.loss = loss
        self.reduction = reduction

    def construct(self, x, target):
        return self.loss(x, target, reduction=self.reduction)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
@pytest.mark.parametrize('loss', [ops.binary_cross_entropy, ops.smooth_l1_loss])
@pytest.mark.parametrize('reduction', ['none', 'mean', 'sum', 'ortho', 'forward', 'floor'])
def test_loss_reduction_enum(mode, loss, reduction):
    """
    Feature: Loss reduction validation.
    Description: Exercise valid reductions and values from unrelated enums.
    Expectation: Compute the requested reduction or raise ValueError.
    """
    ms.set_context(mode=mode, device_target='CPU')
    x = np.array([0.2, 0.5, 0.9], np.float32)
    target = np.array([0., 1., 1.], np.float32)
    net = LossNet(loss, reduction)
    if reduction not in ('none', 'mean', 'sum'):
        with pytest.raises(ValueError):
            net(Tensor(x), Tensor(target)).asnumpy()
        return
    if loss is ops.binary_cross_entropy:
        expected = -(target * np.log(x) + (1 - target) * np.log(1 - x))
    else:
        expected = 0.5 * (x - target) ** 2
    if reduction == 'mean':
        expected = expected.mean()
    elif reduction == 'sum':
        expected = expected.sum()
    np.testing.assert_allclose(net(Tensor(x), Tensor(target)).asnumpy(), expected, rtol=1e-5)
