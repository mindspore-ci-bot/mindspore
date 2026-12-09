# Copyright 2021-2023 Huawei Technologies Co., Ltd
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
# ==============================================================================
from tests.mark_utils import arg_mark

import math
import pytest
import numpy as np
import mindspore as ms
from mindspore import context
from mindspore import nn
from mindspore import ops
from mindspore import Tensor
from mindspore.common.parameter import ParameterTuple
from mindspore.common.parameter import Parameter
from mindspore.ops import composite as c


class GradOfAllInputsAndParams(nn.Cell):
    def __init__(self, network, sens_param):
        super().__init__()
        self.grad = c.GradOperation(get_all=True, get_by_list=True, sens_param=sens_param)
        self.network = network
        self.params = ParameterTuple(self.network.trainable_params())

    def construct(self, *inputs):
        gout = self.grad(self.network, self.params)(*inputs)
        return gout


class LSTM(nn.Cell):
    def __init__(self, input_s, hidden_s, num_layers, has_bias, batch_first, bidirectional, dropout):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_s, hidden_size=hidden_s, num_layers=num_layers, has_bias=has_bias,
                            batch_first=batch_first, bidirectional=bidirectional, dropout=dropout)

    def construct(self, inp, h0, c0):
        return self.lstm(inp, (h0, c0))


class LSTMWeightBias():
    def __init__(self, num_layers, has_bias, input_size, num_directions, hidden_size, bidirectional):
        self.num_layers = num_layers
        self.has_bias = has_bias
        self.input_size = input_size
        self.num_directions = num_directions
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional

    def get_weight_bias(self):
        gate_size = 4 * self.hidden_size

        w_ih_list = []
        w_hh_list = []
        b_ih_list = []
        b_hh_list = []
        stdv = 1 / math.sqrt(self.hidden_size)
        for layer in range(self.num_layers):
            for direction in range(self.num_directions):
                layer_input_size = self.input_size if layer == 0 else self.hidden_size * self.num_directions
                suffix = '_reverse' if direction == 1 else ''

                w_ih_list.append(Parameter(
                    Tensor(np.random.uniform(-stdv, stdv, (gate_size, layer_input_size)).astype(np.float32)),
                    name='weight_ih_l{}{}'.format(layer, suffix)))
                w_hh_list.append(Parameter(
                    Tensor(np.random.uniform(-stdv, stdv, (gate_size, self.hidden_size)).astype(np.float32)),
                    name='weight_hh_l{}{}'.format(layer, suffix)))
                if self.has_bias:
                    b_ih_list.append(Parameter(
                        Tensor(np.random.uniform(-stdv, stdv, (gate_size)).astype(np.float32)),
                        name='bias_ih_l{}{}'.format(layer, suffix)))
                    b_hh_list.append(Parameter(
                        Tensor(np.random.uniform(-stdv, stdv, (gate_size)).astype(np.float32)),
                        name='bias_hh_l{}{}'.format(layer, suffix)))
        w_ih_list = ParameterTuple(w_ih_list)
        w_hh_list = ParameterTuple(w_hh_list)
        b_ih_list = ParameterTuple(b_ih_list)
        b_hh_list = ParameterTuple(b_hh_list)
        return w_ih_list, w_hh_list, b_ih_list, b_hh_list


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.15)
def test_sit_lstm_forward_input_3_32_32_is_32_hs_16():
    input_s = 32
    hidden_s = 16
    has_bias = True
    bidirectional = False
    num_layers = 1
    num_directions = 1

    fact = LSTMWeightBias(num_layers, has_bias, input_s, num_directions, hidden_s, bidirectional)
    w_ih_list, w_hh_list, b_ih_list, b_hh_list = fact.get_weight_bias()

    h0 = Tensor(np.random.randn(num_layers * 1, 32, 16).astype(np.float32))
    c0 = Tensor(np.random.randn(num_layers * 1, 32, 16).astype(np.float32))
    input_ms = Tensor(np.random.randn(3, 32, 32).astype(np.float32))

    # graph mode
    context.set_context(mode=context.GRAPH_MODE)
    net = LSTM(input_s=input_s, hidden_s=16, num_layers=num_layers, has_bias=has_bias, batch_first=False,
               bidirectional=bidirectional, dropout=0.0)
    net.lstm.w_ih_list = w_ih_list
    net.lstm.w_hh_list = w_hh_list
    net.lstm.b_ih_list = b_ih_list
    net.lstm.b_hh_list = b_hh_list
    out, (hy, cy) = net(input_ms, h0, c0)

    # pynative mode
    context.set_context(mode=context.PYNATIVE_MODE)
    net_pynative = LSTM(input_s=input_s, hidden_s=16, num_layers=num_layers, has_bias=has_bias, batch_first=False,
                        bidirectional=bidirectional, dropout=0.0)
    net_pynative.lstm.w_ih_list = w_ih_list
    net_pynative.lstm.w_hh_list = w_hh_list
    net_pynative.lstm.b_ih_list = b_ih_list
    net_pynative.lstm.b_hh_list = b_hh_list
    out_pynative, (hy_pynative, cy_pynative) = net_pynative(input_ms, h0, c0)
    context.set_context(mode=context.GRAPH_MODE)

    assert np.allclose(out.asnumpy(), out_pynative.asnumpy(), 0.002, 0.002)
    assert np.allclose(hy.asnumpy(), hy_pynative.asnumpy(), 0.002, 0.002)
    assert np.allclose(cy.asnumpy(), cy_pynative.asnumpy(), 0.002, 0.002)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
        card_mark='onecard', mem_peak=0.31)
def test_sit_lstm_grad_input_3_32_32_is_32_hs_16():
    input_s = 32
    hidden_s = 16
    has_bias = True
    bidirectional = False
    num_layers = 1
    num_directions = 1

    fact = LSTMWeightBias(num_layers, has_bias, input_s, num_directions, hidden_s, bidirectional)
    w_ih_list, w_hh_list, b_ih_list, b_hh_list = fact.get_weight_bias()

    h0 = Tensor(np.random.randn(num_layers * 1, 32, 16).astype(np.float32))
    c0 = Tensor(np.random.randn(num_layers * 1, 32, 16).astype(np.float32))
    input_ms = Tensor(np.random.randn(3, 32, 32).astype(np.float32))

    # graph mode
    context.set_context(mode=context.GRAPH_MODE)
    net = LSTM(input_s=input_s, hidden_s=16, num_layers=num_layers, has_bias=has_bias, batch_first=False,
               bidirectional=bidirectional, dropout=0.0)
    net.lstm.w_ih_list = w_ih_list
    net.lstm.w_hh_list = w_hh_list
    net.lstm.b_ih_list = b_ih_list
    net.lstm.b_hh_list = b_hh_list

    grad_net_inp = GradOfAllInputsAndParams(net, sens_param=False)
    grad_net_inp.set_train()
    out_grad, _ = grad_net_inp(input_ms, h0, c0)
    x_grad = out_grad[0].asnumpy()
    h_grad = out_grad[1].asnumpy()
    c_grad = out_grad[2].asnumpy()

    # pynative mode
    context.set_context(mode=context.PYNATIVE_MODE)
    net_pynative = LSTM(input_s=input_s, hidden_s=16, num_layers=num_layers, has_bias=has_bias, batch_first=False,
                        bidirectional=bidirectional, dropout=0.0)
    net_pynative.lstm.w_ih_list = w_ih_list
    net_pynative.lstm.w_hh_list = w_hh_list
    net_pynative.lstm.b_ih_list = b_ih_list
    net_pynative.lstm.b_hh_list = b_hh_list

    grad_net_inp_pynative = GradOfAllInputsAndParams(net_pynative, sens_param=False)
    grad_net_inp_pynative.set_train()
    out_grad_pynative, _ = grad_net_inp_pynative(input_ms, h0, c0)
    x_grad_pynative = out_grad_pynative[0].asnumpy()
    h_grad_pynative = out_grad_pynative[1].asnumpy()
    c_grad_pynative = out_grad_pynative[2].asnumpy()
    context.set_context(mode=context.GRAPH_MODE)

    assert np.allclose(x_grad, x_grad_pynative, 0.001, 0.001)
    assert np.allclose(h_grad, h_grad_pynative, 0.001, 0.001)
    assert np.allclose(c_grad, c_grad_pynative, 0.001, 0.001)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level2', card_mark='onecard')
def test_bilstm_variable_length_gradients():
    """
    Feature: Bidirectional LSTM with per-example lengths on Ascend 910B.
    Description: Compare gradients for valid tokens against a fixed-width LSTM in GRAPH O2.
    Expectation: Zero padding with zero initial states and no biases preserves valid-token gradients.
    """
    rng = np.random.default_rng(42)
    batch, time, width = 64, 64, 64
    lengths = np.arange(1, batch + 1, dtype=np.int32)
    valid = np.arange(time) < lengths[:, None]
    inputs = rng.uniform(-0.1, 0.1, (batch, time, width)).astype(np.float32)
    inputs[~valid] = 0
    net = nn.LSTM(width, width, has_bias=False, bidirectional=True, batch_first=True)
    for weight in net.trainable_params():
        weight.set_data(Tensor(rng.uniform(-0.1, 0.1, weight.shape).astype(np.float32)))
    net.set_train()

    def masked_loss(x, mask, seq_length):
        output, _ = net(x, seq_length=seq_length)
        return (output * mask.expand_dims(-1)).sum() / batch

    grad = ms.value_and_grad(masked_loss, 0, net.trainable_params())

    @ms.jit(backend="GE")
    def run(x, mask, seq_length):
        return grad(x, mask, seq_length)

    x = Tensor(inputs)
    mask = Tensor(valid)
    expected_loss, (expected_dx, expected_dw) = run(x, mask, None)
    loss, (dx, dw) = run(x, mask, Tensor(lengths))
    np.testing.assert_allclose(loss.asnumpy(), expected_loss.asnumpy(), rtol=2e-3, atol=1e-4, equal_nan=False)
    np.testing.assert_allclose(dx.asnumpy()[valid], expected_dx.asnumpy()[valid],
                               rtol=2e-3, atol=1e-4, equal_nan=False)
    np.testing.assert_array_equal(dx.asnumpy()[~valid], 0)
    for actual, expected in zip(dw, expected_dw):
        np.testing.assert_allclose(actual.asnumpy(), expected.asnumpy(), rtol=2e-3, atol=1e-3, equal_nan=False)


class _LengthAwareClassifier(nn.Cell):
    """Exercise prefix reversal between embedding lookup, DynamicRNN and masked attention."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(12000, 64, padding_idx=0)
        self.encoder = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.query = Parameter(ops.zeros((1, 1, 1, 128), ms.float32))
        self.classifier = nn.Dense(128, 3)

    def construct(self, ids, mask):
        lengths = ops.ReduceSum()(mask.astype(ms.int32), 1)
        states, _ = self.encoder(self.embedding(ids), seq_length=lengths)
        batch, time, width = states.shape
        keys = states.reshape(batch, 1, time, width)
        query = ops.broadcast_to(self.query, (batch, 1, 1, width))
        scores = ops.matmul(query, keys.swapaxes(-1, -2)) / math.sqrt(width)
        scores = ops.where(mask[:, None, None, :], scores, Tensor(-1e4, scores.dtype))
        pooled = ops.matmul(ops.softmax(scores, axis=-1), keys)
        return self.classifier(pooled.reshape(batch, width))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level2', card_mark='onecard')
def test_bilstm_variable_length_training():
    """
    Feature: Length-aware bidirectional LSTM training on Ascend 910B.
    Description: Train with right-padded synthetic batches and audit gradients before each Adam update.
    Expectation: Loss stays finite and the raw gradients can be squared in FP32.
    """
    context.set_context(mode=context.GRAPH_MODE, jit_config={"jit_level": "O2"})
    rng = np.random.default_rng(42)
    ms.set_seed(42)
    net = _LengthAwareClassifier()
    net.set_train()
    adam = nn.Adam(net.trainable_params(), learning_rate=1e-3)
    cross_entropy = nn.CrossEntropyLoss()

    def loss_fn(ids, mask, labels):
        return cross_entropy(net(ids, mask), labels)

    backward = ms.value_and_grad(loss_fn, None, adam.parameters)

    @ms.jit
    def forward_backward(ids, mask, labels):
        return backward(ids, mask, labels)

    @ms.jit
    def update(grads):
        return adam(grads)

    for step in range(32):
        lengths = rng.integers(1, 65, size=(64, 1))
        mask = np.arange(64) < lengths
        ids = rng.integers(1, 12000, size=(64, 64), dtype=np.int32)
        ids[~mask] = 0
        labels = rng.integers(0, 3, size=64, dtype=np.int32)
        loss, grads = forward_backward(Tensor(ids), Tensor(mask), Tensor(labels))
        assert np.isfinite(loss.asnumpy()).all(), f"Non-finite loss at step {step + 1}"
        for param, grad in zip(adam.parameters, grads):
            peak = np.max(np.abs(grad.asnumpy()))
            assert peak < np.sqrt(np.finfo(np.float32).max), f"Invalid gradient for {param.name} at step {step + 1}"
        update(ms.mutable(grads))
