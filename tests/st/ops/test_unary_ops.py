# Copyright 2025 Huawei Technologies Co., Ltd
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
"""
Tests for unary operation.
"""
import numpy as np
import pytest
import mindspore as ms
from tests.mark_utils import arg_mark
from tests.st.ops.share._internal.unary_ops import UnaryOpsFactory
from tests.st.ops.share._internal.utils import make_tensor_with_np_array, ms_asnumpy
from tests.st.ops.share._op_info.op_database import (get_op_info, unary_op_error_kbk_db,
                                                     unary_op_db, unary_op_kbk_db, unary_op_error_db)
ops_params_dict = {
    'test_unary_op_reference_forward' : (['pynative'], unary_op_db),
    'test_unary_op_reference_backward' : (['pynative'], unary_op_db),
    'test_unary_op_reference_forward_kbk' : (['kbk'], unary_op_kbk_db),
    'test_unary_op_reference_backward_kbk' : (['kbk'], unary_op_kbk_db),
    'test_unary_op_dynamic_forward' : (['kbk'], unary_op_kbk_db),
    'test_unary_op_dynamic_backward' : (['kbk'], unary_op_kbk_db),
    'test_unary_op_error': (['pynative'], unary_op_error_db),
    'test_unary_op_error_kbk': (['kbk'], unary_op_error_kbk_db),
}

@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_reference_forward'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_reference_forward'][1])
def test_unary_op_reference_forward(mode, op_info):
    '''
    Feature: Unary operations
    Description: Compare forward.
    Expectation: MindSpore matches Benchmark for outputs.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_op_reference()


def _hardswish_backward_inputs(op_info, dtype, device=None):
    """Keep rounded bfloat16 endpoints out of the gradient comparison."""
    for sample in op_info.op_basic_reference_inputs_func(op_info, dtype, device=device):
        if dtype == ms.bfloat16:
            values = ms_asnumpy(sample.op_input)
            endpoints = np.isin(values, op_info.exclude_value)
            if endpoints.any():
                # Move each endpoint one bfloat16 step toward zero.
                values = np.where(endpoints, np.copysign(2.984375, values), values)
                sample.op_input = make_tensor_with_np_array(values, dtype=dtype, device=device)
        yield sample


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_reference_backward'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_reference_backward'][1])
def test_unary_op_reference_backward(mode, op_info):
    '''
    Feature: Unary operations
    Description: Compare gradients.
    Expectation: MindSpore matches Benchmark for gradients.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    if op_info == 'mint.nn.functional.hardswish':
        fact.op_basic_reference_inputs_func = _hardswish_backward_inputs
    fact.set_context_mode(mode=mode)
    fact.test_op_reference(grad_cmp=True)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=24.00)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_reference_forward_kbk'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_reference_forward_kbk'][1])
def test_unary_op_reference_forward_kbk(mode, op_info):
    '''
    Feature: Unary operations
    Description: Compare forward.
    Expectation: MindSpore matches Benchmark for outputs.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_op_reference()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_reference_backward_kbk'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_reference_backward_kbk'][1])
def test_unary_op_reference_backward_kbk(mode, op_info):
    '''
    Feature: Unary operations
    Description: Compare gradients.
    Expectation: MindSpore matches Benchmark for gradients.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_op_reference(grad_cmp=True)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.01)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_dynamic_forward'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_dynamic_forward'][1])
def test_unary_op_dynamic_forward(mode, op_info):
    '''
    Feature: Unary operations
    Description: Dynamic shape with tensor inputs, keeping alpha as mutable.
    Expectation: Outputs match Benchmark.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_op_dynamic(only_dynamic_shape=True)
    fact.test_op_dynamic(only_dynamic_rank=True)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.00)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_dynamic_backward'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_dynamic_backward'][1])
def test_unary_op_dynamic_backward(mode, op_info):
    '''
    Feature: Unary operations
    Description: Dynamic shape with tensor inputs, keeping alpha as mutable
    Expectation: Gradients match Benchmark.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_op_dynamic(only_dynamic_shape=True, grad_cmp=True)
    fact.test_op_dynamic(only_dynamic_rank=True, grad_cmp=True)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.00)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_error'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_error'][1])
def test_unary_op_error(mode, op_info):
    '''
    Feature: unary operations
    Description: Test unary op error cases.
    Expectation: Run success without error.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_unary_op_error()

@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level1',
          card_mark='onecard', mem_peak=1024.00)
@pytest.mark.parametrize("mode", ops_params_dict['test_unary_op_error_kbk'][0])
@pytest.mark.parametrize("op_info", ops_params_dict['test_unary_op_error_kbk'][1])
def test_unary_op_error_kbk(mode, op_info):
    '''
    Feature: unary operations
    Description: Test unary op error cases.
    Expectation: Run success without error.
    '''
    fact = UnaryOpsFactory(
        op_info=get_op_info(op_info),
    )
    fact.set_context_mode(mode=mode)
    fact.test_unary_op_error()
