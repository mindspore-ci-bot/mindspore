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
"""Cross-language SymInt expression semantics; no device initialization required."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

from concurrent.futures import ThreadPoolExecutor
import operator

import pytest

from mindspore._c_expression import ReplaySymIntExpr_, register_replay_symint_type
from mindspore.common._symint import ShapeEnv, SymInt


def test_common_parser_type_registration_is_idempotent_and_cannot_be_replaced():
    register_replay_symint_type(SymInt)
    register_replay_symint_type(SymInt)
    with pytest.raises(ValueError, match="already registered"):
        register_replay_symint_type(int)
    with pytest.raises(TypeError, match="Python SymInt type"):
        register_replay_symint_type(3)
    register_replay_symint_type(SymInt)


@pytest.mark.parametrize("configuration", [lambda value: value,
                                         lambda value: {'shape': [1, (value,)]},
                                         lambda value: value > 1])
def test_primitive_cache_does_not_retain_capture_owned_symbolic_attributes(monkeypatch, configuration):
    from mindspore import _lazy_scheduler_state
    from mindspore.ops import Primitive
    from mindspore.ops import _primitive_cache

    class AttributePrimitive(Primitive):
        def __init__(self, attribute):
            super().__init__('SymIntCacheTest')
            self.attribute = attribute

    monkeypatch.setattr(_primitive_cache, '_PRIM_CACHE', {})
    monkeypatch.setattr(_primitive_cache, '_is_need_compile', lambda _: False)
    factory = _primitive_cache._get_cache_prim(AttributePrimitive)
    created = []
    for _ in range(2):
        env = ShapeEnv()
        length, = env.shape(1, (3,))
        argument = configuration(length)
        previous = _lazy_scheduler_state.set_symint_env(env)
        try:
            primitive = factory(argument)
            assert primitive.attribute is argument
            assert factory(argument) is not primitive
            assert factory((3, 4)) is factory((3, 4))
            created.append(primitive)
            assert env.guard_count == 0
        finally:
            _lazy_scheduler_state.set_symint_env(previous)
    assert created[0] is not created[1]
    assert len(_primitive_cache._PRIM_CACHE) == 1


@pytest.mark.parametrize("function", [operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod,
                                     operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge])
def test_python_export_and_cpp_runtime_agree(function):
    env = ShapeEnv()
    length, = env.shape(10, (8,))
    for constant in (-3, 2):
        for symbolic in (function(length, constant), function(constant, length)):
            compiled = ReplaySymIntExpr_(env.export(symbolic))
            for extent in (1, 7, 128, 1949):
                expected = env.evaluate(symbolic, {10: (extent,)})
                actual = compiled.evaluate({10: (extent,)})
                assert actual == expected
                assert type(actual) is type(expected)
                assert compiled.is_bool == isinstance(expected, bool)
    assert env.guard_count == 0


def test_cpp_compilation_keeps_symbols_not_capture_hints():
    env = ShapeEnv()
    length, = env.shape(2, (128,))
    expression = length * 4 + 3
    compiled = ReplaySymIntExpr_(env.export(expression))
    assert compiled.evaluate({2: (128,)}) == 515
    assert compiled.evaluate({2: (257,)}) == 1031
    assert compiled.evaluate({2: (128,)}) == 515
    assert env.guard_count == 0


@pytest.mark.parametrize("records", [(), (("bogus",),), (("constant",),), (("constant", True),),
                                    (("symbol", -1, 0, 1),), (("symbol", 1, 1, 1),),
                                    (("symbol", 1, 0, -1),), (("add", 0, 0),),
                                    (("constant", 1), ("add", 0, 2)),
                                    (("constant", 1), ("eq", 0, 0), ("add", 1, 0))])
def test_cpp_rejects_malformed_or_cyclic_records(records):
    with pytest.raises((TypeError, ValueError)):
        ReplaySymIntExpr_(records)


@pytest.mark.parametrize("shapes", [{}, {1: (2, 3)}, {1: (-1,)}])
def test_cpp_rejects_missing_resource_or_invalid_shape(shapes):
    compiled = ReplaySymIntExpr_((("symbol", 1, 0, 1),))
    with pytest.raises(RuntimeError):
        compiled.evaluate(shapes)


@pytest.mark.parametrize("op,left,right", [("add", 2**63 - 1, 1), ("sub", -2**63, 1),
                                          ("mul", 2**62, 4), ("floordiv", -2**63, -1)])
def test_cpp_arithmetic_overflow_is_never_silent(op, left, right):
    compiled = ReplaySymIntExpr_((("constant", left), ("constant", right), (op, 0, 1)))
    with pytest.raises(OverflowError):
        compiled.evaluate({})


def test_cpp_minimum_integer_mod_minus_one_is_zero():
    compiled = ReplaySymIntExpr_((("constant", -2**63), ("constant", -1), ("mod", 0, 1)))
    assert compiled.evaluate({}) == 0


def test_cpp_constant_outside_int64_is_rejected():
    with pytest.raises(OverflowError):
        ReplaySymIntExpr_((("constant", 2**63),))


def test_cpp_divisor_zero_fails_before_dispatch():
    env = ShapeEnv()
    divisor, = env.shape(1, (2,))
    compiled = ReplaySymIntExpr_(env.export(8 // divisor))
    with pytest.raises(ValueError):
        compiled.evaluate({1: (0,)})


def test_exported_predicate_guards_rebind_in_cpp():
    env = ShapeEnv()
    length, = env.shape(1, (128,))
    assert bool(length > 1)
    records, expected = env.export_guards()[0]
    guard = ReplaySymIntExpr_(records)
    assert guard.evaluate({1: (257,)}) is expected
    assert guard.evaluate({1: (1,)}) is not expected


def test_shared_cpp_expression_is_safe_across_threads_and_requests():
    env = ShapeEnv()
    value, = env.shape(1, (1,))
    for _ in range(1000):
        value = (value + value) // 2
    compiled = ReplaySymIntExpr_(env.export(value))
    assert compiled.node_count == 3001
    lengths = list(range(1, 121))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda length: compiled.evaluate({1: (length,)}), lengths))
    assert results == lengths
