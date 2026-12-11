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
"""CPU-only contracts for symbolic integers before enabling Tensor integration."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import importlib.util
import operator
from pathlib import Path
import sys

import pytest


def _load_source():
    path = Path(__file__).resolve().parents[4] / "mindspore/python/mindspore/common/_symint.py"
    spec = importlib.util.spec_from_file_location("_lazy_scheduler_symint_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_symint = _load_source()
ShapeEnv, SymInt, SymBool, GuardError = _symint.ShapeEnv, _symint.SymInt, _symint.SymBool, _symint.GuardError


def test_shape_arithmetic_rebinds_without_python_concretization():
    env = ShapeEnv()
    batch, length, hidden = env.shape(1, (1, 128, 1024))
    output_shape = (batch, length * 2, hidden // 16)
    assert isinstance(length, SymInt) and not isinstance(length, int)
    assert env.evaluate(output_shape, {1: (1, 128, 1024)}) == (1, 256, 64)
    assert env.evaluate(output_shape, {1: (2, 257, 2048)}) == (2, 514, 128)
    assert env.guard_count == 0


@pytest.mark.parametrize("function", [operator.add, operator.sub, operator.mul, operator.floordiv, operator.mod])
def test_arithmetic_and_reverse_operators_match_python(function):
    env = ShapeEnv()
    value, = env.shape(3, (7,))
    for literal in (-3, 2):
        expr = function(value, literal)
        reverse = function(literal, value)
        for extent in (4, 9):
            assert env.evaluate(expr, {3: (extent,)}) == function(extent, literal)
            assert env.evaluate(reverse, {3: (extent,)}) == function(literal, extent)
    assert env.guard_count == 0


@pytest.mark.parametrize("function", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge])
def test_predicates_record_only_when_python_consumes_them(function):
    env = ShapeEnv()
    value, = env.shape(1, (128,))
    predicate = function(value, 200)
    assert isinstance(predicate, SymBool)
    assert env.guard_count == 0
    assert bool(predicate) == function(128, 200)
    assert env.guard_count == 1
    env.check_guards({1: (128,)})
    for extent in (199, 200, 201):
        if function(extent, 200) == function(128, 200):
            env.check_guards({1: (extent,)})
        else:
            with pytest.raises(GuardError):
                env.check_guards({1: (extent,)})


def test_branch_guard_allows_new_extent_when_branch_stays_the_same():
    env = ShapeEnv()
    length, = env.shape(5, (128,))
    if length > 1:
        output = length + 4
    else:
        output = length
    env.check_guards({5: (512,)})
    assert env.evaluate(output, {5: (512,)}) == 516
    with pytest.raises(GuardError):
        env.check_guards({5: (1,)})


@pytest.mark.parametrize("escape", [int, operator.index, lambda value: list(range(value))])
def test_integer_escape_requires_exact_guard(escape):
    env = ShapeEnv()
    length, = env.shape(1, (3,))
    escape(length)
    assert env.guard_count == 1
    env.check_guards({1: (3,)})
    with pytest.raises(GuardError):
        env.check_guards({1: (4,)})


def test_repeated_integer_escape_is_deduplicated():
    env = ShapeEnv()
    length, = env.shape(1, (4,))
    assert int(length) == int(length) == operator.index(length) == 4
    assert env.guard_count == 1


def test_truthiness_and_negation():
    env = ShapeEnv()
    value, = env.shape(2, (3,))
    assert bool(value)
    assert +value is value
    assert env.evaluate(-value, {2: (5,)}) == -5
    env.check_guards({2: (5,)})
    with pytest.raises(GuardError):
        env.check_guards({2: (0,)})


def test_unresolved_inputs_and_rank_changes_fail_closed():
    env = ShapeEnv()
    value, = env.shape(7, (5,))
    for bindings in ({}, {7: (5, 1)}, {7: (-1,)}, {7: (True,)}, {7: (2.0,)}):
        with pytest.raises(GuardError):
            env.evaluate(value + 1, bindings)


def test_nested_arguments_share_one_fresh_evaluation_cache():
    env = ShapeEnv()
    value, = env.shape(1, (8,))
    expression = value * 4
    arguments = {"size": [expression, (expression // 2, None)], "dtype": "float16"}
    assert env.evaluate(arguments, {1: (4,)}) == {"size": [16, (8, None)], "dtype": "float16"}
    assert env.evaluate(arguments, {1: (9,)}) == {"size": [36, (18, None)], "dtype": "float16"}


def test_no_cross_capture_expression_or_resolution():
    left, right = ShapeEnv(), ShapeEnv()
    a, = left.shape(1, (3,))
    b, = right.shape(1, (3,))
    with pytest.raises(ValueError):
        _ = a + b
    with pytest.raises(ValueError):
        _ = a == b
    with pytest.raises(ValueError):
        left.evaluate(b, {1: (4,)})


def test_unsupported_types_cannot_silently_freeze_a_predicate():
    env = ShapeEnv()
    value, = env.shape(1, (3,))
    for other in (None, 3.0, "3", True):
        with pytest.raises(TypeError):
            _ = value == other
    with pytest.raises(TypeError):
        _ = value + 0.5
    with pytest.raises(TypeError):
        hash(value)


def test_division_rechecks_zero_at_runtime():
    env = ShapeEnv()
    length, = env.shape(1, (4,))
    expression = 16 // length
    with pytest.raises(ZeroDivisionError):
        env.evaluate(expression, {1: (0,)})


def test_unsupported_symbool_equality_cannot_silently_choose_a_branch():
    env = ShapeEnv()
    length, = env.shape(1, (4,))
    predicate = length > 1
    with pytest.raises(TypeError):
        _ = predicate == True  # pylint: disable=singleton-comparison
    with pytest.raises(TypeError):
        _ = predicate != False  # pylint: disable=singleton-comparison


def test_duplicate_resources_preserve_symbols_and_reject_shape_mutation():
    env = ShapeEnv()
    first, = env.shape(1, (8,))
    second, = env.shape(1, (8,))
    assert first._node is second._node
    with pytest.raises(GuardError):
        env.shape(1, (9,))


def test_shared_dag_evaluation_and_export_are_linear_not_recursive():
    env = ShapeEnv()
    value, = env.shape(1, (2,))
    for _ in range(2000):
        value = (value + value) // 2
    assert env.evaluate(value, {1: (7,)}) == 7
    records = env.export(value)
    assert len(records) == 6001
    assert records[0] == ("symbol", 1, 0, 1)
    for index, (op, *args) in enumerate(records):
        if op not in ("symbol", "constant"):
            assert all(0 <= item < index for item in args)
    assert env.guard_count == 0


def test_export_contains_expression_and_guard_not_frozen_result():
    env = ShapeEnv()
    length, = env.shape(1, (128,))
    assert env.export(length * 2) == (("symbol", 1, 0, 1), ("constant", 2), ("mul", 0, 1))
    assert bool(length > 1)
    assert env.export_guards() == (((("symbol", 1, 0, 1), ("constant", 1), ("gt", 0, 1)), True),)
    assert env.evaluate(length, {1: (256,)}) == 256
