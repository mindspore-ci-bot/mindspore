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
"""Private Python symbolic integers for explicit replay shape arguments.

This dependency-free expression layer is deliberately not an int subclass:
PyLong conversions must not silently freeze a shape argument. Tensor accessors
and the C++ operator boundary must opt into this representation together.
It is not enabled by importing this module.
"""

# Exact built-in types prevent bool and overloaded integer subclasses from bypassing guards.
# ShapeEnv and its symbolic values share private graph state within this module.
# pylint: disable=unidiomatic-typecheck,protected-access

from dataclasses import dataclass
import operator


_INTEGER_OPS = {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
                "floordiv": operator.floordiv, "mod": operator.mod}
_PREDICATE_OPS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
                  "le": operator.le, "gt": operator.gt, "ge": operator.ge}


@dataclass(frozen=True, eq=False)
class _Node:
    """Identity-keyed immutable DAG node; hints are never used by replay evaluation."""

    op: str
    args: tuple
    hint: object


class GuardError(RuntimeError):
    """A captured Python decision or materialized integer is no longer valid."""


def contains_symbolic(value):
    """Whether nested primitive attributes retain a capture-owned expression."""
    if isinstance(value, (SymInt, SymBool)):
        return True
    if isinstance(value, (tuple, list)):
        return any(contains_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(contains_symbolic(key) or contains_symbolic(item) for key, item in value.items())
    return False


class ShapeEnv:
    """One capture's symbols and Python guards, with explicit per-replay bindings.

    Resource IDs refer to logical Tensor resources, not their memory addresses.
    This object does not own Tensors, execute operators, or change scheduler state.
    Each evaluate call has a fresh memoization table, so values cannot leak from
    one request into the next. Missing bindings and changed ranks fail closed.
    """

    def __init__(self, replay_handle=None):
        self._shapes = {}
        self._symbols = {}
        self._guards = []
        self._guard_keys = set()
        self._replay_handle = replay_handle

    def tensor_shape(self, tensor, concrete_shape):
        """Register a logical Tensor source without retaining Python Tensor objects."""
        if self._replay_handle is None:
            raise RuntimeError("This ShapeEnv is not attached to an explicit replay capture")
        resource = self._replay_handle.register_symint_tensor(tensor)
        return self.shape(resource, concrete_shape)

    def shape(self, resource_id, concrete_shape):
        """Create Python-visible symbolic extents from an observed Tensor shape."""
        if type(resource_id) is not int or resource_id < 0:
            raise TypeError("A symbolic resource ID must be a nonnegative Python int")
        shape = tuple(concrete_shape)
        if any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError("Captured Tensor dimensions must be concrete nonnegative Python ints")
        if resource_id in self._shapes and self._shapes[resource_id] != shape:
            raise GuardError("A logical resource changed shape within the same capture")
        self._shapes[resource_id] = shape
        result = []
        for dim, extent in enumerate(shape):
            key = (resource_id, dim)
            if key not in self._symbols:
                self._symbols[key] = _Node("symbol", key, extent)
            result.append(SymInt(self, self._symbols[key]))
        return tuple(result)

    @property
    def guard_count(self):
        return len(self._guards)

    def _guard(self, node, expected):
        key = (node, expected)
        if key not in self._guard_keys:
            self._guards.append(key)
            self._guard_keys.add(key)
            if self._replay_handle is not None:
                value = SymBool(self, node) if type(expected) is bool else SymInt(self, node)
                self._replay_handle.record_symint_guard(self.export(value), int(expected))

    def _operand(self, value):
        if isinstance(value, SymInt):
            if value._env is not self:
                raise ValueError("Cannot mix symbolic integers from different captures")
            return value._node
        if type(value) is int:
            return _Node("constant", (value,), value)
        return None

    def _binary(self, left, right, op):
        """Build an arithmetic expression or guarded predicate in this capture environment."""
        lhs, rhs = self._operand(left), self._operand(right)
        if lhs is None or rhs is None:
            if op in _PREDICATE_OPS:
                # Python turns NotImplemented from __eq__ into an ordinary
                # False, which would erase a shape-dependent branch guard.
                raise TypeError("Symbolic shape comparisons require SymInt or Python int operands")
            return NotImplemented
        if op in _INTEGER_OPS:
            hint = _INTEGER_OPS[op](lhs.hint, rhs.hint)
            return SymInt(self, _Node(op, (lhs, rhs), hint))
        hint = _PREDICATE_OPS[op](lhs.hint, rhs.hint)
        return SymBool(self, _Node(op, (lhs, rhs), hint))

    def _evaluate_node(self, node, bindings, memo):
        """Evaluate the shared expression graph once per node without recursion."""
        # Iterative postorder supports long shape expressions without Python's
        # recursion limit and evaluates a shared residual expression only once.
        pending = [(node, False)]
        while pending:
            current, ready = pending.pop()
            if current in memo:
                continue
            if current.op == "constant":
                memo[current] = current.args[0]
                continue
            if current.op == "symbol":
                resource, dim = current.args
                if resource not in bindings:
                    raise GuardError(f"Missing shape for symbolic resource {resource}")
                shape = bindings[resource]
                if len(shape) != len(self._shapes[resource]):
                    raise GuardError(f"Rank changed for symbolic resource {resource}")
                if any(type(value) is not int or value < 0 for value in shape):
                    raise GuardError(f"Invalid concrete shape for symbolic resource {resource}")
                memo[current] = shape[dim]
                continue
            if not ready:
                pending.append((current, True))
                pending.extend((child, False) for child in reversed(current.args) if child not in memo)
                continue
            function = _INTEGER_OPS.get(current.op) or _PREDICATE_OPS.get(current.op)
            if function is None:
                raise RuntimeError(f"Unknown symbolic operation: {current.op}")
            memo[current] = function(*(memo[child] for child in current.args))
        return memo[node]

    def check_guards(self, bindings):
        """Check captured Python branches/concretizations before dependent work."""
        memo = {}
        for node, expected in self._guards:
            if self._evaluate_node(node, bindings, memo) != expected:
                raise GuardError("A symbolic Python guard changed; recapture is required")

    def evaluate(self, value, bindings):
        """Resolve nested operator arguments without recording concretization guards.

        The scheduler must check Python guards at their appropriate boundaries.
        Resolving arguments alone does not authorize dispatch or Backend replay.
        """
        memo = {}

        def resolve(item):
            if isinstance(item, (SymInt, SymBool)):
                if item._env is not self:
                    raise ValueError("Cannot resolve another capture's symbolic value")
                return self._evaluate_node(item._node, bindings, memo)
            if isinstance(item, tuple):
                return tuple(resolve(child) for child in item)
            if isinstance(item, list):
                return [resolve(child) for child in item]
            if isinstance(item, dict):
                return {key: resolve(child) for key, child in item.items()}
            return item

        return resolve(value)

    def export(self, value):
        """Export a topologically ordered primitive-only DAG for the C++ boundary.

        Records are (op, operand indices), (constant, integer), or
        (symbol, resource ID, dimension, captured rank). The last record is the
        requested result. Export does not evaluate or concretize that result.
        """
        if not isinstance(value, (SymInt, SymBool)) or value._env is not self:
            raise TypeError("Expected a symbolic value owned by this capture")
        indices, records = {}, []
        pending = [(value._node, False)]
        while pending:
            node, ready = pending.pop()
            if node in indices:
                continue
            if node.op in ("constant", "symbol"):
                record = (node.op, *node.args)
                if node.op == "symbol":
                    record += (len(self._shapes[node.args[0]]),)
            elif ready:
                record = (node.op, *(indices[child] for child in node.args))
            else:
                pending.append((node, True))
                pending.extend((child, False) for child in reversed(node.args) if child not in indices)
                continue
            indices[node] = len(records)
            records.append(record)
        return tuple(records)

    def export_guards(self):
        """Return guard DAGs and captured decisions for runtime installation."""
        return tuple((self.export(SymBool(self, node) if type(expected) is bool else SymInt(self, node)), expected)
                     for node, expected in self._guards)


class SymInt:
    """Symbolic integer with guarded Python escapes and explicit runtime resolution."""

    __slots__ = ("_env", "_node")
    __hash__ = None

    def __init__(self, env, node):
        self._env, self._node = env, node

    def __repr__(self):
        return f"SymInt({self._node.op}, hint={self._node.hint})"

    def _replay_expression(self):
        return self._env.export(self)

    def _replay_hint(self):
        return self._node.hint

    def __int__(self):
        self._env._guard(self._node, self._node.hint)
        return self._node.hint

    def __index__(self):
        # Python indexing/range may discard the symbolic expression. Preserve
        # correctness with an exact guard rather than silently freezing it.
        return int(self)

    def __bool__(self):
        return bool(self != 0)

    def __neg__(self):
        return self._env._binary(0, self, "sub")

    def __pos__(self):
        return self


class SymBool:
    """A shape predicate; Python bool conversion records the chosen branch."""

    __slots__ = ("_env", "_node")
    __hash__ = None

    def __init__(self, env, node):
        self._env, self._node = env, node

    def __bool__(self):
        self._env._guard(self._node, self._node.hint)
        return self._node.hint

    def __repr__(self):
        return f"SymBool({self._node.op}, hint={self._node.hint})"

    def __eq__(self, other):
        raise TypeError("Use a symbolic predicate directly; comparing SymBool objects is not supported yet")

    def __ne__(self, other):
        raise TypeError("Use a symbolic predicate directly; comparing SymBool objects is not supported yet")


def _binary_method(op, reverse=False):
    def binary(self, other):
        left, right = (other, self) if reverse else (self, other)
        return self._env._binary(left, right, op)
    return binary


for _op in _INTEGER_OPS:
    setattr(SymInt, f"__{_op}__", _binary_method(_op))
    setattr(SymInt, f"__r{_op}__", _binary_method(_op, reverse=True))
for _op in _PREDICATE_OPS:
    setattr(SymInt, f"__{_op}__", _binary_method(_op))


def _expand_basic_tensor_indices(value, index):
    """Expand ellipsis and omitted axes after validating the index count."""
    indexes = index if isinstance(index, tuple) else (index,)
    if sum(item is Ellipsis for item in indexes) > 1:
        raise IndexError("Only one ellipsis is permitted")
    consumed = sum(item is not None and item is not Ellipsis for item in indexes)
    rank = value.ndim
    if consumed > rank:
        raise IndexError("Too many Tensor indices")
    expanded = []
    for item in indexes:
        if item is Ellipsis:
            expanded.extend([slice(None)] * (rank - consumed))
        else:
            expanded.append(item)
    if not any(item is Ellipsis for item in indexes):
        expanded.extend([slice(None)] * (rank - consumed))
    return expanded


def tensor_getitem(value, index):
    """Lower basic capture-time indexing to replayable Tensor primitives.

    Keep symbolic slice bounds as operator arguments rather than letting
    PySlice unpack them to frozen integers. Advanced indices and non-unit
    strides are not silently approximated by this inference-only path.
    """
    from mindspore import mint
    expanded = _expand_basic_tensor_indices(value, index)
    axis = 0
    for item in expanded:
        if item is None:
            value = value.unsqueeze(axis)
            axis += 1
        elif isinstance(item, slice):
            if item.step is not None and item.step != 1:
                raise NotImplementedError("SymInt replay currently requires unit-stride basic slices")
            if item.start is None and item.stop is None:
                axis += 1
                continue
            size = value.shape[axis]
            start = 0 if item.start is None else item.start
            stop = size if item.stop is None else item.stop
            if start < 0:
                start = start + size
            if stop < 0:
                stop = stop + size
            start, stop = min(max(start, 0), size), min(max(stop, 0), size)
            value = mint.narrow(value, axis, start, max(stop - start, 0))
            axis += 1
        elif type(item) is int or isinstance(item, SymInt):
            value = value.select(axis, item)
        else:
            raise NotImplementedError("SymInt replay does not yet support advanced Tensor indices")
    return value


def tensor_setitem(value, index, source):
    """Preserve basic slice assignment as a view plus an in-place copy."""
    from mindspore import Tensor, mint
    target = tensor_getitem(value, index)
    if not isinstance(source, Tensor):
        source = mint.full_like(target, source)
    target.copy_(source)
    return value
