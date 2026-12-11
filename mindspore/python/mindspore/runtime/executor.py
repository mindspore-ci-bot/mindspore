# Copyright 2024 Huawei Technologies Co., Ltd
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

"""Executor manager interfaces."""
from collections import OrderedDict
import inspect
import math
import threading
import time
from mindspore._c_expression import RuntimeConf, PyNativeExecutor_
from mindspore.runtime.thread_bind_core import _get_cpu_affinity_strategy, _validate_affinity_cpu_list, \
    _validate_module_cpu_index, _adapt_to_dict
from mindspore._checkparam import args_type_check
from mindspore import _checkparam as Validator
from mindspore import log as logger
from mindspore import _lazy_scheduler_state


# Replay plans strongly own final outputs and, for ACLGraph, fixed-address
# buffers. Bound both count and estimated footprint so alternating shapes can
# reuse plans without allowing an unbounded model-sized cache.
_LAZY_SCHEDULER_DEFAULT_PLAN_CACHE_SIZE = 4
_LAZY_SCHEDULER_DEFAULT_PLAN_CACHE_BUDGET_MB = 512.0


def _require_lazy_scheduler():
    """Reject scheduler use when its native implementation was excluded at build time."""
    if not hasattr(PyNativeExecutor_, "create_lazy_scheduler_replay_handle"):
        raise RuntimeError("LazyScheduler is unavailable in this build. Rebuild MindSpore with ENABLE_DYGE=ON.")


class _LazySchedulerRuntimeConfigManager:
    """Maintain process-global RuntimeConf values for overlapping scopes."""

    _lock = threading.RLock()
    _active = []
    _baseline = None

    @staticmethod
    def _read(runtime_conf):
        return (
            runtime_conf.get_pynative_lazy_scheduler_enabled(),
            runtime_conf.get_pynative_lazy_scheduler_window_size(),
            runtime_conf.get_pynative_lazy_scheduler_verbose(),
        )

    @staticmethod
    def _write(runtime_conf, state):
        runtime_conf.set_pynative_lazy_scheduler_enabled(state[0])
        runtime_conf.set_pynative_lazy_scheduler_window_size(state[1])
        runtime_conf.set_pynative_lazy_scheduler_verbose(state[2])

    @classmethod
    def enter(cls, window_size, verbose):
        """Register a scope and make the most recently entered configuration visible."""
        runtime_conf = RuntimeConf.get_instance()
        with cls._lock:
            if not cls._active:
                cls._baseline = cls._read(runtime_conf)
            token = object()
            cls._active.append((token, window_size, verbose))
            try:
                cls._write(runtime_conf, (True, window_size, verbose))
            except BaseException:
                cls._active.pop()
                if cls._active:
                    _, previous_window_size, previous_verbose = cls._active[-1]
                    cls._write(runtime_conf, (True, previous_window_size, previous_verbose))
                else:
                    restore = cls._baseline
                    cls._baseline = None
                    if restore is not None:
                        cls._write(runtime_conf, restore)
                raise
            return token

    @classmethod
    def exit(cls, token):
        """Remove a scope without assuming scopes on different threads exit in LIFO order."""
        runtime_conf = RuntimeConf.get_instance()
        with cls._lock:
            index = next((i for i in range(len(cls._active) - 1, -1, -1)
                          if cls._active[i][0] is token), None)
            if index is None:
                return
            cls._active.pop(index)
            if cls._active:
                _, window_size, verbose = cls._active[-1]
                cls._write(runtime_conf, (True, window_size, verbose))
                return
            baseline = cls._baseline
            cls._baseline = None
            if baseline is not None:
                cls._write(runtime_conf, baseline)


def _lazy_scheduler_value_signature(value):
    """Build a hashable, identity-safe signature for an explicit replay input."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            shape = tuple(value.shape)
        except TypeError:
            shape = str(value.shape)
        return ("tensor", id(value), shape, str(value.dtype))
    if isinstance(value, dict):
        items = ((_lazy_scheduler_value_signature(key), _lazy_scheduler_value_signature(item))
                 for key, item in value.items())
        return ("dict", tuple(sorted(items, key=lambda item: repr(item[0]))))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_lazy_scheduler_value_signature(item) for item in value))
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return (type(value).__name__, value)
    return (type(value).__module__, type(value).__qualname__, id(value))


def _lazy_scheduler_compatibility_signature(value):
    """Build a signature for safely probing a different-shape plan."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            rank = len(tuple(value.shape))
        except TypeError:
            rank = -1
        return ("tensor", id(value), rank, str(value.dtype))
    if isinstance(value, dict):
        items = ((_lazy_scheduler_compatibility_signature(key), _lazy_scheduler_compatibility_signature(item))
                 for key, item in value.items())
        return ("dict", tuple(sorted(items, key=lambda item: repr(item[0]))))
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_lazy_scheduler_compatibility_signature(item) for item in value))
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return (type(value).__name__, value)
    return (type(value).__module__, type(value).__qualname__, id(value))


def _lazy_scheduler_value_nbytes(value):
    """Conservatively estimate live Tensor payload bytes retained by a plan."""
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        try:
            elements = 1
            for dim in tuple(value.shape):
                if dim is None or int(dim) < 0:
                    return 0
                elements *= int(dim)
            dtype_text = str(value.dtype).lower()
            if "64" in dtype_text:
                item_size = 8
            elif "16" in dtype_text:
                item_size = 2
            elif "8" in dtype_text or "bool" in dtype_text:
                item_size = 1
            else:
                item_size = 4
            return elements * item_size
        except (TypeError, ValueError, OverflowError):
            return 0
    if isinstance(value, dict):
        return sum(_lazy_scheduler_value_nbytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_lazy_scheduler_value_nbytes(item) for item in value)
    return 0


def _lazy_scheduler_callable_scope_key(workload):
    """Build a process-local scope key that distinguishes explicit workloads."""
    target = getattr(workload, "__func__", workload)
    owner = getattr(workload, "__self__", None)
    code = getattr(target, "__code__", None)
    module = getattr(target, "__module__", type(workload).__module__)
    qualname = getattr(target, "__qualname__", type(workload).__qualname__)
    if code is None:
        location = f"{module}:{qualname}"
    else:
        location = f"{code.co_filename}:{code.co_firstlineno}:{qualname}"
    identity = f"{id(target)}" if owner is None else f"{id(target)}:{id(owner)}"
    return f"explicit:{location}:{identity}"


class _LazySchedulerCtx:
    """Context manager for lazy scheduler scope."""

    def __init__(self, window_size, verbose, enable_aclgraph, enable_reorder, plan_cache_size,
                 plan_cache_budget_mb, dynamic_shape_policy, replay_level="auto", enable_symint=False,
                 reorder_order=None, retain_device_buffers=False, device_dispatch="queued"):
        _require_lazy_scheduler()
        self._window_size = window_size
        self._verbose = verbose
        self._enable_aclgraph = enable_aclgraph
        self._enable_reorder = enable_reorder
        self._reorder_order = reorder_order
        self._retain_device_buffers = retain_device_buffers
        self._device_dispatch = device_dispatch
        self._effective_window_size = 1 if enable_reorder is False else window_size
        self._plan_cache_limit = plan_cache_size
        self._plan_cache_budget_bytes = int(plan_cache_budget_mb * 1024 * 1024)
        self._dynamic_shape_policy = dynamic_shape_policy
        self._replay_level = replay_level
        self._enable_symint = enable_symint
        self._scope_state = threading.local()
        self._plan_lock = threading.RLock()
        self._capture_in_progress = False
        self._captured_workload = None
        self._captured_args = ()
        self._captured_kwargs = {}
        self._captured_output = None
        self._plan_cache = OrderedDict()
        self._timing_counters = {
            "cache_lookup_ns": 0,
            "cache_lookup_calls": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "initial_capture_ns": 0,
            "initial_capture_calls": 0,
            "fallback_calls": 0,
            "replanning_ns": 0,
            "replanning_calls": 0,
            "cache_evictions": 0,
            "cache_budget_rejections": 0,
            "plan_cache_peak_bytes": 0,
            "compatible_cache_probes": 0,
            "compatible_cache_hits": 0,
            "compatible_cache_failures": 0,
        }
        self._retired_replay_stats = {}
        self._replay_handle = None

    def _thread_scope_stacks(self):
        state_stack = getattr(self._scope_state, "state_stack", None)
        if state_stack is None:
            state_stack = []
            self._scope_state.state_stack = state_stack
        scope_key_stack = getattr(self._scope_state, "scope_key_stack", None)
        if scope_key_stack is None:
            scope_key_stack = []
            self._scope_state.scope_key_stack = scope_key_stack
        return state_stack, scope_key_stack

    def __enter__(self):
        state_stack, scope_key_stack = self._thread_scope_stacks()
        scope_key = getattr(self._scope_state, "scope_key_hint", None) or _build_lazy_scheduler_scope_key()
        config_token = None
        tracking_entered = False
        cxx_scope_entered = False
        try:
            # Explicit capture records the source order. Apply the requested
            # replay schedule only when compiling the captured backend queue;
            # ordinary context-manager scopes retain their online window.
            capture_window = 1 if self._capture_in_progress else self._effective_window_size
            config_token = _LazySchedulerRuntimeConfigManager.enter(capture_window, self._verbose)
            _lazy_scheduler_state.enter_mint_scope_tracking()
            tracking_entered = True
            PyNativeExecutor_.get_instance().lazy_scheduler_scope_enter(scope_key)
            cxx_scope_entered = True
            state_stack.append(config_token)
            scope_key_stack.append(scope_key)
        except BaseException:
            if cxx_scope_entered:
                try:
                    PyNativeExecutor_.get_instance().lazy_scheduler_scope_exit(scope_key)
                except BaseException as cleanup_error:  # pylint: disable=broad-except
                    logger.warning("LazyScheduler failed to clean up an interrupted scope entry: %s", cleanup_error)
            if tracking_entered:
                _lazy_scheduler_state.exit_mint_scope_tracking()
            if config_token is not None:
                _LazySchedulerRuntimeConfigManager.exit(config_token)
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        state_stack, scope_key_stack = self._thread_scope_stacks()
        if not state_stack:
            return False
        config_token = state_stack.pop()
        scope_key = scope_key_stack.pop()
        try:
            PyNativeExecutor_.get_instance().lazy_scheduler_scope_exit(scope_key)
        finally:
            try:
                _lazy_scheduler_state.exit_mint_scope_tracking()
            finally:
                _LazySchedulerRuntimeConfigManager.exit(config_token)
        return False

    @staticmethod
    def _plan_cache_key(workload, static_args, static_kwargs):
        # Subclasses must retain the recursive signature path and their custom behavior.
        # pylint: disable-next=unidiomatic-typecheck
        if type(static_args) is tuple and not static_args and type(static_kwargs) is dict and not static_kwargs:
            return (id(workload), ("tuple", ()), ("dict", ()))
        return (
            id(workload),
            _lazy_scheduler_value_signature(static_args),
            _lazy_scheduler_value_signature(static_kwargs),
        )

    @staticmethod
    def _plan_compatibility_key(workload, static_args, static_kwargs):
        return (
            id(workload),
            _lazy_scheduler_compatibility_signature(static_args),
            _lazy_scheduler_compatibility_signature(static_kwargs),
        )

    def _footprint_is_stable(self):
        """Report whether the active plan's Device footprint can no longer change.

        Retention and regional lowering both settle their Device ownership by
        the end of the first replay, after which re-walking the whole plan
        structure on every replay only adds host time to the critical path.
        """
        if not self._retain_device_buffers or self._replay_handle is None:
            return False
        from mindspore.common.tensor import Tensor
        # Mutable output containers can be edited by callers. Cache only a
        # single Tensor whose descriptor is republished by Device replay.
        if not isinstance(self._captured_output, Tensor):
            return False
        # A lowered plan pins its regional Device buffers instead of using the
        # retention table, so it reports a settled footprint separately.
        return (self._replay_handle.has_stable_replay_footprint() or
                self._replay_handle.has_stable_aclgraph_footprint())

    def _store_active_plan(self, cache_key):
        """Cache the current plan after checking its footprint, then evict older plans."""
        footprint = self._active_plan_footprint()
        if footprint["total_bytes"] > self._plan_cache_budget_bytes:
            self._timing_counters["cache_budget_rejections"] += 1
            return False
        footprint_stable = self._footprint_is_stable()
        plan = {
            "workload": self._captured_workload,
            "args": self._captured_args,
            "kwargs": self._captured_kwargs,
            "output": self._captured_output,
            "handle": self._replay_handle,
            "footprint": footprint,
            "footprint_stable": footprint_stable,
            "compatibility_key": self._plan_compatibility_key(
                self._captured_workload, self._captured_args, self._captured_kwargs
            ),
        }
        previous = self._plan_cache.pop(cache_key, None)
        if previous is not None and previous["handle"] is not self._replay_handle:
            self._retire_handle_stats(previous["handle"])
        self._plan_cache[cache_key] = plan
        self._enforce_cache_limits(cache_key)
        self._timing_counters["plan_cache_peak_bytes"] = max(
            self._timing_counters["plan_cache_peak_bytes"], self._plan_cache_total_bytes()
        )
        return True

    def _active_plan_footprint(self):
        if self._replay_handle is None:
            return {"host_bytes": 0, "device_bytes": 0, "output_bytes": 0, "total_bytes": 0}
        host_bytes = int(self._replay_handle.estimated_plan_bytes())
        device_bytes = int(self._replay_handle.estimated_pinned_device_bytes())
        output_bytes = _lazy_scheduler_value_nbytes(self._captured_output)
        return {
            "host_bytes": host_bytes,
            "device_bytes": device_bytes,
            "output_bytes": output_bytes,
            "total_bytes": host_bytes + device_bytes + output_bytes,
        }

    def _plan_cache_total_bytes(self):
        return sum(plan["footprint"]["total_bytes"] for plan in self._plan_cache.values())

    def _retire_handle_stats(self, handle):
        if handle is None:
            return
        for key, value in dict(handle.timing_stats(False)).items():
            if "_avg_" in key or key.endswith("_avg_us"):
                continue
            self._retired_replay_stats[key] = self._retired_replay_stats.get(key, 0) + value

    def _enforce_cache_limits(self, protected_key=None):
        """Evict least recently used plans while preserving the active cache entry."""
        while len(self._plan_cache) > 1 and (
                len(self._plan_cache) > self._plan_cache_limit or
                self._plan_cache_total_bytes() > self._plan_cache_budget_bytes):
            oldest_key = next(iter(self._plan_cache))
            if oldest_key == protected_key:
                self._plan_cache.move_to_end(oldest_key)
                oldest_key = next(iter(self._plan_cache))
            evicted = self._plan_cache.pop(oldest_key)
            self._retire_handle_stats(evicted["handle"])
            self._timing_counters["cache_evictions"] += 1

    def _refresh_plan_footprint(self, cache_key):
        """Account for newly retained buffers before treating a plan footprint as stable."""
        plan = self._plan_cache.get(cache_key)
        if plan is None or plan["handle"] is not self._replay_handle:
            return False
        if plan.get("footprint_stable", False):
            return True
        # First account for allocations materialized since capture, then promote
        # the plan. Promoting before this walk could freeze its smaller capture
        # estimate and bypass the budget check for newly recorded graph buffers.
        footprint_stable = self._footprint_is_stable()
        footprint = self._active_plan_footprint()
        if footprint["total_bytes"] > self._plan_cache_budget_bytes:
            self._timing_counters["cache_budget_rejections"] += 1
            self._drop_cached_plan(cache_key)
            return False
        plan["footprint"] = footprint
        plan["footprint_stable"] = footprint_stable
        self._enforce_cache_limits(cache_key)
        self._timing_counters["plan_cache_peak_bytes"] = max(
            self._timing_counters["plan_cache_peak_bytes"], self._plan_cache_total_bytes()
        )
        return True

    def _activate_plan(self, plan):
        self._captured_workload = plan["workload"]
        self._captured_args = plan["args"]
        self._captured_kwargs = plan["kwargs"]
        self._captured_output = plan["output"]
        self._replay_handle = plan["handle"]

    def _deactivate_plan(self):
        """Drop duplicate active references while retaining cached plan ownership."""
        self._captured_output = None
        self._replay_handle = None

    def _retire_active_plan(self):
        """Drop all scheduler-owned replay resources and accumulate their counters."""
        handles = {id(plan["handle"]): plan["handle"] for plan in self._plan_cache.values()}
        if self._replay_handle is not None:
            handles[id(self._replay_handle)] = self._replay_handle
        for handle in handles.values():
            self._retire_handle_stats(handle)
        self._plan_cache.clear()
        self._deactivate_plan()

    def _drop_cached_plan(self, cache_key):
        plan = self._plan_cache.pop(cache_key, None)
        if plan is None:
            return
        self._retire_handle_stats(plan["handle"])
        if self._replay_handle is plan["handle"]:
            self._deactivate_plan()

    def _abandon_capture(self, forget_workload):
        """Release a failed plan and optionally restore the never-captured state."""
        self._deactivate_plan()
        if forget_workload:
            self._captured_workload = None
            self._captured_args = ()
            self._captured_kwargs = {}

    def _run_capture_workload(self, workload, static_args, static_kwargs):
        """Run Python capture with thread-local guards and restore the enclosing shape environment."""
        _lazy_scheduler_state.enter_python_shape_guard_capture()
        previous_symint_env = _lazy_scheduler_state.current_symint_env()
        try:
            if self._enable_symint:
                from mindspore.common._symint import ShapeEnv, SymInt
                from mindspore._c_expression import register_replay_symint_type
                register_replay_symint_type(SymInt)
                _lazy_scheduler_state.set_symint_env(ShapeEnv(self._replay_handle))
            self._scope_state.scope_key_hint = _lazy_scheduler_callable_scope_key(workload)
            try:
                with self:
                    output = workload(*static_args, **static_kwargs)
            finally:
                self._scope_state.scope_key_hint = None
        finally:
            _lazy_scheduler_state.set_symint_env(previous_symint_env)
            _lazy_scheduler_state.exit_python_shape_guard_capture()
        return output

    def _capture_plan(self, workload, static_args, static_kwargs, cache_key, strict, is_replanning):
        """Execute once under capture, resolve replay levels, and cache the resulting plan."""
        if not callable(workload):
            raise TypeError(
                f"For 'lazy_scheduler.capture', 'workload' should be callable, but got {type(workload)}."
            )
        # Drain in-flight work before mutating plan-owned Tensor descriptors.
        # Other shape plans remain in the bounded cache and can be activated
        # again after their guards validate.
        PyNativeExecutor_.get_instance().sync()
        self._deactivate_plan()
        self._captured_workload = workload
        self._captured_args = static_args
        self._captured_kwargs = dict(static_kwargs)
        self._captured_output = None
        self._replay_handle = PyNativeExecutor_.get_instance().create_lazy_scheduler_replay_handle()
        self._replay_handle.set_aclgraph_lowering_enabled(self._enable_aclgraph)
        self._replay_handle.set_compatible_frontend_replay_enabled(self._dynamic_shape_policy == "frontend")
        self._replay_handle.set_frontend_replay_only(self._replay_level == "frontend")
        self._replay_handle.set_symint_enabled(self._enable_symint)
        if self._enable_reorder is True:
            self._replay_handle.set_replay_reorder_enabled(True, self._effective_window_size)
        if self._reorder_order is not None:
            self._replay_handle.set_replay_order_override(self._reorder_order)
        if self._retain_device_buffers:
            self._replay_handle.set_retain_device_buffers(True)
        if self._device_dispatch == "inline":
            self._replay_handle.set_inline_device_dispatch(True)
        elif self._device_dispatch == "streamed":
            self._replay_handle.set_streamed_device_dispatch(True)
        capture_start = time.perf_counter_ns()
        capture_started = False
        try:
            self._replay_handle.begin_capture(static_args, static_kwargs)
            capture_started = True
            output = self._run_capture_workload(workload, static_args, static_kwargs)
            self._captured_output = output
            self._replay_handle.set_plan_cache_budget(
                self._plan_cache_budget_bytes, _lazy_scheduler_value_nbytes(output)
            )
            self._replay_handle.finish_capture(output)
            capture_started = False
        except BaseException:
            if capture_started:
                try:
                    self._replay_handle.cancel_capture()
                except BaseException as cancel_error:  # pylint: disable=broad-except
                    logger.warning("LazyScheduler failed to clean up an interrupted capture: %s", cancel_error)
            self._abandon_capture(forget_workload=strict)
            raise
        capture_ns = time.perf_counter_ns() - capture_start
        if not is_replanning:
            self._timing_counters["initial_capture_ns"] += capture_ns
            self._timing_counters["initial_capture_calls"] += 1
        replayable = self._replay_handle.is_replayable()
        if not replayable:
            reason = self._replay_handle.last_invalid_reason()
            if self._verbose and reason:
                logger.info("LazyScheduler explicit capture finished without replay support: %s", reason)
            captured_output = self._captured_output
            self._abandon_capture(forget_workload=strict)
            if strict:
                raise RuntimeError(
                    "LazyScheduler explicit capture did not produce a reusable replay plan"
                    + (f": {reason}" if reason else ".")
                )
            return captured_output
        if not self._store_active_plan(cache_key):
            footprint = self._active_plan_footprint()["total_bytes"]
            captured_output = self._captured_output
            self._abandon_capture(forget_workload=strict)
            if strict:
                raise RuntimeError(
                    "LazyScheduler captured plan footprint exceeds 'plan_cache_budget_mb': "
                    f"estimated {footprint} bytes, budget {self._plan_cache_budget_bytes} bytes."
                )
            return captured_output
        return self._captured_output

    def capture(self, workload, *static_args, **static_kwargs):
        """Capture a replayable lazy-scheduler queue for one callable invocation."""
        with self._plan_lock:
            if self._capture_in_progress:
                raise RuntimeError("Recursive LazyScheduler capture is not supported.")
            self._capture_in_progress = True
            try:
                PyNativeExecutor_.get_instance().sync()
                self._retire_active_plan()
                cache_key = self._plan_cache_key(workload, static_args, static_kwargs)
                return self._capture_plan(
                    workload, static_args, static_kwargs, cache_key, strict=True, is_replanning=False
                )
            finally:
                self._capture_in_progress = False

    def _lookup_plan(self, workload, static_args, static_kwargs):
        """Find an exact or compatible plan and record cache lookup timing."""
        lookup_start = time.perf_counter_ns()
        cache_key = self._plan_cache_key(workload, static_args, static_kwargs)
        matched_key = cache_key
        plan = self._plan_cache.get(cache_key)
        compatible = False
        if plan is None and self._dynamic_shape_policy == "frontend":
            self._timing_counters["compatible_cache_probes"] += 1
            compatibility_key = self._plan_compatibility_key(workload, static_args, static_kwargs)
            for candidate_key in reversed(self._plan_cache):
                candidate = self._plan_cache[candidate_key]
                if candidate["compatibility_key"] == compatibility_key:
                    matched_key = candidate_key
                    plan = candidate
                    compatible = True
                    self._timing_counters["compatible_cache_hits"] += 1
                    break
        if plan is not None:
            self._plan_cache.move_to_end(matched_key)
        self._timing_counters["cache_lookup_ns"] += time.perf_counter_ns() - lookup_start
        self._timing_counters["cache_lookup_calls"] += 1
        if plan is None:
            self._timing_counters["cache_misses"] += 1
        else:
            self._timing_counters["cache_hits"] += 1
        return cache_key, matched_key, plan, compatible

    def _replan(self, cache_key, static_args, static_kwargs, reason):
        """Use the eager capture execution as fallback and install its newly resolved plan."""
        if self._capture_in_progress:
            raise RuntimeError("Recursive LazyScheduler capture is not supported.")
        replanning_start = time.perf_counter_ns()
        self._timing_counters["fallback_calls"] += 1
        self._timing_counters["replanning_calls"] += 1
        self._capture_in_progress = True
        try:
            self._drop_cached_plan(cache_key)
            return self._capture_plan(
                self._captured_workload,
                static_args,
                static_kwargs,
                cache_key,
                strict=False,
                is_replanning=True,
            )
        finally:
            self._capture_in_progress = False
            self._timing_counters["replanning_ns"] += time.perf_counter_ns() - replanning_start
            if self._verbose:
                logger.info("[DyGEOverhead] replanning reason=%s", reason)

    def replay(self, *static_args, **static_kwargs):
        """Query the plan cache, replay a valid plan, or eagerly recapture on a miss."""
        with self._plan_lock:
            if self._capture_in_progress:
                raise RuntimeError("LazyScheduler replay is not available during capture.")
            if self._captured_workload is None:
                raise RuntimeError("The 'lazy_scheduler.replay' can only be called after 'capture'.")
            if not static_args and not static_kwargs:
                static_args = self._captured_args
                static_kwargs = self._captured_kwargs
            cache_key, matched_key, plan, compatible = self._lookup_plan(
                self._captured_workload, static_args, static_kwargs
            )
            if plan is None:
                return self._replan(cache_key, static_args, static_kwargs, "plan cache miss")
            self._activate_plan(plan)
            if self._replay_handle.is_replayable() and self._replay_handle.replay():
                captured_output = self._captured_output
                self._refresh_plan_footprint(matched_key)
                return captured_output
            reason = self._replay_handle.last_invalid_reason() or "guard validation or replay failed"
            if compatible:
                self._timing_counters["compatible_cache_failures"] += 1
            return self._replan(cache_key, static_args, static_kwargs, reason)

    def clear_plan_cache(self):
        """Invalidate cached explicit replay plans; the next replay automatically replans."""
        with self._plan_lock:
            if self._capture_in_progress:
                raise RuntimeError("The LazyScheduler plan cache cannot be cleared during capture.")
            PyNativeExecutor_.get_instance().sync()
            self._retire_active_plan()

    def timing_stats(self, log_summary=False):
        """Return accumulated profiling-independent DyGE overhead counters."""
        with self._plan_lock:
            return self._timing_stats(log_summary)

    def _timing_stats(self, log_summary):
        """Collect timing counters while the controller lock is held."""
        handles = {}
        for plan in self._plan_cache.values():
            handle = plan["handle"]
            handles[id(handle)] = handle
        if self._replay_handle is not None:
            handles[id(self._replay_handle)] = self._replay_handle

        replay_stats = dict(self._retired_replay_stats)
        for handle in handles.values():
            current = dict(handle.timing_stats(False))
            for key, value in current.items():
                if "_avg_" in key or key.endswith("_avg_us"):
                    continue
                replay_stats[key] = replay_stats.get(key, 0) + value

        planning_calls = replay_stats.get("planning_calls", 0)
        planning_total_us = replay_stats.get("planning_total_us", 0.0)
        static_guard_calls = replay_stats.get("static_guard_calls", 0)
        static_guard_total_us = replay_stats.get("static_guard_total_us", 0.0)
        symbolic_guard_calls = replay_stats.get("symbolic_guard_calls", 0)
        symbolic_guard_total_us = replay_stats.get("symbolic_guard_total_us", 0.0)
        device_region_guard_calls = replay_stats.get("device_region_guard_calls", 0)
        device_region_guard_total_us = replay_stats.get("device_region_guard_total_us", 0.0)
        guard_total_us = static_guard_total_us + device_region_guard_total_us
        replay_stats.update({
            "planning_avg_us": planning_total_us / planning_calls if planning_calls else 0.0,
            "static_guard_avg_us": static_guard_total_us / static_guard_calls if static_guard_calls else 0.0,
            "symbolic_guard_avg_per_op_us": (
                symbolic_guard_total_us / symbolic_guard_calls if symbolic_guard_calls else 0.0
            ),
            "device_region_guard_avg_us": (
                device_region_guard_total_us / device_region_guard_calls if device_region_guard_calls else 0.0
            ),
            "device_regions_avg_per_replay": (
                device_region_guard_calls / static_guard_calls if static_guard_calls else 0.0
            ),
            "guard_validation_total_us": guard_total_us,
            "guard_validation_avg_per_replay_us": (
                guard_total_us / static_guard_calls if static_guard_calls else 0.0
            ),
        })

        lookup_calls = self._timing_counters["cache_lookup_calls"]
        lookup_total_us = self._timing_counters["cache_lookup_ns"] / 1000.0
        replanning_calls = self._timing_counters["replanning_calls"]
        replanning_total_us = self._timing_counters["replanning_ns"] / 1000.0
        result = {
            "plan_cache_size": len(self._plan_cache),
            "plan_cache_capacity": self._plan_cache_limit,
            "plan_cache_budget_bytes": self._plan_cache_budget_bytes,
            "plan_cache_estimated_bytes": self._plan_cache_total_bytes(),
            "plan_cache_peak_bytes": self._timing_counters["plan_cache_peak_bytes"],
            "cache_evictions": self._timing_counters["cache_evictions"],
            "cache_budget_rejections": self._timing_counters["cache_budget_rejections"],
            "dynamic_shape_policy": self._dynamic_shape_policy,
            "replay_level": self._replay_level,
            "enable_symint": self._enable_symint,
            "compatible_cache_probes": self._timing_counters["compatible_cache_probes"],
            "compatible_cache_hits": self._timing_counters["compatible_cache_hits"],
            "compatible_cache_failures": self._timing_counters["compatible_cache_failures"],
            "cache_lookup_total_us": lookup_total_us,
            "cache_lookup_avg_us": lookup_total_us / lookup_calls if lookup_calls else 0.0,
            "cache_lookup_calls": lookup_calls,
            "cache_hits": self._timing_counters["cache_hits"],
            "cache_misses": self._timing_counters["cache_misses"],
            "initial_capture_total_us": self._timing_counters["initial_capture_ns"] / 1000.0,
            "initial_capture_calls": self._timing_counters["initial_capture_calls"],
            "fallback_calls": self._timing_counters["fallback_calls"],
            "replanning_total_us": replanning_total_us,
            "replanning_avg_us": replanning_total_us / replanning_calls if replanning_calls else 0.0,
            "replanning_calls": replanning_calls,
        }
        result.update(replay_stats)
        if log_summary:
            logger.info(
                "[DyGEOverhead] cache_lookup_avg_us=%.3f, hits=%d, misses=%d, "
                "planning_avg_us=%.3f, guard_avg_per_replay_us=%.3f, replanning_avg_us=%.3f",
                result["cache_lookup_avg_us"], result["cache_hits"], result["cache_misses"],
                result.get("planning_avg_us", 0.0), result.get("guard_validation_avg_per_replay_us", 0.0),
                result["replanning_avg_us"]
            )
            for handle in handles.values():
                handle.timing_stats(True)
        return result

    def reset_timing_stats(self):
        """Reset controller and replay-handle timing counters."""
        with self._plan_lock:
            self._reset_timing_stats()

    def _reset_timing_stats(self):
        """Reset timing counters while the controller lock is held."""
        for key in self._timing_counters:
            self._timing_counters[key] = 0
        self._retired_replay_stats.clear()
        handles = {id(plan["handle"]): plan["handle"] for plan in self._plan_cache.values()}
        if self._replay_handle is not None:
            handles[id(self._replay_handle)] = self._replay_handle
        for handle in handles.values():
            handle.reset_timing_stats()

    def capture_report(self):
        """Return the active plan, cache footprint, boundary counts, and ACLGraph decisions."""
        with self._plan_lock:
            active_plan = dict(self._replay_handle.plan_stats()) if self._replay_handle is not None else {}
            aclgraph = dict(self._replay_handle.aclgraph_stats()) if self._replay_handle is not None else {}
            return {
                "configuration": {
                    "enable_reorder": self._enable_reorder,
                    "effective_window_size": self._effective_window_size,
                    "explicit_capture_window_size": 1,
                    "enable_aclgraph": self._enable_aclgraph,
                    "replay_level": self._replay_level,
                    "enable_symint": self._enable_symint,
                    "reorder_order": self._reorder_order,
                    "retain_device_buffers": self._retain_device_buffers,
                    "device_dispatch": self._device_dispatch,
                    "dynamic_shape_policy": self._dynamic_shape_policy,
                },
                "plan": active_plan,
                "replay": {
                    "is_replayable": self._replay_handle is not None and self._replay_handle.is_replayable(),
                    "requires_backend_replay": (
                        self._replay_handle is not None and self._replay_handle.requires_backend_replay()
                    ),
                    "last_invalid_reason": (
                        self._replay_handle.last_invalid_reason() if self._replay_handle is not None else ""
                    ),
                },
                "aclgraph": aclgraph,
                "cache": {
                    "size": len(self._plan_cache),
                    "capacity": self._plan_cache_limit,
                    "budget_bytes": self._plan_cache_budget_bytes,
                    "estimated_bytes": self._plan_cache_total_bytes(),
                    "budget_rejections": self._timing_counters["cache_budget_rejections"],
                    "dynamic_shape_policy": self._dynamic_shape_policy,
                    "entries": [dict(plan["footprint"]) for plan in self._plan_cache.values()],
                },
            }


def _build_lazy_scheduler_scope_key():
    """Build a stable internal scope key for lazy-scheduler replay."""
    frame = inspect.currentframe()
    try:
        caller = frame.f_back.f_back if frame is not None and frame.f_back is not None else None
        if caller is None:
            return "<unknown>:0:<unknown>"
        code = caller.f_code
        return f"{code.co_filename}:{caller.f_lineno}:{code.co_name}"
    finally:
        del frame


def _validate_lazy_scheduler_replay(dynamic_shape_policy, replay_level, enable_aclgraph,
                                    enable_symint, enable_reorder):
    """Check replay modes before validating schedule overrides or dispatch policies."""
    if not isinstance(dynamic_shape_policy, str):
        raise TypeError(f"For 'lazy_scheduler', 'dynamic_shape_policy' should be str, "
                        f"but got {type(dynamic_shape_policy)}.")
    if dynamic_shape_policy not in ("frontend", "specialize"):
        raise ValueError("For 'lazy_scheduler', 'dynamic_shape_policy' should be 'frontend' or 'specialize'.")
    if not isinstance(replay_level, str):
        raise TypeError(f"For 'lazy_scheduler', 'replay_level' should be str, but got {type(replay_level)}.")
    if replay_level not in ("auto", "frontend"):
        raise ValueError("For 'lazy_scheduler', 'replay_level' should be 'auto' or 'frontend'.")
    if replay_level == "frontend" and enable_aclgraph:
        raise ValueError("Frontend-only replay cannot enable ACLGraph lowering.")
    if not isinstance(enable_symint, bool):
        raise TypeError("enable_symint must be bool")
    if enable_symint and (enable_reorder is not False or enable_aclgraph):
        raise ValueError("SymInt replay currently requires enable_reorder=False and enable_aclgraph=False")


def _normalize_lazy_scheduler_order(reorder_order, enable_reorder, dynamic_shape_policy,
                                    replay_level, enable_symint):
    """Validate an explicit source-index permutation without changing the policy error order."""
    if reorder_order is not None:
        if not isinstance(reorder_order, (list, tuple)) or any(
                isinstance(index, bool) or not isinstance(index, int) for index in reorder_order):
            raise TypeError("reorder_order must be a list or tuple of integer operator indices")
        if not reorder_order or sorted(reorder_order) != list(range(len(reorder_order))):
            raise ValueError("reorder_order must be a nonempty permutation of consecutive zero-based indices")
        if (enable_reorder is not True or dynamic_shape_policy != "specialize" or
                replay_level != "auto" or enable_symint):
            raise ValueError("reorder_order requires reorder enabled, specialize policy and non-SymInt auto replay")
        reorder_order = tuple(reorder_order)
    return reorder_order


def _validate_lazy_scheduler_dispatch(retain_device_buffers, dynamic_shape_policy, replay_level,
                                      enable_symint, device_dispatch):
    """Validate buffer retention and the dependent dispatch mode."""
    if not isinstance(retain_device_buffers, bool):
        raise TypeError("retain_device_buffers must be bool")
    if retain_device_buffers and (dynamic_shape_policy != "specialize" or replay_level != "auto" or enable_symint):
        raise ValueError("retain_device_buffers requires specialize policy and non-SymInt auto replay")
    if not isinstance(device_dispatch, str):
        raise TypeError("device_dispatch must be str")
    if device_dispatch not in ("queued", "inline", "streamed") or (
            device_dispatch != "queued" and not retain_device_buffers):
        raise ValueError("device_dispatch must be queued, inline or streamed; inline/streamed require retained buffers")


def lazy_scheduler(window_size=64, verbose=False, enable_aclgraph=False, enable_reorder=None,
                   plan_cache_size=_LAZY_SCHEDULER_DEFAULT_PLAN_CACHE_SIZE,
                   plan_cache_budget_mb=_LAZY_SCHEDULER_DEFAULT_PLAN_CACHE_BUDGET_MB,
                   dynamic_shape_policy="frontend", replay_level="auto", enable_symint=False, reorder_order=None,
                   retain_device_buffers=False, device_dispatch="queued"):
    """
    Create a LazyScheduler controller for legacy scope scheduling or explicit queue replay.

    Note:
        This API requires MindSpore to be built with the CMake option ``ENABLE_DYGE=ON`` (default: ``OFF``).
        Context-manager scheduling applies to mint-tagged PyBoost ops (``mindspore.mint.*`` path).
        Explicit capture also records supported legacy operators and selects guarded Frontend or Backend replay.
        ``with ms.runtime.lazy_scheduler(...):`` keeps the existing metadata scheduling behavior.
        ``lazy_scheduler.capture(workload, *static_args, **static_kwargs)`` captures a replayable C++ queue,
        and ``lazy_scheduler.replay()`` replays that queue directly from runtime when the captured workload
        remains valid.
        A PyNative training step can include the forward call, parameter gradients, and eager optimizer
        updates such as ``mint.optim.AdamW``. Capture executes the first update. Copy new minibatch values
        into the captured input tensors before each replay and read the current loss before the next step.
        Explicit arguments and Tensor shapes observed by Python are guarded. Non-Tensor values read only from
        a closure are assumed to remain unchanged; pass changing scalars or configuration as explicit arguments
        so a different value triggers replanning.
        ACLGraph lowering is disabled unless both ``enable_aclgraph=True`` and a representative cost model has
        been registered with :func:`mindspore.runtime.register_lazy_scheduler_aclgraph_cost`.

    Args:
        window_size (int, optional): Sliding window size for op reorder. Default: ``64``.
        verbose (bool, optional): Print runtime LazyScheduler stage logs. Default: ``False``.
        enable_aclgraph (bool, optional): Enable profile-guided ACLGraph lowering for profitable Device regions.
            Default: ``False``.
        enable_reorder (Union[bool, None], optional): ``False`` forces source-order replay, ``True`` enables the
            configured window, and ``None`` preserves the legacy window-size behavior. Default: ``None``.
        plan_cache_size (int, optional): Maximum number of guarded replay plans retained by the controller.
            Default: ``4``.
        plan_cache_budget_mb (float, optional): Hard estimated host, fixed-address Device, and output footprint budget
            for cached plans. Profitable ACLGraph regions that would exceed the budget remain per-operator Device
            replay; a plan whose non-graph footprint alone exceeds the budget is not retained. Default: ``512``.
        dynamic_shape_policy (str, optional): ``"frontend"`` first probes a compatible rank/dtype plan and lets
            per-operator guards select Frontend inference when extents change. ``"specialize"`` directly captures a
            concrete plan for each new shape. Default: ``"frontend"``.
        replay_level (str, optional): ``"auto"`` selects the deepest guarded boundary. ``"frontend"`` reruns
            Frontend inference for every operator, retaining Python shape guards and rejecting captures with
            backend-only operators. Frontend-only replay cannot use ACLGraph. Default: ``"auto"``.
        enable_symint (bool, optional): Return symbolic Python shape extents during explicit capture and resolve
            supported integer operator arguments at the Frontend replay boundary. Experimental inference-only
            support; requires reordering and ACLGraph disabled. Unsupported escapes remain guarded. Default: ``False``.
        reorder_order (Union[list[int], tuple[int], None], optional): Experimental explicit permutation of capture
            operator indices for offline schedule search. Requires ``enable_reorder=True``, exact-shape inference,
            ``replay_level="auto"`` and SymInt disabled. Every capture validates all dependencies and effect fences.
            This order replaces cost ranking and its window, but never changes the executor path. Default: ``None``.
        retain_device_buffers (bool, optional): Keep intermediate allocations for eligible static PyBoost Device
            inference plans within the estimated cache budget. Requires ``dynamic_shape_policy="specialize"``,
            auto replay and SymInt disabled. Ineligible/oversized plans keep ordinary lifetime management;
            ACLGraph regions keep their existing allocation ownership. Default: ``False``.
        device_dispatch (str, optional): ``"queued"`` uses the Backend worker. Experimental ``"inline"`` runs
            eligible retained Device closures on the caller while preserving the asynchronous Launch worker.
            Experimental ``"streamed"`` submits the first operator promptly to the Backend worker and continues
            in batches of eight tasks, overlapping later binding preparation with earlier device execution.
            Requires buffer retention; unsupported plans retain queued dispatch. This is a Replay optimization,
            independent of ``enable_reorder``. Default: ``"queued"``.

    Returns:
        Context manager object.

    Examples:
        >>> import mindspore as ms
        >>> with ms.runtime.lazy_scheduler(window_size=64, verbose=True):
        ...     # your pynative workload
        ...     pass
        >>> scheduler = ms.runtime.lazy_scheduler(window_size=64, verbose=True, plan_cache_size=4)
        >>> static_output = scheduler.capture(workload, static_input, static_target)
        >>> static_input.copy_(next_input)
        >>> static_target.copy_(next_target)
        >>> static_output = scheduler.replay()
    """
    if isinstance(window_size, bool) or not isinstance(window_size, int):
        raise TypeError(f"For 'lazy_scheduler', 'window_size' should be int, but got {type(window_size)}.")
    window_size = Validator.check_positive_int(window_size, "window_size")
    if not isinstance(verbose, bool):
        raise TypeError(f"For 'lazy_scheduler', 'verbose' should be bool, but got {type(verbose)}.")
    if not isinstance(enable_aclgraph, bool):
        raise TypeError(f"For 'lazy_scheduler', 'enable_aclgraph' should be bool, but got {type(enable_aclgraph)}.")
    if enable_reorder is not None and not isinstance(enable_reorder, bool):
        raise TypeError(f"For 'lazy_scheduler', 'enable_reorder' should be bool or None, "
                        f"but got {type(enable_reorder)}.")
    if isinstance(plan_cache_size, bool) or not isinstance(plan_cache_size, int):
        raise TypeError(f"For 'lazy_scheduler', 'plan_cache_size' should be int, but got {type(plan_cache_size)}.")
    plan_cache_size = Validator.check_positive_int(plan_cache_size, "plan_cache_size")
    if isinstance(plan_cache_budget_mb, bool) or not isinstance(plan_cache_budget_mb, (int, float)):
        raise TypeError(f"For 'lazy_scheduler', 'plan_cache_budget_mb' should be number, "
                        f"but got {type(plan_cache_budget_mb)}.")
    plan_cache_budget_mb = Validator.check_positive_float(float(plan_cache_budget_mb), "plan_cache_budget_mb")
    _validate_lazy_scheduler_replay(dynamic_shape_policy, replay_level, enable_aclgraph,
                                    enable_symint, enable_reorder)
    reorder_order = _normalize_lazy_scheduler_order(reorder_order, enable_reorder, dynamic_shape_policy,
                                                    replay_level, enable_symint)
    _validate_lazy_scheduler_dispatch(retain_device_buffers, dynamic_shape_policy, replay_level,
                                      enable_symint, device_dispatch)
    return _LazySchedulerCtx(
        window_size=window_size,
        verbose=verbose,
        enable_aclgraph=enable_aclgraph,
        enable_reorder=enable_reorder,
        plan_cache_size=plan_cache_size,
        plan_cache_budget_mb=plan_cache_budget_mb,
        dynamic_shape_policy=dynamic_shape_policy,
        replay_level=replay_level,
        enable_symint=enable_symint,
        reorder_order=reorder_order,
        retain_device_buffers=retain_device_buffers,
        device_dispatch=device_dispatch,
    )


def _normalize_lazy_scheduler_shapes(input_shapes):
    """Validate registered tensor shapes and normalize their dimensions."""
    if not isinstance(input_shapes, (list, tuple)):
        raise TypeError(
            f"For lazy scheduler registration, 'input_shapes' should be list/tuple, got {type(input_shapes)}."
        )
    normalized_shapes = []
    for shape in input_shapes:
        if not isinstance(shape, (list, tuple)):
            raise TypeError(f"For lazy scheduler registration, each shape should be list/tuple, got {type(shape)}.")
        normalized_shape = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TypeError(f"For lazy scheduler registration, each dim should be int, got {type(dim)}.")
            normalized_shape.append(int(dim))
        normalized_shapes.append(normalized_shape)
    return normalized_shapes


def _normalize_lazy_scheduler_dtypes(input_dtypes):
    """Normalize registered dtypes to nonempty strings."""
    if not isinstance(input_dtypes, (list, tuple)):
        raise TypeError(
            f"For lazy scheduler registration, 'input_dtypes' should be list/tuple, got {type(input_dtypes)}."
        )
    normalized_dtypes = []
    for dtype in input_dtypes:
        if isinstance(dtype, str):
            dtype_str = dtype
        else:
            dtype_str = str(dtype)
        if not dtype_str:
            raise ValueError("For lazy scheduler registration, dtype string should not be empty.")
        normalized_dtypes.append(dtype_str)
    return normalized_dtypes


def register_lazy_scheduler_op_cost(op_name, input_shapes, input_dtypes, cpu_us, npu_us):
    """
    Register LazyScheduler cost for one op signature in mint-tagged PyBoost path.

    Args:
        op_name (str): Primitive name.
        input_shapes (Sequence[Sequence[int]]): Tensor input shapes.
        input_dtypes (Sequence[Union[str, object]]): Tensor input dtypes.
        cpu_us (float): CPU stage duration in microseconds.
        npu_us (float): NPU stage duration in microseconds.
    """
    _require_lazy_scheduler()
    if not isinstance(op_name, str):
        raise TypeError(f"For 'register_lazy_scheduler_op_cost', 'op_name' should be str, got {type(op_name)}.")
    if not op_name:
        raise ValueError("For 'register_lazy_scheduler_op_cost', 'op_name' should not be empty.")
    shapes = _normalize_lazy_scheduler_shapes(input_shapes)
    dtypes = _normalize_lazy_scheduler_dtypes(input_dtypes)
    if len(shapes) != len(dtypes):
        raise ValueError("For 'register_lazy_scheduler_op_cost', shape and dtype counts should be equal.")
    if isinstance(cpu_us, bool) or not isinstance(cpu_us, (int, float)):
        raise TypeError(f"For 'register_lazy_scheduler_op_cost', 'cpu_us' should be number, got {type(cpu_us)}.")
    if isinstance(npu_us, bool) or not isinstance(npu_us, (int, float)):
        raise TypeError(f"For 'register_lazy_scheduler_op_cost', 'npu_us' should be number, got {type(npu_us)}.")
    cpu_us = float(cpu_us)
    npu_us = float(npu_us)
    if not math.isfinite(cpu_us) or cpu_us < 0.0:
        raise ValueError("For 'register_lazy_scheduler_op_cost', 'cpu_us' should be finite and >= 0.")
    if not math.isfinite(npu_us) or npu_us < 0.0:
        raise ValueError("For 'register_lazy_scheduler_op_cost', 'npu_us' should be finite and >= 0.")
    return PyNativeExecutor_.get_instance().register_lazy_scheduler_op_cost(op_name, shapes, dtypes, cpu_us, npu_us)


def register_lazy_scheduler_op_costs(records, clear=False):
    """
    Batch register LazyScheduler op costs.

    Args:
        records (Union[list, tuple]): Each item should be a dict with keys
            ``op_name``, ``input_shapes``, ``input_dtypes``, ``cpu_us``, ``npu_us``.
        clear (bool): Clear old records before registering.
    """
    _require_lazy_scheduler()
    if not isinstance(clear, bool):
        raise TypeError(f"For 'register_lazy_scheduler_op_costs', 'clear' should be bool, got {type(clear)}.")
    if clear:
        clear_lazy_scheduler_op_costs()
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"For 'register_lazy_scheduler_op_costs', 'records' should be list/tuple, got {type(records)}.")
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(
                f"For 'register_lazy_scheduler_op_costs', record[{idx}] should be dict, got {type(record)}."
            )
        register_lazy_scheduler_op_cost(record.get("op_name"), record.get("input_shapes"), record.get("input_dtypes"),
                                        record.get("cpu_us"), record.get("npu_us"))


def clear_lazy_scheduler_op_costs():
    """Clear all LazyScheduler op cost records."""
    _require_lazy_scheduler()
    return PyNativeExecutor_.get_instance().clear_lazy_scheduler_op_costs()


def register_lazy_scheduler_aclgraph_cost(launch_us, prepare_us_per_op=0.0, min_ops=2, min_savings_us=0.0):
    """Register a representative ACLGraph regional replay cost model.

    ``launch_us`` is the fixed host cost of one ACLGraph replay and
    ``prepare_us_per_op`` is any residual preparation cost that scales with
    the number of captured backend tasks. A legal region is lowered only when
    its profiled per-operator Device replay cost exceeds this graph cost by at
    least ``min_savings_us``.
    """
    _require_lazy_scheduler()
    values = {
        "launch_us": launch_us,
        "prepare_us_per_op": prepare_us_per_op,
        "min_savings_us": min_savings_us,
    }
    normalized = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"For 'register_lazy_scheduler_aclgraph_cost', '{name}' should be number, "
                            f"but got {type(value)}.")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(
                f"For 'register_lazy_scheduler_aclgraph_cost', '{name}' should be finite and >= 0."
            )
        normalized[name] = value
    if isinstance(min_ops, bool) or not isinstance(min_ops, int):
        raise TypeError(f"For 'register_lazy_scheduler_aclgraph_cost', 'min_ops' should be int, "
                        f"but got {type(min_ops)}.")
    min_ops = Validator.check_positive_int(min_ops, "min_ops")
    return PyNativeExecutor_.get_instance().register_lazy_scheduler_aclgraph_cost(
        normalized["launch_us"], normalized["prepare_us_per_op"], min_ops, normalized["min_savings_us"]
    )


def clear_lazy_scheduler_aclgraph_cost():
    """Clear the representative ACLGraph regional replay cost model."""
    _require_lazy_scheduler()
    return PyNativeExecutor_.get_instance().clear_lazy_scheduler_aclgraph_cost()


def launch_blocking():
    """
    Indicates that synchronizing the execution of the startup device reduces the execution performance of the program.

    - In the initial state when this interface is not called, the operator executes asynchronously on the device.
      In this case, when an error occurs in the execution of the operator,
      it will not be possible to locate the position of the particular error script code.
    - When this interface is called, the operator is executed in a synchronized manner on the device.
      At this point, when an error occurs in the execution of the operator,
      the location of the erroneous script code can be located based on the error call stack.

    Examples:
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.runtime.launch_blocking()
    """
    return RuntimeConf.get_instance().set_launch_blocking()


@args_type_check(threads_num=int)
def dispatch_threads_num(threads_num):
    """
    Set the threads number of runtime used.

    The framework set the runtime number of threads are 5 by default.

    Args:
        threads_num (int): The threads number of runtime used.

    Examples:
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.runtime.dispatch_threads_num(6)
    """
    if RuntimeConf.get_instance().is_dispatch_threads_num_configured():
        raise RuntimeError("The 'dispatch_threads_num' can not be set repeatedly.")

    threads_num = Validator.check_positive_int(threads_num, "threads_num")

    return RuntimeConf.get_instance().set_dispatch_threads_num(threads_num)


def set_cpu_affinity(enable_affinity, affinity_cpu_list=None, module_to_cpu_dict=None):
    """
    Enable thread-level core binding to allocate specific CPU cores for key MindSpore modules (main thread, pynative,
    runtime, and minddata), preventing performance instability caused by CPU core contention among MindSpore threads.

    Note:
        - Flexible Core Binding Configuration:

          1. When `affinity_cpu_list` is not specified, the process automatically determines the CPU affinity range
             based on available CPU cores, NUMA nodes, and device resources in the environment.
          2. When `affinity_cpu_list` is specified, the process manually binds to the CPU range defined in
             `affinity_cpu_list`.
          3. When `module_to_cpu_dict` is not specified, the default bind-core strategy assigns the CPU
             cores to the `"main"` module.
          4. When `module_to_cpu_dict` is specified, the process manually binds each module to CPU ranges as
             defined in `module_to_cpu_dict`.
        - The automated bind-core strategy generation scenario invokes system commands to obtain CPU, NUMA node, and
          device resources on the environment, and some commands cannot be executed successfully due to environment
          differences; the automated bind-core strategy generated will vary according to the resources available on the
          environment:

          1. `cat /sys/fs/cgroup/cpuset/cpuset.cpus`, to obtain the available CPU resources on the environment; if the
             execution of this command fails, the bind-core function will not take effect.
          2. `npu-smi info -m`, get the available NPU resources on the environment; if the execution of this command
             fails, the bind-core strategy will be generated only based on the available CPU resources,
             without considering the device affinity.
          3. `npu-smi info -t board -i {NPU_ID} -c {CHIP_ID}`, get NPU details based on the logical ID of the device;
             if the execution of this command fails, the bind-core strategy is generated based on the available CPU
             resources only, regardless of device affinity.
          4. `lspci -s {PCIe_No} -vvv`, get the hardware information of the device on the environment; if the execution
             of this command fails, the bind-core strategy is generated only based on the available CPU resources,
             without considering the device affinity.
          5. `lscpu`, get information about CPUs and NUMA nodes on the environment; if the execution of this command
             fails, only the available CPU resources are used to generate the bind-core strategy, without considering
             the device affinity.

    Args:
        enable_affinity (bool): Enables/disables thread-level core binding.
        affinity_cpu_list (list, optional): Manually specifies the CPU affinity range for the process. Format:
            `["cpuidX-cpuidY"]` (e.g., ``["0-3", "8-11"]``). Default: ``None`` (uses auto-generated binding strategy
            based on system resources). Passing an empty list `[]` behaves the same as ``None``.
        module_to_cpu_dict (dict, optional): Customizes core binding for specific modules. Valid keys
            (module names) are ``"main"``, ``"runtime"``, ``"pynative"``, ``"minddata"``. Valid value is a list
            of ``int`` indices representing CPU cores (e.g., ``{"main": [0,1], "minddata": [6,7]}``).
            Default: ``None`` (automatically binds core for module `"main"`). Passing an empty dict `{}`
            behaves the same as ``None``.

    Raises:
        TypeError: The `enable_affinity` parameter is not a boolean.
        TypeError: The `affinity_cpu_list` parameter is neither a list nor ``None``.
        TypeError: An element in `affinity_cpu_list` is not a string.
        ValueError: An element in `affinity_cpu_list` does not follow the ``["cpuidX-cpuidY"]`` format.
        TypeError: The `module_to_cpu_dict` parameter is neither a dictionary nor ``None``.
        TypeError: A key in `module_to_cpu_dict` is not a string.
        TypeError: A value in `module_to_cpu_dict` is not a list.
        ValueError: An element in `module_to_cpu_dict` values is not a non-negative integer.
        RuntimeError: In custom core binding scenarios, the specified CPU cores for a device are unavailable
            in the environment.
        RuntimeError: The `mindspore.runtime.set_cpu_affinity` API is called repeatedly.

    Examples:
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.runtime.set_cpu_affinity(True)
        >>>
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.runtime.set_cpu_affinity(True, ["10-19", "23-40"])
        >>>
        >>> import mindspore as ms
        >>> ms.set_device("Ascend", 1)
        >>> ms.runtime.set_cpu_affinity(True, ["10-19", "23-40"], {"main": [0,1,2,3], "runtime": [4,5,6]})
    """
    affinity_cpu_list = _adapt_to_dict(affinity_cpu_list)
    if affinity_cpu_list is False:
        return

    _validate_affinity_cpu_list(affinity_cpu_list)
    _validate_module_cpu_index(module_to_cpu_dict)

    if RuntimeConf.get_instance().is_thread_bind_core_configured():
        raise RuntimeError("The 'mindspore.runtime.set_cpu_affinity' cannot be set repeatedly.")
    if not enable_affinity:
        RuntimeConf.get_instance().set_thread_bind_core_configured()
        return
    module_bind_core_strategy = _get_cpu_affinity_strategy(affinity_cpu_list, module_to_cpu_dict)
    if not module_bind_core_strategy:
        logger.warning("set_cpu_affinity is not enabled because the environment does not meet the "
                       "basic conditions for binding core.")
        RuntimeConf.get_instance().set_thread_bind_core_configured()
        return
    RuntimeConf.get_instance().thread_bind_core(module_bind_core_strategy)


@args_type_check(thread_num=int, kernel_group_num=int)
def set_kernel_launch_group(thread_num=2, kernel_group_num=8):
    """
    O0 mode supports operator batch parallel delivery interface, supports enabling
    parallel delivery, and configures parallel number.

    Args:
        thread_num (int, optional): The number of concurrent threads, generally not recommended
            to increase. The `thread_num` and the number of threads configured by the existing interface
            mindspore.runtime.dispatch_threads_num are independent of each other. Default value is ``2``.
        kernel_group_num (int, optional): Total number of operator groups,
            kernel_group_num/thread_num groups per thread. Default value is ``8``.

    Examples:
        >>> import mindspore as ms
        >>> ms.runtime.set_kernel_launch_group(thread_num=2, kernel_group_num=8)
    """
    if RuntimeConf.get_instance().is_kernel_launch_group_configured():
        raise RuntimeError("The 'kernel_launch_group' can not be set repeatedly.")

    if RuntimeConf.get_instance().get_enable_kernel_launch_capture():
        raise RuntimeError("The kernel launch group and kernel launch capture can not be set together")

    if thread_num < 1:
        raise ValueError(f"The value of thread_num should be at least 1, but got {thread_num}")

    if kernel_group_num < 1:
        raise ValueError(f"The value of kernel_group_num should be at least 1, but got {kernel_group_num}")

    if (kernel_group_num % thread_num) != 0:
        raise ValueError(f"Invalid parameter value, kernel_group_num: {kernel_group_num} cannot "
                         f"be evenly divisible by thread_num: {thread_num}")

    return RuntimeConf.get_instance().set_kernel_launch_group(thread_num, kernel_group_num)


@args_type_check(enable_capture_graph=bool)
def set_kernel_launch_capture(enable_capture_graph, op_capture_skip=None):
    """
    In O0/O1 mode, the incremental inference scenario supports graph capture.
    By capturing the CPU-side operator dispatch behavior into a graph,
    the performance of CPU-side operator dispatch is improved.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        enable_capture_graph (bool): Whether to enable graph capture.
            It can be turned on or off at any position in the script.
        op_capture_skip (list): Custom non-captured operator names. Default: ``None``.

    Examples:
        >>> import mindspore as ms
        >>> op_capture_skip = ['matmul', 'addn']
        >>> ms.runtime.set_kernel_launch_capture(True, op_capture_skip)
    """
    if RuntimeConf.get_instance().is_kernel_launch_group_configured():
        raise RuntimeError("The kernel launch group and kernel launch capture can not be set together")

    if op_capture_skip is None:
        op_capture_skip = []

    if not isinstance(op_capture_skip, list):
        raise TypeError("op_capture_skip must be a list")

    return RuntimeConf.get_instance().set_kernel_launch_capture(enable_capture_graph, op_capture_skip)
