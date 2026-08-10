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
import threading
import time
from mindspore._c_expression import RuntimeConf, PyNativeExecutor_
from mindspore.runtime.thread_bind_core import _get_cpu_affinity_strategy, _validate_affinity_cpu_list, \
    _validate_module_cpu_index, _adapt_to_dict
from mindspore._checkparam import args_type_check
from mindspore import _checkparam as Validator
from mindspore import log as logger
from mindspore import _lazy_scheduler_state



# A replay plan strongly owns its final outputs and device-task descriptors.
# Retain only the active shape so switching among large (up to 16K) sequences
# cannot accumulate several model-sized plans and fail where eager succeeds.
_LAZY_SCHEDULER_PLAN_CACHE_LIMIT = 1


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


class _DispatchOptimizationCtx:
    """Context manager for temporary pynative dispatch optimization."""

    def __init__(self, workers, window_size, infer_cache, frontend_parallel_infer):
        self._workers = workers
        self._window_size = window_size
        self._infer_cache = infer_cache
        self._frontend_parallel_infer = frontend_parallel_infer
        self._prev_state = None

    def __enter__(self):
        runtime_conf = RuntimeConf.get_instance()
        self._prev_state = (
            runtime_conf.get_pynative_dispatch_opt_enabled(),
            runtime_conf.get_pynative_dispatch_parallel_workers(),
            runtime_conf.get_pynative_dispatch_window_size(),
            runtime_conf.get_pynative_frontend_infer_cache_enabled(),
            runtime_conf.get_pynative_frontend_parallel_infer_enabled(),
        )
        runtime_conf.set_pynative_dispatch_opt_enabled(True)
        workers = 0 if self._workers == "auto" else self._workers
        runtime_conf.set_pynative_dispatch_parallel_workers(workers)
        runtime_conf.set_pynative_dispatch_window_size(self._window_size)
        runtime_conf.set_pynative_frontend_infer_cache_enabled(self._infer_cache)
        runtime_conf.set_pynative_frontend_parallel_infer_enabled(self._frontend_parallel_infer)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev_state is None:
            return False
        runtime_conf = RuntimeConf.get_instance()
        runtime_conf.set_pynative_dispatch_opt_enabled(self._prev_state[0])
        runtime_conf.set_pynative_dispatch_parallel_workers(self._prev_state[1])
        runtime_conf.set_pynative_dispatch_window_size(self._prev_state[2])
        runtime_conf.set_pynative_frontend_infer_cache_enabled(self._prev_state[3])
        runtime_conf.set_pynative_frontend_parallel_infer_enabled(self._prev_state[4])
        self._prev_state = None
        return False


class _LazySchedulerCtx:
    """Context manager for lazy scheduler scope."""

    def __init__(self, window_size, verbose):
        self._window_size = window_size
        self._verbose = verbose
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
        }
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
            config_token = _LazySchedulerRuntimeConfigManager.enter(self._window_size, self._verbose)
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
        return (
            id(workload),
            _lazy_scheduler_value_signature(static_args),
            _lazy_scheduler_value_signature(static_kwargs),
        )

    def _store_active_plan(self, cache_key):
        plan = {
            "workload": self._captured_workload,
            "args": self._captured_args,
            "kwargs": self._captured_kwargs,
            "output": self._captured_output,
            "handle": self._replay_handle,
        }
        self._plan_cache.pop(cache_key, None)
        self._plan_cache[cache_key] = plan
        while len(self._plan_cache) > _LAZY_SCHEDULER_PLAN_CACHE_LIMIT:
            self._plan_cache.popitem(last=False)

    def _activate_plan(self, plan):
        self._captured_workload = plan["workload"]
        self._captured_args = plan["args"]
        self._captured_kwargs = plan["kwargs"]
        self._captured_output = plan["output"]
        self._replay_handle = plan["handle"]

    def _retire_active_plan(self):
        """Drop scheduler-owned replay resources before capturing another shape."""
        self._plan_cache.clear()
        self._captured_output = None
        self._replay_handle = None

    def _abandon_capture(self, forget_workload):
        """Release a failed plan and optionally restore the never-captured state."""
        self._retire_active_plan()
        if forget_workload:
            self._captured_workload = None
            self._captured_args = ()
            self._captured_kwargs = {}

    def _capture_plan(self, workload, static_args, static_kwargs, cache_key, strict, is_replanning):
        """Execute once under capture, resolve replay levels, and cache the resulting plan."""
        if not callable(workload):
            raise TypeError(
                f"For 'lazy_scheduler.capture', 'workload' should be callable, but got {type(workload)}."
            )
        # A replay handle strongly owns output allocations and task
        # descriptors. Drain in-flight work and release the previous plan
        # before the next eager capture so shape switching never overlaps two
        # model-sized plans in device memory.
        PyNativeExecutor_.get_instance().sync()
        self._retire_active_plan()
        self._captured_workload = workload
        self._captured_args = static_args
        self._captured_kwargs = dict(static_kwargs)
        self._captured_output = None
        self._replay_handle = PyNativeExecutor_.get_instance().create_lazy_scheduler_replay_handle()
        capture_start = time.perf_counter_ns()
        capture_started = False
        try:
            self._replay_handle.begin_capture(static_args, static_kwargs)
            capture_started = True
            _lazy_scheduler_state.enter_python_shape_guard_capture()
            try:
                self._scope_state.scope_key_hint = _lazy_scheduler_callable_scope_key(workload)
                try:
                    with self:
                        output = workload(*static_args, **static_kwargs)
                finally:
                    self._scope_state.scope_key_hint = None
            finally:
                _lazy_scheduler_state.exit_python_shape_guard_capture()
            self._captured_output = output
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
        self._store_active_plan(cache_key)
        return self._captured_output

    def capture(self, workload, *static_args, **static_kwargs):
        """Capture a replayable lazy-scheduler queue for one callable invocation."""
        with self._plan_lock:
            if self._capture_in_progress:
                raise RuntimeError("Recursive LazyScheduler capture is not supported.")
            self._capture_in_progress = True
            try:
                cache_key = self._plan_cache_key(workload, static_args, static_kwargs)
                return self._capture_plan(
                    workload, static_args, static_kwargs, cache_key, strict=True, is_replanning=False
                )
            finally:
                self._capture_in_progress = False

    def _lookup_plan(self, workload, static_args, static_kwargs):
        lookup_start = time.perf_counter_ns()
        cache_key = self._plan_cache_key(workload, static_args, static_kwargs)
        plan = self._plan_cache.get(cache_key)
        if plan is not None:
            self._plan_cache.move_to_end(cache_key)
        self._timing_counters["cache_lookup_ns"] += time.perf_counter_ns() - lookup_start
        self._timing_counters["cache_lookup_calls"] += 1
        if plan is None:
            self._timing_counters["cache_misses"] += 1
        else:
            self._timing_counters["cache_hits"] += 1
        return cache_key, plan

    def _replan(self, cache_key, static_args, static_kwargs, reason):
        """Use the eager capture execution as fallback and install its newly resolved plan."""
        if self._capture_in_progress:
            raise RuntimeError("Recursive LazyScheduler capture is not supported.")
        replanning_start = time.perf_counter_ns()
        self._timing_counters["fallback_calls"] += 1
        self._timing_counters["replanning_calls"] += 1
        self._capture_in_progress = True
        try:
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
            cache_key, plan = self._lookup_plan(self._captured_workload, static_args, static_kwargs)
            if plan is None:
                return self._replan(cache_key, static_args, static_kwargs, "plan cache miss")
            self._activate_plan(plan)
            if self._replay_handle.is_replayable() and self._replay_handle.replay():
                return self._captured_output
            reason = self._replay_handle.last_invalid_reason() or "guard validation or replay failed"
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

        replay_stats = {}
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
        handles = {id(plan["handle"]): plan["handle"] for plan in self._plan_cache.values()}
        if self._replay_handle is not None:
            handles[id(self._replay_handle)] = self._replay_handle
        for handle in handles.values():
            handle.reset_timing_stats()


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


def dispatch_optimization(workers="auto", window_size=64, infer_cache=True, frontend_parallel_infer=False):
    """
    Enable temporary pynative dispatch optimization in a ``with`` block.

    Args:
        workers (Union[str, int], optional): Number of backend stream lanes for dispatch optimization.
            Use ``"auto"`` to let runtime choose a conservative value. Default: ``"auto"``.
        window_size (int, optional): Dependency detection sliding window size. Default: ``64``.
        infer_cache (bool, optional): Enable frontend infer cache extension. Default: ``True``.
        frontend_parallel_infer (bool, optional): Enable experimental parallel frontend infer in the dispatch
            optimization queue. Default: ``False``.

    Returns:
        Context manager object.

    Note:
        Dispatch optimization in this rollout is applied to mint-tagged PyBoost ops only.

    Examples:
        >>> import mindspore as ms
        >>> with ms.runtime.dispatch_optimization(workers="auto", window_size=64, infer_cache=True):
        ...     # optimization applies to mint-tagged PyBoost ops
        ...     pass
    """
    if workers != "auto":
        if isinstance(workers, bool) or not isinstance(workers, int):
            raise TypeError(f"For 'dispatch_optimization', 'workers' should be 'auto' or int, but got {type(workers)}.")
        workers = Validator.check_positive_int(workers, "workers")
    if isinstance(window_size, bool) or not isinstance(window_size, int):
        raise TypeError(
            f"For 'dispatch_optimization', 'window_size' should be int, but got {type(window_size)}."
        )
    window_size = Validator.check_positive_int(window_size, "window_size")
    if not isinstance(infer_cache, bool):
        raise TypeError(
            f"For 'dispatch_optimization', 'infer_cache' should be bool, but got {type(infer_cache)}."
        )
    if not isinstance(frontend_parallel_infer, bool):
        raise TypeError(
            f"For 'dispatch_optimization', 'frontend_parallel_infer' should be bool, "
            f"but got {type(frontend_parallel_infer)}."
        )
    return _DispatchOptimizationCtx(
        workers=workers,
        window_size=window_size,
        infer_cache=infer_cache,
        frontend_parallel_infer=frontend_parallel_infer
    )


def lazy_scheduler(window_size=64, verbose=False):
    """
    Create a LazyScheduler controller for legacy scope scheduling or explicit queue replay.

    Note:
        LazyScheduler is applied only to mint-tagged PyBoost ops (``mindspore.mint.*`` path). Legacy
        ``run_op_async`` path keeps eager submission behavior.
        ``with ms.runtime.lazy_scheduler(...):`` keeps the existing metadata scheduling behavior.
        ``lazy_scheduler.capture(workload, *static_args, **static_kwargs)`` captures a replayable C++ queue,
        and ``lazy_scheduler.replay()`` replays that queue directly from runtime when the captured workload
        remains valid.
        Explicit arguments and Tensor shapes observed by Python are guarded. Non-Tensor values read only from
        a closure are assumed to remain unchanged; pass changing scalars or configuration as explicit arguments
        so a different value triggers replanning.

    Args:
        window_size (int, optional): Sliding window size for op reorder. Default: ``64``.
        verbose (bool, optional): Print runtime LazyScheduler stage logs. Default: ``False``.

    Returns:
        Context manager object.

    Examples:
        >>> import mindspore as ms
        >>> with ms.runtime.lazy_scheduler(window_size=64, verbose=True):
        ...     # your pynative workload
        ...     pass
        >>> scheduler = ms.runtime.lazy_scheduler(window_size=64, verbose=True)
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
    return _LazySchedulerCtx(window_size=window_size, verbose=verbose)


def _normalize_lazy_scheduler_shapes(input_shapes):
    if not isinstance(input_shapes, (list, tuple)):
        raise TypeError(f"For lazy scheduler registration, 'input_shapes' should be list/tuple, got {type(input_shapes)}.")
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
    if not isinstance(input_dtypes, (list, tuple)):
        raise TypeError(f"For lazy scheduler registration, 'input_dtypes' should be list/tuple, got {type(input_dtypes)}.")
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
    cpu_us = Validator.check_positive_float(float(cpu_us), "cpu_us")
    npu_us = Validator.check_positive_float(float(npu_us), "npu_us")
    return PyNativeExecutor_.get_instance().register_lazy_scheduler_op_cost(op_name, shapes, dtypes, cpu_us, npu_us)


def register_lazy_scheduler_op_costs(records, clear=False):
    """
    Batch register LazyScheduler op costs.

    Args:
        records (Union[list, tuple]): Each item should be a dict with keys
            ``op_name``, ``input_shapes``, ``input_dtypes``, ``cpu_us``, ``npu_us``.
        clear (bool): Clear old records before registering.
    """
    if not isinstance(clear, bool):
        raise TypeError(f"For 'register_lazy_scheduler_op_costs', 'clear' should be bool, got {type(clear)}.")
    if clear:
        clear_lazy_scheduler_op_costs()
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"For 'register_lazy_scheduler_op_costs', 'records' should be list/tuple, got {type(records)}.")
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"For 'register_lazy_scheduler_op_costs', record[{idx}] should be dict, got {type(record)}.")
        register_lazy_scheduler_op_cost(record.get("op_name"), record.get("input_shapes"), record.get("input_dtypes"),
                                        record.get("cpu_us"), record.get("npu_us"))


def clear_lazy_scheduler_op_costs():
    """Clear all LazyScheduler op cost records."""
    return PyNativeExecutor_.get_instance().clear_lazy_scheduler_op_costs()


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
