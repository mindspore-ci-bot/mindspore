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
import inspect
from mindspore._c_expression import RuntimeConf, PyNativeExecutor_
from mindspore.runtime.thread_bind_core import _get_cpu_affinity_strategy, _validate_affinity_cpu_list, \
    _validate_module_cpu_index, _adapt_to_dict
from mindspore._checkparam import args_type_check
from mindspore import _checkparam as Validator
from mindspore import log as logger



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
        self._prev_state = None
        self._scope_key = ""
        self._captured_workload = None
        self._captured_args = ()
        self._captured_kwargs = {}
        self._captured_output = None
        self._replay_handle = PyNativeExecutor_.get_instance().create_lazy_scheduler_replay_handle()

    def __enter__(self):
        runtime_conf = RuntimeConf.get_instance()
        self._prev_state = (
            runtime_conf.get_pynative_lazy_scheduler_enabled(),
            runtime_conf.get_pynative_lazy_scheduler_window_size(),
            runtime_conf.get_pynative_lazy_scheduler_verbose(),
        )
        self._scope_key = _build_lazy_scheduler_scope_key()
        runtime_conf.set_pynative_lazy_scheduler_enabled(True)
        runtime_conf.set_pynative_lazy_scheduler_window_size(self._window_size)
        runtime_conf.set_pynative_lazy_scheduler_verbose(self._verbose)
        PyNativeExecutor_.get_instance().lazy_scheduler_scope_enter(self._scope_key)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev_state is None:
            return False
        runtime_conf = RuntimeConf.get_instance()
        try:
            PyNativeExecutor_.get_instance().lazy_scheduler_scope_exit(self._scope_key)
        finally:
            runtime_conf.set_pynative_lazy_scheduler_enabled(self._prev_state[0])
            runtime_conf.set_pynative_lazy_scheduler_window_size(self._prev_state[1])
            runtime_conf.set_pynative_lazy_scheduler_verbose(self._prev_state[2])
            self._prev_state = None
            self._scope_key = ""
        return False

    def capture(self, workload, *static_args, **static_kwargs):
        """Capture a replayable lazy-scheduler queue for one callable invocation."""
        if not callable(workload):
            raise TypeError(
                f"For 'lazy_scheduler.capture', 'workload' should be callable, but got {type(workload)}."
            )
        self._captured_workload = workload
        self._captured_args = static_args
        self._captured_kwargs = static_kwargs
        self._captured_output = None
        self._replay_handle.begin_capture(static_args, static_kwargs)
        try:
            with self:
                output = workload(*static_args, **static_kwargs)
        except Exception:
            self._replay_handle.cancel_capture()
            raise
        self._captured_output = output
        self._replay_handle.finish_capture(output)
        if self._replay_handle.requires_backend_replay() and not self._replay_handle.is_replayable():
            reason = self._replay_handle.last_invalid_reason()
            raise RuntimeError(
                "LazyScheduler explicit capture requires a reusable Ascend backend replay queue"
                + (f": {reason}" if reason else ".")
            )
        if self._verbose and not self._replay_handle.is_replayable():
            reason = self._replay_handle.last_invalid_reason()
            if reason:
                logger.info("LazyScheduler explicit capture finished without replay support: %s", reason)
        return self._captured_output

    def replay(self):
        """Replay a captured lazy-scheduler queue or fall back to normal Python execution."""
        if self._captured_workload is None:
            raise RuntimeError("The 'lazy_scheduler.replay' can only be called after 'capture'.")
        if self._replay_handle.requires_backend_replay():
            if not self._replay_handle.is_replayable():
                reason = self._replay_handle.last_invalid_reason()
                raise RuntimeError(
                    "LazyScheduler explicit replay requires a valid Ascend backend replay queue"
                    + (f": {reason}" if reason else ".")
                )
            if self._replay_handle.replay():
                return self._captured_output
            reason = self._replay_handle.last_invalid_reason()
            raise RuntimeError(
                "LazyScheduler explicit replay requires a valid Ascend backend replay queue"
                + (f": {reason}" if reason else ".")
            )
        if self._replay_handle.is_replayable():
            if self._replay_handle.replay():
                return self._captured_output
        if self._verbose:
            reason = self._replay_handle.last_invalid_reason()
            if reason:
                logger.info("LazyScheduler explicit replay falls back to Python workload: %s", reason)
        output = self._captured_workload(*self._captured_args, **self._captured_kwargs)
        if self._captured_output is None:
            self._captured_output = output
        elif not self._replay_handle.update_fallback_output(output):
            self._captured_output = output
        return self._captured_output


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
