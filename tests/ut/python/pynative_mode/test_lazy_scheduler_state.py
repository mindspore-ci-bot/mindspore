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
"""Unit tests for LazyScheduler's Python-side process and thread state."""

import threading

import pytest

import mindspore as ms
from mindspore import _lazy_scheduler_state, mint
from mindspore._c_expression import PyNativeExecutor_, RuntimeConf
from mindspore.common.generator import Generator
from mindspore.runtime import executor as runtime_executor
from mindspore.runtime.executor import _LazySchedulerRuntimeConfigManager


def _assert_local_state_disabled():
    assert not _lazy_scheduler_state.is_mint_scope_tracking_enabled()
    assert not _lazy_scheduler_state.is_python_shape_guard_capture_enabled()


def test_lazy_scheduler_capture_flags_are_thread_local():
    """A capture's process-wide fast flags must not enable capture behavior on another thread."""
    original_mint_add = mint.add
    original_mint_silu = mint.nn.functional.silu
    original_generator_step = Generator._step
    original_tensor_value_accessors = (
        ms.Tensor.nbytes, ms.Tensor.numel, ms.Tensor._item, ms.Tensor.asnumpy,
        ms.Tensor._tolist, ms.Tensor.get_bytes, ms.Tensor.strides, ms.Tensor.is_contiguous,
        ms.Tensor.stride, ms.Tensor.storage_offset, ms.Tensor.__repr__, ms.Tensor.__getstate__,
        ms.Tensor._data_ptr, ms.Tensor.data_ptr
    )
    entered = threading.Event()
    release = threading.Event()
    errors = []

    def worker():
        _lazy_scheduler_state.enter_mint_scope_tracking()
        _lazy_scheduler_state.enter_python_shape_guard_capture()
        try:
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("test thread did not release the worker")
        except BaseException as error:  # Propagate worker failures to the test thread.
            errors.append(error)
        finally:
            _lazy_scheduler_state.exit_python_shape_guard_capture()
            _lazy_scheduler_state.exit_mint_scope_tracking()

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(timeout=10)
    try:
        assert _lazy_scheduler_state.mint_scope_tracking_enabled
        assert _lazy_scheduler_state.python_shape_guard_capture_enabled
        if _lazy_scheduler_state.is_lazy_scheduler_available():
            assert mint.add is not original_mint_add
            assert mint.nn.functional.silu is not original_mint_silu
            assert Generator._step is not original_generator_step
            assert (ms.Tensor.nbytes, ms.Tensor.numel, ms.Tensor._item, ms.Tensor.asnumpy,
                    ms.Tensor._tolist, ms.Tensor.get_bytes, ms.Tensor.strides, ms.Tensor.is_contiguous,
                    ms.Tensor.stride, ms.Tensor.storage_offset, ms.Tensor.__repr__, ms.Tensor.__getstate__,
                    ms.Tensor._data_ptr, ms.Tensor.data_ptr) != original_tensor_value_accessors
        _assert_local_state_disabled()
        # Unmatched exits in this thread must not decrement the worker's
        # aggregate depths.
        _lazy_scheduler_state.exit_mint_scope_tracking()
        _lazy_scheduler_state.exit_python_shape_guard_capture()
        assert _lazy_scheduler_state.mint_scope_tracking_enabled
        assert _lazy_scheduler_state.python_shape_guard_capture_enabled
    finally:
        release.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    if errors:
        raise errors[0]
    assert not _lazy_scheduler_state.mint_scope_tracking_enabled
    assert not _lazy_scheduler_state.python_shape_guard_capture_enabled
    assert mint.add is original_mint_add
    assert mint.nn.functional.silu is original_mint_silu
    assert Generator._step is original_generator_step
    assert (ms.Tensor.nbytes, ms.Tensor.numel, ms.Tensor._item, ms.Tensor.asnumpy,
            ms.Tensor._tolist, ms.Tensor.get_bytes, ms.Tensor.strides, ms.Tensor.is_contiguous,
            ms.Tensor.stride, ms.Tensor.storage_offset, ms.Tensor.__repr__, ms.Tensor.__getstate__,
            ms.Tensor._data_ptr, ms.Tensor.data_ptr) == original_tensor_value_accessors
    _assert_local_state_disabled()


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_capture_state_transitions_are_serialized(monkeypatch):
    """Process-wide guard installation must complete before another transition starts."""
    install_started = threading.Event()
    release_install = threading.Event()
    errors = []

    def blocking_install():
        install_started.set()
        if not release_install.wait(timeout=10):
            raise TimeoutError("test did not release guard installation")

    monkeypatch.setattr(_lazy_scheduler_state, "_enable_python_capture_guards", blocking_install)
    monkeypatch.setattr(_lazy_scheduler_state, "_disable_python_capture_guards", lambda: None)

    def worker():
        try:
            _lazy_scheduler_state.enter_python_shape_guard_capture()
            _lazy_scheduler_state.exit_python_shape_guard_capture()
        except BaseException as error:  # Propagate worker failures to the test thread.
            errors.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    lock_was_free_during_install = None
    try:
        assert install_started.wait(timeout=10)
        lock_was_free_during_install = _lazy_scheduler_state._state_lock.acquire(blocking=False)
        if lock_was_free_during_install:
            _lazy_scheduler_state._state_lock.release()
    finally:
        release_install.set()
        thread.join(timeout=10)

    assert not thread.is_alive()
    if errors:
        raise errors[0]
    assert not lock_was_free_during_install
    _assert_local_state_disabled()


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_capture_guards_preserve_external_monkeypatches():
    """Temporary capture guards must not permanently overwrite external method customizations."""
    original_numel = ms.Tensor.numel
    original_generator_step = Generator._step

    def custom_numel(tensor):
        return original_numel(tensor)

    def custom_generator_step(generator, step):
        return original_generator_step(generator, step)

    capture_entered = False
    try:
        ms.Tensor.numel = custom_numel
        _lazy_scheduler_state.enter_python_shape_guard_capture()
        capture_entered = True
        assert ms.Tensor.numel is not custom_numel

        # A customization installed while capture is active is newer than the
        # temporary guard and must also survive guard cleanup.
        Generator._step = custom_generator_step
        _lazy_scheduler_state.exit_python_shape_guard_capture()
        capture_entered = False
        assert ms.Tensor.numel is custom_numel
        assert Generator._step is custom_generator_step
    finally:
        if capture_entered:
            _lazy_scheduler_state.exit_python_shape_guard_capture()
        ms.Tensor.numel = original_numel
        Generator._step = original_generator_step


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_runtime_config_handles_out_of_order_scope_exit():
    """An older overlapping scope exiting first must leave the newer scope's configuration active."""
    runtime_conf = RuntimeConf.get_instance()
    baseline = (
        runtime_conf.get_pynative_lazy_scheduler_window_size(),
        runtime_conf.get_pynative_lazy_scheduler_verbose(),
    )
    first = _LazySchedulerRuntimeConfigManager.enter(7, False)
    second = _LazySchedulerRuntimeConfigManager.enter(11, True)
    try:
        _LazySchedulerRuntimeConfigManager.exit(first)
        assert runtime_conf.get_pynative_lazy_scheduler_window_size() == 11
        assert runtime_conf.get_pynative_lazy_scheduler_verbose()
    finally:
        _LazySchedulerRuntimeConfigManager.exit(first)
        _LazySchedulerRuntimeConfigManager.exit(second)

    restored = (
        runtime_conf.get_pynative_lazy_scheduler_window_size(),
        runtime_conf.get_pynative_lazy_scheduler_verbose(),
    )
    assert restored == baseline


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_scope_snapshots_runtime_config_atomically(monkeypatch):
    """Each thread must snapshot its own RuntimeConf values when entering C++."""
    snapshot_started = threading.Event()
    release_snapshot = threading.Event()
    snapshot = []
    errors = []

    class FakeExecutor:
        @staticmethod
        def lazy_scheduler_scope_enter(_):
            snapshot_started.set()
            if not release_snapshot.wait(timeout=10):
                raise TimeoutError("test did not release the configuration snapshot")
            runtime_conf = RuntimeConf.get_instance()
            snapshot.append((
                runtime_conf.get_pynative_lazy_scheduler_window_size(),
                runtime_conf.get_pynative_lazy_scheduler_verbose(),
            ))

        @staticmethod
        def lazy_scheduler_scope_exit(_):
            return None

    class FakePyNativeExecutor:
        @staticmethod
        def get_instance():
            return FakeExecutor()

    monkeypatch.setattr(runtime_executor, "PyNativeExecutor_", FakePyNativeExecutor)
    monkeypatch.setattr(_lazy_scheduler_state, "enter_mint_scope_tracking", lambda: None)
    monkeypatch.setattr(_lazy_scheduler_state, "exit_mint_scope_tracking", lambda: None)

    def run_scope():
        try:
            with runtime_executor._LazySchedulerCtx(7, False):
                pass
        except BaseException as error:  # Propagate worker failures to the test thread.
            errors.append(error)

    thread = threading.Thread(target=run_scope)
    thread.start()
    lock_was_free_during_snapshot = None
    try:
        assert snapshot_started.wait(timeout=10)
        lock_was_free_during_snapshot = _LazySchedulerRuntimeConfigManager._lock.acquire(blocking=False)
        if lock_was_free_during_snapshot:
            _LazySchedulerRuntimeConfigManager._lock.release()
    finally:
        release_snapshot.set()
        thread.join(timeout=10)

    assert not thread.is_alive()
    if errors:
        raise errors[0]
    assert not lock_was_free_during_snapshot
    assert snapshot == [(7, False)]


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_replay_handle_enforces_capture_owner():
    """A replay handle must reject reentry and must not let another thread close its capture."""
    executor = PyNativeExecutor_.get_instance()
    handle = executor.create_lazy_scheduler_replay_handle()
    handle.begin_capture()
    try:
        with pytest.raises(RuntimeError, match="already active"):
            handle.begin_capture()

        competing_handle = executor.create_lazy_scheduler_replay_handle()
        with pytest.raises(RuntimeError, match="Concurrent LazyScheduler captures"):
            competing_handle.begin_capture()
        competing_handle.cancel_capture()

        # Cancelling a handle whose begin failed must not cancel the owner.
        probe_handle = executor.create_lazy_scheduler_replay_handle()
        with pytest.raises(RuntimeError, match="Concurrent LazyScheduler captures"):
            probe_handle.begin_capture()
        probe_handle.cancel_capture()

        errors = []

        def finish_from_non_owner():
            try:
                handle.finish_capture(None)
            except BaseException as error:  # Propagate the expected binding error to the owner thread.
                errors.append(error)

        thread = threading.Thread(target=finish_from_non_owner)
        thread.start()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert len(errors) == 1
        assert "same thread" in str(errors[0])
    finally:
        handle.cancel_capture()

    # The rejected close must not leave the process-global capture owner stuck.
    next_handle = executor.create_lazy_scheduler_replay_handle()
    next_handle.begin_capture()
    next_handle.cancel_capture()


@pytest.mark.skipif(not _lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires MindSpore built with ENABLE_LAZY_SCHEDULER=ON")
def test_lazy_scheduler_explicit_api_rejects_context_scope_nesting():
    """Explicit replay must not bypass tasks buffered by an enclosing reorder scope."""
    scheduler = ms.runtime.lazy_scheduler(window_size=4)
    with scheduler:
        with pytest.raises(RuntimeError, match="explicit capture cannot run inside"):
            scheduler.capture(lambda: None)
        with pytest.raises(RuntimeError, match="explicit replay cannot run inside"):
            scheduler.replay()


@pytest.mark.skipif(_lazy_scheduler_state.is_lazy_scheduler_available(),
                    reason="requires a build without ENABLE_LAZY_SCHEDULER")
def test_lazy_scheduler_disabled_build_reports_unavailable():
    """A feature-disabled build must keep the Python state and API probe inactive."""
    assert not _lazy_scheduler_state.is_lazy_scheduler_available()
    with pytest.raises(RuntimeError, match="ENABLE_LAZY_SCHEDULER=ON"):
        ms.runtime.lazy_scheduler()
    with pytest.raises(RuntimeError, match="ENABLE_LAZY_SCHEDULER=ON"):
        ms.runtime.clear_lazy_scheduler_op_costs()


def test_lazy_scheduler_cost_batch_validates_before_clear(monkeypatch):
    """A malformed replacement batch must leave the existing registry untouched."""
    clear_calls = []
    monkeypatch.setattr(runtime_executor, "_check_lazy_scheduler_available", lambda _: None)
    monkeypatch.setattr(runtime_executor, "clear_lazy_scheduler_op_costs", lambda: clear_calls.append(True))
    records = [
        {
            "op_name": "AddExt",
            "input_shapes": [[2, 2], [2, 2]],
            "input_dtypes": ["Float32", "Float32"],
            "cpu_us": 2.0,
            "npu_us": 3.0,
        },
        {
            "op_name": "Mul",
            "input_shapes": [[2, 2]],
            "input_dtypes": ["Float32"],
            "cpu_us": float("inf"),
            "npu_us": 3.0,
        },
    ]

    with pytest.raises(ValueError, match="legal value"):
        runtime_executor.register_lazy_scheduler_op_costs(records, clear=True)
    assert not clear_calls

    records[1]["cpu_us"] = 2.0
    records[1]["input_shapes"] = [[1 << 80]]
    with pytest.raises(ValueError, match="int64 range"):
        runtime_executor.register_lazy_scheduler_op_costs(records, clear=True)
    assert not clear_calls
