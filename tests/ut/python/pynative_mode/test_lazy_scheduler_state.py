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

from mindspore import _lazy_scheduler_state
from mindspore._c_expression import RuntimeConf
from mindspore.runtime.executor import _LazySchedulerRuntimeConfigManager


def _assert_local_state_disabled():
    assert not _lazy_scheduler_state.is_mint_scope_tracking_enabled()
    assert not _lazy_scheduler_state.is_python_shape_guard_capture_enabled()


def test_lazy_scheduler_capture_flags_are_thread_local():
    """A capture's process-wide fast flags must not enable capture behavior on another thread."""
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
    _assert_local_state_disabled()


def test_lazy_scheduler_runtime_config_handles_out_of_order_scope_exit():
    """An older overlapping scope exiting first must leave the newer scope's configuration active."""
    runtime_conf = RuntimeConf.get_instance()
    baseline = (
        runtime_conf.get_pynative_lazy_scheduler_enabled(),
        runtime_conf.get_pynative_lazy_scheduler_window_size(),
        runtime_conf.get_pynative_lazy_scheduler_verbose(),
    )
    first = _LazySchedulerRuntimeConfigManager.enter(7, False)
    second = _LazySchedulerRuntimeConfigManager.enter(11, True)
    try:
        _LazySchedulerRuntimeConfigManager.exit(first)
        assert runtime_conf.get_pynative_lazy_scheduler_enabled()
        assert runtime_conf.get_pynative_lazy_scheduler_window_size() == 11
        assert runtime_conf.get_pynative_lazy_scheduler_verbose()
    finally:
        _LazySchedulerRuntimeConfigManager.exit(first)
        _LazySchedulerRuntimeConfigManager.exit(second)

    restored = (
        runtime_conf.get_pynative_lazy_scheduler_enabled(),
        runtime_conf.get_pynative_lazy_scheduler_window_size(),
        runtime_conf.get_pynative_lazy_scheduler_verbose(),
    )
    assert restored == baseline
