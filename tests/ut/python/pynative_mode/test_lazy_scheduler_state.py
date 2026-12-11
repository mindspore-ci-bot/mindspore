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
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import threading

import pytest

from mindspore import _lazy_scheduler_state
from mindspore._c_expression import RuntimeConf
from mindspore.runtime.executor import _LazySchedulerCtx, _LazySchedulerRuntimeConfigManager, lazy_scheduler


def test_empty_replay_key_preserves_signature_without_recursive_construction(monkeypatch):
    """The empty-input shortcut preserves identity and does not inspect nonexistent inputs."""
    import mindspore.runtime.executor as executor_module
    def workload():
        return None

    expected = (id(workload), executor_module._lazy_scheduler_value_signature(()),
                executor_module._lazy_scheduler_value_signature({}))
    def unexpected_signature(_value):
        raise AssertionError('Empty replay inputs should not require recursive signatures')
    monkeypatch.setattr(executor_module, '_lazy_scheduler_value_signature', unexpected_signature)
    assert _LazySchedulerCtx._plan_cache_key(workload, (), {}) == expected
    assert _LazySchedulerCtx._plan_cache_key(lambda: None, (), {}) != expected


def test_nonempty_replay_key_still_tracks_input_metadata():
    """The empty-input shortcut must not bypass shape, dtype or scalar argument keys."""
    class TensorLike:
        shape = (2, 4)
        dtype = 'Float32'
    value = TensorLike()
    def workload(*_args, **_kwargs):
        return None

    first = _LazySchedulerCtx._plan_cache_key(workload, (value,), {'axis': 0})
    value.shape = (4, 2)
    assert _LazySchedulerCtx._plan_cache_key(workload, (value,), {'axis': 0}) != first
    value.shape = (2, 4)
    value.dtype = 'Float16'
    assert _LazySchedulerCtx._plan_cache_key(workload, (value,), {'axis': 0}) != first
    value.dtype = 'Float32'
    assert _LazySchedulerCtx._plan_cache_key(workload, (value,), {'axis': 1}) != first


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
        # Let the test thread re-raise every worker failure.
        except BaseException as error:  # pylint: disable=broad-exception-caught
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


class _FakeReplayHandle:
    """Minimal replay handle for deterministic Python cache-policy tests."""

    def __init__(self, plan_bytes):
        self._plan_bytes = plan_bytes

    def estimated_plan_bytes(self):
        return self._plan_bytes

    @staticmethod
    def aclgraph_stats():
        return {"estimated_pinned_device_bytes": 0}

    @staticmethod
    def estimated_pinned_device_bytes():
        return 0

    @staticmethod
    def timing_stats(_log_summary=False):
        return {"replay_calls": 0, "replay_failures": 0}


def test_lazy_scheduler_footprint_does_not_build_diagnostic_report():
    """Hot cache accounting obtains pinned bytes without allocating a per-operator ACLGraph report."""
    class LightHandle(_FakeReplayHandle):
        @staticmethod
        def estimated_pinned_device_bytes():
            return 32

        @staticmethod
        def aclgraph_stats():
            raise AssertionError("Heavy diagnostic report used for cache accounting")

    scheduler = _LazySchedulerCtx(
        window_size=1, verbose=False, enable_aclgraph=True, enable_reorder=False,
        plan_cache_size=2, plan_cache_budget_mb=1, dynamic_shape_policy="specialize")
    scheduler._replay_handle = LightHandle(128)
    assert scheduler._active_plan_footprint() == {
        "host_bytes": 128, "device_bytes": 32, "output_bytes": 0, "total_bytes": 160}


def test_lazy_scheduler_plan_cache_is_bounded_lru():
    """The controller retains alternating specializations but evicts the least recently used plan."""
    scheduler = _LazySchedulerCtx(
        window_size=4,
        verbose=False,
        enable_aclgraph=False,
        enable_reorder=None,
        plan_cache_size=2,
        plan_cache_budget_mb=1,
        dynamic_shape_policy="specialize",
    )
    def workload(value):
        return value

    for shape_id in range(3):
        scheduler._captured_workload = workload
        scheduler._captured_args = (shape_id,)
        scheduler._captured_output = None
        scheduler._replay_handle = _FakeReplayHandle(128)
        assert scheduler._store_active_plan(("shape", shape_id))

    assert list(scheduler._plan_cache) == [("shape", 1), ("shape", 2)]
    stats = scheduler.timing_stats()
    assert stats["plan_cache_size"] == 2
    assert stats["plan_cache_capacity"] == 2
    assert stats["cache_evictions"] == 1
    assert stats["plan_cache_estimated_bytes"] == 256


@pytest.mark.parametrize('mutable_output', [False, True])
def test_retained_footprint_fast_path_excludes_mutable_output_containers(mutable_output):
    """Only a native-proven stable plan returning one Tensor may skip footprint rescanning."""
    from mindspore import Tensor
    class StableHandle(_FakeReplayHandle):
        def __init__(self):
            super().__init__(128)
            self.queries = 0
        def estimated_plan_bytes(self):
            self.queries += 1
            return self._plan_bytes
        @staticmethod
        def has_stable_replay_footprint():
            return True

    scheduler = _LazySchedulerCtx(window_size=1, verbose=False, enable_aclgraph=False, enable_reorder=False,
                                  plan_cache_size=2, plan_cache_budget_mb=1, dynamic_shape_policy='specialize',
                                  retain_device_buffers=True)
    scheduler._captured_workload = lambda: None
    output = Tensor([1., 2.])
    scheduler._captured_output = [output] if mutable_output else output
    handle = StableHandle()
    scheduler._replay_handle = handle
    assert scheduler._store_active_plan(('shape', 0))
    initial_bytes = scheduler._plan_cache_total_bytes()
    if mutable_output:
        scheduler._captured_output.append(Tensor([3., 4.]))
    for _ in range(3):
        assert scheduler._refresh_plan_footprint(('shape', 0))
    assert handle.queries == (4 if mutable_output else 1)
    assert scheduler._plan_cache_total_bytes() == initial_bytes + (8 if mutable_output else 0)


@pytest.mark.parametrize('oversized', [False, True])
def test_aclgraph_footprint_promotion_accounts_first_replay_allocations(oversized):
    """Promoting a recorded graph must account its allocations before skipping future walks."""
    from mindspore import Tensor

    class GraphHandle(_FakeReplayHandle):
        stable = False
        pinned = 0

        def has_stable_replay_footprint(self):
            return False

        def has_stable_aclgraph_footprint(self):
            return self.stable

        def estimated_pinned_device_bytes(self):
            return self.pinned

    scheduler = _LazySchedulerCtx(window_size=1, verbose=False, enable_aclgraph=True, enable_reorder=False,
                                  plan_cache_size=2, plan_cache_budget_mb=1, dynamic_shape_policy='specialize',
                                  retain_device_buffers=True)
    scheduler._captured_workload = lambda: None
    scheduler._captured_output = Tensor([1., 2.])
    handle = GraphHandle(128)
    scheduler._replay_handle = handle
    key = ('shape', 0)
    assert scheduler._store_active_plan(key)
    handle.pinned = 2 * 1024 * 1024 if oversized else 4096
    handle.stable = True
    assert scheduler._refresh_plan_footprint(key) is (not oversized)
    if oversized:
        assert key not in scheduler._plan_cache
        assert scheduler.timing_stats()['cache_budget_rejections'] == 1
    else:
        assert scheduler._plan_cache[key]['footprint_stable']
        assert scheduler._plan_cache[key]['footprint']['device_bytes'] == 4096
        assert scheduler._plan_cache_total_bytes() == 128 + 4096 + 8


def test_lazy_scheduler_rejects_single_plan_larger_than_footprint_budget():
    """The newest plan must not make the supposedly bounded cache exceed its byte budget."""
    scheduler = _LazySchedulerCtx(
        window_size=4,
        verbose=False,
        enable_aclgraph=False,
        enable_reorder=None,
        plan_cache_size=2,
        plan_cache_budget_mb=1,
        dynamic_shape_policy="specialize",
    )
    scheduler._captured_workload = lambda value: value
    scheduler._captured_args = (0,)
    scheduler._captured_output = None
    scheduler._replay_handle = _FakeReplayHandle(2 * 1024 * 1024)

    assert not scheduler._store_active_plan(("oversized", 0))
    stats = scheduler.timing_stats()
    assert stats["plan_cache_size"] == 0
    assert stats["plan_cache_estimated_bytes"] == 0
    assert stats["plan_cache_peak_bytes"] == 0
    assert stats["cache_budget_rejections"] == 1


@pytest.mark.parametrize(
    "kwargs, error_type",
    [
        ({"enable_aclgraph": 1}, TypeError),
        ({"enable_reorder": "yes"}, TypeError),
        ({"plan_cache_size": 0}, ValueError),
        ({"plan_cache_budget_mb": 0}, ValueError),
        ({"dynamic_shape_policy": "guess"}, ValueError),
        ({"replay_level": 1}, TypeError),
        ({"replay_level": "python"}, ValueError),
        ({"replay_level": "frontend", "enable_aclgraph": True}, ValueError),
        ({"retain_device_buffers": 1}, TypeError),
        ({"retain_device_buffers": True}, ValueError),
        ({"retain_device_buffers": True, "dynamic_shape_policy": "specialize", "replay_level": "frontend"},
         ValueError),
        ({"retain_device_buffers": True, "dynamic_shape_policy": "specialize", "enable_symint": True,
          "enable_reorder": False}, ValueError),
        ({"reorder_order": []}, ValueError),
        ({"reorder_order": [True]}, TypeError),
        ({"reorder_order": [0, 0]}, ValueError),
        ({"reorder_order": [0, 1]}, ValueError),
        ({"device_dispatch": True}, TypeError),
        ({"device_dispatch": "guess"}, ValueError),
        ({"device_dispatch": "inline"}, ValueError),
        ({"device_dispatch": "streamed"}, ValueError),
    ],
)
def test_lazy_scheduler_validates_new_cache_and_lowering_options(kwargs, error_type):
    """Invalid public cache/lowering options fail before changing runtime state."""
    with pytest.raises(error_type):
        lazy_scheduler(**kwargs)
