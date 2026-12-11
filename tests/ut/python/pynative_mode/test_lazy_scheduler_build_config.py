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
"""Availability checks for wheels built with and without ENABLE_DYGE."""

import pytest

from mindspore import _c_expression
from mindspore.mint import _api_scope
from mindspore.runtime import executor
from mindspore.runtime import _detached_specialization


@pytest.mark.parametrize("invoke", [
    executor.lazy_scheduler,
    lambda: executor.register_lazy_scheduler_op_cost("Add", [[2], [2]], ["Float32", "Float32"], 1.0, 1.0),
    lambda: executor.register_lazy_scheduler_op_costs([]),
    executor.clear_lazy_scheduler_op_costs,
    lambda: executor.register_lazy_scheduler_aclgraph_cost(1.0),
    executor.clear_lazy_scheduler_aclgraph_cost,
    lambda: _detached_specialization.capture_template(None, lambda: None),
])
def test_scheduler_unavailable_error(monkeypatch, invoke):
    """Missing native support must report the build option before accessing any scheduler state."""
    monkeypatch.setattr(executor, "PyNativeExecutor_", object())
    with pytest.raises(RuntimeError, match="ENABLE_DYGE=ON"):
        invoke()


def test_disabled_mint_scope_preserves_callable(monkeypatch):
    """Disabled builds avoid adding a scheduler wrapper to ordinary mint calls."""
    monkeypatch.setattr(_api_scope, "PyNativeExecutor_", object())

    def original(value):
        return value

    exported = {"original": original}
    _api_scope.wrap_exported_callables(exported, ["original"])
    assert exported["original"] is original


def test_native_scheduler_bindings_match_build():
    """A disabled wheel imports normally and does not expose partial native scheduler APIs."""
    enabled = hasattr(_c_expression.PyNativeExecutor_, "create_lazy_scheduler_replay_handle")
    assert hasattr(_c_expression, "LazySchedulerReplayHandle_") == enabled
    assert hasattr(_c_expression, "ReplaySymIntExpr_") == enabled
    assert hasattr(_c_expression, "DetachedFrontendTemplate") == enabled
    assert hasattr(_c_expression.RuntimeConf, "set_pynative_lazy_scheduler_enabled") == enabled
    if enabled:
        assert executor.lazy_scheduler() is not None
    else:
        with pytest.raises(RuntimeError, match="ENABLE_DYGE=ON"):
            executor.lazy_scheduler()
