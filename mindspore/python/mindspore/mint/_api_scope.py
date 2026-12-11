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
"""Internal mint API scope wrapper."""

from functools import wraps
from types import ModuleType
from mindspore._c_expression import PyNativeExecutor_
from mindspore import _lazy_scheduler_state


def _is_wrappable_callable(obj):
    if obj is None or isinstance(obj, (type, ModuleType)):
        return False
    return callable(obj)


def _wrap_callable_with_mint_scope(func):
    """Attribute calls to mint while the calling thread is inside a scheduler scope."""
    if not _is_wrappable_callable(func):
        return func
    if getattr(func, "__ms_mint_scope_wrapped__", False):
        return func

    @wraps(func)
    def _wrapped(*args, **kwargs):
        if (not _lazy_scheduler_state.mint_scope_tracking_enabled or
                not _lazy_scheduler_state.is_mint_scope_tracking_enabled()):
            return func(*args, **kwargs)
        executor = PyNativeExecutor_.get_instance()
        executor.mint_api_scope_enter()
        try:
            return func(*args, **kwargs)
        finally:
            executor.mint_api_scope_exit()

    setattr(_wrapped, "__ms_mint_scope_wrapped__", True)
    return _wrapped


def wrap_exported_callables(module_globals, exported_names):
    """Wrap exported callables to mark mint API invocation scope."""
    if not hasattr(PyNativeExecutor_, "mint_api_scope_enter"):
        return
    for name in exported_names:
        obj = module_globals.get(name)
        if not _is_wrappable_callable(obj):
            continue
        module_globals[name] = _wrap_callable_with_mint_scope(obj)
