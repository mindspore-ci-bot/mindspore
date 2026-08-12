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
"""Internal mint API scope wrapper used by LazyScheduler."""

from functools import wraps
from types import ModuleType
from mindspore._c_expression import PyNativeExecutor_
from mindspore import _lazy_scheduler_state


def _is_wrappable_callable(obj):
    if obj is None or isinstance(obj, (type, ModuleType)):
        return False
    return callable(obj)


def _wrap_callable_with_mint_scope(func):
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


def install_exported_callables(module_globals, exported_names):
    """Install temporary mint scope wrappers and return their original bindings."""
    installed = {}
    try:
        for name in exported_names:
            obj = module_globals.get(name)
            if not _is_wrappable_callable(obj):
                continue
            wrapped = _wrap_callable_with_mint_scope(obj)
            if wrapped is obj:
                continue
            module_globals[name] = wrapped
            installed[name] = (obj, wrapped)
    except BaseException:
        restore_exported_callables(module_globals, installed)
        raise
    return installed


def restore_exported_callables(module_globals, installed):
    """Restore bindings installed by :func:`install_exported_callables`."""
    for name, (original, wrapped) in installed.items():
        if module_globals.get(name) is wrapped:
            module_globals[name] = original


def install_mint_exported_callables(mint_module):
    """Install wrappers on the public mint module surfaces used by eager workloads."""
    modules = [mint_module]
    for name in ("nn", "functional", "linalg", "special", "distributed"):
        module = getattr(mint_module, name, None)
        if isinstance(module, ModuleType):
            modules.append(module)
    nn_module = getattr(mint_module, "nn", None)
    nn_functional = getattr(nn_module, "functional", None)
    if isinstance(nn_functional, ModuleType):
        modules.append(nn_functional)

    installed_modules = []
    visited = set()
    try:
        for module in modules:
            if id(module) in visited:
                continue
            visited.add(id(module))
            installed = install_exported_callables(module.__dict__, getattr(module, "__all__", ()))
            if installed:
                installed_modules.append((module.__dict__, installed))
    except BaseException:
        restore_mint_exported_callables(installed_modules)
        raise
    return installed_modules


def restore_mint_exported_callables(installed_modules):
    """Restore all public mint module bindings installed for one active scope."""
    for module_globals, installed in reversed(installed_modules):
        restore_exported_callables(module_globals, installed)
