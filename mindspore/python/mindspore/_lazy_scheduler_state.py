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
"""Small, dependency-free state shared by LazyScheduler Python entry points."""

import threading
from mindspore._c_expression import PyNativeExecutor_


_lazy_scheduler_available = hasattr(PyNativeExecutor_, "record_lazy_scheduler_python_shape_guard")

# These process-wide flags are intentionally retained as the fast disabled-path
# check used by every mint call and Python-visible Tensor shape accessor. The
# thread-local depth must also match before capture-only work is performed: a
# capture can release the GIL while another Python thread continues eager work.
mint_scope_tracking_enabled = False
python_shape_guard_capture_enabled = False

_mint_scope_tracking_depth = 0
_python_shape_guard_capture_depth = 0
_thread_state = threading.local()
_state_lock = threading.RLock()
_mint_scope_wrappers = None
_generator_step_guard = None


def is_lazy_scheduler_available():
    """Return whether this MindSpore build includes LazyScheduler."""
    return _lazy_scheduler_available


def is_mint_scope_tracking_enabled():
    """Return whether mint API attribution is enabled for this thread."""
    return mint_scope_tracking_enabled and getattr(_thread_state, "mint_scope_tracking_depth", 0) > 0


def is_python_shape_guard_capture_enabled():
    """Return whether Python-visible shape guards are captured on this thread."""
    return (python_shape_guard_capture_enabled and
            getattr(_thread_state, "python_shape_guard_capture_depth", 0) > 0)


def enter_mint_scope_tracking():
    """Enable mint API attribution until the matching exit."""
    global _mint_scope_tracking_depth
    global mint_scope_tracking_enabled
    global _mint_scope_wrappers
    with _state_lock:
        thread_depth = getattr(_thread_state, "mint_scope_tracking_depth", 0)
        enable_wrappers = _lazy_scheduler_available and _mint_scope_tracking_depth == 0
        _thread_state.mint_scope_tracking_depth = thread_depth + 1
        _mint_scope_tracking_depth += 1
        mint_scope_tracking_enabled = True
        try:
            if enable_wrappers:
                import mindspore.mint as mint
                from mindspore.mint._lazy_scheduler_api_scope import install_mint_exported_callables
                _mint_scope_wrappers = install_mint_exported_callables(mint)
        except BaseException:
            _thread_state.mint_scope_tracking_depth = thread_depth
            _mint_scope_tracking_depth -= 1
            mint_scope_tracking_enabled = _mint_scope_tracking_depth > 0
            _mint_scope_wrappers = None
            raise


def exit_mint_scope_tracking():
    """Disable mint API attribution after the outermost matching exit."""
    global _mint_scope_tracking_depth
    global mint_scope_tracking_enabled
    global _mint_scope_wrappers
    with _state_lock:
        thread_depth = getattr(_thread_state, "mint_scope_tracking_depth", 0)
        if thread_depth == 0:
            return
        _thread_state.mint_scope_tracking_depth = thread_depth - 1
        _mint_scope_tracking_depth -= 1
        mint_scope_tracking_enabled = _mint_scope_tracking_depth > 0
        if not mint_scope_tracking_enabled and _mint_scope_wrappers is not None:
            installed_modules = _mint_scope_wrappers
            _mint_scope_wrappers = None
            from mindspore.mint._lazy_scheduler_api_scope import restore_mint_exported_callables
            restore_mint_exported_callables(installed_modules)


def _enable_python_capture_guards():
    """Install temporary guards for Python observations and state changes."""
    global _generator_step_guard
    from mindspore.common.tensor import _enable_lazy_scheduler_shape_guards
    from mindspore.common.generator import Generator

    _enable_lazy_scheduler_shape_guards()
    try:
        original_step = Generator._step

        def guarded_step(generator, step):
            if (python_shape_guard_capture_enabled and
                    is_python_shape_guard_capture_enabled()):
                PyNativeExecutor_.get_instance().mark_lazy_scheduler_replay_unsupported(
                    "Python Generator state advancement cannot be replayed"
                )
            return original_step(generator, step)

        Generator._step = guarded_step
        _generator_step_guard = (Generator, original_step, guarded_step)
    except BaseException:
        from mindspore.common.tensor import _disable_lazy_scheduler_shape_guards
        _disable_lazy_scheduler_shape_guards()
        raise


def _disable_python_capture_guards():
    """Restore exact eager Python behavior after the outermost capture."""
    global _generator_step_guard
    try:
        if _generator_step_guard is not None:
            guard = _generator_step_guard
            _generator_step_guard = None
            generator_type, original_step, guarded_step = guard  # pylint: disable=unpacking-non-sequence
            if generator_type._step is guarded_step:
                generator_type._step = original_step
    finally:
        from mindspore.common.tensor import _disable_lazy_scheduler_shape_guards
        _disable_lazy_scheduler_shape_guards()


def enter_python_shape_guard_capture():
    """Enable recording of Python-observed tensor extents during capture."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    with _state_lock:
        thread_depth = getattr(_thread_state, "python_shape_guard_capture_depth", 0)
        enable_guards = _lazy_scheduler_available and _python_shape_guard_capture_depth == 0
        _thread_state.python_shape_guard_capture_depth = thread_depth + 1
        _python_shape_guard_capture_depth += 1
        python_shape_guard_capture_enabled = True
        try:
            if enable_guards:
                _enable_python_capture_guards()
        except BaseException:
            _thread_state.python_shape_guard_capture_depth = thread_depth
            _python_shape_guard_capture_depth -= 1
            python_shape_guard_capture_enabled = _python_shape_guard_capture_depth > 0
            raise


def exit_python_shape_guard_capture():
    """Disable shape-guard recording after the outermost matching exit."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    with _state_lock:
        thread_depth = getattr(_thread_state, "python_shape_guard_capture_depth", 0)
        if thread_depth == 0:
            return
        _thread_state.python_shape_guard_capture_depth = thread_depth - 1
        _python_shape_guard_capture_depth -= 1
        python_shape_guard_capture_enabled = _python_shape_guard_capture_depth > 0
        if _lazy_scheduler_available and not python_shape_guard_capture_enabled:
            _disable_python_capture_guards()
