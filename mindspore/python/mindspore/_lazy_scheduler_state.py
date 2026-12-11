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

# These process-wide flags are intentionally retained as the fast disabled-path
# check used by every mint call and Python-visible Tensor shape accessor. The
# thread-local depth must also match before capture-only work is performed: a
# capture can release the GIL while another Python thread continues eager work.
mint_scope_tracking_enabled = False
python_shape_guard_capture_enabled = False

_mint_scope_tracking_depth = 0
_python_shape_guard_capture_depth = 0
_thread_state = threading.local()


def current_symint_env():
    """Symbolic shape state is local to the Python capture owner thread."""
    return getattr(_thread_state, "symint_env", None)


def set_symint_env(env):
    previous = current_symint_env()
    _thread_state.symint_env = env
    return previous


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
    thread_depth = getattr(_thread_state, "mint_scope_tracking_depth", 0)
    _thread_state.mint_scope_tracking_depth = thread_depth + 1
    _mint_scope_tracking_depth += 1
    mint_scope_tracking_enabled = True


def exit_mint_scope_tracking():
    """Disable mint API attribution after the outermost matching exit."""
    global _mint_scope_tracking_depth
    global mint_scope_tracking_enabled
    thread_depth = getattr(_thread_state, "mint_scope_tracking_depth", 0)
    if thread_depth == 0:
        return
    _thread_state.mint_scope_tracking_depth = thread_depth - 1
    _mint_scope_tracking_depth -= 1
    mint_scope_tracking_enabled = _mint_scope_tracking_depth > 0


def enter_python_shape_guard_capture():
    """Enable recording of Python-observed tensor extents during capture."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    thread_depth = getattr(_thread_state, "python_shape_guard_capture_depth", 0)
    _thread_state.python_shape_guard_capture_depth = thread_depth + 1
    _python_shape_guard_capture_depth += 1
    python_shape_guard_capture_enabled = True


def exit_python_shape_guard_capture():
    """Disable shape-guard recording after the outermost matching exit."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    thread_depth = getattr(_thread_state, "python_shape_guard_capture_depth", 0)
    if thread_depth == 0:
        return
    _thread_state.python_shape_guard_capture_depth = thread_depth - 1
    _python_shape_guard_capture_depth -= 1
    python_shape_guard_capture_enabled = _python_shape_guard_capture_depth > 0
