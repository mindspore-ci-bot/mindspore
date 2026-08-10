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

mint_scope_tracking_enabled = False
python_shape_guard_capture_enabled = False

_mint_scope_tracking_depth = 0
_python_shape_guard_capture_depth = 0


def enter_mint_scope_tracking():
    """Enable mint API attribution until the matching exit."""
    global _mint_scope_tracking_depth
    global mint_scope_tracking_enabled
    _mint_scope_tracking_depth += 1
    mint_scope_tracking_enabled = True


def exit_mint_scope_tracking():
    """Disable mint API attribution after the outermost matching exit."""
    global _mint_scope_tracking_depth
    global mint_scope_tracking_enabled
    if _mint_scope_tracking_depth > 0:
        _mint_scope_tracking_depth -= 1
    mint_scope_tracking_enabled = _mint_scope_tracking_depth > 0


def enter_python_shape_guard_capture():
    """Enable recording of Python-observed tensor extents during capture."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    _python_shape_guard_capture_depth += 1
    python_shape_guard_capture_enabled = True


def exit_python_shape_guard_capture():
    """Disable shape-guard recording after the outermost matching exit."""
    global _python_shape_guard_capture_depth
    global python_shape_guard_capture_enabled
    if _python_shape_guard_capture_depth > 0:
        _python_shape_guard_capture_depth -= 1
    python_shape_guard_capture_enabled = _python_shape_guard_capture_depth > 0
