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
"""Construct shape-specialized backend plans outside the execution pipeline.

The caller owns the bounded executor/cache. Keep tickets alive on the Python
owner until workers finish; publish/replay on that same owner. Unsupported
constructors reject explicitly, allowing callers to retain ordinary Frontend.
"""

from mindspore import _c_expression
from mindspore.runtime.executor import _require_lazy_scheduler


def capture_template(frontend, workload, *args, **kwargs):
    """Capture once, optionally saving an independent task-construction template."""
    _require_lazy_scheduler()
    # The build guard above checks availability of these optional native bindings.
    # pylint: disable=c-extension-no-member
    previous = _c_expression.set_detached_frontend_capture(True)
    try:
        output = frontend.capture(workload, *args, **kwargs)
    finally:
        _c_expression.set_detached_frontend_capture(previous)
    # This internal bridge shares the capture controller's native handle.
    # pylint: disable-next=protected-access
    template = _c_expression.DetachedFrontendTemplate.from_handle(frontend._replay_handle)
    return output, template


class DetachedBackendPlan:
    """Owner-thread wrapper for a constructed plan; never calls Python workload."""

    def __init__(self, job):
        self.handle, self.inputs, self.outputs = job.publish()
        self.shapes = tuple(tuple(value.shape) for value in self.inputs)
        self.dtypes = tuple(value.dtype for value in self.inputs)
        self.construction_stats = job.stats()

    def replay(self, *inputs):
        """Bind fresh values only when the complete concrete signature matches."""
        if (len(inputs) != len(self.inputs) or tuple(tuple(value.shape) for value in inputs) != self.shapes
                or tuple(value.dtype for value in inputs) != self.dtypes):
            raise ValueError('Detached Backend plan input shape/dtype mismatch')
        if any(not value.is_contiguous() or value.storage_offset() != 0 for value in inputs):
            raise ValueError('Detached prototype requires contiguous, zero-offset inputs')
        for target, source in zip(self.inputs, inputs):
            target.assign_value(source)
        if not self.handle.replay():
            raise RuntimeError('Detached Backend replay rejected: ' + self.handle.last_invalid_reason())
        return self.outputs[0] if len(self.outputs) == 1 else self.outputs
