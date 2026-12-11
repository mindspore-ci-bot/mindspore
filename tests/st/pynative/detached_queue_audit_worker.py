# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Subprocess regression: inplace/view construction must never submit pipeline work."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
import threading
import sys
from pathlib import Path
import numpy as np
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.ops.auto_generate.gen_ops_def import inplace_mul
from mindspore.runtime._detached_specialization import capture_template, DetachedBackendPlan

runtime_library = Path(ms.__file__).resolve().parent / 'lib/libmindspore_runtime_pipeline.so'
os.environ['DETACHED_QUEUE_RUNTIME_LIBRARY'] = str(runtime_library)
ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
ms.set_device('Ascend', 0)
audit = ctypes.CDLL(os.environ['DETACHED_QUEUE_AUDIT_LIBRARY'])
audit.detached_audit_allowed_pushes.restype = ctypes.c_uint64
root = Tensor(np.ones((2, 8), np.float32)).to('Ascend')
one = Tensor(np.ones((8,), np.float32)).to('Ascend')
calls = []
reduce_mean = '--reduce-mean' in sys.argv


def workload(x):
    calls.append(1)
    if reduce_mean:
        return ms.ops.ReduceMean(keep_dims=True)(mint.mul(x, x), -1)
    x = mint.clone(x)
    for _ in range(8):
        x = inplace_mul(x, one)
        x = mint.reshape(x, (x.shape[0], 8))
    return mint.mul(x, one)


frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend', dynamic_shape_policy='frontend',
                                     enable_aclgraph=False, enable_reorder=False)
if reduce_mean:
    workload(root).asnumpy()  # Initialize legacy constant inputs outside capture.
    calls.clear()
_, blueprint = capture_template(frontend, workload, root)
values = [Tensor(np.arange(length * 8, dtype=np.float32).reshape(length, 8)).to('Ascend')
          for length in (3, 5, 7, 11, 13, 17)]
ms.runtime.synchronize()
barrier = threading.Barrier(3)


def initialize():
    audit.detached_audit_mark_constructor()
    barrier.wait(timeout=30)


jobs = [blueprint.new_job([list(value.shape)]) for value in values]


def expected(input_tensor):
    data = input_tensor.asnumpy()
    return np.mean(data * data, axis=-1, keepdims=True) if reduce_mean else data


with ThreadPoolExecutor(max_workers=3, initializer=initialize) as executor:
    futures = [executor.submit(job.build) for job in jobs]
    for value in values:
        root.assign_value(value)
        np.testing.assert_array_equal(frontend.replay().asnumpy(), expected(value))
    for future in futures:
        future.result(timeout=30)
plans = [DetachedBackendPlan(job) for job in jobs]
for value, plan in zip(values, plans):
    np.testing.assert_array_equal(plan.replay(value).asnumpy(), expected(value))
    if reduce_mean:
        assert plan.construction_stats['precompiled_frontend_entries'] == 0
assert calls == [1]
assert audit.detached_audit_allowed_pushes() > 0, 'Queue interposition was not active'
print(json.dumps({'status': 'passed', 'plans': len(plans), 'constructor_queue_submissions': 0,
                  'ordinary_queue_submissions': audit.detached_audit_allowed_pushes(), 'python_calls': len(calls)}))
