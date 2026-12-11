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
"""Independent construction must neither rerun Python nor mutate live promises."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import subprocess
import sys
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.runtime._detached_specialization import capture_template, DetachedBackendPlan
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_detached_shape_constructor_and_replay():
    """
    Feature: Isolated Frontend template specialization.
    Description: Build without another forward, then replay new values/shapes.
    Expectation: Exact outputs, one Python call, source Frontend unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    calls = []
    root = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to('Ascend')
    weight = Tensor(np.full((4,), 2.0, dtype=np.float32)).to('Ascend')

    def workload(x):
        calls.append(1)
        flat = mint.reshape(x, (x.shape[0] * 4,))
        return mint.mul(mint.reshape(flat, (x.shape[0], 4)), weight)

    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    output, blueprint = capture_template(frontend, workload, root)
    expected = output.asnumpy().copy()
    before = ms.runtime.memory_allocated()
    job = blueprint.new_job([[5, 4]], profile=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(job.build).result(timeout=30)
    ms.runtime.synchronize()
    assert ms.runtime.memory_allocated() == before, 'Construction allocated NPU storage'
    np.testing.assert_array_equal(output.asnumpy(), expected)
    backend = DetachedBackendPlan(job)
    assert backend.handle.plan_stats()['frontend_closures'] == 0
    for offset in (0, 3):
        value = np.arange(20, dtype=np.float32).reshape(5, 4) + offset
        result = backend.replay(Tensor(value).to('Ascend')).asnumpy()
        np.testing.assert_array_equal(result, value * 2)
    np.testing.assert_array_equal(frontend.replay().asnumpy(), expected)
    assert calls == [1]
    assert job.stats()['constructed_backend_tasks'] > 0
    stats = job.stats()
    assert stats['precompiled_entries'] == stats['frontend_entries']
    assert stats['precompiled_frontend_entries'] == 0
    assert stats['precompiled_device_regions'] == 1
    assert stats['phase_ms']['construct_backend_tasks'] > 0
    assert all(value >= 0 for value in stats['phase_ms'].values())
    assert sum(stats['phase_ms'].values()) <= stats['build_ms']
    with pytest.raises(ValueError, match='shape/dtype'):
        backend.replay(root)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_detached_constructor_does_not_follow_live_shape_changes():
    """
    Feature: Independent per-shape construction state.
    Description: Change source roots while another thread constructs its own plan.
    Expectation: Both paths compute correct fresh outputs without recapture.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.ones((2, 4), np.float32)).to('Ascend')
    calls = []

    def workload(x):
        calls.append(1)
        for _ in range(32):
            x = mint.mul(x, 1.0)
        return mint.reshape(x, (x.shape[0] * 4,))

    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    _, blueprint = capture_template(frontend, workload, root)
    job = blueprint.new_job([[11, 4]])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(job.build)
        for length in (3, 7, 5):
            value = np.arange(length * 4, dtype=np.float32).reshape(length, 4)
            root.assign_value(Tensor(value).to('Ascend'))
            np.testing.assert_array_equal(frontend.replay().asnumpy(), value.reshape(-1))
        future.result(timeout=30)
    backend = DetachedBackendPlan(job)
    value = np.arange(44, dtype=np.float32).reshape(11, 4)
    np.testing.assert_array_equal(backend.replay(Tensor(value).to('Ascend')).asnumpy(), value.reshape(-1))
    assert calls == [1]
    assert frontend.timing_stats()['replanning_calls'] == 0
    assert 'phase_ms' not in job.stats(), 'Worker timing must remain opt-in'
    with pytest.raises(RuntimeError, match='only build once'):
        job.build()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_detached_constructor_rejects_value_dependent_graph():
    """
    Feature: Fail-closed metadata-only construction.
    Description: NonZero cannot infer its output size from shape metadata alone.
    Expectation: No speculative construction; ordinary Frontend remains usable.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.array([0, 1, 0, 2], np.int32)).to('Ascend')
    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    with pytest.raises(RuntimeError, match='Detached constructor not available'):
        capture_template(frontend, mint.nonzero, root)
    np.testing.assert_array_equal(frontend.replay().asnumpy(), np.array([[1], [3]], np.int64))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('reduce_mean', [False, True])
def test_detached_inplace_workers_never_submit_to_live_queues(tmp_path, reduce_mean):
    """
    Feature: Metadata construction stays outside single-producer runtime queues.
    Description: Audit all AsyncRQueue::Push calls in a separate mixed inplace/view process.
    Expectation: Concurrent constructors perform zero submissions and preserve replay results.
    """
    compiler = shutil.which('gcc')
    if compiler is None:
        pytest.skip('Queue audit needs a C compiler')
    directory = Path(__file__).resolve().parent
    library = tmp_path / 'detached_queue_audit.so'
    subprocess.run([compiler, '-std=c11', '-shared', '-fPIC', '-O2', str(directory / 'detached_queue_audit.c'),
                    '-o', str(library), '-ldl', '-pthread'], check=True, timeout=60)
    environment = os.environ.copy()
    environment['DETACHED_QUEUE_AUDIT_LIBRARY'] = str(library)
    environment['DETACHED_QUEUE_RUNTIME_LIBRARY'] = str(
        Path(ms.__file__).resolve().parent / 'lib/libmindspore_runtime_pipeline.so')
    existing_preload = environment.get('LD_PRELOAD')
    environment['LD_PRELOAD'] = str(library) + (':' + existing_preload if existing_preload else '')
    arguments = ['--reduce-mean'] if reduce_mean else []
    checked = subprocess.run([sys.executable, str(directory / 'detached_queue_audit_worker.py'), *arguments],
                             env=environment, capture_output=True, text=True, timeout=120, check=False)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert '"constructor_queue_submissions": 0' in checked.stdout


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_detached_legacy_reduction_lowers_without_running_legacy_engine():
    """
    Feature: Isolated metadata construction across legacy boundaries.
    Description: Specialize Dense/Softmax around genuine ReduceMean and StopGradient calls.
    Expectation: No construction allocations; ReduceMean is precompiled Backend and changed values match Eager.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.ones((1, 2, 4), np.float32)).to('Ascend')
    weight = Tensor(np.arange(24, dtype=np.float32).reshape(6, 4) * .01).to('Ascend')

    def model(x):
        mean = ms.ops.ReduceMean(keep_dims=True)(x, -1)
        mean = ms.ops.stop_gradient(mean)
        value = ms.ops.dense(x, weight)
        value = mint.add(value, mean)
        value = ms.ops.softmax(value, axis=-1)
        return mint.nn.functional.dropout(value, p=.2, training=False)

    calls = []

    def workload(x):
        calls.append(1)
        return model(x)

    model(root).asnumpy()  # Prepare legacy operator constants before the one capture.
    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    output, template = capture_template(frontend, workload, root)
    original = output.asnumpy().copy()
    job = template.new_job([[1, 5, 4]])
    before = ms.runtime.memory_allocated()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(job.build).result(timeout=30)
    assert ms.runtime.memory_allocated() == before
    plan = DetachedBackendPlan(job)
    construction = job.stats()
    regions = construction['precompiled_device_regions']
    assert construction['precompiled_entries'] == construction['frontend_entries']
    assert construction['precompiled_frontend_entries'] == 0
    assert regions == 1
    assert plan.handle.plan_stats()['device_regions'] == regions
    assert plan.handle.plan_stats()['device_batch_eligible']
    assert plan.handle.plan_stats()['frontend_closures'] == construction['precompiled_frontend_entries']
    assert plan.handle.plan_stats()['exact_dtype_device_regions'] == regions
    for offset in (0, 3):
        values = Tensor((np.arange(20, dtype=np.float32).reshape(1, 5, 4) + offset) * .1).to('Ascend')
        before_timing = plan.handle.timing_stats(False)
        np.testing.assert_allclose(plan.replay(values).asnumpy(), model(values).asnumpy(), rtol=1e-6, atol=1e-6)
        after_timing = plan.handle.timing_stats(False)
        assert after_timing['symbolic_guard_calls'] - before_timing['symbolic_guard_calls'] == regions
        assert after_timing['device_region_guard_calls'] - before_timing['device_region_guard_calls'] == regions
        assert plan.handle.plan_stats()['device_regions'] == regions
    assert plan.handle.timing_stats(False)['frontend_replay_entries'] == 0
    # Bypass the Python convenience guard: the native precompiled handle must
    # still reject a mismatched root before submitting this exact-shape plan.
    plan.inputs[0].assign_value(Tensor(np.ones((1, 7, 4), np.float32)).to('Ascend'))
    assert not plan.handle.replay()
    np.testing.assert_array_equal(frontend.replay().asnumpy(), original)
    assert calls == [1]


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
@pytest.mark.parametrize('axes,keep_dims', [(-1, True), ((0, 2), False), ((), False), ((-1, -1), True)])
def test_detached_reduce_mean_axes_and_dtype(dtype, axes, keep_dims):
    """
    Feature: Backend construction for legacy ReduceMean's audited floating-point subset.
    Description: Keep negative/multiple/empty/duplicate axes, dtype and fresh values consistent with Eager.
    Expectation: No construction allocations, no Frontend fallback, matching output shape/dtype and values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4) * .03, dtype).to('Ascend')
    reduce = ms.ops.ReduceMean(keep_dims=keep_dims)
    reduce(root, axes).astype(ms.float32).asnumpy()
    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    _, template = capture_template(frontend, lambda value: reduce(value, axes), root)
    job = template.new_job([[3, 5, 7]])
    before = ms.runtime.memory_allocated()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(job.build).result(timeout=30)
    assert ms.runtime.memory_allocated() == before
    plan = DetachedBackendPlan(job)
    assert job.stats()['precompiled_frontend_entries'] == 0
    assert plan.handle.plan_stats()['device_batch_eligible']
    rng = np.random.default_rng(19)
    tolerance = 1e-6 if dtype == ms.float32 else 2e-3 if dtype == ms.float16 else 2e-2
    for _ in range(2):
        values = Tensor(rng.normal(size=(3, 5, 7)).astype(np.float32), dtype).to('Ascend')
        actual = plan.replay(values)
        expected = reduce(values, axes)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype == dtype
        np.testing.assert_allclose(actual.astype(ms.float32).asnumpy(), expected.astype(ms.float32).asnumpy(),
                                   rtol=tolerance, atol=tolerance)
    assert plan.handle.timing_stats(False)['frontend_replay_entries'] == 0


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', essential_mark='essential')
def test_detached_integer_reduce_mean_keeps_legacy_fallback():
    """
    Feature: Restricted ReduceMean lowering preserves unvalidated dtype semantics.
    Description: Integer ReduceMean stays Frontend while its multiply consumer specializes.
    Expectation: The precompiled mixed plan reproduces Eager's integer truncation on fresh values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={'jit_level': 'O0'})
    ms.set_device('Ascend', 0)
    root = Tensor(np.arange(8, dtype=np.int32).reshape(2, 4)).to('Ascend')
    two = Tensor(np.array([2], np.int32)).to('Ascend')

    def model(value):
        return mint.mul(ms.ops.ReduceMean(keep_dims=True)(value, -1), two)

    model(root).asnumpy()
    frontend = ms.runtime.lazy_scheduler(enable_symint=True, replay_level='frontend',
                                         dynamic_shape_policy='frontend', enable_reorder=False, enable_aclgraph=False)
    _, template = capture_template(frontend, model, root)
    job = template.new_job([[3, 5]])
    before = ms.runtime.memory_allocated()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(job.build).result(timeout=30)
    assert ms.runtime.memory_allocated() == before
    assert job.stats()['precompiled_frontend_entries'] == 1
    plan = DetachedBackendPlan(job)
    for offset in (0, 7):
        value = Tensor(np.arange(15, dtype=np.int32).reshape(3, 5) + offset).to('Ascend')
        np.testing.assert_array_equal(plan.replay(value).asnumpy(), model(value).asnumpy())
    assert plan.handle.timing_stats(False)['frontend_replay_entries'] == 2
