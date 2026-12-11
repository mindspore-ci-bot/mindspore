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
"""System tests for explicit LazyScheduler capture/replay."""
# White-box coverage of scheduler and replay-handle state.
# pylint: disable=protected-access

import gc
import threading

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint, nn, ops
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("policy", ["frontend", "specialize"])
def test_lazy_scheduler_cached_plan_accounting_preserves_invalidation(policy):
    """
    Feature: Cache immutable replay coverage and pure Device plan structure accounting.
    Description: Query/replay an existing plan, reject a changed rank, replan, and cancel the new handle.
    Expectation: Metadata scans are cached without bypassing guards or surviving cancellation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.ones((2, 4), np.float32)).to("Ascend")

    def workload(data):
        return mint.mul(mint.add(data, 1.0), 2.0)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy=policy,
                                          replay_level="frontend" if policy == "frontend" else "auto")
    scheduler.capture(workload, value)
    handle = scheduler._replay_handle
    # Frontend discovers its stage partition on the first replay; account for
    # that legitimate growth before checking repeated steady-state estimates.
    assert np.array_equal(scheduler.replay().asnumpy(), np.full((2, 4), 4.0, np.float32))
    footprint = handle.estimated_plan_bytes()
    for fill in (2.0, 3.0, 4.0):
        assert handle.is_replayable()
        value.assign_value(Tensor(np.full((2, 4), fill, np.float32)).to("Ascend"))
        assert np.array_equal(scheduler.replay().asnumpy(), np.full((2, 4), (fill + 1) * 2, np.float32))
        assert handle.estimated_plan_bytes() == footprint
        assert handle.plan_stats()["tier_coverage_cached"]
        assert handle.plan_stats()["plan_structure_bytes_cached"] == (policy == "specialize")
        assert handle.plan_stats()["legacy_edge_cleanup_tasks"] == 0
        assert handle.timing_stats()["legacy_edge_cleanup_entries"] == 0

    value.assign_value(Tensor(np.full((2, 2, 2), 5.0, np.float32)).to("Ascend"))
    assert not handle.replay()
    assert not handle.is_replayable()
    assert np.array_equal(scheduler.replay().asnumpy(), np.full((2, 2, 2), 12.0, np.float32))
    replacement = scheduler._replay_handle
    assert replacement is not handle
    assert replacement.is_replayable()
    replacement.cancel_capture()
    assert not replacement.is_replayable()
    assert not replacement.plan_stats()["tier_coverage_cached"]
    assert not replacement.plan_stats()["plan_structure_bytes_cached"]
    assert replacement.plan_stats()["legacy_edge_cleanup_tasks"] == 0
    assert replacement.estimated_plan_bytes() < footprint


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_async_private_binding_preserves_dense_values():
    """
    Feature: Graph-ordered Device descriptor rebinding without eager pipeline drains.
    Description: A private producer feeds rank-three Dense and dtype operations over changing root values.
    Expectation: Safe asynchronous binding is used and every replay agrees with eager, including a shape miss.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    weight_np = np.arange(20, dtype=np.float32).reshape(5, 4) / 20
    weight = Tensor(weight_np).to("Ascend")
    data = Tensor(np.arange(12, dtype=np.float32).reshape(1, 3, 4)).to("Ascend")

    def workload(value):
        return mint.nn.functional.linear(mint.add(value, 1.0), weight).to(ms.float32)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy="specialize")
    scheduler.capture(workload, data)
    for index, rows in enumerate((3, 3, 5, 3)):
        values = np.arange(rows * 4, dtype=np.float32).reshape(1, rows, 4) + index
        data.assign_value(Tensor(values).to("Ascend"))
        np.testing.assert_allclose(scheduler.replay().asnumpy(), (values + 1) @ weight_np.T,
                                   rtol=1e-5, atol=1e-5)
    stats = scheduler.timing_stats()
    assert stats["async_binding_copies"] > 0
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_backend_microbatches_preserve_release_order():
    """
    Feature: Pipelined Backend microbatch submission.
    Description: Execute a chain longer than two batches repeatedly with changing root values.
    Expectation: Multiple ordered batches execute, intermediate releases remain safe, and output stays exact.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.zeros((32, 32), np.float32)).to("Ascend")

    def workload(data):
        result = data
        for index in range(130):
            result = mint.add(result, float(index % 3 + 1))
        return result

    increment = sum(index % 3 + 1 for index in range(130))
    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy="specialize")
    scheduler.capture(workload, value)
    assert scheduler.capture_report()["plan"]["device_batch_eligible"]
    assert scheduler.capture_report()["plan"]["compiled_release_actions"] > 0
    for index in range(4):
        value.assign_value(Tensor(np.full((32, 32), index, np.float32)).to("Ascend"))
        np.testing.assert_array_equal(scheduler.replay().asnumpy(),
                                      np.full((32, 32), index + increment, np.float32))
    stats = scheduler.timing_stats()
    assert stats["backend_batch_replay_calls"] == 4
    assert 8 <= stats["backend_batch_submissions"] < stats["device_replay_entries"]
    assert stats["compiled_release_hits"] > 0
    assert 0 < stats["coalesced_release_launches"] <= stats["backend_batch_submissions"]
    assert stats["coalesced_release_actions"] > stats["coalesced_release_launches"]
    assert stats["replanning_calls"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("max_norm", [None, 1.0])
def test_lazy_scheduler_embedding_effect_depends_on_renorm(max_norm):
    """
    Feature: Conditional Embedding effect refinement.
    Description: Distinguish read-only gather from the optional in-place weight renorm branch.
    Expectation: Only max_norm=None is batch eligible; renorm still updates precisely the selected rows.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    host_weight = np.array([[3, 4], [6, 8], [5, 12], [8, 15]], np.float32)
    weight = Tensor(host_weight.copy()).to("Ascend")
    ids = Tensor(np.array([[0, 2]], np.int32)).to("Ascend")

    def workload(indices):
        return mint.nn.functional.embedding(indices, weight, max_norm=max_norm)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy="specialize")
    output = scheduler.capture(workload, ids).asnumpy()
    expected = host_weight.copy()
    if max_norm is not None:
        for row in (0, 2):
            expected[row] /= np.linalg.norm(expected[row]) + 1e-7
    np.testing.assert_allclose(output, expected[[[0, 2]]], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(weight.asnumpy(), expected, rtol=1e-5, atol=1e-6)
    assert scheduler.capture_report()["plan"]["device_batch_eligible"] == (max_norm is None)
    ids.assign_value(Tensor(np.array([[1, 3]], np.int32)).to("Ascend"))
    output = scheduler.replay().asnumpy()
    if max_norm is not None:
        for row in (1, 3):
            expected[row] /= np.linalg.norm(expected[row]) + 1e-7
    np.testing.assert_allclose(output, expected[[[1, 3]]], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(weight.asnumpy(), expected, rtol=1e-5, atol=1e-6)
    assert scheduler.timing_stats()["replanning_calls"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_specialized_capture_precompiles_device_regions():
    """
    Feature: Specialized plans include their guarded Device partition before the first replay.
    Description: Capture an all-Device chain, update values, then visit a new shape and return.
    Expectation: Each first cache hit uses region guards, with no extra forward or unguarded shape reuse.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    def workload(data):
        return mint.mul(mint.add(data, 1.0), 2.0)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy="specialize")
    captured = scheduler.capture(workload, value)
    np.testing.assert_array_equal(captured.asnumpy(), (np.arange(8).reshape(2, 4) + 1) * 2)
    plan = scheduler.capture_report()["plan"]
    assert plan["capture_precompiled_device_stages"]
    assert plan["device_batch_eligible"]
    assert plan["selected_device_entries"] == plan["operator_entries"]
    assert plan["device_regions"] == 1
    assert scheduler.timing_stats()["replay_calls"] == 0
    value.assign_value(Tensor(np.full((2, 4), 3.0, np.float32)).to("Ascend"))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((2, 4), 8.0, np.float32))
    first = scheduler.timing_stats()
    assert first["backend_batch_replay_calls"] == 1
    assert first["symbolic_guard_calls"] == 1
    assert first["device_replay_entries"] == plan["operator_entries"]
    value.assign_value(Tensor(np.full((3, 4), 4.0, np.float32)).to("Ascend"))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((3, 4), 10.0, np.float32))
    assert scheduler.timing_stats()["replanning_calls"] == 1
    assert scheduler.capture_report()["plan"]["capture_precompiled_device_stages"]
    value.assign_value(Tensor(np.full((2, 4), 5.0, np.float32)).to("Ascend"))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((2, 4), 12.0, np.float32))
    assert scheduler.timing_stats()["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_device_batch_views_on_nondefault_stream():
    """
    Feature: Ordered Backend batch replay.
    Description: Replay offset views and dtype operations on a nondefault stream with changing values.
    Expectation: Stream/layout bindings and launch-ordered releases remain correct across repeated batches.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    stream = ms.runtime.Stream()
    with ms.runtime.StreamCtx(stream):
        value = Tensor(np.arange(96, dtype=np.float32).reshape(6, 16)).to("Ascend")

        def workload(data):
            view = mint.narrow(data, 1, 3, 5).swapaxes(0, 1)
            return mint.mul(view.to(ms.float16), 2.0).to(ms.float32)

        scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                              dynamic_shape_policy="specialize")
        scheduler.capture(workload, value)
    assert scheduler.capture_report()["plan"]["device_batch_eligible"]
    for index in range(8):
        host = np.arange(96, dtype=np.float32).reshape(6, 16) + index
        with ms.runtime.StreamCtx(stream):
            value.assign_value(Tensor(host).to("Ascend"))
            output = scheduler.replay()
        np.testing.assert_array_equal(output.asnumpy(), host[:, 3:8].T * 2)
    assert scheduler.timing_stats()["backend_batch_replay_calls"] == 8
    assert scheduler.timing_stats()["replanning_calls"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_device_batch_rejects_changed_closure_shape():
    """
    Feature: Backend batch boundary guards.
    Description: Change a closure-owned weight shape without changing the root argument signature.
    Expectation: Reject the old batch before execution and replan outside the Backend worker.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")
    weight = Tensor(np.ones((4, 3), np.float32)).to("Ascend")

    def workload(data):
        return mint.matmul(data, weight)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, enable_aclgraph=False,
                                          dynamic_shape_policy="specialize")
    scheduler.capture(workload, value)
    assert scheduler.capture_report()["plan"]["device_batch_eligible"]
    new_weight = np.arange(20, dtype=np.float32).reshape(4, 5)
    weight.assign_value(Tensor(new_weight).to("Ascend"))
    output = scheduler.replay().asnumpy()
    np.testing.assert_array_equal(output, np.arange(8, dtype=np.float32).reshape(2, 4) @ new_weight)
    stats = scheduler.timing_stats()
    assert stats["backend_batch_replay_calls"] == 1
    assert stats["replanning_calls"] == 1
    assert stats["device_replay_entries"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("replay_level", ["frontend", "auto"])
def test_lazy_scheduler_capture_without_submit_thread_abstract_seed(replay_level):
    """
    Feature: Lightweight source-order explicit capture metadata.
    Description: Capture a pending producer followed by dtype/reshape/transpose operations.
    Expectation: Capture and changed-value/shape replay stay correct without speculative abstract inference.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")
    calls = []

    def workload(data):
        calls.append(1)
        result = mint.mul(data, 2.0).to(ms.float16).reshape(1, -1, 4)
        return result.swapaxes(1, 2).to(ms.float32) + 1.0

    scheduler = ms.runtime.lazy_scheduler(
        enable_reorder=False, enable_aclgraph=False, replay_level=replay_level,
        dynamic_shape_policy="frontend" if replay_level == "frontend" else "specialize")
    captured = scheduler.capture(workload, value)
    np.testing.assert_array_equal(captured.asnumpy(), (np.arange(8).reshape(1, 2, 4) * 2).swapaxes(1, 2) + 1)
    for index, rows in enumerate((3, 2, 3)):
        host = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4) + index * 10
        value.assign_value(Tensor(host).to("Ascend"))
        result = scheduler.replay().asnumpy()
        np.testing.assert_array_equal(result, (host * 2).reshape(1, rows, 4).swapaxes(1, 2) + 1)
    stats = scheduler.timing_stats()
    assert stats["initial_capture_calls"] == 1
    assert stats["replanning_calls"] == (0 if replay_level == "frontend" else 1)
    assert len(calls) == (1 if replay_level == "frontend" else 2)
    assert stats["frontend_replay_entries" if replay_level == "frontend" else "device_replay_entries"] > 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_only_reuses_dynamic_trace():
    """
    Feature: Explicit Frontend-only replay.
    Description: Infer fresh shapes for a matmul, same-dtype identity, and elementwise chain.
    Expectation: Changed sizes and values reuse one plan with no Device replay or Python re-entry.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    weight_np = np.arange(20, dtype=np.float32).reshape(4, 5) / 20
    weight = Tensor(weight_np).to("Ascend")
    value = Tensor(np.ones((2, 4), np.float32)).to("Ascend")
    python_calls = []

    def workload(data):
        python_calls.append(1)
        projected = mint.matmul(data, weight).to(ms.float32)
        return mint.mul(mint.add(projected, 0.5), 1.25)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, replay_level="frontend")
    scheduler.capture(workload, value)
    for index, rows in enumerate((2, 3, 1, 5, 2, 3)):
        values = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4) + index
        value.assign_value(Tensor(values).to("Ascend"))
        actual = scheduler.replay().asnumpy()
        np.testing.assert_allclose(actual, (values @ weight_np + 0.5) * 1.25, rtol=1e-5, atol=1e-5)
    stats = scheduler.timing_stats()
    assert len(python_calls) == 1
    assert stats["replanning_calls"] == 0
    assert stats["plan_cache_size"] == 1
    assert stats["frontend_replay_entries"] > 0
    assert stats["device_replay_entries"] == 0
    assert stats["aclgraph_execute_calls"] == 0
    report = scheduler.capture_report()["plan"]
    assert report["selected_frontend_entries"] == report["operator_entries"]
    assert report["selected_device_entries"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_only_preserves_python_shape_guard():
    """
    Feature: Frontend-only Python shape guards.
    Description: A Python branch changes when the input extent changes.
    Expectation: The controller recaptures instead of reusing the obsolete branch.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.ones((2, 4), np.float32)).to("Ascend")

    def workload(data):
        return mint.add(data, 2.0 if data.shape[0] == 2 else 3.0)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, replay_level="frontend")
    scheduler.capture(workload, value)
    value.assign_value(Tensor(np.ones((3, 4), np.float32)).to("Ascend"))
    np.testing.assert_array_equal(scheduler.replay().asnumpy(), np.full((3, 4), 4.0, np.float32))
    assert scheduler.timing_stats()["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_only_dynamic_views_on_stream():
    """
    Feature: Caller-thread Frontend replay.
    Description: Replay inferred reshapes and offset views on a non-default stream.
    Expectation: Fresh shapes, values, and view offsets remain correct without recapture.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.arange(64, dtype=np.float32).reshape(2, 4, 8)).to("Ascend")
    stream = ms.runtime.Stream()

    def workload(data):
        flat = mint.reshape(data, (-1, 8))
        first = mint.narrow(flat, -1, 0, 4)
        second = mint.narrow(flat, -1, 4, 4)
        return mint.cat((mint.neg(second), first), dim=-1)

    scheduler = ms.runtime.lazy_scheduler(enable_reorder=False, replay_level="frontend")
    with ms.runtime.StreamCtx(stream):
        scheduler.capture(workload, value)
    plan = scheduler.capture_report()["plan"]
    assert plan["frontend_stub_replay"], plan["frontend_stub_replay_reject_reason"]
    for index, length in enumerate((4, 5, 3, 4)):
        values = np.arange(2 * length * 8, dtype=np.float32).reshape(2, length, 8) + index
        value.assign_value(Tensor(values).to("Ascend"))
        ms.runtime.synchronize()
        with ms.runtime.StreamCtx(stream):
            actual = scheduler.replay()
            stream.synchronize()
        flat = values.reshape(-1, 8)
        np.testing.assert_array_equal(actual.asnumpy(), np.concatenate((-flat[:, 4:], flat[:, :4]), axis=-1))
    assert scheduler.timing_stats()["replanning_calls"] == 0
    assert scheduler.timing_stats()["device_replay_entries"] == 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_capture_exception_releases_owner():
    """
    Feature: LazyScheduler explicit capture cleanup.
    Description: A workload raises after submitting asynchronous device work during capture.
    Expectation: Capture cleanup preserves the original error and a subsequent plan can capture and replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")

    def failing_workload(value):
        mint.add(value, 1.0)
        raise RuntimeError("intentional capture failure")

    def healthy_workload(value):
        return mint.mul(value, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    with pytest.raises(RuntimeError, match="intentional capture failure"):
        scheduler.capture(failing_workload, x)

    captured = scheduler.capture(healthy_workload, x)
    expected = np.arange(8, dtype=np.float32) * 2.0
    assert np.array_equal(captured.asnumpy(), expected)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("replay_level", ["auto", "frontend"])
def test_lazy_scheduler_replay_releases_intermediate_memory(replay_level):
    """
    Feature: LazyScheduler explicit capture/replay.
    Description: Replay closures retain descriptors but release intermediate device allocations.
    Expectation: Results are stable and live allocation does not grow with the captured chain length.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    tensor_shape = (1024, 1024)
    tensor_bytes = int(np.prod(tensor_shape)) * np.dtype(np.float32).itemsize
    chain_length = 64
    x = Tensor(np.ones(tensor_shape, np.float32)).to("Ascend")
    ms.runtime.synchronize()
    baseline = ms.runtime.memory_allocated()

    def workload(value):
        result = mint.add(value, 1.0)
        for _ in range(chain_length):
            result = mint.mul(result, 1.001)
        return mint.add(result, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False, replay_level=replay_level)
    captured = scheduler.capture(workload, x)
    ms.runtime.synchronize()
    capture_allocated = ms.runtime.memory_allocated()
    if replay_level == "frontend":
        assert scheduler.capture_report()["plan"]["frontend_stub_replay"]
    expected = 2.0 * (1.001 ** chain_length) + 2.0
    assert np.allclose(captured.asnumpy(), expected, rtol=1e-5, atol=1e-5)
    # The final output and small runtime metadata may remain live. The long
    # chain of same-sized intermediates must not remain allocated through
    # replay closures.
    assert capture_allocated - baseline < 3 * tensor_bytes

    for index in range(3):
        input_value = float(index + 2)
        x.assign_value(Tensor(np.full(tensor_shape, input_value, np.float32)).to("Ascend"))
        ms.runtime.synchronize()
        replay_baseline = ms.runtime.memory_allocated()
        ms.runtime.reset_max_memory_allocated()
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        replay_peak_delta = ms.runtime.max_memory_allocated() - replay_baseline
        replay_expected = (input_value + 1.0) * (1.001 ** chain_length) + 2.0
        assert np.allclose(replayed.asnumpy(), replay_expected, rtol=1e-5, atol=1e-5)
        assert ms.runtime.memory_allocated() - baseline < 3 * tensor_bytes
        # Replay need not match eager's instantaneous allocation frontier.
        # It may enqueue the complete eager-sized chain before the device
        # frees intermediates, but it must not amplify that footprint beyond
        # one same-sized allocation for each operator output.
        assert replay_peak_delta < (chain_length + 2) * tensor_bytes

    del replayed, captured, scheduler, x
    gc.collect()
    ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("replay_level", ["auto", "frontend"])
@pytest.mark.parametrize("window_size", [1, 4])
def test_lazy_scheduler_value_dependent_shape_uses_frontend_replay(replay_level, window_size):
    """
    Feature: LazyScheduler symbolic-shape replay boundary selection.
    Description: A value-dependent NonZero output cannot use a captured Device shape and falls back to Frontend.
    Expectation: Replay observes changed input values and publishes a differently shaped result through the same stub.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([[1, 0], [0, 2]], np.float32)).to("Ascend")

    scheduler = ms.runtime.lazy_scheduler(window_size=window_size, verbose=False, replay_level=replay_level,
                                          dynamic_shape_policy="specialize")
    captured = scheduler.capture(mint.nonzero, x)
    ms.runtime.synchronize()
    assert np.array_equal(captured.asnumpy(), np.array([[0, 0], [1, 1]], np.int64))
    assert not scheduler.capture_report()["plan"]["capture_precompiled_device_stages"]

    x.assign_value(Tensor(np.array([[0, 3], [4, 5]], np.float32)).to("Ascend"))
    replayed = scheduler.replay()
    ms.runtime.synchronize()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array([[0, 1], [1, 0], [1, 1]], np.int64))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_python_len_guard_replans_dynamic_control_flow():
    """
    Feature: LazyScheduler guards shapes observed by Python control flow.
    Description: Python len() branches on a value-dependent NonZero extent.
    Expectation: A changed extent rejects the unrolled trace and replans before publishing a result.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        if len(indices) < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))

    x.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1

    same_path = scheduler.replay()
    assert np.array_equal(same_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1
    assert stats["cache_hits"] == 2


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_alternating_shapes_reuse_bounded_plans():
    """
    Feature: LazyScheduler bounded multi-plan cache.
    Description: One stable Tensor wrapper alternates between two concrete shapes.
    Expectation: The first transition replans and returning to either observed shape reuses its guarded plan.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    def workload(value):
        return mint.mul(mint.add(value, 1.0), 2.0)

    scheduler = ms.runtime.lazy_scheduler(
        window_size=4, plan_cache_size=2, dynamic_shape_policy="specialize", verbose=False
    )
    output_2x4 = scheduler.capture(workload, x)
    assert np.array_equal(output_2x4.asnumpy(), (np.arange(8).reshape(2, 4) + 1) * 2)

    x.assign_value(Tensor(np.arange(12, dtype=np.float32).reshape(3, 4)).to("Ascend"))
    output_3x4 = scheduler.replay()
    assert output_3x4.shape == (3, 4)
    assert np.array_equal(output_3x4.asnumpy(), (np.arange(12).reshape(3, 4) + 1) * 2)

    x.assign_value(Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend"))
    assert scheduler.replay() is output_2x4
    x.assign_value(Tensor(np.arange(12, dtype=np.float32).reshape(3, 4)).to("Ascend"))
    assert scheduler.replay() is output_3x4

    stats = scheduler.timing_stats()
    assert stats["plan_cache_size"] == 2
    assert stats["cache_misses"] == 1
    assert stats["cache_hits"] == 2
    assert stats["replanning_calls"] == 1
    assert stats["plan_cache_estimated_bytes"] > 0


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_changed_extent_uses_compatible_frontend_plan():
    """
    Feature: LazyScheduler conservative dynamic-shape policy.
    Description: An input extent changes while identity, rank, and dtype remain stable.
    Expectation: A compatible guarded plan re-executes Frontend inference without capturing another plan.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    def workload(value):
        return ops.relu(mint.add(mint.mul(value, 1.25), 0.5))

    scheduler = ms.runtime.lazy_scheduler(window_size=4, dynamic_shape_policy="frontend", verbose=False)
    captured = scheduler.capture(workload, x)
    x.assign_value(Tensor(np.arange(12, dtype=np.float32).reshape(3, 4)).to("Ascend"))
    replayed = scheduler.replay()
    assert replayed is captured
    assert replayed.shape == (3, 4)
    assert np.array_equal(replayed.asnumpy(), np.maximum(np.arange(12).reshape(3, 4) * 1.25 + 0.5, 0))

    # Frontend replay resized the compact output descriptors to 3x4. Returning
    # to the captured shape must validate those live descriptors and use
    # Frontend once more instead of launching a 2x4 Device task into 3x4 out.
    x.assign_value(Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend"))
    restored = scheduler.replay()
    assert restored is captured
    assert restored.shape == (2, 4)
    assert np.array_equal(restored.asnumpy(), np.maximum(np.arange(8).reshape(2, 4) * 1.25 + 0.5, 0))

    stats = scheduler.timing_stats()
    assert stats["compatible_cache_hits"] == 1
    assert stats["cache_hits"] == 2
    assert stats["replanning_calls"] == 0
    assert stats["plan_cache_size"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_requires_and_uses_profitable_profile():
    """
    Feature: Profile-guided ACLGraph regional lowering.
    Description: Three safe Device-replay operators have known host costs and a cheaper graph-launch profile.
    Expectation: The region lowers, executes correctly, and exports the profile comparison and dispatch count.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.linspace(-2.0, 2.0, 32, dtype=np.float32)).to("Ascend")
    ms.runtime.register_lazy_scheduler_op_cost(
        "ReLU", [list(x.shape)], [str(x.dtype)], cpu_us=20.0, npu_us=2.0
    )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            return ops.relu(ops.relu(ops.relu(value)))

        scheduler = ms.runtime.lazy_scheduler(window_size=1, enable_aclgraph=True, verbose=False)
        captured = scheduler.capture(workload, x)
        expected = np.maximum(x.asnumpy(), 0)
        assert np.array_equal(captured.asnumpy(), expected)

        # The first replay resolves and caches per-op boundaries. The second
        # records the profitable Device region; the third directly replays it.
        for _ in range(3):
            replayed = scheduler.replay()
            ms.runtime.synchronize()
            assert np.array_equal(replayed.asnumpy(), expected)

        report = scheduler.capture_report()
        assert report["aclgraph"]["lowered_regions"] == 1
        assert report["aclgraph"]["lowered_ops"] == 3
        assert report["aclgraph"]["predicted_device_host_us"] == pytest.approx(60.0)
        assert report["aclgraph"]["predicted_graph_host_us"] == pytest.approx(5.0)
        assert report["aclgraph"]["runtime_fallbacks"] == 0
        assert report["plan"]["aclgraph_dispatches"] == 1
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_lowers_profiled_legacy_layer_norm_region():
    """
    Feature: Profile-guided ACLGraph lowering of proven legacy DeviceOp tasks.
    Description: Three static inference LayerNorm tasks have tensor-only offline costs and no effects or aliases.
    Expectation: The legacy region lowers and replays correctly without weakening runtime fallback or pointer guards.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    epsilon = 1e-7
    x_array = np.linspace(-2.0, 2.0, 32, dtype=np.float32).reshape((2, 4, 4))
    x = Tensor(x_array).to("Ascend")
    gamma = Tensor(np.linspace(0.5, 1.5, 4, dtype=np.float32)).to("Ascend")
    beta = Tensor(np.linspace(-0.25, 0.25, 4, dtype=np.float32)).to("Ascend")
    layer_norm = ops.LayerNorm(begin_norm_axis=-1, begin_params_axis=-1, epsilon=epsilon)
    ms.runtime.register_lazy_scheduler_op_cost(
        "LayerNorm",
        [list(x.shape), list(gamma.shape), list(beta.shape)],
        [str(x.dtype), str(gamma.dtype), str(beta.dtype)],
        cpu_us=20.0,
        npu_us=2.0,
    )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            for _ in range(3):
                value, _, _ = layer_norm(value, gamma, beta)
            return value

        expected = x_array
        for _ in range(3):
            mean = np.mean(expected, axis=-1, keepdims=True)
            variance = np.var(expected, axis=-1, keepdims=True)
            expected = (expected - mean) / np.sqrt(variance + epsilon)
            expected = expected * gamma.asnumpy() + beta.asnumpy()

        scheduler = ms.runtime.lazy_scheduler(window_size=1, enable_aclgraph=True, verbose=False)
        captured = scheduler.capture(workload, x)
        assert np.allclose(captured.asnumpy(), expected, rtol=1e-4, atol=1e-4)

        for _ in range(3):
            replayed = scheduler.replay()
            ms.runtime.synchronize()
            assert np.allclose(replayed.asnumpy(), expected, rtol=1e-4, atol=1e-4)

        report = scheduler.capture_report()
        assert report["aclgraph"]["lowered_regions"] == 1
        assert report["aclgraph"]["lowered_ops"] == 3
        assert report["aclgraph"]["runtime_fallbacks"] == 0
        assert report["plan"]["aclgraph_dispatches"] == 1
        assert report["cache"]["estimated_bytes"] <= report["cache"]["budget_bytes"]
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_coalesces_same_dtype_identity_bridge():
    """
    Feature: ACLGraph lowering across metadata-only Device identities.
    Description: A same-dtype ToDtype bridge connects two profiled ReLU kernels.
    Expectation: The bridge is rebound before launch and both kernels lower as one correct graph region.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.linspace(-2.0, 2.0, 32, dtype=np.float32)).to("Ascend")
    ms.runtime.register_lazy_scheduler_op_cost(
        "ReLU", [list(x.shape)], [str(x.dtype)], cpu_us=20.0, npu_us=2.0
    )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            first = ops.relu(value)
            converted = first.to(first.dtype)
            return ops.relu(converted)

        scheduler = ms.runtime.lazy_scheduler(window_size=1, enable_aclgraph=True, verbose=False)
        captured = scheduler.capture(workload, x)
        expected = np.maximum(x.asnumpy(), 0)
        for _ in range(3):
            replayed = scheduler.replay()
            ms.runtime.synchronize()
            assert np.array_equal(replayed.asnumpy(), expected)
        assert np.array_equal(captured.asnumpy(), expected)

        report = scheduler.capture_report()
        assert report["aclgraph"]["lowered_regions"] == 1
        assert report["aclgraph"]["lowered_ops"] == 3
        assert report["aclgraph"]["transparent_bridge_entries"] == 1
        assert report["aclgraph"]["runtime_fallbacks"] == 0
        assert report["plan"]["aclgraph_dispatches"] == 1
        assert report["plan"]["lowered_backend_task_dispatches"] == 2
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_coalesces_pure_select_view():
    """
    Feature: ACLGraph lowering across a pure graph-view alias.
    Description: SelectExtView connects profiled kernels while preserving a storage alias and shape guards.
    Expectation: Alias bookkeeping does not become a false mutation fence and the region replays correctly.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    input_array = np.linspace(-2.0, 2.0, 64, dtype=np.float32).reshape(2, 32)
    x = Tensor(input_array).to("Ascend")
    for shape in (list(x.shape), [32]):
        ms.runtime.register_lazy_scheduler_op_cost(
            "ReLU", [shape], [str(x.dtype)], cpu_us=20.0, npu_us=2.0
        )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            first = ops.relu(value)
            selected = mint.select(first, 0, 0)
            return ops.relu(selected)

        scheduler = ms.runtime.lazy_scheduler(window_size=1, enable_aclgraph=True, verbose=False)
        captured = scheduler.capture(workload, x)
        expected = np.maximum(input_array[0], 0)
        for _ in range(3):
            replayed = scheduler.replay()
            ms.runtime.synchronize()
            assert np.array_equal(replayed.asnumpy(), expected)
        assert np.array_equal(captured.asnumpy(), expected)

        report = scheduler.capture_report()
        aclgraph = report["aclgraph"]
        detail = (aclgraph["last_reject_reason"], aclgraph["rejected_entries"],
                  aclgraph["view_only_profile_entries"])
        assert aclgraph["lowered_regions"] == 1, detail
        assert report["aclgraph"]["lowered_ops"] == 3
        assert report["aclgraph"]["view_only_profile_entries"] == 1
        assert report["aclgraph"]["runtime_fallbacks"] == 0
        assert report["plan"]["aclgraph_dispatches"] == 1
        assert report["plan"]["lowered_backend_task_dispatches"] == 3
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_coalesces_legacy_dense_tasks():
    """
    Feature: ACLGraph lowering across legacy nn.Dense expansion tasks.
    Description: Static MatMul and BiasAdd DeviceOp tasks feed profiled PyBoost kernels.
    Expectation: Their conservative zero-cost records connect one correct graph without weakening effect guards.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(2, 32)).to("Ascend")
    dense = nn.Dense(32, 32)
    ms.runtime.register_lazy_scheduler_op_cost(
        "ReLU", [list(x.shape)], [str(x.dtype)], cpu_us=20.0, npu_us=2.0
    )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            return ops.relu(ops.relu(dense(value)))

        expected = workload(x).asnumpy().copy()
        scheduler = ms.runtime.lazy_scheduler(window_size=1, enable_aclgraph=True, verbose=False)
        captured = scheduler.capture(workload, x)
        for _ in range(3):
            replayed = scheduler.replay()
            ms.runtime.synchronize()
            assert np.allclose(replayed.asnumpy(), expected, rtol=1e-4, atol=1e-4)
        assert np.allclose(captured.asnumpy(), expected, rtol=1e-4, atol=1e-4)

        report = scheduler.capture_report()
        assert report["aclgraph"]["lowered_regions"] == 1
        assert report["aclgraph"]["conservative_connector_entries"] >= 2
        assert report["aclgraph"]["runtime_fallbacks"] == 0
        assert report["plan"]["aclgraph_dispatches"] == 1
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_aclgraph_respects_plan_cache_footprint_budget():
    """
    Feature: Hard plan-cache footprint budget for ACLGraph lowering.
    Description: A profitable three-op graph would pin more Device output memory than the configured budget allows.
    Expectation: The graph region stays as Device replay, remains correct, and the cached plan stays under budget.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.linspace(-2.0, 2.0, 4096, dtype=np.float32)).to("Ascend")
    ms.runtime.register_lazy_scheduler_op_cost(
        "ReLU", [list(x.shape)], [str(x.dtype)], cpu_us=20.0, npu_us=2.0
    )
    ms.runtime.register_lazy_scheduler_aclgraph_cost(
        launch_us=5.0, prepare_us_per_op=0.0, min_ops=2, min_savings_us=1.0
    )
    try:
        def workload(value):
            return ops.relu(ops.relu(ops.relu(value)))

        scheduler = ms.runtime.lazy_scheduler(
            window_size=1, enable_aclgraph=True, plan_cache_budget_mb=0.04, verbose=False
        )
        captured = scheduler.capture(workload, x)
        expected = np.maximum(x.asnumpy(), 0)
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        assert np.array_equal(captured.asnumpy(), expected)
        assert np.array_equal(replayed.asnumpy(), expected)

        report = scheduler.capture_report()
        assert report["aclgraph"]["candidate_regions"] == 1
        assert report["aclgraph"]["lowered_regions"] == 0
        assert report["aclgraph"]["budget_rejected_regions"] == 1
        assert "footprint budget" in report["aclgraph"]["last_reject_reason"]
        assert report["plan"]["aclgraph_dispatches"] == 0
        assert report["cache"]["estimated_bytes"] <= report["cache"]["budget_bytes"]
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
        ms.runtime.clear_lazy_scheduler_aclgraph_cost()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_view_bridge_rebinds_tensor():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: A backend-only view bridge consumes a fresh Frontend tensor and feeds a Frontend suffix.
    Expectation: The view address follows the replay tensor rather than retaining the captured allocation.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([[1, 0], [0, 2]], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        return mint.add(indices[:, :1], 1)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [2]], np.int64))

    # Keep the value-dependent output shape unchanged while changing its data,
    # so SliceExtView remains a legal Device bridge after Frontend replay.
    x.assign_value(Tensor(np.array([[0, 0], [3, 4]], np.float32)).to("Ascend"))
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.array([[2], [2]], np.int64))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_frontend_identity_consumes_compact_device_output():
    """
    Feature: LazyScheduler mixed Device and Frontend replay.
    Description: A same-dtype ToDtype Frontend boundary consumes a compact FlashAttention output.
    Expectation: Its surviving input stub is rebound to the current Device descriptor before downstream replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    rng = np.random.default_rng(11)
    query = Tensor(rng.normal(size=(1, 1, 2, 16)).astype(np.float16)).to("Ascend")
    key = Tensor(rng.normal(size=(1, 1, 1, 16)).astype(np.float16)).to("Ascend")
    value = Tensor(rng.normal(size=(1, 1, 1, 16)).astype(np.float16)).to("Ascend")
    attention_mask = Tensor(np.zeros((1, 1, 1, 1), np.bool_)).to("Ascend")
    weight = Tensor(rng.normal(size=(32, 8)).astype(np.float16)).to("Ascend")

    def workload(q, k, v, mask, projection):
        attention = ops.flash_attention_score(
            q,
            k,
            v,
            head_num=2,
            attn_mask=mask,
            keep_prob=1.0,
            scalar_value=16 ** -0.5,
            input_layout="BSND",
        )
        converted = attention.to(attention.dtype)
        return mint.matmul(converted.reshape((1, 1, 32)).contiguous(), projection)

    expected = workload(query, key, value, attention_mask, weight).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, query, key, value, attention_mask, weight)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_legacy_backend_consumes_compact_device_output():
    """
    Feature: LazyScheduler mixed backend replay.
    Description: Legacy ReduceMean consumes a compact PyBoost PowTensorScalar output, as in Llama RMSNorm.
    Expectation: The legacy task is rebound to each replay descriptor instead of reading its released capture tensor.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    rng = np.random.default_rng(17)
    input_array = (rng.normal(size=(1, 16, 64)) * 0.01).astype(np.float16)
    x = Tensor(input_array).to("Ascend")

    def workload(value):
        value_fp32 = value.to(ms.float32)
        variance = value_fp32.pow(2).mean(-1, keep_dims=True)
        return value_fp32 * ops.rsqrt(variance + 1e-6)

    expected = workload(x).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), expected)
    cleanup_tasks = scheduler.capture_report()["plan"]["legacy_edge_cleanup_tasks"]
    assert cleanup_tasks > 0

    for offset in (0.0, 0.01, -0.02):
        changed = (input_array + np.float16(offset)).astype(np.float16)
        x.assign_value(Tensor(changed).to("Ascend"))
        expected = workload(x).asnumpy().copy()
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)
    assert scheduler.timing_stats()["legacy_edge_cleanup_entries"] == 6 * cleanup_tasks


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_nested_offset_views_keep_storage_metadata():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: Two offset slices consume a reshaped value-dependent Frontend tensor.
    Expectation: Rebinding one child view does not overwrite its base or sibling view metadata.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.ones((4, 2), np.float32)).to("Ascend")

    def workload(value):
        reshaped = mint.nonzero(value).to(ms.float32).reshape(1, 2, 2, 4)
        left = reshaped[..., :2]
        right = reshaped[..., 2:]
        return mint.cat((-right, left), dim=-1)

    expected = workload(x).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_inplace_slice_rebinds_released_alias():
    """
    Feature: LazyScheduler mixed Frontend and Device replay.
    Description: An InplaceCopy destination is a synchronous slice alias whose captured allocation was released.
    Expectation: Replay reconnects the slice to the fresh Frontend base tensor, including after input data changes.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(4, dtype=np.float32).reshape(2, 2)).to("Ascend")

    def workload(value):
        target = mint.zeros_like(value)
        target[:, :] = mint.add(value, 1)
        return mint.mul(target, 2)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[2, 4], [6, 8]], np.float32))

    for input_value in (3, 4, 5):
        x.assign_value(Tensor(np.full((2, 2), input_value, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), np.full((2, 2), 2 * (input_value + 1), np.float32))


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_preserves_closure_owned_view_storage():
    """
    Feature: LazyScheduler external input lifetime across a view.
    Description: A view of a closure-owned Tensor feeds a Frontend matmul while intermediates are released.
    Expectation: Replay preserves the externally owned base storage and reproduces eager results.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    inv_freq_storage = Tensor(np.linspace(2.0, 0.01, 65, dtype=np.float32)).to("Ascend")

    def workload():
        position_ids = mint.arange(8).unsqueeze(0)
        inv_freq = inv_freq_storage[1:]
        inv_freq_expanded = inv_freq[None, :, None].float().broadcast_to((position_ids.shape[0], -1, 1))
        position_ids_expanded = position_ids[:, None, :].float()
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).swapaxes(1, 2)
        embedding = mint.cat((freqs, freqs), dim=-1)
        return embedding.cos().to(ms.float16)

    expected = workload().asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("window_size", [1, 4])
def test_lazy_scheduler_preserves_gradient_outputs(window_size):
    """
    Feature: LazyScheduler final-output lifetime for gradient replay.
    Description: A value-and-grad call returns a scalar loss and a Tensor gradient through different wrappers.
    Expectation: Capture and replay keep both final allocations live while releasing intermediates.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).to("Ascend")

    def loss_fn(value):
        return mint.sum(mint.mul(value, value))

    grad_fn = ms.value_and_grad(loss_fn, grad_position=0)
    expected_loss, expected_grad = grad_fn(x)
    scheduler = ms.runtime.lazy_scheduler(window_size=window_size, verbose=False)
    captured_loss, captured_grad = scheduler.capture(grad_fn, x)
    assert np.array_equal(captured_loss.asnumpy(), expected_loss.asnumpy())
    assert np.array_equal(captured_grad.asnumpy(), expected_grad.asnumpy())

    replayed_loss, replayed_grad = scheduler.replay()
    assert replayed_loss is captured_loss
    assert replayed_grad is captured_grad
    assert np.array_equal(replayed_loss.asnumpy(), expected_loss.asnumpy())
    assert np.array_equal(replayed_grad.asnumpy(), expected_grad.asnumpy())


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_select_view_uses_rebound_input():
    """
    Feature: LazyScheduler Device-only view bridge after Frontend replay.
    Description: A SelectExtView consumes a fresh Frontend Tensor whose capture-time wrapper can expire.
    Expectation: Replay derives the view address from the current logical input and preserves input updates.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32).reshape(2, 4)).to("Ascend")

    def workload(value):
        base = mint.mul(value, 2)
        selected = base[1]
        return mint.add(selected, 3)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([11, 13, 15, 17], np.float32))

    for input_value in (2, 4, 6):
        x.assign_value(Tensor(np.full((2, 4), input_value, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), np.full((4,), 2 * input_value + 3, np.float32))


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_lazy_scheduler_rejects_compiled_optimizer_update():
    """
    Feature: Completeness of a PyNative training capture.
    Description: An eager loss is followed by an optimizer update inside a compiled graph.
    Expectation: Capture executes the update once and rejects the incomplete plan.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    weight = ms.Parameter(Tensor([2.0], ms.float32), name="weight")

    optimizer = nn.AdamWeightDecay([weight], learning_rate=0.01, weight_decay=0.01)

    def step(delta):
        loss = mint.mul(weight, weight)
        optimizer((delta,))
        return loss

    scheduler = ms.runtime.lazy_scheduler(dynamic_shape_policy="specialize", enable_reorder=False)
    delta = Tensor([0.5], ms.float32).to("Ascend")
    with pytest.raises(RuntimeError, match="compiled graph execution is not represented"):
        scheduler.capture(step, delta)
    assert optimizer.global_step.item() == 1
    assert weight.item() < 2.0
    with pytest.raises(RuntimeError, match="after 'capture'"):
        scheduler.replay()
    scheduler.capture(mint.square, delta)
    assert scheduler.replay().item() == 0.25


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_lazy_scheduler_backend_training_updates_adamw_state():
    """
    Feature: PyNative backend replay of a training step.
    Description: Train on successive batches and compare every AdamW update against eager execution.
    Expectation: Loss, gradients, parameters, moments and the step counter match after capture and each replay.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)

    def make_trainer():
        weight = ms.Parameter(Tensor(np.arange(16, dtype=np.float32).reshape(4, 4) * 0.05), name="weight")
        optimizer = mint.optim.AdamW([weight], lr=0.01, weight_decay=0.01)

        def loss_fn(data):
            return mint.mean(mint.square(mint.matmul(data, weight)))

        grad_fn = ms.value_and_grad(loss_fn, grad_position=None, weights=(weight,))

        def train_step(data):
            loss, gradients = grad_fn(data)
            optimizer(gradients)
            return loss, gradients[0]

        return train_step, (weight, optimizer.state_step, optimizer.exp_avg[0], optimizer.exp_avg_sq[0])

    eager_step, eager_state = make_trainer()
    train_step, replay_state = make_trainer()
    scheduler = ms.runtime.lazy_scheduler(dynamic_shape_policy="specialize", enable_reorder=False)
    batch = Tensor(np.ones((8, 4), np.float32)).to("Ascend")
    for index in range(4):
        batch.copy_(Tensor(np.full((8, 4), index + 1, np.float32)).to("Ascend"))
        expected = eager_step(batch)
        observed = scheduler.capture(train_step, batch) if index == 0 else scheduler.replay()
        for actual, reference in zip((*observed, *replay_state), (*expected, *eager_state)):
            np.testing.assert_array_equal(actual.asnumpy(), reference.asnumpy())
        assert replay_state[1].item() == index
    plan = scheduler.capture_report()["plan"]
    assert plan["selected_device_entries"] == plan["operator_entries"] > 0
    assert plan["plan_structure_bytes_cached"]
    assert scheduler.timing_stats()["fallback_calls"] == 0
    assert scheduler.timing_stats()["replay_calls"] == 3


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_inplace_copy_preserves_full_slice_base():
    """
    Feature: LazyScheduler alias lifetime across synchronous in-place assignment.
    Description: A full slice is filled and copied back through same-dtype view wrappers, as in Qwen's causal mask.
    Expectation: Replay updates the logical base allocation instead of an expired capture-time alias.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    sequence_length = 8
    attention_mask = Tensor(np.ones((1, sequence_length), np.bool_)).to("Ascend")
    cache_position = mint.arange(sequence_length)
    min_value = Tensor(np.finfo(np.float32).min, ms.float32).to("Ascend")

    def workload(mask):
        causal_mask = mint.ones((sequence_length, sequence_length), dtype=ms.float32) * min_value
        diagonal_attend_mask = mint.arange(sequence_length) > cache_position.reshape(-1, 1)
        causal_mask *= diagonal_attend_mask
        causal_mask = causal_mask[None, None, :, :].broadcast_to((1, 1, -1, -1)).clone()

        padding_mask = causal_mask[:, :, :, :sequence_length] + mask[:, None, None, :]
        padding_mask = padding_mask == 0
        causal_mask = causal_mask.to(ms.float32)
        causal_mask[:, :, :, :sequence_length] = causal_mask[:, :, :, :sequence_length].masked_fill(
            padding_mask, min_value.to(ms.float32)
        )
        causal_mask = causal_mask.to(ms.float32)
        return mint.add(causal_mask, 7.0)

    expected = workload(attention_mask).asnumpy().copy()
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, attention_mask)
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert replayed is captured
        assert np.array_equal(replayed.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_overhead_stats_and_cache_miss_replanning():
    """
    Feature: DyGE overhead accounting and explicit replay plan cache.
    Description: Replays hit the cached plan; clearing the cache triggers eager recapture and replanning.
    Expectation: Timings and hit/miss counters are populated and both plans produce correct results.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(16, dtype=np.float32).reshape(4, 4)).to("Ascend")

    def workload(value):
        return mint.add(mint.mul(value, 2.0), 3.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=1, verbose=False)
    captured = scheduler.capture(workload, x)
    expected = np.arange(16, dtype=np.float32).reshape(4, 4) * 2.0 + 3.0
    assert np.array_equal(captured.asnumpy(), expected)

    for _ in range(3):
        replayed = scheduler.replay()
        assert np.array_equal(replayed.asnumpy(), expected)

    stats = scheduler.timing_stats()
    assert stats["planning_calls"] == 1
    assert stats["planning_total_us"] > 0
    assert stats["cache_hits"] == 3
    assert stats["cache_misses"] == 0
    assert stats["static_guard_calls"] == 3
    assert stats["symbolic_guard_calls"] >= 3
    assert stats["device_region_guard_calls"] >= 3
    assert stats["device_regions_avg_per_replay"] >= 1.0
    assert stats["guard_validation_total_us"] >= stats["static_guard_total_us"]
    assert stats["guard_validation_total_us"] <= (
        stats["static_guard_total_us"] + stats["symbolic_guard_total_us"]
    )

    scheduler.clear_plan_cache()
    replanned = scheduler.replay()
    assert np.array_equal(replanned.asnumpy(), expected)
    stats = scheduler.timing_stats(log_summary=True)
    assert stats["cache_misses"] == 1
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1
    assert stats["replanning_total_us"] > 0
    assert stats["plan_cache_size"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_cached_reorder_respects_forced_flush_fence():
    """
    Feature: LazyScheduler replay-order semantic fences.
    Description: Python waits for the first of two independent operators before the second is submitted.
    Expectation: The cached plan never waits for that future task and both invocations complete correctly.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    shape = (32, 32)
    x = Tensor(np.full(shape, 3.0, np.float32)).to("Ascend")
    y = Tensor(np.full(shape, 5.0, np.float32)).to("Ascend")
    z = Tensor(np.full(shape, 2.0, np.float32)).to("Ascend")
    signature_shapes = [list(shape), list(shape)]
    signature_dtypes = ["Float32", "Float32"]
    records = [
        {"op_name": name, "input_shapes": signature_shapes, "input_dtypes": signature_dtypes,
         "cpu_us": cpu_us, "npu_us": 1.0}
        for name, cpu_us in (("AddExt", 100.0), ("Add", 100.0), ("Mul", 1.0))
    ]

    ms.runtime.register_lazy_scheduler_op_costs(records, clear=True)
    try:
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
        for _ in range(2):
            with scheduler:
                waited = mint.add(x, z)
                assert np.array_equal(waited.asnumpy(), np.full(shape, 5.0, np.float32))
                independent = mint.mul(y, z)
                output = mint.add(waited, independent)
            ms.runtime.synchronize()
            assert np.array_equal(output.asnumpy(), np.full(shape, 15.0, np.float32))
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_unsupported_capture_restores_uncaptured_state():
    """
    Feature: LazyScheduler explicit capture cleanup.
    Description: A workload with no replayable tasks is rejected by strict capture.
    Expectation: Replay remains unavailable and a subsequent valid capture succeeds.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)

    with pytest.raises(RuntimeError, match="did not produce a reusable replay plan"):
        scheduler.capture(lambda value: value, x)
    with pytest.raises(RuntimeError, match="only be called after 'capture'"):
        scheduler.replay()

    captured = scheduler.capture(lambda value: mint.add(value, 2.0), x)
    replayed = scheduler.replay()
    assert replayed is captured
    assert np.array_equal(replayed.asnumpy(), np.arange(8, dtype=np.float32) + 2.0)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_capture_excludes_unrelated_thread_work():
    """
    Feature: LazyScheduler capture provenance across asynchronous stages.
    Description: Another Python thread submits and completes a disjoint mint operation while capture is open.
    Expectation: Replay executes only capture-originated work and does not update the unrelated result.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.arange(8, dtype=np.float32)).to("Ascend")
    unrelated_input = Tensor(np.full(8, 3.0, np.float32)).to("Ascend")
    start_unrelated = threading.Event()
    unrelated_done = threading.Event()
    holder = {}

    def unrelated_worker():
        try:
            if not start_unrelated.wait(timeout=30):
                raise TimeoutError("capture did not release the unrelated worker")
            holder["output"] = mint.mul(unrelated_input, 5.0)
            holder["captured_value"] = holder["output"].asnumpy().copy()
        # Let the test thread re-raise every worker failure.
        except BaseException as error:  # pylint: disable=broad-exception-caught
            holder["error"] = error
        finally:
            unrelated_done.set()

    worker = threading.Thread(target=unrelated_worker)
    worker.start()

    def workload(value):
        result = mint.add(value, 1.0)
        start_unrelated.set()
        assert unrelated_done.wait(timeout=30)
        if "error" in holder:
            raise holder["error"]
        return mint.mul(result, 2.0)

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    try:
        captured = scheduler.capture(workload, x)
        assert np.array_equal(captured.asnumpy(), (np.arange(8, dtype=np.float32) + 1.0) * 2.0)
        unrelated_input.assign_value(Tensor(np.full(8, 7.0, np.float32)).to("Ascend"))
        replayed = scheduler.replay()
        ms.runtime.synchronize()
        assert replayed is captured
        assert np.array_equal(holder["output"].asnumpy(), holder["captured_value"])
    finally:
        start_unrelated.set()
        worker.join(timeout=30)
    assert not worker.is_alive()


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_python_shape_property_replans_dynamic_control_flow():
    """
    Feature: LazyScheduler guards Tensor.shape values observed by Python control flow.
    Description: A branch reads a value-dependent NonZero output extent through Tensor.shape.
    Expectation: A changed extent rejects the captured trace and eagerly replans it.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    x = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")

    def workload(value):
        indices = mint.nonzero(value)
        if indices.shape[0] < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
    captured = scheduler.capture(workload, x)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))

    x.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
@pytest.mark.parametrize("replay_level", ["auto", "frontend"])
@pytest.mark.parametrize("window_size", [1, 4])
def test_lazy_scheduler_shape_replan_does_not_repeat_external_inplace_update(replay_level, window_size):
    """
    Feature: LazyScheduler guard failure is atomic with respect to observable mutation.
    Description: An external in-place update precedes a value-dependent Python shape guard that changes.
    Expectation: The invalid replay prefix is rejected before dispatch and eager replanning updates state once.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    value = Tensor(np.array([1, 0, 2, 0], np.float32)).to("Ascend")
    counter = Tensor(np.array([0.0], np.float32)).to("Ascend")
    increment = Tensor(np.array([1.0], np.float32)).to("Ascend")

    def workload(data, state):
        state.add_(increment)
        indices = mint.nonzero(data)
        if indices.shape[0] < 3:
            return mint.add(indices, 1)
        return indices

    scheduler = ms.runtime.lazy_scheduler(window_size=window_size, verbose=False, replay_level=replay_level)
    captured = scheduler.capture(workload, value, counter)
    assert np.array_equal(captured.asnumpy(), np.array([[1], [3]], np.int64))
    assert np.array_equal(counter.asnumpy(), np.array([1.0], np.float32))

    value.assign_value(Tensor(np.ones(4, np.float32)).to("Ascend"))
    changed_path = scheduler.replay()
    assert np.array_equal(changed_path.asnumpy(), np.array([[0], [1], [2], [3]], np.int64))
    assert np.array_equal(counter.asnumpy(), np.array([2.0], np.float32))
    stats = scheduler.timing_stats()
    assert stats["fallback_calls"] == 1
    assert stats["replanning_calls"] == 1


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0',
          card_mark='onecard',
          essential_mark='essential')
def test_lazy_scheduler_cached_reorder_revalidates_dependency_topology():
    """
    Feature: LazyScheduler cached-plan validation.
    Description: Identical operator signatures acquire an additional producer edge on the second invocation.
    Expectation: Buffered work is safely dispatched and the changed dependency trace is recaptured.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, jit_config={"jit_level": "O0"})
    ms.set_device("Ascend", 0)
    shape = (32, 32)
    x = Tensor(np.full(shape, 7.0, np.float32)).to("Ascend")
    y = Tensor(np.full(shape, 5.0, np.float32)).to("Ascend")
    z = Tensor(np.full(shape, 2.0, np.float32)).to("Ascend")
    signature_shapes = [list(shape), list(shape)]
    signature_dtypes = ["Float32", "Float32"]
    records = [
        {"op_name": name, "input_shapes": signature_shapes, "input_dtypes": signature_dtypes,
         "cpu_us": cpu_us, "npu_us": 1.0}
        for name, cpu_us in (("SubExt", 1.0), ("Sub", 1.0), ("Mul", 100.0),
                             ("AddExt", 1.0), ("Add", 1.0))
    ]

    ms.runtime.register_lazy_scheduler_op_costs(records, clear=True)
    try:
        scheduler = ms.runtime.lazy_scheduler(window_size=4, verbose=False)
        for use_right in (False, True):
            with scheduler:
                left = mint.sub(x, z)
                right = mint.mul(y, z)
                output = mint.add(left, right if use_right else left)
            ms.runtime.synchronize()
            expected = 15.0 if use_right else 10.0
            assert np.array_equal(output.asnumpy(), np.full(shape, expected, np.float32))
    finally:
        ms.runtime.clear_lazy_scheduler_op_costs()
