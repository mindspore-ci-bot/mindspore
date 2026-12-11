# Copyright 2026 Huawei Technologies Co., Ltd
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# https://www.apache.org/licenses/LICENSE-2.0
"""Host-only checks of the detached-factory transformation and path boundary."""
import ast
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]


def _load_detached_factory_generator():
    """Load the pure transformation without running the operator generation entrypoint."""
    path = ROOT / 'mindspore/python/mindspore/ops_generate/pyboost/pyboost_functions_impl_cpp_generator.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    func = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_add_detached_factory')
    func.decorator_list = []
    namespace = {}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), 'exec'), namespace)  # pylint: disable=exec-used
    return namespace[func.name]


@pytest.mark.parametrize("enable_dyge", [False, True])
def test_detached_codegen_preserves_original_closure(enable_dyge):
    """Both builds keep ordinary dispatch; only enabled builds retain capture factories."""
    source = '''void Foo() {
  auto run_task = [x, promises](const PyboostOpRunInfoPtr &op_run_info) { run(x, promises); };
  auto set_exception_task = [promises]() { fail(promises); };
  PyNativeAlgo::PyBoost::MaybeCaptureLazySchedulerReplayNode(op_run_info, run_task, set_exception_task);
  DispatchOp(run_task);
}
'''
    generated = _load_detached_factory_generator()(source, ['x'])
    command = ['c++', '-E', '-P', '-x', 'c++', '-']
    if enable_dyge:
        command.append('-DENABLE_DYGE')
    preprocessed = subprocess.run(command, input=generated, text=True, check=True, capture_output=True).stdout
    closure = 'auto run_task = [x, promises](const PyboostOpRunInfoPtr &op_run_info) { run(x, promises); };'
    assert preprocessed.count(closure) == (2 if enable_dyge else 1)
    assert preprocessed.count('DispatchOp(run_task);') == 1
    if enable_dyge:
        assert 'frame.Clone(promises)' in preprocessed
        assert 'frame.CloneInfo(op_run_info)' in preprocessed
        assert 'frame.Clone(std::make_tuple(x))' in preprocessed
    else:
        assert 'MaybeCaptureLazySchedulerReplayNode' not in preprocessed
        assert 'DetachedFrontend' not in preprocessed
