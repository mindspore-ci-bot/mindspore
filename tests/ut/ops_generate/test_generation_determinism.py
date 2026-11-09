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
"""Generation must not invalidate build inputs when the YAML is unchanged."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


SOURCE_ROOT = Path(__file__).resolve().parents[3]
GENERATOR = Path('mindspore/python/mindspore/ops_generate')


def prepare_source(destination):
    """Keep generation isolated from the source checkout and installed MindSpore."""
    directories = (GENERATOR, Path('mindspore/ops/op_def/yaml'),
                   Path('mindspore/ops/op_def/deprecated'), Path('mindspore/ops/op_def/func_op'),
                   Path('mindspore/ops/api_def'),
                   Path('mindspore/ops/kernel/ascend/aclnn/kernel_mod_impl/customize'),
                   Path('mindspore/ops/kernel/host/view'))
    for relative in directories:
        shutil.copytree(SOURCE_ROOT / relative, destination / relative,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    relative = Path('mindspore/python/mindspore/ops/tensor_method.py')
    (destination / relative).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE_ROOT / relative, destination / relative)
    for template in (SOURCE_ROOT / 'mindspore').rglob('*.tpl'):
        relative = template.relative_to(SOURCE_ROOT)
        (destination / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template, destination / relative)


def generate(source, seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, str(source / GENERATOR / 'gen_ops.py')],
                            cwd=source, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    files = json.loads((source / 'gen_file_lists.json').read_text())
    return {str(Path(name).relative_to(source)):
            (hashlib.sha256(Path(name).read_bytes()).hexdigest(), Path(name).stat().st_mtime_ns)
            for name in files}


def test_all_generated_files_are_stable_across_hash_seeds(tmp_path):
    """Different Python processes must preserve content and mtimes of all outputs."""
    prepare_source(tmp_path)
    before = generate(tmp_path, 0)
    assert before
    for seed in (1, 2):
        after = generate(tmp_path, seed)
        assert before.keys() == after.keys()
        changed = [name for name in before if before[name] != after[name]]
        assert not changed, f'Unchanged inputs regenerated these files: {changed}'
