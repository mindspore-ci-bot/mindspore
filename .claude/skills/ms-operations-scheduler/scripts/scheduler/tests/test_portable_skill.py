"""Exercise the shipped entry point after relocation, with an empty user home."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


class PortableSkill(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.skill = self.root / 'relocated skill'
        source = Path(__file__).resolve().parents[3]
        shutil.copytree(source, self.skill, ignore=shutil.ignore_patterns(
            '__pycache__', '*.pyc', '*.egg-info', '.venv'))
        self.home = self.root / 'empty-home'
        self.home.mkdir()
        self.cwd = self.root / 'unrelated-cwd'
        self.cwd.mkdir()
        self.entry = self.skill / 'scripts/scheduler/bin/opdev'
        self.env = dict(os.environ, HOME=str(self.home), OPDEV_PYTHON=sys.executable)
        for key in ('PYTHONPATH', 'PYTHONHOME', 'OPDEV_OPERATOR_SKILL',
                    'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH', 'CONDA_PREFIX'):
            self.env.pop(key, None)

    def run_cli(self, *args):
        return subprocess.run([str(self.entry), *args], env=self.env, cwd=self.cwd,
                              capture_output=True, text=True, timeout=30, check=True)

    def test_help_works_without_an_installed_opdev_or_machine_file(self):
        result = self.run_cli('--help')
        self.assertIn('machine-check', result.stdout)
        self.assertIn('submit', result.stdout)
        self.assertFalse((self.home / '.codex').exists())

    def test_machine_preflight_initialization_and_status_use_relocated_engine(self):
        repo = self.root / 'fixture-repo'
        repo.mkdir()
        for args in [('init', '-q'), ('config', 'user.name', 'Fixture'),
                     ('config', 'user.email', 'fixture@example.invalid')]:
            subprocess.run(['git', '-C', str(repo), *args], check=True,
                           capture_output=True)
        (repo / 'fixture.txt').write_text('portable source snapshot')
        subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'fixture'], check=True)
        commit = subprocess.check_output(
            ['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        companion = self.root / 'configured-operator-skill'
        companion.mkdir()
        (companion / 'SKILL.md').write_text('Fixture companion; no model is invoked.')
        profile = {
            'version': 2,
            'paths': {'repo': str(repo), 'python': sys.executable,
                      'skill': str(companion), 'state': './state',
                      'worktrees': './worktrees', 'locks': './locks'},
            'resources': {'chip': 'A5', 'devices': [], 'agents': 1,
                          'build_slots': 1, 'tests': 1},
            'agent': {'kind': 'codex', 'model': None},
            'sources': {name: {'repo': str(repo), 'commit': commit}
                        for name in ('pta', 'op_plugin', 'parity')},
            'testing': {'parity': {'repo': str(repo), 'branch': 'HEAD'},
                        'atk': {'enabled': False}},
            'runtime': {},
            'build': {'args': ['-e', 'ascend'], 'jobs': 1},
        }
        path = self.root / 'machine.yaml'
        path.write_text(yaml.safe_dump(profile))
        result = json.loads(self.run_cli('machine-check', str(path)).stdout)
        self.assertTrue(result['passed'], result)
        self.run_cli('--machine', str(path), 'init')
        self.run_cli('--state', str(self.root / 'state'), 'status')
        config = json.loads((self.root / 'state/config.json').read_text())
        pinned = [Path(name) for name in config['input_hashes']
                  if '/opdev/' in name]
        self.assertTrue(pinned)
        self.assertTrue(all(name.is_relative_to(self.skill) for name in pinned))
        self.assertFalse((self.home / '.codex').exists())


if __name__ == '__main__':
    unittest.main()
