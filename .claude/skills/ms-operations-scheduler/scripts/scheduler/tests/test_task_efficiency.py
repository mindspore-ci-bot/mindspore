import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from opdev import lifecycle, task_material, task_runner
from opdev.util import digest, git, save
from opdev.worker import archive_generated_test_files, commit_development


class TaskEfficiency(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_audit_yaml_is_not_executable_but_runner_still_invalidates(self):
        runner = self.root / 'runner.py'
        runner.write_text('x=1')
        before = task_material.execution_files(self.root)
        audit = self.root / 'audit'
        audit.mkdir()
        (audit / 'template.yml').write_text('form: feature')
        self.assertEqual(before, task_material.execution_files(self.root))
        runner.write_text('x=2')
        self.assertNotEqual(before, task_material.execution_files(self.root))

    def test_manifest_rejects_unregistered_executables_and_escapes(self):
        (self.root / 'runner.py').write_text('x=1')
        save(self.root / 'execution-inputs.json', {'schema': 1, 'files': ['runner.py']})
        task_material.execution_files(self.root)
        (self.root / 'unlisted.sh').write_text('exit 0')
        with self.assertRaisesRegex(ValueError, 'unregistered'):
            task_material.execution_files(self.root)
        save(self.root / 'execution-inputs.json', {'schema': 1, 'files': ['../outside.py']})
        with self.assertRaises(ValueError):
            task_material.execution_files(self.root)

    def test_capture_only_new_refs_and_never_rewrites_old_hashes(self):
        source = self.root / 'source.cc'
        source.write_text('source')
        save(self.root / 'implementation-plan.json', {'evidence': [{'path': str(source), 'capture': True}]})
        task_material.capture_evidence(self.root)
        record = json.loads((self.root / 'implementation-plan.json').read_text())
        self.assertEqual(record['evidence'][0]['sha256'], digest(source))
        source.write_text('changed')
        task_material.capture_evidence(self.root)
        self.assertNotEqual(json.loads((self.root / 'implementation-plan.json').read_text())['evidence'][0]['sha256'], digest(source))

    def test_preflight_collects_all_missing_prerequisites(self):
        with self.assertRaises(ValueError) as error:
            task_material.preflight({'required_assets': [str(self.root / 'missing')]}, {'base': 'base'})
        self.assertIn('baseline manifest', str(error.exception))
        self.assertIn('baseline reports', str(error.exception))
        self.assertIn('test asset', str(error.exception))

    def test_preflight_checks_baseline_library_not_just_manifest_title(self):
        artifact = self.root / 'artifact'
        library = artifact / 'runtime/lib.so'
        library.parent.mkdir(parents=True)
        library.write_bytes(b'fixture library')
        save(artifact / 'manifest.json', {'commit': 'base', 'files': {'lib.so': {'sha256': digest(library)}}})
        runtime = self.root / 'runtime.json'
        save(runtime, {'artifact': str(artifact), 'loaded_artifacts': [{'path': str(library), 'sha256': digest(library)}]})
        report = self.root / 'before.json'
        save(report, {'fixture': 'baseline observations'})
        plan = {'ms_baseline': {'artifact': str(artifact), 'reports': [{'path': str(report), 'sha256': digest(report)}],
                                'runtime_report': {'path': str(runtime), 'sha256': digest(runtime)}}}
        self.assertEqual(task_material.preflight(plan, {'base': 'base'})['artifact'], str(artifact))
        library.write_bytes(b'other library')
        with self.assertRaisesRegex(ValueError, 'another artifact'):
            task_material.preflight(plan, {'base': 'base'})

    def test_generated_outputs_archived_without_loosening_source_scope(self):
        repo = self.root / 'repo'
        repo.mkdir()
        for args in [('init', '-q'), ('config', 'user.name', 'Fixture'), ('config', 'user.email', 'f@example.invalid')]:
            git(repo, *args)
        (repo / 'source.cc').write_text('one')
        git(repo, 'add', '.')
        git(repo, 'commit', '-qm', 'base')
        base = git(repo, 'rev-parse', 'HEAD')
        (repo / 'fusion_result.json').write_text('{}')
        dump = repo / 'extra-info/data-dump/0'
        dump.mkdir(parents=True)
        (dump / 'exception_info.1').write_text('runtime diagnostic')
        (repo / 'unexpected.cc').write_text('must not be ignored')
        task_file = self.root / 'task.json'
        save(task_file, {'scope': {'source.cc': {}}})
        archived = archive_generated_test_files(repo, task_file, self.root / 'attempt')
        self.assertEqual(len(archived), 2)
        self.assertTrue((repo / 'unexpected.cc').exists())
        self.assertFalse((repo / 'fusion_result.json').exists())
        (repo / 'fusion_result.json').write_text('{"second":true}')
        again = archive_generated_test_files(repo, task_file, self.root / 'attempt')
        self.assertNotEqual(archived[1]['path'], again[0]['path'])
        self.assertTrue(Path(archived[1]['path']).exists())
        with self.assertRaisesRegex(ValueError, 'outside declared'):
            commit_development(repo, {'commit_sha': base}, {'base': base}, task_file)

    def test_standard_definition_compiles_without_operator_launcher(self):
        definition = self.root / 'test-definition.yaml'
        definition.write_text('''schema: 1
sources: [parity]
runs:
  - kind: native
    mode: pytest
    nodes: ['{worktree}/tests/test_op.py']
    inputs: ['{worktree}/tests/test_op.py']
  - kind: pta
    mode: script
    script: '{parity}/runner.py'
    summary: '{attempt}/raw.json'
    registry: '{parity}/op.yaml'
    inputs: ['{parity}/runner.py']
''')
        plan = task_runner.compile_plan(definition, self.root / 'test-plan.json')
        self.assertEqual([r['kind'] for r in plan['runs']], ['native', 'pta'])
        self.assertIn('opdev.task_runner', plan['runs'][0]['argv'])
        self.assertIn('{parity}/op.yaml', plan['runs'][1]['inputs'])

    def test_runner_uses_real_child_exit_and_junit_without_device_warmup(self):
        values = {'attempt': str(self.root), 'artifact': '/frozen', 'worktree': '/source',
                  'device': '0', 'python': sys.executable}
        item = {'kind': 'native', 'mode': 'pytest', 'nodes': ['test_op.py']}
        def child(argv, **kwargs):
            save(self.root / 'runs-native/runtime.json', {'loaded_artifacts': ['verified']})
            (self.root / 'runs-native/junit.xml').write_text('<testsuite><testcase name="ok"/><testcase name="skip"><skipped/></testcase></testsuite>')
            self.assertIn('opdev.test_process', argv)
            self.assertNotIn('warmup', str(argv))
            return subprocess.CompletedProcess(argv, 0)
        with patch('opdev.task_runner.subprocess.run', side_effect=child):
            report = task_runner.run_item(item, values, 'runs')
        self.assertEqual((report['effective_checks'], report['skipped']), (1, 1))
        with patch('opdev.task_runner.subprocess.run', return_value=subprocess.CompletedProcess([], 1)):
            failed = task_runner.run_item(item, values, 'runs')
        self.assertEqual((failed['verdict'], failed['effective_checks']), ('failed', 0))

    def test_framework_failures_never_restore_develop(self):
        self.assertEqual(lifecycle.recovery_stage({'stage': 'review'}, {'failure_kind': 'acceptance_validator'}), 'review')
        self.assertEqual(lifecycle.recovery_stage({'stage': 'triage'}, {'failure_kind': 'test_framework'}), 'test')
        self.assertEqual(lifecycle.recovery_stage({'stage': 'triage'},
                         {'failure_kind': 'acceptance_validator', 'failed_stage': 'test'}), 'test')

    def test_controller_requires_real_child_reports_not_parent_import(self):
        values = {'attempt': str(self.root), 'artifact': '/frozen', 'worktree': '/source',
                  'device': '0', 'python': sys.executable}
        summary = self.root / 'raw.json'
        item = {'kind': 'pta', 'mode': 'script', 'script': 'existing-controller.py',
                'summary': str(summary), 'orchestrates_children': True}
        save(summary, {'verdict': 'passed', 'effective_checks': 3, 'runtime_reports': ['/actual-child.json']})
        with patch('opdev.task_runner.subprocess.run', return_value=subprocess.CompletedProcess([], 0)) as child:
            result = task_runner.run_item(item, values, 'runs')
        self.assertEqual(child.call_args[0][0], [sys.executable, 'existing-controller.py'])
        self.assertEqual(result['runtime_reports'], ['/actual-child.json'])
        save(summary, {'verdict': 'passed', 'effective_checks': 3})
        with patch('opdev.task_runner.subprocess.run', return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(ValueError, 'actual child-process'):
                task_runner.run_item(item, values, 'runs')


if __name__ == '__main__':
    unittest.main()
