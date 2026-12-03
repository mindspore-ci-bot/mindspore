"""Offline delivery protocol fixtures and boundary checks."""
import hashlib
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest
import argparse
import contextlib
import io
import subprocess

import delivery_protocol as protocol
import quality_contracts as quality


class DeliveryProtocol(unittest.TestCase):
    """Offline DeliveryProtocol contract checks."""
    def setUp(self):
        self.temp = ExitStack()
        self.addCleanup(self.temp.close)
        self.root = Path(self.temp.enter_context(tempfile.TemporaryDirectory()))

    def write(self, name, text):
        path = self.root / name
        path.write_text(text)
        return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

    def test_analysis_reads_one_plan_without_duplicate_task_fields(self):
        """Test analysis reads one plan without duplicate task fields."""
        plan = {'operator': 'mint.op', 'pta_chain': 'pta', 'ms_chain': 'ms',
                'root_cause': {'conclusion': 'infer'}, 'api': {'changed': False},
                'backward': 'preserved', 'mechanisms': 'existing'}
        self.write('implementation-plan.json', json.dumps(plan))
        task = {'operator': 'mint.op', 'workflow_contract': {'material_schema': 2}}
        self.assertEqual(protocol.analysis(self.root, task)['root_cause_or_plan'], 'infer')
        self.assertNotIn('analysis', task)
        plan['root_cause']['conclusion'] = 'new finding'
        self.write('implementation-plan.json', json.dumps(plan))
        self.assertEqual(protocol.analysis(self.root, task)['root_cause_or_plan'], 'new finding')

    def test_plan_references_reuse_evidence_but_do_not_waive_validation(self):
        self.write('implementation-plan.json', json.dumps({'behavior_contract': {'status': 'pending'}}))
        task = {'operator': 'mint.op', 'workflow_contract': {'material_schema': 2},
                'quality': {'behavior_contract': {'from_plan': 'behavior_contract'}}}
        resolved = protocol.quality_view(self.root, task)
        with self.assertRaises(ValueError):
            quality.validate_behavior_contract(self.root, resolved['behavior_contract'])
        task['quality']['acceptance'] = {'from_plan': 'acceptance'}
        with self.assertRaises(ValueError):
            protocol.quality_view(self.root, task)

    def test_chip_coverage_uses_single_plan_source(self):
        coverage = {'status': 'pending'}
        self.write('implementation-plan.json', json.dumps({'chip_coverage': coverage}))
        task = {'operator': 'mint.op', 'workflow_contract': {'material_schema': 2},
                'quality': {'chip_coverage': {'from_plan': 'chip_coverage'}}}
        self.assertEqual(protocol.quality_view(self.root, task)['chip_coverage'], coverage)
        with self.assertRaisesRegex(ValueError, 'chip coverage not reviewed'):
            quality.validate_chip_coverage(self.root, task,
                protocol.quality_view(self.root, task)['chip_coverage'])

    def test_log_noise_groups_once_but_dtype_changes_remain_distinct(self):
        log = self.root / 'run.log'
        log.write_text('[ERROR] 2026-11-23 10:01:02 PID:12 unsupported float64\n'
                       '[ERROR] 2026-11-23 10:01:03 PID:13 unsupported float64\n'
                       '[ERROR] 2026-11-23 10:01:04 PID:14 unsupported int64\n')
        groups = protocol.log_groups([log], 'mint.op')
        self.assertEqual(len(groups), 2)
        self.assertEqual(sorted(len(g['occurrences']) for g in groups.values()), [1, 2])

    def test_traceback_group_includes_actual_cause(self):
        log = self.root / 'run.log'
        log.write_text('Traceback (most recent call last):\n  File "a.py", line 1\nValueError: dim=2\n'
                       'Traceback (most recent call last):\n  File "a.py", line 1\nRuntimeError: dim=2\n')
        self.assertEqual(len(protocol.log_groups([log], 'mint.op')), 2)

    def test_grouped_logs_preserve_raw_sha_and_reject_new_errors(self):
        """Test grouped logs preserve raw sha and reject new errors."""
        ref = self.write('run.log', '[ERROR] PID:1 unsupported float64\n[ERROR] PID:2 unsupported float64\n')
        groups = protocol.log_groups([ref['path']], 'mint.op')
        note = self.write('diagnosis.md', 'fixture original error diagnosis')
        spec = {'schema': 2, 'status': 'reviewed', 'files': [ref],
                'groups': [{'id': ident, 'status': 'explained', 'reason': 'fixture',
                            'impact': 'negative fixture only', 'evidence': [note]} for ident in groups]}
        task = {'operator': 'mint.op', 'delivery': {'pr_body': 'pr.md'}}
        self.assertEqual(quality.validate_logs(self.root, task, spec, []), [])
        ref2 = self.write('run.log', '[ERROR] PID:3 unsupported int32\n')
        spec['files'] = [ref2]
        with self.assertRaisesRegex(ValueError, 'unknown|unclassified'):
            quality.validate_logs(self.root, task, spec, [])

    def test_quality_errors_are_collected_in_one_round(self):
        task = {'operator': 'mint.op', 'quality': quality.blank(), 'mode': 'repair', 'api_changed': False}
        findings = []
        quality.validate(self.root, task, [], findings=findings)
        self.assertGreaterEqual(len(findings), 8)
        self.assertIn('acceptance', {r['section'] for r in findings})
        self.assertIn('documentation', {r['section'] for r in findings})
        with self.assertRaises(ValueError):
            quality.validate(self.root, task, [])

    def test_findings_distinguish_publication_format_from_runtime_failure(self):
        formatting = protocol.finding('PR draft template', 'template guidance comments')
        runtime = protocol.finding('quality evidence and retrospective',
                                   'built/loaded artifact hashes differ', 'build_provenance')
        self.assertEqual((formatting['failure_kind'], formatting['repair_stage']), ('review_material', 'review'))
        self.assertEqual((runtime['failure_kind'], runtime['repair_stage']), ('runtime_origin', 'test'))

    def test_init_preserves_host_directory_and_refuses_reinitialization(self):
        """Test init preserves host directory and refuses reinitialization."""
        import operator_task
        repo = self.root / 'repo'
        repo.mkdir()
        for args in [('init', '-q'), ('config', 'user.name', 'Fixture'), ('config', 'user.email', 'f@example.invalid')]:
            subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
        (repo / 'x.py').write_text('pass')
        subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(repo), 'commit', '-qm', 'base'], check=True)
        directory = self.root / 'host-task'
        directory.mkdir()
        (directory / 'agent-session.json').write_text('{"session":"original"}')
        args = argparse.Namespace(repo=str(repo), base='HEAD', operator='mint.op', mode='repair',
                                  directory=str(directory), target_repo='fixture/ms', target_branch='next_gen')
        with contextlib.redirect_stdout(io.StringIO()):
            operator_task.init(args)
        self.assertEqual(json.loads((directory / 'agent-session.json').read_text())['session'], 'original')
        with self.assertRaises(operator_task.CheckError):
            operator_task.init(args)


if __name__ == '__main__':
    unittest.main()
