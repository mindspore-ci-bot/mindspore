import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from opdev.admission import AdmissionBlocked, inspect_plan, run, selected


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'snapshot' / 'test_op.py'
        self.source.parent.mkdir()
        self.source.write_text('class TestOp:\n    def test_good(self): pass\n    def test_bad(self): pass\n')
        self.attempt = self.root / 'attempt'
        self.attempt.mkdir()
        (self.root / 'state/tasks/op').mkdir(parents=True)
        self.runner = self.root / 'baseline.py'
        self.runner.write_text('''import json, pathlib, sys
path=pathlib.Path(sys.argv[1]);path.parent.mkdir(parents=True,exist_ok=True)
rows=[{'case':'TestOp.test_good','status':'passed'},
      {'case':'TestOp.test_bad','status':'failure'}]
path.write_text(''.join(json.dumps(row)+'\\n' for row in rows))
raise SystemExit(1)
''')
        self.plan = {'sources': [{'snapshot': 'pta', 'path': 'test_op.py',
                                 'sha256': hashlib.sha256(self.source.read_bytes()).hexdigest(),
                                 'methods': ['TestOp.test_good', 'TestOp.test_bad'],
                                 'method_kinds': {'TestOp.test_good': 'numerical',
                                                  'TestOp.test_bad': 'exception'},
                                 'target_api': 'torch.op'}],
                     'adapter': {'status': 'supported', 'evidence': [str(self.source)]},
                     'baseline': {'argv': [sys.executable, str(self.runner),
                                           '{attempt}/baseline/methods.jsonl'],
                                  'reports': ['{attempt}/baseline/**/methods.jsonl',
                                              '{attempt}/baseline/methods.jsonl']}}
        self.request = {'config': {'state': str(self.root / 'state'),
                                   'source_snapshots': {'pta': str(self.source.parent)}},
                        'spec': {'worktree': str(self.root), 'operator': 'mint.op'},
                        'task': {'id': 'op'}, 'directory': str(self.attempt), 'device': 5}

    def test_partial_original_pta_failure_does_not_block_valid_methods(self):
        self.plan['baseline']['reports'] = ['{attempt}/baseline/methods.jsonl']
        result = run(self.request, self.plan)
        self.assertEqual(result['status'], 'passed')
        report = json.loads((self.root / 'state/tasks/op/admission-result.json').read_text())
        self.assertEqual(report['passed_methods'], 1)
        self.assertEqual(report['baseline_exit'], 1)
        self.assertEqual(report['statuses']['TestOp.test_bad'], ['failure'])

    def test_overlapping_report_globs_do_not_double_count_methods(self):
        outcome = run(self.request, self.plan)
        self.assertEqual(outcome['status'], 'passed')
        report = json.loads((self.root / 'state/tasks/op/admission-result.json').read_text())
        self.assertEqual(report['passed_methods'], 1)

    def test_missing_or_disabled_method_blocks_before_development(self):
        self.plan['sources'][0]['methods'] = ['TestOp.missing']
        self.plan['sources'][0]['method_kinds'] = {'TestOp.missing': 'numerical'}
        with self.assertRaisesRegex(AdmissionBlocked, 'missing'):
            inspect_plan(self.plan, self.request['config']['source_snapshots'])
        self.plan['sources'][0]['methods'] = ['TestOp.test_bad']
        self.plan['sources'][0]['method_kinds'] = {'TestOp.test_bad': 'exception'}
        self.plan['baseline']['reports'] = ['{attempt}/baseline/methods.jsonl']
        with self.assertRaisesRegex(AdmissionBlocked, 'all selected'):
            run(self.request, self.plan)

    def test_adapter_blocker_stops_before_development(self):
        self.plan['adapter']['status'] = 'blocked'
        with self.assertRaises(AdmissionBlocked) as error:
            inspect_plan(self.plan, self.request['config']['source_snapshots'])
        self.assertEqual(error.exception.kind, 'shared_mechanism')

    def test_runner_summary_is_not_parsed_as_method_jsonl(self):
        summary = self.attempt / 'baseline' / 'summary.json'
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text('{"files": 1, "methods": 2}')
        self.plan['sources'][0]['method_kinds']['TestOp.test_bad'] = 'negative'
        self.plan['baseline']['reports'] = ['{attempt}/baseline/summary.json',
                                            '{attempt}/baseline/methods.jsonl']
        outcome = run(self.request, self.plan)
        self.assertEqual(outcome['status'], 'passed')

    def test_contract_kind_is_a_supported_api_check(self):
        self.plan['sources'][0]['method_kinds']['TestOp.test_bad'] = 'contract'
        self.plan['baseline']['reports'] = ['{attempt}/baseline/methods.jsonl']
        self.assertEqual(run(self.request, self.plan)['status'], 'passed')

    def test_pytorch_device_instantiation_preserves_source_method_identity(self):
        self.assertTrue(selected('TestSortAndSelectPRIVATEUSE1.test_isin_npu_float32',
                                 'TestSortAndSelect.test_isin'))
        self.assertTrue(selected('TestSortAndSelectPRIVATEUSE1.test_isin_different_dtypes_npu',
                                 'TestSortAndSelect.test_isin_different_dtypes'))
        self.assertFalse(selected('TestSortAndSelectPRIVATEUSE1.test_isin_different_dtypes_npu',
                                  'TestSortAndSelect.test_isin'))

    def test_malformed_method_report_is_a_named_admission_blocker(self):
        self.runner.write_text('''import pathlib,sys
p=pathlib.Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
p.write_text('[bad report]\\n')
''')
        self.plan['baseline']['reports'] = ['{attempt}/baseline/methods.jsonl']
        with self.assertRaisesRegex(AdmissionBlocked, 'invalid methods.jsonl'):
            run(self.request, self.plan)


if __name__ == '__main__':
    unittest.main()
