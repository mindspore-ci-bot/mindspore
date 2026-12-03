"""Offline regression and bounded-I/O checks for the evidence gates."""
import json
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import evidence_io
import execution_contracts as contracts
from runtime_artifacts import capture

class ExecutionContracts(unittest.TestCase):
    """Offline ExecutionContracts contract checks."""
    def setUp(self):
        self.tmp = ExitStack()
        self.addCleanup(self.tmp.close)
        self.root = Path(self.tmp.enter_context(tempfile.TemporaryDirectory()))
        self.proof = self.write('proof.txt', 'new infer branch')
        self.report = self.write('direct.json', json.dumps({'rows': [
            {'mode': mode, 'input': {'dtype': 'float16'}, 'status': 'passed', 'comparisons': [1]}
            for mode in ('PyNative', 'KBK')]}))
    def write(self, name, data):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        return p
    def ref(self, p):
        return {'path': str(p), 'sha256': evidence_io.digest(p)}
    def modes(self):
        return {'status': 'reviewed', 'rows': [
            {'mode': mode, 'previously_supported': True, 'basis': [self.ref(self.proof)],
             'requirements': [{'id': 'fp16', 'covers': ['regression', 'changed_behavior'],
                               'report': self.ref(self.report),
                               'selector': {'kind': 'rows', 'input': {'dtype': 'float16'}}}]}
            for mode in ('PyNative', 'KBK')]}
    def test_existing_mode_cannot_be_dropped_or_replaced_by_pynative(self):
        """Test existing mode cannot be dropped or replaced by pynative."""
        spec = self.modes()
        self.assertEqual(contracts.modes(self.root, {'mode': 'repair'}, spec)['KBK']['checks'], 1)
        spec['rows'][1]['requirements'] = []
        with self.assertRaisesRegex(ValueError, 'missing mode'):
            contracts.modes(self.root, {'mode': 'repair'}, spec)
        spec = self.modes()
        self.report.write_text(json.dumps({'rows': [{'mode': 'PyNative', 'input': {'dtype': 'float16'},
                                                     'status': 'passed', 'comparisons': [1]}]}))
        for row in spec['rows']:
            row['requirements'][0]['report'] = self.ref(self.report)
        with self.assertRaisesRegex(ValueError, 'mode comparison'):
            contracts.modes(self.root, {'mode': 'repair'}, spec)
    def test_repair_kbk_regression_suffices_without_new_behavior(self):
        spec = self.modes()
        spec['rows'][1]['requirements'][0]['covers'] = ['regression']
        self.assertEqual(contracts.modes(self.root, {'mode': 'repair'}, spec)['KBK'],
                         {'required': True, 'checks': 1})

    def test_repair_kbk_changed_behavior_does_not_replace_regression(self):
        spec = self.modes()
        spec['rows'][1]['requirements'][0]['covers'] = ['changed_behavior']
        with self.assertRaisesRegex(ValueError, 'missing regression'):
            contracts.modes(self.root, {'mode': 'repair'}, spec)

    def test_repair_pynative_still_requires_changed_behavior(self):
        spec = self.modes()
        spec['rows'][0]['requirements'][0]['covers'] = ['regression']
        with self.assertRaisesRegex(ValueError, 'changed-behavior scope: PyNative'):
            contracts.modes(self.root, {'mode': 'repair'}, spec)

    def test_new_operator_does_not_require_kbk(self):
        spec = self.modes()
        spec['rows'][1].update(previously_supported=False, requirements=[], reason='Task scope is PyNative')
        self.assertFalse(contracts.modes(self.root, {'mode': 'new'}, spec)['KBK']['required'])

    def kbk_deferment(self):
        """Build real synthetic before/after evidence for a graph-only regression."""
        before = self.write('before.xml', '<testsuite><testcase name="ok" classname="C"/>'
                            '<testcase name="kbk" classname="C"/></testsuite>')
        after = self.write('after.xml', '<testsuite><testcase name="ok" classname="C"/>'
                           '<testcase name="kbk" classname="C"><failure message="graph mechanism"/>'
                           '</testcase></testsuite>')
        unaffected = self.write('unaffected.xml', '<testsuite><testcase name="ok" classname="C"/></testsuite>')
        lib = self.write('baseline/runtime/lib.so', 'original library')
        manifest = self.write('baseline/manifest.json', json.dumps(
            {'commit': 'base', 'files': {'lib.so': {'sha256': evidence_io.digest(lib)}}}))
        runtime = self.write('runtime.json', json.dumps(
            {'artifact': str(manifest.parent), 'loaded_artifacts': [self.ref(lib)]}))
        case = {'id': 'graph-gap', 'classification': 'kbk_public_mechanism_regression',
                'condition': {'mode': 'KBK'}, 'mechanism': 'graph lowering',
                'root_cause': 'missing graph lowering capability', 'repair_attempts': 'tried input isolation',
                'reason': 'requires shared graph support', 'impact': 'one KBK testcase',
                'unaffected_core_path': 'PyNative passed', 'evidence': [self.ref(self.proof)]}
        acceptance = {'native_junit': self.ref(after), 'native_unaffected_junit': self.ref(unaffected),
                      'native_deferred': [{'id': 'graph-gap', 'case': 'kbk', 'condition': {'mode': 'KBK'},
                                           'error_signature': 'graph mechanism'}],
                      'native_baseline': {'manifest': self.ref(manifest), 'runtime': self.ref(runtime),
                                          'junit': self.ref(before)}, 'whole_suite_passed': False}
        spec = self.modes()
        spec['rows'][1]['requirements'] = [{'id': 'kbk', 'covers': ['regression'],
            'deferred_id': 'graph-gap', 'report': self.ref(after),
            'selector': {'kind': 'junit', 'name': 'kbk', 'classname': 'C'}}]
        task = {'mode': 'repair', 'base_commit': 'base', 'public_mechanism_status': 'scoped_deferred',
                'public_mechanism_cases': [case],
                'tests': {'native': {'verdict': 'passed_with_deferred', 'effective_checks': 1}},
                'quality': {'execution_modes': spec, 'acceptance': acceptance}}
        return task, spec

    def test_diagnosed_kbk_regression_is_deferred_without_counting_as_passed(self):
        task, spec = self.kbk_deferment()
        result = contracts.modes(self.root, task, spec)
        self.assertEqual(result['PyNative']['checks'], 1)
        self.assertEqual(result['KBK'], {'required': True, 'checks': 0, 'deferred_checks': 1,
                                         'deferred_ids': ['graph-gap']})

    def test_kbk_regression_needs_diagnosis_and_repair_attempts(self):
        for key in ('classification', 'root_cause', 'repair_attempts'):
            with self.subTest(key=key):
                task, spec = self.kbk_deferment()
                task['public_mechanism_cases'][0].pop(key)
                with self.assertRaises(ValueError):
                    contracts.modes(self.root, task, spec)

    def test_pynative_cannot_use_kbk_deferment(self):
        task, spec = self.kbk_deferment()
        spec['rows'][0]['requirements'][0]['deferred_id'] = 'graph-gap'
        with self.assertRaisesRegex(ValueError, 'PyNative failures'):
            contracts.modes(self.root, task, spec)

    def test_kbk_deferment_does_not_bypass_pynative_failure(self):
        task, spec = self.kbk_deferment()
        self.report.write_text(json.dumps({'rows': [{'mode': 'PyNative', 'input': {'dtype': 'float16'},
                                                     'status': 'failed', 'comparisons': []}]}))
        spec['rows'][0]['requirements'][0]['report'] = self.ref(self.report)
        with self.assertRaisesRegex(ValueError, 'mode comparison'):
            contracts.modes(self.root, task, spec)

    def test_kbk_skipped_baseline_cannot_become_regression_deferment(self):
        task, spec = self.kbk_deferment()
        before = self.write('before.xml', '<testsuite><testcase name="ok" classname="C"/>'
                            '<testcase name="kbk" classname="C"><skipped/></testcase></testsuite>')
        task['quality']['acceptance']['native_baseline']['junit'] = self.ref(before)
        with self.assertRaisesRegex(ValueError, 'untested base'):
            contracts.modes(self.root, task, spec)

    def test_kbk_regression_requires_exact_mode_case_and_original_failed_report(self):
        task, spec = self.kbk_deferment()
        spec['rows'][1]['requirements'][0]['selector']['classname'] = 'another-mode'
        with self.assertRaisesRegex(ValueError, 'untested base'):
            contracts.modes(self.root, task, spec)

    def test_kbk_regression_rejects_modified_base_artifact(self):
        task, spec = self.kbk_deferment()
        manifest = self.write('baseline/manifest.json', json.dumps({'commit': 'development'}))
        task['quality']['acceptance']['native_baseline']['manifest'] = self.ref(manifest)
        with self.assertRaisesRegex(ValueError, 'unmodified task base'):
            contracts.modes(self.root, task, spec)
    def test_skipped_junit_is_not_mode_validation(self):
        p = self.write('native.xml', '<testsuite><testcase name="case[0]" classname="C">'
                                    '<skipped/></testcase></testsuite>')
        spec = self.modes()
        spec['rows'][1]['requirements'][0].update(
            report=self.ref(p), selector={'kind': 'junit', 'name': 'case[0]', 'classname': 'C'})
        with self.assertRaisesRegex(ValueError, 'not passed'):
            contracts.modes(self.root, {'mode': 'repair'}, spec)
    def build(self):
        self.write('runs/1-build.json', json.dumps({'after': {'tree': 'tree1'}}))
        runtime = self.write('runtime.json', json.dumps({'loaded_artifacts': [self.ref(self.proof)]}))
        return {'status': 'reviewed', 'source_tree': 'tree1', 'inputs': [self.ref(self.proof)],
                'generation': 'required', 'generated': [self.ref(self.proof)], 'artifacts': [self.ref(self.proof)],
                'runtime_reports': [self.ref(runtime)], 'probes': [{'file': self.ref(self.proof),
                    'contains': ['new infer'], 'absent': ['old guard'],
                    'reason': 'Changed branch must reach merged source'}]}
    def test_stale_generated_source_fails_even_with_matching_hash(self):
        """Test stale generated source fails even with matching hash."""
        spec = self.build()
        contracts.build(self.root, spec)
        self.proof.write_text('old guard')
        spec['probes'][0]['file'] = self.ref(self.proof)
        for key in ('inputs', 'generated', 'artifacts'):
            spec[key] = [self.ref(self.proof)]
        runtime = self.write('runtime.json', json.dumps({'loaded_artifacts': [self.ref(self.proof)]}))
        spec['runtime_reports'] = [self.ref(runtime)]
        with self.assertRaisesRegex(ValueError, 'probe failed'):
            contracts.build(self.root, spec)
    def test_loaded_library_must_match_built_library(self):
        spec = self.build()
        p = self.write('runtime.json', json.dumps({'loaded_artifacts': [{'path': str(self.proof), 'sha256': 'old'}]}))
        spec['runtime_reports'] = [self.ref(p)]
        with self.assertRaisesRegex(ValueError, 'hashes differ'):
            contracts.build(self.root, spec)
    def test_source_tree_must_match_original_build(self):
        spec = self.build()
        spec['source_tree'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'source tree'):
            contracts.build(self.root, spec)
    def test_hash_reuse_and_change_invalidation(self):
        vars(evidence_io)['_cache'].clear()
        with patch.object(Path, 'open', autospec=True, side_effect=Path.open) as opened:
            first = evidence_io.digest(self.proof)
            evidence_io.digest(self.proof)
            self.assertEqual(opened.call_count, 1)
            self.proof.write_text('different')
            self.assertNotEqual(first, evidence_io.digest(self.proof))
            self.assertEqual(opened.call_count, 3)
    def test_runtime_capture_rejects_library_not_loaded(self):
        with self.assertRaisesRegex(ValueError, 'not loaded'):
            capture(self.root / 'out.json', [self.proof])

if __name__ == '__main__':
    unittest.main()
