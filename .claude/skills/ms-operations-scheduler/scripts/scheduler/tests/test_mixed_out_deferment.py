"""Keep scoped failure checks strict in methods containing authorized out exclusions."""
import json
from pathlib import Path
import tempfile
import unittest

from opdev.project_stage import _condition_matches, scoped_deferments


class MixedOutDeferment(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.report = self.root / 'methods.jsonl'
        self.condition = {'phase': 'pta_tracing'}
        self.task = {'public_mechanism_status': 'scoped_deferred', 'public_mechanism_cases': [
            {'id': 'tracing', 'condition': self.condition}]}
        self.summary = {'effective_checks': 1, 'runtime_reports': ['actual-runtime.json'],
                        'raw_reports': [str(self.report)], 'deferred_cases': [
                            {'id': 'tracing', 'case': 'Case.mixed', 'condition': self.condition,
                             'error_signature': 'unavailable tracing adapter'}]}
        self.tracing = {'status': 'blocked', 'phase': 'pta_tracing',
                        'error': 'unavailable tracing adapter'}
        self.out = {'status': 'excluded_out', 'kwargs': {'out': {'tensor': True}}}

    def validate(self, events):
        rows = [{'case': 'Case.core', 'status': 'passed', 'events': [{'status': 'passed'}]},
                {'case': 'Case.mixed', 'status': 'parity_failure', 'events': events}]
        self.report.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return scoped_deferments(self.summary, self.task, self.root)

    def test_proven_out_event_does_not_need_tracing_signature(self):
        self.assertEqual(self.validate([self.tracing, self.out, {'status': 'passed'}]), ['tracing'])
        self.assertEqual(self.summary['effective_checks'], 1)

    def test_unproven_out_exclusion_is_rejected(self):
        for event in [{'status': 'excluded_out'}, {'status': 'excluded_out', 'kwargs': {'out': None}}]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.validate([self.tracing, event])

    def test_exact_sparse_tracing_out_is_excluded_without_passing_credit(self):
        event = {'status': 'excluded_out', 'phase': 'pta_tracing',
                 'error': 'out= outside phase-one scope'}
        self.assertEqual(self.validate([self.tracing, event]), ['tracing'])
        self.assertEqual(self.summary['effective_checks'], 1)

    def test_changed_sparse_out_identity_is_rejected(self):
        event = {'status': 'excluded_out', 'phase': 'pta_tracing',
                 'error': 'out= outside phase-one scope'}
        for modified in [dict(event, phase='other'), dict(event, error='other'),
                         dict(event, status='mismatch'), dict(event, status='blocked'),
                         dict(event, kwargs={'out': None})]:
            with self.subTest(event=modified), self.assertRaises(ValueError):
                self.validate([self.tracing, modified])
        with self.assertRaises(ValueError):
            self.validate([event])

    def test_real_mismatch_is_not_hidden_by_out(self):
        with self.assertRaises(ValueError):
            self.validate([self.tracing, self.out, {'status': 'mismatch', 'error': 'wrong dtype'}])

    def test_out_only_is_not_a_deferred_failure(self):
        with self.assertRaises(ValueError):
            self.validate([self.out])

    def test_changed_failure_condition_is_rejected(self):
        with self.assertRaises(ValueError):
            self.validate([dict(self.tracing, phase='other'), self.out])


class DtypeAlternatives(unittest.TestCase):
    def test_each_declared_dtype_matches_without_widening_to_dense(self):
        condition = {'dtypes': ['quint8', 'qint8', 'qint32']}
        for dtype in condition['dtypes']:
            event = {'args': [{'tensor': True, 'dtype': dtype, 'shape': [2, 2, 2]}]}
            self.assertTrue(_condition_matches(event, condition))
        self.assertFalse(_condition_matches({'args': [{'tensor': True, 'dtype': 'float32'}]}, condition))

    def test_mixed_undeclared_input_dtype_is_not_exempt(self):
        event = {'args': [{'tensor': True, 'dtype': 'quint8'}, {'tensor': True, 'dtype': 'float32'}]}
        self.assertFalse(_condition_matches(event, {'dtypes': ['quint8']}))

    def test_invalid_or_ambiguous_alternatives_are_rejected(self):
        event = {'args': [{'tensor': True, 'dtype': 'qint8'}]}
        for condition in [{'dtypes': []}, {'dtypes': 'qint8'}, {'dtypes': ['qint8', 'qint8']},
                          {'dtype': 'qint8', 'dtypes': ['qint8']}, {'dtypes': [None]}, {'dtypes': ['']}]:
            with self.subTest(condition=condition):
                self.assertFalse(_condition_matches(event, condition))

    def test_missing_runtime_dtype_cannot_match(self):
        self.assertFalse(_condition_matches({'args': []}, {'dtypes': ['qint8']}))

    def test_other_exact_conditions_are_still_required(self):
        event = {'args': [{'tensor': True, 'dtype': 'qint8'}], 'phase': 'unexpected'}
        self.assertFalse(_condition_matches(event, {'dtypes': ['qint8'], 'phase': 'pta_tracing'}))


if __name__ == '__main__':
    unittest.main()
