"""Mixed optimizer contracts retain metadata, exceptions and actual step precision separately."""
import copy
import hashlib
import json
import unittest

from test_acceptance_counts import AcceptanceCounts
import quality_contracts as quality


class OptimizerContracts(unittest.TestCase):
    """Offline OptimizerContracts contract checks."""
    spec: dict

    ref = AcceptanceCounts.ref
    compare = AcceptanceCounts.compare
    event = AcceptanceCounts.event
    def setUp(self):
        AcceptanceCounts.setUp(self)
        self.spec.update(kind='mixed_contract', count_unit='passed_methods')

    def metadata(self):
        return {'status': 'metadata_only', 'phase': 'constructor',
                'execution': {'public_api': True, 'actual_entry': 'mindspore.mint.op',
                              'phase': 'constructor', 'entry_kind': 'optimizer'},
                'forward': {'passed': True, 'numerical_validation': False,
                            'validation_limit': 'optimizer_constructor_contract'},
                'contract_checks': [{'kind': 'sequence', 'passed': True,
                                     'children': [{'kind': 'scalar', 'passed': True,
                                                   'numerical_validation': False}]}]}

    def rejection(self):
        event = self.metadata()
        execution = event['execution']
        return {'status': 'both_raised', 'phase': 'constructor', 'execution': execution,
                'exception_source': 'source_assertion', 'pta_error': 'invalid lr',
                'forward': {'passed': True, 'numerical_validation': False,
                            'validation_limit': 'source_constructor_exception'},
                'exception_contract': {'expected_types': ['ValueError'], 'pattern': 'lr',
                                       'type_matches': True, 'message_matches': True, 'phase_matches': True},
                'negative_check': {'status': 'rejected', 'phase': 'constructor', 'error': 'invalid lr',
                                   'exception_mro': ['ValueError', 'Exception'], 'execution': dict(execution)}}

    def methods(self, rows):
        """Methods."""
        for row in rows:
            row.setdefault('source_status', 'passed')
            row.setdefault('source', 'optim.py')
            row.setdefault('upstream_sha256', 'a' * 64)
        original = [{'case': row['case'], 'source': row['source'], 'status': getattr(self, 'original_status', 'passed')}
                    for row in rows]
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps({'jobs': [{'file': 'optim.py',
            'runtime_methods': [row['case'] for row in rows] + getattr(self, 'extra_manifest_methods', []),
                                                  'upstream_sha256': 'a' * 64}]}))
        reference = self.ref('original.jsonl', original)
        reference.update(format='jsonl', manifest={'path': str(manifest),
                         'sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()})
        self.spec['original_reports'] = [reference]
        self.spec['raw_reports'] = [self.ref('mixed.jsonl', rows)]
        self.task['tests']['pta']['effective_checks'] = len(rows)
        return quality.validate_acceptance(self.root, self.task, self.spec)


    def output(self):
        event = self.event(self.compare(optimizer_stage='after_step', reference_device='npu:0'))
        event.update(phase='step', reference_devices=['npu:0'])
        event['execution'].update(entry_kind='optimizer', phase='step')
        event['comparisons'].insert(0, self.compare(optimizer_stage='before_step', reference_device='npu:0'))
        return event

    def test_input_state_comparisons_never_inflate_output_precision(self):
        result = self.methods([{'case': 'T.step', 'status': 'passed', 'events': [self.output()]}])
        self.assertEqual(result['numerical_checks'], 1)
        self.assertEqual(result['optimizer_output_checks_by_reference'], {'npu:0': 1})
        for role in ['constructor', None]:
            event = self.output()
            event['comparisons'][0]['optimizer_stage'] = role
            with self.subTest(role=role), self.assertRaises(ValueError):
                self.methods([{'case': 'T.step', 'status': 'passed', 'events': [event]}])

    def test_mixed_constructor_step_and_exception_methods(self):
        rows = [{'case': 'T.metadata', 'status': 'metadata_only', 'events': [self.metadata()]},
                {'case': 'T.step', 'status': 'passed', 'events': [self.metadata(), self.output()]},
                {'case': 'T.reject', 'status': 'passed', 'events': [self.rejection()]}]
        result = self.methods(rows)
        self.assertEqual((result['passed_methods'], result['numerical_checks'],
                          result['expected_exception_checks'], result['whole_suite_passed']), (3, 1, 1, True))

    def test_metadata_and_negative_only_do_not_invent_precision(self):
        for event, status in [(self.metadata(), 'metadata_only'), (self.rejection(), 'passed')]:
            result = self.methods([{'case': 'T.test', 'status': status, 'events': [event]}])
            self.assertEqual(result['numerical_checks'], 0)


    def test_missing_step_kind_or_phase_cannot_bypass_output_roles(self):
        for change in [{'entry_kind': 'function'}, {'entry_kind': None}, {'phase': 'constructor'}]:
            event = self.output()
            event['execution'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.methods([{'case': 'T.step', 'status': 'passed', 'events': [event]}])

    def test_source_failure_or_changed_source_cannot_be_called_passed(self):
        for change in [{'source_status': 'failed'}, {'upstream_sha256': 'b' * 64}]:
            row = {'case': 'T.meta', 'status': 'metadata_only', 'events': [self.metadata()], **change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.methods([row])
        self.original_status = 'failed'
        with self.assertRaises(ValueError):
            self.methods([{'case': 'T.meta', 'status': 'metadata_only', 'events': [self.metadata()]}])


    def test_missing_or_changed_reference_device_is_rejected(self):
        for device in [None, '', 'cpu']:
            event = self.output()
            event['comparisons'][0]['reference_device'] = device
            with self.subTest(device=device), self.assertRaises(ValueError):
                self.methods([{'case': 'T.step', 'status': 'passed', 'events': [event]}])


    def test_both_reports_cannot_omit_a_manifest_method(self):
        self.extra_manifest_methods = ['T.omitted']
        with self.assertRaisesRegex(ValueError, 'complete manifest'):
            self.methods([{'case': 'T.meta', 'status': 'metadata_only', 'events': [self.metadata()]}])

    def test_metadata_requires_opt_in_and_method_unit(self):
        for change in [{'kind': 'numerical'}, {'count_unit': 'numeric_checks'}, {'target_public_only': False}]:
            with self.subTest(change=change):
                original = copy.deepcopy(self.spec)
                self.spec.update(change)
                with self.assertRaises(ValueError):
                    self.methods([{'case': 'T.test', 'status': 'metadata_only', 'events': [self.metadata()]}])
                self.spec = original

    def test_unverified_constructor_metadata_is_rejected(self):
        """Test unverified constructor metadata is rejected."""
        mutations = [lambda e: e.update(phase='forward'),
                     lambda e: e['execution'].update(actual_entry='mindspore.mint.other'),
                     lambda e: e['execution'].update(entry_kind='function'),
                     lambda e: e.update(contract_checks=[]),
                     lambda e: e['contract_checks'][0]['children'][0].update(passed=False),
                     lambda e: e['forward'].update(numerical_validation=True),
                     lambda e: e['contract_checks'][0].update(children=[]),
                     lambda e: e.update(status='blocked')]
        for mutate in mutations:
            event = self.metadata()
            mutate(event)
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.methods([{'case': 'T.test', 'status': 'metadata_only', 'events': [event]}])

    def test_unverified_constructor_rejections_are_rejected(self):
        """Test unverified constructor rejections are rejected."""
        mutations = [lambda e: e.pop('exception_source'),
                     lambda e: e['negative_check'].update(phase='forward'),
                     lambda e: e['negative_check'].update(exception_mro=['RuntimeError']),
                     lambda e: e['negative_check']['execution'].update(actual_entry='mindspore.mint.other'),
                     lambda e: e['exception_contract'].update(message_matches=False),
                     lambda e: e['negative_check'].update(error='wrong message'),
                     lambda e: e['negative_check'].update(exception_mro='ValueError'),
                     lambda e: e['exception_contract'].update(expected_types=[1]),
                     lambda e: e['forward'].update(numerical_validation=True),
                     lambda e: e['negative_check'].update(error='')]
        for mutate in mutations:
            event = self.rejection()
            mutate(event)
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.methods([{'case': 'T.test', 'status': 'passed', 'events': [event]}])


if __name__ == '__main__':
    unittest.main()
