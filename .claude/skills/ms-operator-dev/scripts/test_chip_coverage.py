"""Offline target coverage contracts; no chip or numerical support is inferred."""
import copy
import hashlib
from pathlib import Path
import tempfile
from contextlib import ExitStack
import unittest

import quality_contracts as q


class ChipCoverage(unittest.TestCase):
    """Offline ChipCoverage contract checks."""
    def setUp(self):
        self.tmp = ExitStack()
        self.addCleanup(self.tmp.close)
        self.root = Path(self.tmp.enter_context(tempfile.TemporaryDirectory()))
        self.refs = {}
        for name in ('scope.md', 'pta.cpp', 'ms.cpp', 'test.json', 'approval.md'):
            file = self.root / name
            file.write_text('Offline synthetic ' + name)
            self.refs[name] = {'path': name, 'sha256': hashlib.sha256(file.read_bytes()).hexdigest()}
        self.task = {'public_mechanism_status': 'existing_sufficient', 'public_mechanism_cases': []}
        self.coverage = {'status': 'reviewed', 'implementation_chips': ['A2', 'A5'],
            'validation_chips': ['A2'], 'scope_basis': [self.refs['scope.md']],
            'pta_entries': [self.refs['pta.cpp']], 'exclusions': [], 'branches': [{
                'id': 'common', 'chips': ['A2', 'A5'], 'condition': 'normal public dispatch',
                'pta_sources': [self.refs['pta.cpp']], 'ms_plan': 'equivalent shared MS dispatch',
                'implementation': 'existing', 'ms_sources': [self.refs['ms.cpp']]}]}
        self.matrix = {'status': 'reviewed', 'rows': [{
            'chip': chip, 'dtype': 'float32', 'forward': 'supported', 'backward': 'supported',
            'validation': 'runtime' if chip == 'A2' else 'source_only', 'branches': ['common'],
            'sources': [self.refs['ms.cpp']], 'tests': [self.refs['test.json']],
            'reason': 'A5 hardware unavailable; implementation source reviewed'} for chip in ('A2', 'A5')]}

    def check(self):
        return q.validate_target_matrix(self.root, self.task,
            {'chip_coverage': self.coverage, 'support_matrix': self.matrix})

    def test_common_path_a5_source_only_a2_runtime(self):
        self.check()

    def test_runtime_chip_does_not_replace_implementation_scope(self):
        self.coverage['implementation_chips'] = ['A2']
        with self.assertRaisesRegex(ValueError, 'A5 implementation cannot be omitted'):
            self.check()

    def test_a5_hardware_does_not_justify_omitting_a2(self):
        self.coverage.update(implementation_chips=['A5'], validation_chips=['A5'])
        self.coverage['branches'][0]['chips'] = ['A5']
        self.matrix['rows'] = [self.matrix['rows'][1]]
        self.matrix['rows'][0]['validation'] = 'runtime'
        with self.assertRaisesRegex(ValueError, 'A2 implementation cannot be omitted'):
            self.check()

    def test_both_implementations_allow_later_hardware_validation(self):
        self.coverage['validation_chips'] = []
        for row in self.matrix['rows']:
            row.update(validation='source_only', reason='Developer will validate on each chip later')
        self.check()

    def test_missing_a5_matrix_row_is_rejected(self):
        self.matrix['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'omits implementation chip'):
            self.check()

    def test_missing_mapping_for_a5_is_rejected(self):
        self.coverage['branches'][0]['chips'] = ['A2']
        with self.assertRaisesRegex(ValueError, 'no PTA-to-MS branch mapping'):
            self.check()

    def test_planned_is_allowed_before_code_but_not_before_build(self):
        branch = self.coverage['branches'][0]
        branch['implementation'] = 'planned'
        branch.pop('ms_sources')
        q.validate_chip_coverage(self.root, self.task, self.coverage)
        with self.assertRaisesRegex(ValueError, 'still planned'):
            q.validate_chip_coverage(self.root, self.task, self.coverage, complete=True)

    def test_each_chip_specific_branch_must_be_completed_before_build(self):
        """Require both chip routes to be complete before building on either device."""
        for pending in ('A2', 'A5'):
            with self.subTest(pending=pending):
                coverage = copy.deepcopy(self.coverage)
                coverage['branches'] = []
                for chip in ('A2', 'A5'):
                    branch = copy.deepcopy(self.coverage['branches'][0])
                    branch.update(id=chip.lower(), chips=[chip])
                    if chip == pending:
                        branch['implementation'] = 'planned'
                        branch.pop('ms_sources')
                    coverage['branches'].append(branch)
                q.validate_chip_coverage(self.root, self.task, coverage)
                with self.assertRaisesRegex(ValueError, 'still planned: ' + pending.lower()):
                    q.validate_chip_coverage(self.root, self.task, coverage, complete=True)

    def test_implemented_needs_ms_source_evidence(self):
        self.coverage['branches'][0]['implementation'] = 'implemented'
        self.coverage['branches'][0].pop('ms_sources')
        with self.assertRaisesRegex(ValueError, 'concrete evidence'):
            self.check()

    def test_missing_pta_entry_review_rejected(self):
        self.coverage.pop('pta_entries')
        with self.assertRaisesRegex(ValueError, 'concrete evidence'):
            self.check()

    def test_each_specific_branch_must_appear_in_matrix(self):
        branch = copy.deepcopy(self.coverage['branches'][0])
        branch.update(id='a5-grad', chips=['A5'], condition='Ascend950 and V3Grad available')
        self.coverage['branches'].append(branch)
        with self.assertRaisesRegex(ValueError, 'omits implementation chip or PTA branch'):
            self.check()
        self.matrix['rows'][1]['branches'].append('a5-grad')
        self.check()

    def test_changed_source_invalidates_coverage_evidence(self):
        (self.root / 'ms.cpp').write_text('different implementation')
        with self.assertRaisesRegex(ValueError, 'changed evidence'):
            self.check()

    def test_a5_runtime_claim_requires_a5_validation_hardware(self):
        self.matrix['rows'][1]['validation'] = 'runtime'
        with self.assertRaisesRegex(ValueError, 'no matching validation hardware'):
            self.check()

    def test_no_hardware_does_not_justify_not_in_scope(self):
        self.matrix['rows'][1].update(forward='not_in_scope', backward='not_in_scope')
        with self.assertRaisesRegex(ValueError, 'without explicit approval'):
            self.check()

    def test_explicit_chip_scope_exclusion_requires_approval(self):
        self.coverage['implementation_chips'] = ['A2']
        self.coverage['branches'][0]['chips'] = ['A2']
        self.matrix['rows'].pop()
        self.coverage['exclusions'] = [{'chip': 'A5', 'reason': 'User narrowed this task to A2'}]
        with self.assertRaisesRegex(ValueError, 'concrete evidence'):
            self.check()
        self.coverage['exclusions'][0]['approval'] = [self.refs['approval.md']]
        self.check()

    def test_explicit_a2_exclusion_requires_approval(self):
        self.coverage.update(implementation_chips=['A5'], validation_chips=['A5'])
        self.coverage['branches'][0]['chips'] = ['A5']
        self.matrix['rows'] = [self.matrix['rows'][1]]
        self.matrix['rows'][0]['validation'] = 'runtime'
        self.coverage['exclusions'] = [{'chip': 'A2', 'reason': 'User narrowed this task to A5'}]
        with self.assertRaisesRegex(ValueError, 'concrete evidence'):
            self.check()
        self.coverage['exclusions'][0]['approval'] = [self.refs['approval.md']]
        self.check()

    def test_unapproved_branch_exclusion_rejected(self):
        self.coverage['branches'][0].update(implementation='excluded', reason='No hardware')
        with self.assertRaisesRegex(ValueError, 'concrete evidence'):
            self.check()

    def test_declared_partial_public_dependency_not_counted_as_supported(self):
        """Test declared partial public dependency not counted as supported."""
        branch = self.coverage['branches'][0]
        branch.update(implementation='blocked', public_case='rng', reason='Shared RNG mode absent')
        with self.assertRaisesRegex(ValueError, 'concrete declared public mechanism'):
            self.check()
        self.task.update(public_mechanism_status='scoped_deferred',
                         public_mechanism_cases=[{'id': 'rng'}])
        with self.assertRaisesRegex(ValueError, 'cannot be reported supported'):
            self.check()
        for row in self.matrix['rows']:
            row.update(forward='unsupported', backward='unsupported')
        self.check()
        self.task['public_mechanism_status'] = 'blocked'
        with self.assertRaisesRegex(ValueError, 'core public mechanism blocker'):
            self.check()


if __name__ == '__main__':
    unittest.main()
