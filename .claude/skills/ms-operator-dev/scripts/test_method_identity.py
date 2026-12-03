"""Keep acceptance method identities distinct across source files."""
import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
import quality_contracts as q

class MethodIdentity(unittest.TestCase):
    """Check duplicate and ambiguous method identities in raw evidence."""

    def setUp(self):
        self.tmp = ExitStack()
        self.addCleanup(self.tmp.close)
        self.root = Path(self.tmp.enter_context(tempfile.TemporaryDirectory()))
        self.task = {'operator': 'mint.x', 'tests': {'pta': {'effective_checks': 2}}}
        self.spec = {'status': 'reviewed', 'kind': 'numerical', 'whole_suite_passed': True, 'exceptions': []}
        self.row = {'case': 'TestX.test_x', 'status': 'passed', 'events': [{
            'status': 'passed', 'comparisons': [{'passed': True, 'numerical_validation': True,
                                               'dtype_check': 'passed', 'shape_check': 'passed'}]}]}

    def run_rows(self, rows):
        """Write raw methods and validate their exact acceptance identities."""
        path = self.root / 'methods.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        self.spec['raw_reports'] = [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]
        return q.validate_acceptance(self.root, self.task, self.spec)

    def test_same_name_different_files(self):
        """Count matching method names independently in different files."""
        self.assertEqual(self.run_rows([dict(self.row, source='a.py'), dict(self.row, source='b.py')])['methods'], 2)

    def test_duplicate_same_file_rejected(self):
        """Reject repeated records for the same file and method."""
        with self.assertRaisesRegex(ValueError, 'duplicate method'):
            self.run_rows([dict(self.row, source='a.py')] * 2)

    def test_ambiguous_legacy_exception_rejected(self):
        """Reject a source-free exception that matches multiple methods."""
        self.spec['exceptions'] = [{'case': 'TestX.test_x'}]
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            self.run_rows([dict(self.row, source='a.py'), dict(self.row, source='b.py')])

    def test_wrong_exception_source_rejected(self):
        """Reject an exception naming a source absent from the evidence."""
        self.spec['exceptions'] = [{'case': 'TestX.test_x', 'source': 'wrong.py'}]
        with self.assertRaisesRegex(ValueError, 'unknown'):
            self.run_rows([dict(self.row, source='a.py'), dict(self.row, source='b.py')])


if __name__ == '__main__':
    unittest.main()
