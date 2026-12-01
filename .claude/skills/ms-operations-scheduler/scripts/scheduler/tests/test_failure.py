from pathlib import Path
import tempfile
import unittest

from opdev.failure import classify


class FailureClassification(unittest.TestCase):
    def test_import_and_memory_errors_are_environment_not_operator_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'test.log').write_text("ModuleNotFoundError: No module named 'torch_npu._C'\n")
            self.assertEqual(classify({}, root), 'environment')
            (root / 'test.log').write_text('requested memory exceeds free memory\n')
            self.assertEqual(classify({}, root), 'environment')

    def test_unknown_numeric_mismatch_still_needs_triage(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'test.log').write_text('float32 result differs by 0.01\n')
            self.assertEqual(classify({}, directory), 'unclassified')


if __name__ == '__main__':
    unittest.main()
