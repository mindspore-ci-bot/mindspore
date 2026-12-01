"""Narrow recovery gate for the retired PTA-all-green acceptance policy."""
from pathlib import Path
import tempfile
import unittest

from opdev.cli import parity_retry_cause


class ParityRetryCause(unittest.TestCase):
    def test_verified_old_gate_is_retriable(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'old-test.log'
            log.write_text('original PTA baseline is incomplete or failed; inspect raw method events')
            self.assertTrue(parity_retry_cause({'failure_kind': 'environment'}, [log]))
            self.assertFalse(parity_retry_cause({'failure_kind': 'implementation'}, [log]))
            log.write_text('unrelated device failure')
            self.assertFalse(parity_retry_cause({'failure_kind': 'environment'}, [log]))
            self.assertTrue(parity_retry_cause({'failure_kind': 'shared_mechanism'}, [log]))


if __name__ == '__main__':
    unittest.main()
