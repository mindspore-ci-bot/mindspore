"""Verify explicit commit-prefix approval against its original evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from evidence_io import digest
from commit_policy import verify


class CommitPolicy(unittest.TestCase):
    """Exercise default and approved-prefix commit limits."""

    def test_default_and_exact_approved_prefix(self):
        """Reject changed prefixes or changed approval evidence."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = {'operator': 'mint.op', 'base_commit': 'base', 'repo': 'repo'}
            with self.assertRaises(ValueError):
                verify(root, task, lambda *args: 'prefix\noperator')
            approval = root / 'approval.json'
            policy = {'expected_count': 2, 'prefix': ['prefix']}
            approval.write_text(json.dumps({'operator': 'mint.op', 'base_commit': 'base',
                                            'reviewer': 'primary_agent', 'reason': 'explicit user exception',
                                            'policy': policy}))
            task['workflow_contract'] = {'commit_policy': dict(
                policy, approval={'path': str(approval), 'sha256': digest(approval)})}
            verify(root, task, lambda *args: 'prefix\noperator')
            with self.assertRaises(ValueError):
                verify(root, task, lambda *args: 'other\noperator')
            approval.write_text('changed')
            with self.assertRaises(ValueError):
                verify(root, task, lambda *args: 'prefix\noperator')
