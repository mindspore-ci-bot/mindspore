"""Host-pin auto-retry must be narrow, bounded, and never mask real failures.

The boundary under test: a pin/hash mismatch that the host itself introduced and has since
resolved may be re-queued automatically, but an unexplained worker death, an operator defect,
an adapter defect or a genuine build error stays explicitly blocked.
"""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from opdev.scheduler import AUTO_RETRY_SUMMARIES, Scheduler
from opdev.store import submit

PIN = 'configured runner/environment input changed: /tmp/engine.py'


class AutomaticRetry(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {'state': str(self.root), 'max_repairs': 2,
                       'max_analysis_retries': 2, 'max_review_retries': 2,
                       'max_auto_retries': 2, 'stages': {'triage': {}}}
        self.scheduler = Scheduler(self.config)
        self.addCleanup(self.scheduler.db.close)
        # The engine check is exercised separately; here it always verifies.
        patcher = mock.patch('opdev.thirdparty_worker.verify_engine', lambda config: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        with self.scheduler.db:
            submit(self.scheduler.db, {'id': 'op', 'operator': 'mint.op',
                                      'mode': 'repair', 'worktree': str(self.root / 'worktree')})
            self.scheduler.db.execute("UPDATE tasks SET commit_sha='source',artifact='frozen' WHERE id='op'")
        self.serial = 0

    def complete(self, stage, result):
        self.serial += 1
        attempt = {'id': 'a' + str(self.serial), 'task_id': 'op', 'stage': stage, 'revision': 0}
        with self.scheduler.db:
            self.scheduler.db.execute("UPDATE tasks SET stage=?,status='running' WHERE id='op'", (stage,))
            self.scheduler.db.execute(
                'INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES(?,?,?,?,?,?,?,?)',
                (attempt['id'], 'op', stage, 0, 'running', time.time(), '[]', 'fixture.log'))
        self.scheduler.complete(attempt, result)
        return self.scheduler.db.execute(
            "SELECT status, stage, last_error FROM tasks WHERE id='op'").fetchone()

    def test_pin_mismatch_is_requeued_and_stays_recorded(self):
        status, stage, error = self.complete('build', {
            'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
            'input_identity': {'contract': 'c1'}})
        detail = json.loads(error)
        self.assertEqual((status, stage), ('queued', 'build'))
        self.assertEqual(detail['auto_retry']['count'], 1)
        # Evidence is preserved verbatim; the retry is recorded, not hidden.
        self.assertEqual(detail['summary'], PIN)
        self.assertTrue(detail['resolution']['requires_explicit_recovery'])

    def test_pin_retry_requires_the_engine_to_verify(self):
        def broken(config):
            raise ValueError('configured runner/environment input changed: /tmp/engine.py')
        with mock.patch('opdev.thirdparty_worker.verify_engine', broken):
            status, stage, error = self.complete('build', {
                'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
                'input_identity': {'contract': 'c2'}})
        detail = json.loads(error)
        self.assertEqual((status, stage), ('blocked', 'build'))
        self.assertEqual(detail['auto_retry_blocked'], 'engine still does not verify')
        self.assertNotIn('auto_retry', detail)

    def test_pin_retries_are_bounded_then_block(self):
        result = {'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
                  'input_identity': {'contract': 'c3'}}
        for expected in (1, 2):
            status, _, error = self.complete('build', result)
            self.assertEqual(status, 'queued')
            self.assertEqual(json.loads(error)['auto_retry']['count'], expected)
        status, stage, error = self.complete('build', result)
        detail = json.loads(error)
        self.assertEqual((status, stage), ('blocked', 'build'))
        self.assertEqual(detail['auto_retry_exhausted']['count'], 2)

    def test_worker_loss_stays_blocked(self):
        # Mirrors tests/test_recovery.py: an unexplained worker death must not be silently repeated.
        status, stage, error = self.complete('analyze', {
            'status': 'blocked', 'failure_kind': 'environment',
            'summary': 'Worker interrupted without completion. Inspect log/processes, then resume explicitly.',
            'input_identity': {'contract': 'c4'}})
        self.assertEqual((status, stage), ('blocked', 'analyze'))
        self.assertNotIn('auto_retry', json.loads(error))

    def test_operator_defects_are_never_auto_retried(self):
        for kind, summary in (
                ('test_framework', 'test category atk failed with exit 1'),
                ('test_adapter', 'paired prepare failed'),
                ('build_config', 'SDK bridge build failed with exit 1'),
                ('build_config', 'bridge build produced no fresh extension at /tmp/x.so'),
                ('review_material', 'thirdparty review needs the missing review record'),
                ('shared_mechanism', 'core capability is missing'),
                ('acceptance_validator', 'validator produced no structured result'),
                ('runtime_origin', 'pytest used another bridge'),
                ('environment', 'npu-smi reports the assigned device is unhealthy')):
            status, stage, error = self.complete('test', {
                'status': 'blocked', 'failure_kind': kind, 'summary': summary,
                'input_identity': {'contract': 'x'}})
            self.assertNotIn('auto_retry', json.loads(error), (kind, summary))

    def test_implementation_failures_use_the_repair_loop_not_auto_retry(self):
        status, stage, error = self.complete('test', {
            'status': 'blocked', 'failure_kind': 'implementation',
            'summary': 'worktree differs from the task commit', 'input_identity': {'c': 'x'}})
        detail = json.loads(error)
        self.assertEqual((status, stage), ('queued', 'develop'))
        self.assertNotIn('auto_retry', detail)

    def test_changed_inputs_do_not_inherit_a_prior_retry_budget(self):
        old = {'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
               'input_identity': {'contract': 'old'}}
        for _ in range(2):
            self.complete('build', old)
        status, _, error = self.complete('build', {
            'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
            'input_identity': {'contract': 'new'}})
        self.assertEqual(status, 'queued')
        self.assertEqual(json.loads(error)['auto_retry']['count'], 1)

    def test_auto_retry_can_be_disabled(self):
        self.scheduler.config = dict(self.config, max_auto_retries=0)
        status, stage, error = self.complete('build', {
            'status': 'blocked', 'failure_kind': 'build_config', 'summary': PIN,
            'input_identity': {'contract': 'c5'}})
        self.assertEqual((status, stage), ('blocked', 'build'))
        self.assertNotIn('auto_retry', json.loads(error))

    def test_allow_list_contains_only_pin_summaries(self):
        for forbidden in ('test category', 'build failed', 'scope', 'accuracy', 'evidence',
                          'interrupted', 'device'):
            self.assertFalse(any(forbidden in item for item in AUTO_RETRY_SUMMARIES), forbidden)


if __name__ == '__main__':
    unittest.main()
