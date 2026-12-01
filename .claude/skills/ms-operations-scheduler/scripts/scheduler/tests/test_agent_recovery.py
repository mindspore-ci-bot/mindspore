import json
import unittest
from tests import test_pipeline
from opdev.store import connect


class AgentRecovery(unittest.TestCase):
    setUp = test_pipeline.Pipeline.setUp
    cli = test_pipeline.Pipeline.cli
    submit = test_pipeline.Pipeline.submit

    def prepare(self, transport=True):
        self.submit(['sample'])
        db = connect(self.state)
        error = {'attempt': 'review-failed'}
        with db:
            db.execute("UPDATE tasks SET stage='review',status='blocked',last_error=? WHERE id='sample'", (json.dumps(error),))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,finished,resources,log,result) VALUES('review-failed','sample','review',0,'failed',1,2,'[]','unused','{}')")
        db.close()
        folder = self.state / 'attempts/review-failed'
        folder.mkdir(parents=True)
        (folder / 'opencode.log').write_text(json.dumps({'type': 'error', 'error': {'type': 'provider.transport' if transport else 'tool.failed'}}))

    def test_restore_original_review_from_transport_triage(self):
        self.prepare()
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',last_error=? WHERE id='sample'", (json.dumps({'attempt': 'triage-failed'}),))
        folder = self.state / 'attempts/triage-failed'
        folder.mkdir()
        (folder / 'handoff.json').write_text(json.dumps({'previous_error': json.dumps({'attempt': 'review-failed'})}))
        self.assertEqual(self.cli('retry-agent', 'sample', '--attempt', 'review-failed', '--kind', 'codex', '--reason', 'switch unavailable provider'), 0)
        row = db.execute("SELECT stage,status,revision,repairs FROM tasks WHERE id='sample'").fetchone()
        self.assertEqual(tuple(row), ('review', 'queued', 0, 0))
        self.assertEqual(json.loads((self.state/'config.json').read_text())['agent'], {'kind': 'codex'})
        self.assertEqual(db.execute('SELECT count(*) FROM attempts').fetchone()[0], 1)
        db.close()

    def test_does_not_retry_implementation_error(self):
        self.prepare(transport=False)
        self.assertEqual(self.cli('retry-agent', 'sample', '--attempt', 'review-failed', '--kind', 'codex', '--reason', 'test'), 2)

    def test_recovers_codex_connection_failure(self):
        self.prepare(transport=False)
        log = self.state / 'attempts/review-failed/codex.log'
        log.write_text(json.dumps({'type': 'turn.failed', 'error': {'message': 'stream disconnected before completion'}}))
        self.assertEqual(self.cli('retry-agent', 'sample', '--attempt', 'review-failed', '--kind', 'codex', '--reason', 'recovered'), 0)

    def test_does_not_retry_stale_revision(self):
        self.prepare()
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET revision=1 WHERE id='sample'")
        db.close()
        self.assertEqual(self.cli('retry-agent', 'sample', '--attempt', 'review-failed', '--kind', 'codex', '--reason', 'test'), 2)
