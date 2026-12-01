import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from opdev import agent
from opdev.scheduler import Scheduler
from tests import test_pipeline


class TransportClassification(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.log = self.root / 'events.log'

    def events(self, events):
        self.log.write_text('\n'.join(json.dumps(e) for e in events))
        return agent.transport_failure(self.log)

    def test_opencode_terminal_transport(self):
        error = self.events([{'type': 'error', 'error': {'type': 'provider.transport', 'message': 'ECONNRESET at https://secret.invalid/?key=hidden'}}])
        self.assertEqual(error['agent_error_code'], 'ECONNRESET')
        self.assertNotIn('hidden', json.dumps(error))

    def test_codex_terminal_transport(self):
        error = self.events([{'type': 'turn.failed', 'error': {'message': 'stream disconnected before completion: error sending request'}}])
        self.assertEqual(error['agent_error_type'], 'provider.transport')

    def test_recovered_retry_and_tool_output_are_not_failures(self):
        for events in (
            [{'type': 'retry', 'error': {'type': 'provider.transport'}}],
            [{'type': 'error', 'message': 'ECONNRESET'}, {'type': 'turn.completed'}],
            [{'type': 'item.completed', 'item': {'type': 'command_execution', 'aggregated_output': 'ECONNRESET'}}],
            [{'type': 'error', 'error': {'type': 'provider.authentication', 'message': 'invalid token'}}],
        ):
            with self.subTest(events=events):
                self.assertIsNone(self.events(events))

    def test_failure_does_not_reuse_events_from_earlier_invocation(self):
        self.events([{'type': 'error', 'error': {'type': 'provider.transport'}}])
        self.assertIsNone(agent.transport_failure(self.log, self.log.stat().st_size))

    def test_opencode_transport_skips_result_reminder(self):
        result = self.root / 'result.json'
        def failed(command, **kwargs):
            kwargs['stdout'].write((json.dumps({'type': 'error', 'error': {'type': 'provider.transport', 'message': 'ECONNRESET'}})+'\n').encode())
            return subprocess.CompletedProcess(command, 7)
        with patch.dict(os.environ, {'OPDEV_RESULT': str(result), 'OPDEV_ATTEMPT': str(self.root)}, clear=True):
            with patch.object(agent.subprocess, 'run', side_effect=failed) as run:
                self.assertEqual(agent.run_opencode({}, 'review', {}), 0)
                self.assertEqual(run.call_count, 1)
        receipt = json.loads(result.read_text())
        self.assertEqual((receipt['status'], receipt['failure_kind'], receipt['agent_exit_code']), ('blocked', 'agent_transport', 7))

    def test_successful_result_survives_retry_notification(self):
        result = self.root / 'result.json'
        def succeeded(command, **kwargs):
            kwargs['stdout'].write((json.dumps({'type': 'retry', 'error': {'type': 'provider.transport'}})+'\n').encode())
            result.write_text(json.dumps({'status': 'passed', 'summary': 'reviewed'}))
            return subprocess.CompletedProcess(command, 0)
        with patch.dict(os.environ, {'OPDEV_RESULT': str(result), 'OPDEV_ATTEMPT': str(self.root)}, clear=True):
            with patch.object(agent.subprocess, 'run', side_effect=succeeded) as run:
                self.assertEqual(agent.run_opencode({}, 'review', {}), 0)
                self.assertEqual(run.call_count, 1)
        self.assertEqual(json.loads(result.read_text())['status'], 'passed')

    def test_codex_transport_writes_result_and_preserves_exit(self):
        result = self.root / 'result.json'
        def failed(command, **kwargs):
            kwargs['stdout'].write((json.dumps({'type': 'turn.failed', 'error': {'message': 'stream disconnected before completion'}})+'\n').encode())
            return subprocess.CompletedProcess(command, 1)
        with patch.dict(os.environ, {'OPDEV_RESULT': str(result)}, clear=True):
            with patch.object(agent.subprocess, 'run', side_effect=failed):
                self.assertEqual(agent.run_codex(self.root/'handoff.json', {'operator_task_json':str(self.root/'task.json')}, 'review', self.root/'schema.json'), 0)
        self.assertEqual(json.loads(result.read_text())['agent_exit_code'], 1)


class TransportScheduling(unittest.TestCase):
    setUp = test_pipeline.Pipeline.setUp
    cli = test_pipeline.Pipeline.cli
    submit = test_pipeline.Pipeline.submit
    finish = test_pipeline.Pipeline.finish

    def test_review_recovery_reuses_build_and_test_without_triage(self):
        runner = self.root / 'review.py'
        runner.write_text('''import json, os
from pathlib import Path
marker = Path(os.environ['OPDEV_ATTEMPT']).parents[1] / 'model-recovered'
result = {'status': 'passed', 'summary': 'review completed'}
if not marker.exists():
    marker.touch()
    result.update(status='blocked', failure_kind='agent_transport', summary='connection reset')
Path(os.environ['OPDEV_RESULT']).write_text(json.dumps(result))
''')
        self.config['stages']['review']['argv'] = [sys.executable, str(runner)]
        self.config['stages']['triage'] = dict(self.config['stages']['analyze'])
        self.config['limits']['triage'] = 1
        (self.state / 'config.json').write_text(json.dumps(self.config))
        self.submit(['sample'])
        scheduler = self.finish()
        before = dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='sample'").fetchone())
        attempt = scheduler.db.execute("SELECT id FROM attempts WHERE stage='review'").fetchone()[0]
        self.assertEqual((before['stage'], before['status']), ('review', 'blocked'))
        scheduler.db.close()
        self.assertEqual(self.cli('retry-agent', 'sample', '--attempt', attempt,
                                  '--kind', 'codex', '--reason', 'provider recovered'), 0)
        scheduler = self.finish()
        self.addCleanup(scheduler.db.close)
        after = dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='sample'").fetchone())
        self.assertEqual(after['status'], 'done')
        for key in ('revision', 'commit_sha', 'artifact', 'repairs'):
            self.assertEqual(before[key], after[key])
        counts = dict(scheduler.db.execute('SELECT stage,count(*) FROM attempts GROUP BY stage'))
        self.assertEqual((counts['build'], counts['test'], counts['review']), (1, 1, 2))
        self.assertNotIn('triage', counts)

    def test_transport_does_not_enter_triage_or_consume_repairs(self):
        self.submit(['sample'])
        scheduler = Scheduler(self.config)
        self.addCleanup(scheduler.db.close)
        db = scheduler.db
        for stage in ('analyze', 'develop', 'review', 'triage'):
            with self.subTest(stage=stage):
                attempt_id = 'failed-' + stage
                with db:
                    db.execute("UPDATE tasks SET stage=?,status='running',revision=3,commit_sha='same',artifact='frozen',repairs=0 WHERE id='sample'", (stage,))
                    db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES(?,'sample',?,3,'running',1,'[]','unused')", (attempt_id,stage))
                attempt = dict(db.execute('SELECT * FROM attempts WHERE id=?',(attempt_id,)).fetchone())
                scheduler.complete(attempt, {'status':'failed','failure_kind':'agent_transport','summary':'connection failed'})
                row = db.execute("SELECT stage,status,revision,commit_sha,artifact,repairs FROM tasks WHERE id='sample'").fetchone()
                self.assertEqual(tuple(row), (stage,'blocked',3,'same','frozen',0))
