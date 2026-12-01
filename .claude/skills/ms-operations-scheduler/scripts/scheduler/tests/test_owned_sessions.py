import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from opdev import agent
from opdev.sessions import SessionError, read_session


class OwnedSessions(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.binary=self.root/'fake-codex'
        self.binary.write_text('''#!/usr/bin/env python3
import sys,os,json
from pathlib import Path
sys.stdin.read()
args=sys.argv[1:]
sid='fixture-session-'+Path.cwd().name
if 'resume' in args:sid=args[-2]
trace=Path(os.environ['TRACE'])
with trace.open('a') as f:f.write(json.dumps(args)+'\\n')
print(json.dumps({'type':'thread.started','thread_id':sid}),flush=True)
Path(os.environ['OPDEV_RESULT']).write_text(json.dumps({'status':'passed','summary':'fixture'}))
print(json.dumps({'type':'turn.completed'}),flush=True)
''');self.binary.chmod(0o755)
        self.handoff={'task':{'id':'operator-a','worktree':str(self.root)},'stage':'analyze',
                      'session_file':str(self.root/'agent-session.json'),'operator_task_json':str(self.root/'task.json')}

    def run_turn(self,stage):
        folder=self.root/stage;folder.mkdir(exist_ok=True)
        handoff={**self.handoff,'stage':stage};path=folder/'handoff.json';path.write_text(json.dumps(handoff))
        env={'OPDEV_HANDOFF':str(path),'OPDEV_RESULT':str(folder/'result.json'),'OPDEV_ATTEMPT':str(folder),
             'OPDEV_CODEX':str(self.binary),'TRACE':str(self.root/'trace.jsonl')}
        with patch.dict(os.environ,env):self.assertEqual(agent.main(),0)
        return json.loads((folder/'result.json').read_text())

    def test_analysis_development_repair_review_resume_exact_session(self):
        for stage in ['analyze','develop','triage','repair','review']:
            self.assertEqual(self.run_turn(stage)['status'],'passed')
        calls=[json.loads(l) for l in (self.root/'trace.jsonl').read_text().splitlines()]
        self.assertNotIn('resume',calls[0])
        sid=json.loads((self.root/'agent-session.json').read_text())['session_id']
        for call in calls[1:]:
            self.assertIn('resume',call);self.assertEqual(call[-2],sid)
            self.assertNotIn('--last',call)

    def test_missing_id_does_not_start_another_conversation(self):
        self.run_turn('analyze')
        path=self.root/'agent-session.json';record=json.loads(path.read_text());record['session_id']=None;path.write_text(json.dumps(record))
        result=self.run_turn('develop');self.assertEqual(result['status'],'blocked')
        self.assertEqual(len((self.root/'trace.jsonl').read_text().splitlines()),1)

    def test_cross_task_session_is_rejected(self):
        self.run_turn('analyze')
        with self.assertRaises(SessionError):read_session(self.root/'agent-session.json',{'id':'b','worktree':str(self.root)})

    def test_opencode_missing_session_does_not_fall_back_to_creation(self):
        record={'task':'operator-a','worktree':str(self.root),'kind':'opencode','session_id':'session-missing',
                'settings':{'kind':'opencode'}}
        (self.root/'agent-session.json').write_text(json.dumps(record))
        import subprocess
        with patch.object(agent.subprocess,'run',return_value=subprocess.CompletedProcess([],1,stdout='',stderr='missing')) as run:
            result=self.run_turn('review')
        self.assertEqual(result['status'],'blocked');self.assertEqual(run.call_count,1)
        self.assertNotIn('run',run.call_args.args[0])
