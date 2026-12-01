"""Offline tests for host-owned GitCode Issue creation."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from opdev.gitcode_issue import IssueError, ensure_issue
from opdev import skill_stage


class HostIssue(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.task_path = self.root / 'task.json'
        self.title = '[Feature]: add mint.example'
        self.body = '\n'.join('## section ' + str(i) for i in range(7))
        (self.root / 'issue.md').write_text('# ' + self.title + '\n\n' + self.body + '\n')
        (self.root / 'pr.md').write_text('**Which issue(s) this PR fixes**:\nFixes #<pending>\n')
        self.task = {'target_repo': 'mindspore/mindspore', 'operator': 'mint.example',
                     'delivery': {'issue': '', 'issue_body': 'issue.md', 'pr_body': 'pr.md'},
                     'quality': {'retrospective': {'status': 'complete', 'events': [], 'user_summary': ''}}}
        self.task_path.write_text(json.dumps(self.task))
        self.issue = {'number': 'I123', 'title': self.title, 'body': self.body,
                      'html_url': 'https://gitcode.com/mindspore/mindspore/issues/I123',
                      'labels': [{'name': 'feature'}],
                      'repository': {'full_name': 'mindspore/mindspore'}}

    def test_creates_once_and_reuses_verified_issue(self):
        calls = []

        def request(method, path, value, params=None, payload=None):
            calls.append((method, path, params, payload))
            if path.endswith('/issues') and method == 'GET':
                return []
            return self.issue

        with patch('opdev.gitcode_issue.token', return_value='test-secret'), \
                patch('opdev.gitcode_issue.request_json', side_effect=request):
            ensure_issue(self.task_path)
            ensure_issue(self.task_path)
        self.assertEqual([x[0] for x in calls], ['GET', 'POST', 'GET', 'GET'])
        self.assertEqual(calls[1][3]['labels'], 'feature')
        self.assertEqual(json.loads(self.task_path.read_text())['delivery']['issue'], 'I123')
        self.assertIn('Fixes #I123', (self.root / 'pr.md').read_text())
        self.assertNotIn('test-secret', self.task_path.read_text())
        self.assertEqual(len(json.loads(self.task_path.read_text())['quality']['retrospective']['events']), 1)

    def test_related_issue_needs_review_before_post(self):
        with patch('opdev.gitcode_issue.token', return_value='test-secret'), \
                patch('opdev.gitcode_issue.request_json', return_value=[
                    {'number': 'I7', 'title': 'mint.example needs a different feature'}]) as request:
            with self.assertRaisesRegex(IssueError, 'Potential duplicate'):
                ensure_issue(self.task_path)
        request.assert_called_once()
        self.assertEqual(json.loads(self.task_path.read_text())['delivery']['issue'], '')

    def test_missing_token_stops_before_network(self):
        with patch('opdev.gitcode_issue.token', side_effect=IssueError('missing')), \
                patch('opdev.gitcode_issue.request_json') as request:
            with self.assertRaisesRegex(IssueError, 'missing'):
                ensure_issue(self.task_path)
        request.assert_not_called()

    def test_review_stage_creates_issue_before_pre_push(self):
        handoff = self.root / 'handoff.json'
        result = self.root / 'stage-result.json'
        handoff.write_text(json.dumps({'operator_task_json': str(self.task_path),
                                       'skill': str(self.root / 'skill'), 'stage': 'review'}))
        result.write_text(json.dumps({'status': 'passed', 'summary': 'local review ready'}))
        env = {'OPDEV_HANDOFF': str(handoff), 'OPDEV_RESULT': str(result)}
        with patch.dict('os.environ', env), patch('opdev.skill_stage.ensure_issue', return_value=self.issue), \
                patch('opdev.skill_stage.subprocess.run') as run:
            run.return_value.returncode = 0
            self.assertEqual(skill_stage.main(), 0)
        self.assertEqual(run.call_count, 2)
        self.assertIn('pre-push', run.call_args.args[0])
        self.assertIn('I123', json.loads(result.read_text())['summary'])

    def test_review_stage_marks_missing_host_token_as_delivery_block(self):
        handoff = self.root / 'handoff.json'
        result = self.root / 'stage-result.json'
        handoff.write_text(json.dumps({'operator_task_json': str(self.task_path),
                                       'skill': str(self.root / 'skill'), 'stage': 'review'}))
        result.write_text(json.dumps({'status': 'passed', 'summary': 'local review ready'}))
        env = {'OPDEV_HANDOFF': str(handoff), 'OPDEV_RESULT': str(result)}
        with patch.dict('os.environ', env), patch('opdev.skill_stage.ensure_issue', side_effect=IssueError('missing token')), \
                patch('opdev.skill_stage.subprocess.run') as run:
            self.assertEqual(skill_stage.main(), 0)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(json.loads(result.read_text())['failure_kind'], 'delivery')


if __name__ == '__main__':
    unittest.main()

class IssueUpdateRecovery(unittest.TestCase):
    setUp=HostIssue.setUp
    def test_known_issue_draft_can_be_updated_without_duplicate(self):
        from opdev.gitcode_issue import update_task
        update_task(self.task_path,self.task,self.issue,[])
        (self.root/'issue.md').write_text('# '+self.title+'\n\n'+self.body+'\nnew detail')
        remote=dict(self.issue)
        calls=[]
        def request(method,path,value,params=None,payload=None):
            calls.append(method)
            if method=='PATCH':remote.update(payload)
            return dict(remote)
        with patch('opdev.gitcode_issue.token',return_value='fixture'),patch('opdev.gitcode_issue.request_json',side_effect=request):
            ensure_issue(self.task_path)
        self.assertEqual(calls,['GET','PATCH','GET'])

    def test_remote_issue_edit_stops_update(self):
        from opdev.gitcode_issue import update_task
        update_task(self.task_path,self.task,self.issue,[])
        remote=dict(self.issue,body='maintainer changed it')
        with patch('opdev.gitcode_issue.token',return_value='fixture'),patch('opdev.gitcode_issue.request_json',return_value=remote) as request:
            with self.assertRaisesRegex(IssueError,'reconcile'):
                ensure_issue(self.task_path)
        request.assert_called_once()
