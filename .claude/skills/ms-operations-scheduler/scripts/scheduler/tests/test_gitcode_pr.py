import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from opdev import gitcode_pr


class HostPR(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task_path = self.root / 'task.json'
        self.task = {'repo': str(self.root / 'worktree'), 'base_commit': 'b' * 40,
                     'target_repo': 'mindspore/mindspore', 'target_branch': 'next_gen',
                     'delivery': {'issue': '29737', 'pr': '', 'pr_body': 'pr.md',
                                  'pr_title': '新增 mint.index_copy'}}
        self.task_path.write_text(json.dumps(self.task))
        (self.root / 'pr.md').write_text('PR 正文\nFixes #29737\n')

    def detail(self):
        return {'number': 93416, 'html_url': 'https://gitcode.com/mindspore/mindspore/merge_requests/93416',
                'title': self.task['delivery']['pr_title'], 'state': 'open', 'draft': False,
                'body': 'PR 正文\nFixes #29737\n',
                'head': {'sha': 'a' * 40, 'ref': 'codex/opdev-new-mint-index-copy',
                         'repo': {'full_name': 'fixture-owner/mindspore'}},
                'base': {'ref': 'next_gen'}}

    def git(self, _repo, *args):
        if args[:2] == ('rev-parse', 'HEAD'):
            return 'a' * 40
        if args[:2] == ('symbolic-ref', '--short'):
            return 'codex/opdev-new-mint-index-copy'
        if args[:3] == ('remote', 'get-url', 'origin'):
            return 'https://gitcode.com/fixture-owner/mindspore.git'
        raise AssertionError(args)

    def test_host_creates_ready_pr_and_records_verified_state(self):
        calls = []
        def api(method, path, value, params=None, payload=None):
            calls.append((method, path, payload))
            if method == 'GET' and path.endswith('/pulls'):
                return []
            if method == 'POST':
                return {'number': 93416}
            return self.detail()
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'token', return_value='fixture-token'), \
             patch.object(gitcode_pr, 'push'), \
             patch.object(gitcode_pr, 'request_json', side_effect=api):
            result = gitcode_pr.ensure_pr(self.task_path)
        self.assertEqual(result['number'], 93416)
        post = next(payload for method, _, payload in calls if method == 'POST')
        self.assertEqual(post['head'], 'fixture-owner:codex/opdev-new-mint-index-copy')
        self.assertEqual(post['inner_issue_nums'], '29737')
        self.assertIs(post['draft'], False)
        saved = json.loads(self.task_path.read_text())['delivery']
        self.assertIs(saved['pr_draft'], False)
        self.assertEqual(saved['pr_state'], 'open')
        self.assertIs(json.loads((self.root / 'published-pr-state.json').read_text())['draft'], False)
        self.assertEqual(json.loads(self.task_path.read_text())['delivery']['pr'], '93416')

    def test_existing_matching_pr_is_updated_without_duplicate(self):
        calls = []
        def api(method, path, value, params=None, payload=None):
            calls.append(method)
            if method == 'GET' and path.endswith('/pulls'):
                return [self.detail()]
            return self.detail()
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'token', return_value='fixture-token'), \
             patch.object(gitcode_pr, 'push'), \
             patch.object(gitcode_pr, 'request_json', side_effect=api):
            gitcode_pr.ensure_pr(self.task_path)
        self.assertIn('PATCH', calls)
        self.assertNotIn('POST', calls)

    def test_imported_pr_is_pinned_to_its_original_branch_and_head(self):
        target = dict(number=93416, head='b' * 40, branch='existing/branch',
                      fork='fixture-owner/mindspore')
        detail = self.detail()
        detail['head']['ref'] = target['branch']
        detail['state'] = 'open'
        original = dict(detail, head=dict(detail['head'], sha=target['head']))
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'token', return_value='fixture-token'), \
             patch.object(gitcode_pr, 'push') as push, \
             patch.object(gitcode_pr, 'request_json', side_effect=[original, detail, detail]) as api:
            gitcode_pr.ensure_pr(self.task_path, target)
        self.assertEqual([c.args[0] for c in api.call_args_list], ['GET', 'PATCH', 'GET'])
        self.assertEqual(push.call_args.args[2], target['branch'])
        self.assertEqual(push.call_args.args[-1], target['head'])
        original['head']['sha'] = 'c' * 40
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'token', return_value='fixture-token'), \
             patch.object(gitcode_pr, 'push') as push, \
             patch.object(gitcode_pr, 'request_json', return_value=original):
            with self.assertRaises(gitcode_pr.PullRequestError):
                gitcode_pr.ensure_pr(self.task_path, target)
        push.assert_not_called()


    def test_unclean_body_is_sanitized_before_publication(self):
        unclean = ('<!-- 模板说明 -->\nPR 正文\nFixes #<待填写>\nFixes #29737\n'
                   '### 1. 接口变更\n无\n')
        self.assertEqual(gitcode_pr.sanitize_pr_body(unclean, '29737'),
                         'PR 正文\nFixes #29737\n### 1. 接口变更\n无\n')
        with self.assertRaises(gitcode_pr.PullRequestError):
            gitcode_pr.sanitize_pr_body('PR 正文\nFixes #29736\n', '29738')
        with self.assertRaises(gitcode_pr.PullRequestError):
            gitcode_pr.sanitize_pr_body('PR 正文\nFixes #29737\nattempts/abc\n', '29737')
        with self.assertRaises(gitcode_pr.PullRequestError):
            gitcode_pr.sanitize_pr_body('PR 正文\n', '29737')


if __name__ == '__main__':
    unittest.main()

class HostPRRecovery(unittest.TestCase):
    setUp=HostPR.setUp
    detail=HostPR.detail
    git=HostPR.git
    def test_combined_patch_ignored_body_retries_body_only(self):
        calls=[]
        remote=self.detail();remote['body']='old';remote['title']=self.task['delivery']['pr_title']
        def api(method,path,value,params=None,payload=None):
            calls.append((method,payload))
            if method=='GET' and path.endswith('/pulls'):
                return [dict(remote)]
            if method=='PATCH' and set(payload)=={'body'}:
                remote['body']=payload['body']
            return dict(remote)
        with patch.object(gitcode_pr,'git',side_effect=self.git),patch.object(gitcode_pr,'token',return_value='fixture-token'),patch.object(gitcode_pr,'push'),patch.object(gitcode_pr,'request_json',side_effect=api):
            gitcode_pr.ensure_pr(self.task_path)
        patches=[payload for method,payload in calls if method=='PATCH']
        self.assertEqual(len(patches),2)
        self.assertIs(patches[0]['draft'], False)
        self.assertEqual(set(patches[1]), {'body'})

    def test_remote_human_edit_is_not_overwritten(self):
        (self.root/'published-pr-state.json').write_text(json.dumps({'body':'known old'}))
        remote=self.detail();remote['body']='human edit'
        with patch.object(gitcode_pr,'git',side_effect=self.git),patch.object(gitcode_pr,'token',return_value='fixture-token'),patch.object(gitcode_pr,'push') as push,patch.object(gitcode_pr,'request_json',return_value=[remote]) as api:
            with self.assertRaisesRegex(gitcode_pr.PullRequestError,'changed remotely'):
                gitcode_pr.ensure_pr(self.task_path)
        push.assert_not_called()
        self.assertEqual(api.call_count,1)


class FormalPRReadiness(unittest.TestCase):
    setUp = HostPR.setUp
    detail = HostPR.detail
    git = HostPR.git

    def publish(self, remote, *, ignore_combined=False, ignore_all=False):
        calls = []
        def api(method, path, value, params=None, payload=None):
            if method == 'GET' and path.endswith('/pulls'):
                return [dict(remote)]
            if method == 'PATCH':
                calls.append(payload)
                if not ignore_all and (not ignore_combined or len(payload) == 1):
                    remote.update(payload)
            return dict(remote)
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'token', return_value='fixture-token'), \
             patch.object(gitcode_pr, 'push'), \
             patch.object(gitcode_pr, 'request_json', side_effect=api):
            result = gitcode_pr.ensure_pr(self.task_path)
        return result, calls

    def test_existing_draft_is_made_ready_and_wip_removed(self):
        self.task['delivery']['pr_title'] = '[WIP][Draft] [RNG] draft state'
        self.task_path.write_text(json.dumps(self.task))
        remote = self.detail()
        remote['draft'] = True
        result, calls = self.publish(remote)
        self.assertEqual(result['title'], '[RNG] draft state')
        self.assertIs(result['draft'], False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['body'], 'PR 正文\nFixes #29737\n')

    def test_ignored_combined_patch_retries_draft_field(self):
        remote = self.detail()
        remote['draft'] = True
        result, calls = self.publish(remote, ignore_combined=True)
        self.assertIs(result['draft'], False)
        self.assertEqual(calls[-1], {'draft': False})

    def test_unready_remote_is_not_recorded_as_delivered(self):
        for flag in (True, None):
            with self.subTest(draft=flag):
                remote = self.detail()
                remote['draft'] = flag
                with self.assertRaisesRegex(gitcode_pr.PullRequestError, 'draft=false'):
                    self.publish(remote, ignore_all=True)
                self.assertFalse((self.root / 'published-pr-state.json').exists())
                self.assertEqual(json.loads(self.task_path.read_text())['delivery']['pr'], '')

    def test_closed_pr_is_not_recorded_as_delivered(self):
        remote = self.detail()
        remote['state'] = 'closed'
        with self.assertRaisesRegex(gitcode_pr.PullRequestError, 'state=open'):
            self.publish(remote)
        self.assertFalse((self.root / 'published-pr-state.json').exists())

    def test_marker_only_title_fails_before_push(self):
        self.task['delivery']['pr_title'] = 'Draft: [WIP]'
        self.task_path.write_text(json.dumps(self.task))
        with patch.object(gitcode_pr, 'git', side_effect=self.git), \
             patch.object(gitcode_pr, 'push') as push:
            with self.assertRaisesRegex(gitcode_pr.PullRequestError, 'only draft markers'):
                gitcode_pr.ensure_pr(self.task_path)
        push.assert_not_called()
