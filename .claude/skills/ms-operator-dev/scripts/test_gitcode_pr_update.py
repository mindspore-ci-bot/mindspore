"""Offline PR update/readback regressions using the real HTTP request encoder."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse

import gitcode_delivery_issue as issues
import gitcode_delivery_pr as prs


COMMIT = 'a' * 40
TITLE = '修复公开机制 & 保留 + 字符'
BODY = '背景：中文 & = + % / ? #\n第一行\n第二行\\n保留字面转义\nFixes #12\n'


def detail():
    """A complete, explicitly bound existing PR identity."""
    return {'number': 7, 'state': 'open', 'title': '原标题', 'body': '原正文', 'draft': True,
            'html_url': 'https://example.invalid/pr/7',
            'head': {'sha': COMMIT, 'ref': 'fix/shared', 'repo': {'full_name': 'author/ms'}},
            'base': {'ref': 'next_gen', 'repo': {'full_name': 'mindspore/mindspore'}}}


class Remote:
    """Decode Request bytes and emulate ignored, failed or concurrent updates."""
    def __init__(self, json_applies=True, form_applies=True):
        self.pr = detail()
        self.json_applies = json_applies
        self.form_applies = form_applies
        self.requests = []
        self.gets = 0
        self.before_get = {}
        self.errors = {}
        self.partial_json = None

    def open(self, request, timeout):
        """No sockets: exercise request_json's exact body and error handling."""
        self.assert_timeout(timeout)
        method = request.get_method()
        content_type = request.get_header('Content-type')
        payload = None
        if request.data is not None:
            if content_type == 'application/json':
                payload = json.loads(request.data)
            elif content_type == 'application/x-www-form-urlencoded':
                payload = {key: values[0] for key, values in
                           urllib.parse.parse_qs(request.data.decode(), keep_blank_values=True).items()}
                if 'draft' in payload:
                    if payload['draft'] not in ('true', 'false'):
                        raise AssertionError('form boolean must use lowercase true/false')
                    payload['draft'] = payload['draft'] == 'true'
            else:
                raise AssertionError('unexpected content type: ' + str(content_type))
        self.requests.append((method, content_type, copy.deepcopy(payload)))
        if method == 'GET':
            self.gets += 1
            if self.gets in self.before_get:
                self.before_get[self.gets](self.pr)
            if ('GET', self.gets) in self.errors:
                raise self.errors[('GET', self.gets)]
        elif method == 'PATCH':
            applies = self.json_applies if content_type == 'application/json' else self.form_applies
            fields = payload if content_type != 'application/json' or self.partial_json is None else {
                key: value for key, value in payload.items() if key in self.partial_json}
            if applies:
                self.pr.update({key: value for key, value in fields.items() if key != 'description'})
            if content_type in self.errors:
                raise self.errors[content_type]
        else:
            raise AssertionError('existing PR update must never create another PR')
        return io.BytesIO(json.dumps(self.pr, ensure_ascii=False).encode())

    @staticmethod
    def assert_timeout(timeout):
        if timeout != 20:
            raise AssertionError('transport lost its bounded request timeout')

    def writes(self):
        """Return observable writes, including exact media types and fields."""
        return [row for row in self.requests if row[0] != 'GET']


class ExistingPRUpdate(unittest.TestCase):
    """Protect PR identity, reviewed metadata and bounded compatibility writes."""
    def setUp(self):
        self.remote = Remote()
        self.opener = patch.object(issues.urllib.request, 'build_opener', return_value=self.remote)
        self.build = self.opener.start()
        self.addCleanup(self.opener.stop)

    def update(self, previous=None):
        """Invoke the shared update helper with a verified baseline."""
        return prs.update_existing_pr('mindspore/mindspore', '7', 'secret-fixture',
                                      fork='author/ms', branch='fix/shared', base='next_gen',
                                      commit=COMMIT, title=TITLE, body=BODY,
                                      previous=previous or detail())

    def test_json_success_never_uses_form(self):
        result = self.update()
        self.assertEqual(result['body'], BODY)
        self.assertEqual(result['title'], TITLE)
        self.assertIs(result['draft'], False)
        self.assertEqual([x[1] for x in self.remote.writes()], ['application/json'])
        self.build.assert_called_with(issues.NoRedirect)

    def test_json_ignored_form_roundtrips_unicode_newlines_and_symbols(self):
        self.remote.json_applies = False
        result = self.update()
        self.assertEqual(result['body'], BODY)
        self.assertEqual(result['title'], TITLE)
        self.assertIs(result['draft'], False)
        self.assertEqual([x[1] for x in self.remote.writes()],
                         ['application/json', 'application/x-www-form-urlencoded'])

    def test_partial_json_then_form_updates_remaining_fields(self):
        self.remote.partial_json = {'title'}
        self.assertEqual(self.update()['body'], BODY)
        self.assertEqual(len(self.remote.writes()), 2)

    def test_already_current_is_read_only(self):
        self.remote.pr.update(title=TITLE, body=BODY, draft=False)
        self.update()
        self.assertEqual(self.remote.writes(), [])

    def test_baseline_from_another_pr_is_rejected_without_requests(self):
        previous = detail()
        previous['number'] = 8
        with self.assertRaises(prs.PullRequestError):
            self.update(previous)
        self.assertEqual(self.remote.requests, [])

    def test_verified_pre_push_baseline_accepts_reviewed_new_head(self):
        previous = detail()
        previous['head']['sha'] = 'b' * 40
        self.assertEqual(self.update(previous)['head']['sha'], COMMIT)

    def test_ignored_form_is_bounded_and_not_success(self):
        self.remote.json_applies = self.remote.form_applies = False
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 2)
        self.assertLessEqual(self.remote.gets, 4)

    def test_form_failure_is_read_back_without_another_write(self):
        self.remote.json_applies = self.remote.form_applies = False
        self.remote.errors['application/x-www-form-urlencoded'] = urllib.error.URLError('secret-fixture')
        with self.assertRaises(prs.PullRequestError) as caught:
            self.update()
        self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(len(self.remote.writes()), 2)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_uncertain_write_applied_is_accepted_only_after_get(self):
        self.remote.errors['application/json'] = TimeoutError('secret-fixture')
        self.assertEqual(self.update()['body'], BODY)
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_uncertain_write_unapplied_stops_after_get(self):
        self.remote.json_applies = False
        self.remote.errors['application/json'] = TimeoutError('secret-fixture')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_failed_readback_never_retries_a_write(self):
        self.remote.errors[('GET', 2)] = urllib.error.URLError('secret-fixture')
        with self.assertRaises(prs.PullRequestError) as caught:
            self.update()
        self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(len(self.remote.writes()), 1)

    def test_form_readback_failure_does_not_repeat_write(self):
        self.remote.json_applies = False
        self.remote.errors[('GET', 4)] = TimeoutError('secret-fixture')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 2)
        self.assertEqual(self.remote.pr['body'], BODY)

    def test_uncertain_form_applied_requires_verified_get(self):
        self.remote.json_applies = False
        self.remote.errors['application/x-www-form-urlencoded'] = TimeoutError('secret-fixture')
        self.assertEqual(self.update()['body'], BODY)
        self.assertEqual(len(self.remote.writes()), 2)
        self.assertEqual(self.remote.requests[-1][0], 'GET')

    def test_identity_drift_before_first_write_is_rejected(self):
        """Test identity drift before first write is rejected."""
        for mutate in [lambda p: p['head'].update(sha='b' * 40),
                       lambda p: p['head'].update(ref='other'),
                       lambda p: p['head']['repo'].update(full_name='other/ms'),
                       lambda p: p['base'].update(ref='other'),
                       lambda p: p['base']['repo'].update(full_name='other/ms'),
                       lambda p: p.update(state='closed'), lambda p: p.update(number=8)]:
            with self.subTest(mutate=mutate):
                self.remote.pr = detail()
                self.remote.requests = []
                mutate(self.remote.pr)
                with self.assertRaises(prs.PullRequestError):
                    self.update()
                self.assertEqual(self.remote.writes(), [])

    def test_head_drift_after_write_never_uses_form(self):
        self.remote.json_applies = False
        self.remote.before_get[2] = lambda p: p['head'].update(sha='b' * 40)
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_external_body_change_before_first_write_is_rejected(self):
        self.remote.pr['body'] = '外部审阅者修改'
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(self.remote.writes(), [])

    def test_external_title_change_is_not_overwritten(self):
        self.remote.json_applies = False
        self.remote.before_get[2] = lambda p: p.update(title='外部修改标题')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_identity_is_rechecked_immediately_before_form_write(self):
        self.remote.json_applies = False
        self.remote.before_get[3] = lambda p: p.update(state='closed')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)

    def test_external_body_change_between_json_and_form_is_not_overwritten(self):
        self.remote.json_applies = False
        self.remote.before_get[3] = lambda p: p.update(body='外部审阅者修改')
        with self.assertRaises(prs.PullRequestError):
            self.update()
        self.assertEqual(len(self.remote.writes()), 1)
        self.assertEqual(self.remote.pr['body'], '外部审阅者修改')

    def test_ensure_pr_reuses_existing_pr_and_full_gate(self):
        """The prior backend repeatedly sent ignored JSON instead of compatible form."""
        self.remote.json_applies = False
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task_path = root / 'task.json'
            (root / 'pr.md').write_text(BODY, encoding='utf-8')
            task_path.write_text(json.dumps({'target_repo': 'mindspore/mindspore', 'repo': directory,
                'target_branch': 'next_gen', 'base_commit': 'c' * 40,
                'delivery': {'pr_body': 'pr.md', 'pr_title': TITLE, 'issue': '12',
                             'expected_pr_head': COMMIT}}), encoding='utf-8')
            with patch('delivery_evidence.validate_publication_gate') as gate, \
                    patch.object(prs, 'token', return_value='secret-fixture'), \
                    patch.object(prs, 'fork_name', return_value='author/ms'), \
                    patch.object(prs, 'git', side_effect=lambda _, *args: (
                        COMMIT if args[0] == 'rev-parse' else 'fix/shared')), \
                    patch.object(prs, 'matching_prs', return_value=[detail()]), patch.object(prs, 'push'):
                result = prs.ensure_pr(task_path)
            gate.assert_called_once_with(task_path)
            self.assertEqual(result['number'], 7)
            self.assertEqual(result['body'], BODY)
            self.assertEqual(len(self.remote.writes()), 2)
            self.assertEqual(json.loads((root / 'published-pr-state.json').read_text())['number'], '7')

    def test_form_booleans_are_lowercase_for_both_values(self):
        issues.request_json('PATCH', 'repos/mindspore/mindspore/pulls/7', 'secret-fixture',
                            payload={'draft': True, 'body': BODY}, form=True)
        self.assertIs(self.remote.pr['draft'], True)
        self.assertEqual(self.remote.pr['body'], BODY)

    def test_auth_failure_is_redacted(self):
        self.remote.json_applies = False
        self.remote.errors['application/json'] = urllib.error.HTTPError(
            'https://example.invalid/?access_token=secret-fixture', 403, 'secret-fixture', {}, None)
        with self.assertRaises(prs.PullRequestError) as caught:
            self.update()
        self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(len(self.remote.writes()), 1)

    def test_redirect_handler_never_follows_token_bearing_redirect(self):
        with self.assertRaises(issues.IssueError) as caught:
            issues.NoRedirect().redirect_request(None, None, 302, 'moved', {},
                                                 'https://example.invalid/?secret-fixture')
        self.assertNotIn('secret-fixture', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
