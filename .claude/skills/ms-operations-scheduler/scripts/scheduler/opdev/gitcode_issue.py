"""Create and verify a task's Feature Issue from the unsandboxed host stage."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request


class IssueError(ValueError):
    """Issue delivery could not be verified without risking a duplicate."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, url):
        raise IssueError('GitCode API redirected; verify the endpoint before retrying')


def token():
    value = os.environ.get(os.environ.get('OPDEV_GITCODE_TOKEN_ENV','GITCODE_ACCESS_TOKEN'), '').strip()
    if value:
        return value
    path = Path(os.environ.get('OPDEV_GITCODE_CONFIG',str(Path.home()/'.config/gitcode-skills/config.json'))).expanduser()
    if not path.is_file():
        raise IssueError('GitCode token is absent from the host environment and config file')
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise IssueError('GitCode token config must have mode 0600')
    try:
        value = json.loads(path.read_text()).get('access_token', '').strip()
    except (ValueError, TypeError, AttributeError):
        raise IssueError('GitCode token config must be JSON with access_token') from None
    if not value:
        raise IssueError('GitCode access_token is empty')
    return value


def request_json(method, path, value, params=None, payload=None):
    """Never include token-bearing URLs or remote bodies in exceptions."""
    query = urllib.parse.urlencode({**(params or {}), 'access_token': value})
    url = 'https://api.gitcode.com/api/v5/' + path + '?' + query
    headers = {'Accept': 'application/json'}
    data = None
    if payload is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise IssueError('GitCode ' + method + ' failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise IssueError('GitCode ' + method + ' outcome is uncertain; search before retrying') from None


def atomic_write(path, content):
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def issue_detail(repo, number, value):
    result = request_json('GET', 'repos/' + repo + '/issues/' + str(number), value)
    if not isinstance(result, dict):
        raise IssueError('Issue readback is not an object')
    labels = {item.get('name') if isinstance(item, dict) else item for item in result.get('labels', [])}
    if (str(result.get('number')) != str(number) or
            result.get('repository', {}).get('full_name', '').lower() != repo.lower() or
            'feature' not in labels):
        raise IssueError('Created Issue readback has wrong identity or lacks feature label')
    return result


def update_task(task_path, task, issue, candidates):
    root = task_path.parent
    number = str(issue['number'])
    pr_path = root / task['delivery']['pr_body']
    pr = pr_path.read_text()
    pr, count = re.subn(r'(\*\*Which issue\(s\) this PR fixes\*\*:\s*\n)[^\n]*',
                        lambda match: match.group(1) + 'Fixes #' + number, pr, count=1)
    if count != 1:
        raise IssueError('PR draft lacks the Issue link section')
    delivery = task['delivery']
    delivery.update(issue=number, issue_url=issue['html_url'], issue_verified='remote-issue.json',
                    issue_search='issue-search.json', issue_title=issue['title'])
    search = {'repository': task['target_repo'], 'operator': task['operator'],
              'candidates': [{'number': str(item.get('number')), 'title': item.get('title')}
                             for item in candidates or []],
              'result': 'verified Feature Issue', 'issue_number': number}
    readback = {'repository': task['target_repo'], 'number': number, 'html_url': issue['html_url'],
                'title': issue['title'], 'body_sha256': hashlib.sha256(issue.get('body', '').strip().encode()).hexdigest(),
                'labels': issue['labels'], 'verified': True}
    atomic_write(pr_path, pr)
    if candidates is not None or not (root / 'issue-search.json').exists():
        atomic_write(root / 'issue-search.json', json.dumps(search, ensure_ascii=False, indent=2) + '\n')
    atomic_write(root / 'remote-issue.json', json.dumps(readback, ensure_ascii=False, indent=2) + '\n')
    quality = task.get('quality', {})
    changed = {pr_path, root / 'issue-search.json', root / 'remote-issue.json'}

    def refresh(value):
        if isinstance(value, dict):
            if value.get('path') and value.get('sha256') and Path(value['path']) in changed:
                value['sha256'] = hashlib.sha256(Path(value['path']).read_bytes()).hexdigest()
            for item in value.values():
                refresh(item)
        elif isinstance(value, list):
            for item in value:
                refresh(item)

    refresh(quality)
    review = quality.get('retrospective', {})
    if review.get('status') == 'complete' and not any('Issue #' + number in item.get('verification', '')
                                                     for item in review.get('events', [])):
        record = root / 'remote-issue.json'
        review['events'].append({'category': 'environment',
                                 'observed': '评审 agent 的沙箱无法访问 GitCode。',
                                 'action': '宿主机查重、创建或复用 Feature Issue，并重新读取核对。',
                                 'verification': 'Issue #' + number + ' 已在 ' + task['target_repo'] + ' 核对',
                                 'evidence': [{'path': str(record),
                                               'sha256': hashlib.sha256(record.read_bytes()).hexdigest()}]})
        review['user_summary'] = review.get('user_summary', '') + ' 已核对 Feature Issue #' + number + '。'
    atomic_write(task_path, json.dumps(task, ensure_ascii=False, indent=2) + '\n')


def ensure_issue(task_path):
    """Use the prepared draft; stop on ambiguous duplicates or uncertain writes."""
    task_path = Path(task_path)
    task = json.loads(task_path.read_text())
    repo = task['target_repo']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise IssueError('Invalid target repository')
    draft = (task_path.parent / task['delivery']['issue_body']).read_text()
    title, _, body = draft.partition('\n')
    title = title.removeprefix('# ').strip()
    body = body.strip()
    if not title.startswith('[Feature]: ') or body.count('## ') < 7:
        raise IssueError('Feature Issue draft is incomplete')
    value = token()
    if task['delivery'].get('issue'):
        issue = issue_detail(repo, task['delivery']['issue'], value)
        if issue['title'] != title or issue.get('body', '').strip() != body:
            previous = task_path.parent / 'remote-issue.json'
            known = json.loads(previous.read_text()) if previous.is_file() else {}
            remote_hash = hashlib.sha256(issue.get('body', '').strip().encode()).hexdigest()
            if known.get('number') != str(issue['number']) or known.get('title') != issue['title'] or known.get('body_sha256') != remote_hash:
                raise IssueError('Recorded Issue differs from draft and remote baseline; reconcile before updating')
            endpoint = 'repos/' + repo + '/issues/' + str(issue['number'])
            request_json('PATCH', endpoint, value, payload={'title': title, 'body': body})
            issue = issue_detail(repo, issue['number'], value)
            if issue['title'] != title or issue.get('body', '').strip() != body:
                raise IssueError('Issue update readback differs from prepared draft')
        update_task(task_path, task, issue, None)
        return issue
    owner, name = repo.split('/')
    symbol = task['operator'].split('.')[-1]
    candidates = request_json('GET', 'repos/' + repo + '/issues', value,
                              {'state': 'all', 'search': symbol, 'per_page': 100})
    if not isinstance(candidates, list) or len(candidates) >= 100:
        raise IssueError('Issue search is incomplete; refusing to create a possible duplicate')
    exact = [item for item in candidates if item.get('title') == title]
    related = [item for item in candidates if symbol.lower() in item.get('title', '').lower()]
    if len(exact) == 1:
        issue = issue_detail(repo, exact[0]['number'], value)
    elif exact or related:
        raise IssueError('Potential duplicate Issues need review: ' + ', '.join(
            str(item.get('number')) for item in related))
    else:
        issue = request_json('POST', 'repos/' + owner + '/issues', value,
                             payload={'repo': name, 'title': title, 'body': body, 'labels': 'feature',
                                      'template_path': '.gitcode/ISSUE_TEMPLATE/003-feature-request.yml'})
        if not isinstance(issue, dict) or not issue.get('number'):
            raise IssueError('Issue POST outcome is uncertain; search before retrying')
        issue = issue_detail(repo, issue['number'], value)
    if issue['title'] != title or issue.get('body', '').strip() != body:
        raise IssueError('Feature Issue readback differs from the prepared draft')
    update_task(task_path, task, issue, candidates)
    return issue
