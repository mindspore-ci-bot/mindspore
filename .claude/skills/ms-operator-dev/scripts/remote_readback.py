"""Read-only GitCode v5 delivery verification. Credentials stay inside the process."""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import operator_config


class RemoteError(ValueError):
    """Remote state could not be verified."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RemoteError('API redirect encountered; verify the current API endpoint')


def token():
    data, _ = operator_config.load()
    return operator_config.credential_token(data)[0]


def endpoint(repo, path):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        raise RemoteError('target_repo must be owner/repo')
    return 'https://api.gitcode.com/api/v5/repos/' + repo + '/' + path


def get(repo, path, **params):
    """Read authenticated GitCode metadata with bounded pagination checks."""
    value = token()
    if value:
        params['access_token'] = value
    url = endpoint(repo, path) + ('?' + urllib.parse.urlencode(params) if params else '')
    request = urllib.request.Request(url, headers={'Accept': 'application/json'}, method='GET')
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        # Error URLs may contain query credentials: never print the exception/body.
        raise RemoteError('GitCode GET failed with HTTP ' + str(exc.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        raise RemoteError('GitCode GET unavailable or invalid JSON; remote state unverified') from None


def get_all(repo, path):
    result = []
    for page in range(1, 101):
        data = get(repo, path, page=page, per_page=100)
        if not isinstance(data, list):
            raise RemoteError('Expected an array from GitCode list endpoint')
        result.extend(data)
        if len(data) < 100:
            return result
    raise RemoteError('Pagination limit reached; refusing to report partial data')


def fetch_issue(repo, number):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', number):
        raise RemoteError('Invalid issue number')
    data = get(repo, 'issues/' + urllib.parse.quote(number, safe=''))
    if not isinstance(data, dict) or str(data.get('number')) != number:
        raise RemoteError('Issue response identity mismatch')
    if data.get('repository', {}).get('full_name', '').lower() != repo.lower():
        raise RemoteError('Issue repository mismatch')
    return data


def fetch_pr(repo, number):
    """Read PR details, complete commits, files and linked Issues."""
    if not number.isdigit():
        raise RemoteError('Invalid PR number')
    path = 'pulls/' + number
    data = get(repo, path)
    if not isinstance(data, dict) or str(data.get('number')) != number:
        raise RemoteError('PR response identity mismatch')
    files = get(repo, path + '/files')  # This endpoint returns the complete, non-paginated file list.
    if not isinstance(files, list):
        raise RemoteError('Expected an array from PR files endpoint')
    return {'pr': data, 'commits': get_all(repo, path + '/commits'),
            'files': files, 'issues': get_all(repo, path + '/issues')}


def wait_for_pr_detail(repo, number, head, body, branch, attempts=5, delay=1):
    """Read a known PR after mutation; never create or update it on a retry."""
    if not str(number).isdigit() or not 1 <= attempts <= 10 or not 0 <= delay <= 5:
        raise RemoteError('Invalid bounded PR readback parameters')
    missing = []
    for attempt in range(attempts):
        data = get(repo, 'pulls/' + str(number))
        if not isinstance(data, dict):
            raise RemoteError('Expected PR detail object')
        missing = []
        if str(data.get('number')) != str(number):
            missing.append('identity')
        if data.get('head', {}).get('sha') != head:
            missing.append('head')
        if data.get('base', {}).get('ref') != branch:
            missing.append('base')
        if str(data.get('body', '')).strip() != body.strip():
            missing.append('body')
        if not missing:
            return data
        if attempt + 1 < attempts:
            time.sleep(delay)
    raise RemoteError('PR readback still differs after bounded retries: ' + ', '.join(missing))
