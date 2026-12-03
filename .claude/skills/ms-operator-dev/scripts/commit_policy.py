"""Default one commit; an exact, primary-approved prefix is a recorded exception."""
import json
from pathlib import Path
from evidence_io import digest


def verify(root, task, git):
    """Validate the exact allowed commit history and its recorded approval."""
    commits = git(task['repo'], 'rev-list', '--reverse', task['base_commit'] + '..HEAD').splitlines()
    policy = task.get('workflow_contract', {}).get('commit_policy')
    if not policy:
        if len(commits) != 1:
            raise ValueError('expected exactly one commit')
        return
    approval = policy.get('approval', {})
    path = Path(approval.get('path', ''))
    if not path.is_absolute():
        path = Path(root) / path
    if not path.is_file() or digest(path) != approval.get('sha256'):
        raise ValueError('commit exception lacks unchanged primary approval')
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = {k: policy.get(k) for k in ('expected_count','prefix')}
    if (record.get('operator') != task['operator'] or record.get('base_commit') != task['base_commit']
            or record.get('policy') != expected or record.get('reviewer') != 'primary_agent'
            or not record.get('reason')):
        raise ValueError('commit exception does not match operator/base/policy')
    prefix = policy.get('prefix', [])
    if len(commits) != policy.get('expected_count') or commits[:-1] != prefix:
        raise ValueError('commit chain differs from approved prefix and one operator commit')
