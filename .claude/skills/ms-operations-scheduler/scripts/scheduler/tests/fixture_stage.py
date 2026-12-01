"""Small real Git/build/test pipeline; no framework or network dependencies."""
import json
import os
from pathlib import Path
import subprocess
import time

handoff = json.loads(Path(os.environ['OPDEV_HANDOFF']).read_text())
stage = handoff['stage']; spec = handoff['task']
state = Path(os.environ['OPDEV_ATTEMPT']).parents[1]
result = {'status': 'passed', 'summary': 'fixture ' + stage}
def git(*args):
    return subprocess.check_output(['git', '-C', spec['worktree'], *args], text=True).strip()
if stage == 'analyze':
    time.sleep(.05)
elif stage == 'develop':
    path = Path(spec['worktree']) / 'value.py'
    path.write_text('VALUE = ' + repr(spec['id']) + '\n')
    git('add', 'value.py')
    if git('rev-parse', 'HEAD') == spec['base']:
        git('commit', '-qm', 'fix: fixture operator')
    else:
        git('commit', '--amend', '--no-edit', '--allow-empty')
elif stage == 'build':
    root = Path.cwd();out = root / 'package';out.mkdir(exist_ok=True)
    (out / 'value.py').write_text((root / 'value.py').read_text())
    counter = root / 'build-count.txt'
    count = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(count))
    (out / 'build-count.txt').write_text(str(count))
    time.sleep(.08)
elif stage == 'test':
    import value
    expected = spec['id']
    assert value.VALUE == expected
    # The scheduler should build the next operator while this snapshot is in use.
    time.sleep(.8)
    assert Path(value.__file__).resolve().is_relative_to(Path(os.environ['OPDEV_ARTIFACT']).resolve())
    assert value.VALUE == expected
    result.update(effective_checks=2, artifact=os.environ['OPDEV_ARTIFACT'])
    if spec.get('fail_once') and not (state / ('failed-' + spec['id'])).exists():
        (state / ('failed-' + spec['id'])).write_text('seen')
        result.update(status='failed', failure_kind=spec.get('failure_kind', 'implementation'), summary='fixture first revision fails')
elif stage == 'triage':
    result.update(failure_kind=spec.get('diagnosed_kind', 'implementation'), summary='fixture diagnosis from first failure')
elif stage == 'deliver':
    result.update(pr_url='https://example.invalid/pr/' + spec['id'], head=handoff['commit'], remote_verified=True)
Path(os.environ['OPDEV_RESULT']).write_text(json.dumps(result))
