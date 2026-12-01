"""Exact task session continuation. No --last, --continue or silent new session."""
import json
import os
from pathlib import Path
import re
import subprocess
import time

from opdev.util import save
from opdev.machine import agent_environment


class SessionError(ValueError):
    pass


def event_session(event, kind):
    if not isinstance(event, dict):
        return None
    if kind == 'codex' and event.get('type') == 'thread.started':
        value = event.get('thread_id')
    elif kind == 'opencode':
        value = event.get('sessionID')
    else:
        return None
    if value and not re.fullmatch(r'[A-Za-z0-9_-]{8,120}', value):
        raise SessionError('invalid session identifier from Agent CLI')
    return value


def read_session(path, task, kind=None):
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if data.get('task') != task['id'] or data.get('worktree') != task['worktree']:
        raise SessionError('session belongs to another task/worktree')
    if kind and data.get('kind') != kind:
        raise SessionError('task is bound to ' + data.get('kind', '?') + '; changing Agent requires explicit session migration')
    return data


def stream_run(command, handoff, kind, settings, context, log):
    path = Path(handoff['session_file'])
    task = handoff['task']
    old = read_session(path, task, kind)
    expected = old.get('session_id') if old else None
    # Persist a starting marker before invoking the CLI. A crash before observing
    # an ID is ambiguous; resuming must not silently create another conversation.
    if old and not expected and old.get('state') != 'not_started':
        raise SessionError('previous session start has no confirmed ID; inspect Agent history before resuming')
    record = old or {'task': task['id'], 'worktree': task['worktree'], 'kind': kind,
                     'settings': settings, 'session_id': None, 'created': time.time()}
    record.update(last_attempt=os.environ.get('OPDEV_ATTEMPT'), state='starting' if not old else 'resuming')
    save(path, record)
    identified = False
    with Path(log).open('wb') as output:
        try:
            process = subprocess.Popen(command, cwd=task['worktree'], stdin=subprocess.PIPE if kind == 'codex' else subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                       env=agent_environment(settings))
        except OSError:
            record['state'] = 'idle' if expected else 'not_started'
            save(path, record)
            raise
        try:
            if kind == 'codex':
                process.stdin.write(context)
                process.stdin.close()
            for line in process.stdout:
                output.write(line.encode());output.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                session_id = event_session(event, kind)
                if session_id:
                    if expected and session_id != expected:
                        raise SessionError('Agent resumed a different session; refusing this turn')
                    expected = session_id
                    identified = True
                    record.update(session_id=session_id, state='running')
                    save(path, record)
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill();process.wait()
            raise
        finally:
            process.stdout.close()
    record.update(state='idle' if identified else 'interrupted', last_exit_code=code, updated=time.time())
    save(path, record)
    return code, identified


def adopt_history(config, db):
    """Import only an ID actually emitted by this task's most recent Agent run."""
    state = Path(config['state'])
    adopted, unresolved = [], []
    for task_row in db.execute("SELECT id,spec FROM tasks WHERE status!='done'").fetchall():
        task = json.loads(task_row['spec']);path = state/'tasks'/task['id']/'agent-session.json'
        if path.exists():
            read_session(path, task);continue
        attempts = db.execute("SELECT id FROM attempts WHERE task_id=? AND stage IN ('analyze','develop','review','triage') ORDER BY started DESC",
                              (task['id'],)).fetchall()
        for attempt in attempts:
            folder = state/'attempts'/attempt['id'];request = folder/'request.json'
            if not request.exists():
                continue
            saved = json.loads(request.read_text())
            settings = saved.get('config', {}).get('agent') or {'kind': 'codex'}
            kind = settings.get('kind', 'codex')
            logs = [folder/('opencode.log' if kind == 'opencode' else 'codex.log')]
            if kind == 'codex': logs.append(folder/'command.log')
            found = None
            for log in logs:
                if not log.exists(): continue
                with log.open(errors='replace') as stream:
                    for line in stream:
                        try: item=json.loads(line)
                        except ValueError: continue
                        found = event_session(item, kind) or found
                if found: break
            if found:
                save(path, {'task': task['id'], 'worktree': task['worktree'], 'kind': kind,
                            'settings': settings, 'session_id': found, 'state': 'idle',
                            'adopted_attempt': attempt['id'], 'created': time.time()})
                adopted.append(task['id']);break
        else:
            if attempts:
                # Historical tasks cannot silently lose their conversation.
                save(path, {'task': task['id'], 'worktree': task['worktree'],
                            'kind': config.get('agent', {}).get('kind', 'codex'),
                            'settings': config.get('agent', {}), 'session_id': None,
                            'state': 'history_unresolved', 'created': time.time()})
                unresolved.append(task['id'])
    return {'adopted': adopted, 'unresolved': unresolved}
