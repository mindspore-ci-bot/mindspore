"""Task ownership and machine configuration. No development-stage state machine."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time

import yaml

FORMAT = 'opdev-task-pool-v1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    """Atomically persist a task-pool JSON record."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def git(repo, *args):
    result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True,
                            text=True, timeout=120, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'}, check=False)
    if result.returncode:
        raise ValueError('git ' + ' '.join(args[:2]) + ': ' + result.stderr[-1500:])
    return result.stdout.strip()


def absolute(value, base):
    p = Path(value).expanduser()
    return str((base / p).resolve()) if not p.is_absolute() else str(p.resolve())


def initialize(config_path, state):
    """Validate a machine configuration and initialize an empty task pool."""
    config_path, state = Path(config_path).resolve(), Path(state).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict) or cfg.get('version') != 1:
        raise ValueError('expected task-pool machine version: 1; old stage configurations are not compatible')
    # Preserve exact YAML scalar types; bool is an int subclass.
    # pylint: disable-next=unidiomatic-typecheck
    if type(cfg.get('slots')) is not int or cfg['slots'] < 1:
        raise ValueError('slots must be a positive integer')
    for key in ('workspace', 'operator_skill'):
        cfg[key] = absolute(cfg[key], config_path.parent)
    if not (Path(cfg['operator_skill']) / 'scripts/operator_task.py').is_file():
        raise ValueError('operator_skill must contain the complete ms-operator-dev skill')
    cfg.setdefault('python', os.sys.executable)
    cfg.setdefault('poll_seconds', 2)
    cfg.setdefault('retry_seconds', 10)
    cfg.setdefault('max_no_progress_turns', 12)
    cfg.setdefault('attention_seconds', 1800)
    cfg.setdefault('verify_timeout', 600)
    for key in ('poll_seconds', 'retry_seconds', 'max_no_progress_turns', 'attention_seconds', 'verify_timeout'):
        if not isinstance(cfg[key], (int, float)) or isinstance(cfg[key], bool) or cfg[key] <= 0:
            raise ValueError(key + ' must be positive')
    # Preserve exact YAML scalar types; bool is an int subclass.
    # pylint: disable-next=unidiomatic-typecheck
    if type(cfg['max_no_progress_turns']) is not int:
        raise ValueError('max_no_progress_turns must be an integer')
    agent = cfg.setdefault('agent', {})
    if not isinstance(agent, dict):
        raise ValueError('agent must be a configuration object')
    if agent.get('kind') not in ('codex', 'opencode'):
        raise ValueError('agent.kind must be codex or opencode')
    agent.setdefault('executable', agent['kind'])
    if '/' in agent['executable']:
        agent['executable'] = absolute(agent['executable'], config_path.parent)
    if not shutil.which(agent['executable']):
        raise ValueError('agent executable is unavailable: ' + agent['executable'])
    # Full access was explicitly requested for these workers. Still preserve a
    # configured narrower boundary; never turn an approval prompt into a hang.
    agent.setdefault('sandbox', 'danger-full-access')
    if agent['sandbox'] not in ('read-only', 'workspace-write', 'danger-full-access'):
        raise ValueError('invalid agent.sandbox')
    if agent.get('reasoning_effort') not in (None, 'minimal', 'low', 'medium', 'high', 'xhigh'):
        raise ValueError('invalid agent.reasoning_effort')
    if not isinstance(cfg.get('environment', {}), dict):
        raise ValueError('environment must map names to strings or {from_env: NAME}')
    devices = cfg.setdefault('devices', [])
    if not isinstance(devices, list) or len(set(map(str, devices))) != len(devices):
        raise ValueError('devices must be a list of distinct physical device numbers')
    if any(not re.fullmatch(r'\d+', str(d)) for d in devices):
        raise ValueError('devices must contain physical device numbers')
    cfg['devices'] = list(map(str, devices))
    cfg.setdefault('devices_idle_only', True)
    # Preserve exact YAML scalar types; bool is an int subclass.
    # pylint: disable-next=unidiomatic-typecheck
    if type(cfg['devices_idle_only']) is not bool:
        raise ValueError('devices_idle_only must be a boolean')
    cfg['device_lock_dir'] = absolute(cfg.get('device_lock_dir', '~/.cache/opdev-device-locks'), config_path.parent)
    if 'verify_command' in cfg and (not isinstance(cfg['verify_command'], list) or not cfg['verify_command']
                                  or not all(isinstance(x, str) for x in cfg['verify_command'])):
        raise ValueError('verify_command must be an argv array')
    state.mkdir(parents=True, exist_ok=True)
    if any(state.iterdir()):
        raise ValueError('init requires an empty state directory; do not reuse an old queue')
    cfg['format'] = FORMAT
    cfg['state'] = str(state)
    save(state / 'config.json', cfg)
    with database(state) as db:
        db.executescript('''
        CREATE TABLE tasks (
          id TEXT PRIMARY KEY, spec TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
          slot INTEGER UNIQUE, worktree TEXT, session TEXT, turns INTEGER NOT NULL DEFAULT 0,
          stalled INTEGER NOT NULL DEFAULT 0, fingerprint TEXT, pending TEXT,
          next_run REAL NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '',
          pr_url TEXT, delivery TEXT, created REAL NOT NULL, updated REAL NOT NULL);
        CREATE TABLE control (id INTEGER PRIMARY KEY CHECK(id=1), paused INTEGER NOT NULL);
        INSERT INTO control VALUES (1,0);
        ''')
    return cfg


def config(state):
    cfg = read(Path(state) / 'config.json')
    if cfg.get('format') != FORMAT:
        raise ValueError('not a task-pool state; old queues must remain on the old scheduler')
    return cfg


@contextlib.contextmanager
def database(state):
    db = sqlite3.connect(str(Path(state) / 'queue.sqlite3'), timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    try:
        with db:
            yield db
    finally:
        db.close()


def submit(state, path):
    """Validate and atomically enqueue the requested task batch."""
    config(state)
    path = Path(path).resolve()
    items = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(items, list) or not items:
        raise ValueError('tasks YAML must be a nonempty list')
    prepared = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('each task must be an object')
        spec = dict(item)
        unknown = set(spec) - {'id', 'operator', 'instruction', 'repo', 'base', 'start',
                               'target_repo', 'target_branch', 'existing_pr', 'protocol', 'context'}
        if unknown:
            raise ValueError('unsupported task fields: ' + ', '.join(sorted(unknown)))
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', str(spec.get('id', ''))):
            raise ValueError('invalid task id')
        for key in ('operator', 'instruction', 'repo', 'base', 'target_repo', 'target_branch'):
            if not isinstance(spec.get(key), str) or not spec[key].strip():
                raise ValueError('missing task field: ' + key)
        spec['repo'] = absolute(spec['repo'], path.parent)
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', spec['target_repo']):
            raise ValueError('target_repo must be owner/repository')
        if spec.get('existing_pr') and not re.fullmatch(
                r'https://gitcode\.com/' + re.escape(spec['target_repo']) + r'/pull/[1-9][0-9]*/?',
                spec['existing_pr']):
            raise ValueError('existing_pr must be a GitCode PR in target_repo')
        if git(spec['repo'], 'rev-parse', '--show-toplevel') != spec['repo']:
            raise ValueError('repo must be a checkout root')
        spec['base'] = git(spec['repo'], 'rev-parse', '--verify', spec['base'] + '^{commit}')
        spec['start'] = git(spec['repo'], 'rev-parse', '--verify', spec.get('start', spec['base']) + '^{commit}')
        if spec.get('protocol', 'native') != 'native' and 'verify_command' not in config(state):
            raise ValueError('non-native tasks require a machine verify_command for their delivery protocol')
        prepared.append(spec)
    # One transaction: a duplicate or invalid entry cannot partly submit a batch.
    now = time.time()
    with database(state) as db:
        for spec in prepared:
            old = db.execute('SELECT spec FROM tasks WHERE id=?', (spec['id'],)).fetchone()
            if old:
                if json.loads(old['spec']) != spec:
                    raise ValueError('task id already has a different specification: ' + spec['id'])
                continue
            db.execute('INSERT INTO tasks(id,spec,created,updated) VALUES (?,?,?,?)',
                       (spec['id'], json.dumps(spec, ensure_ascii=False), now, now))
    return [s['id'] for s in prepared]


def tasks(state):
    with database(state) as db:
        return [dict(r) for r in db.execute('SELECT * FROM tasks ORDER BY rowid')]


def update(state, task_id, **values):
    values['updated'] = time.time()
    with database(state) as db:
        db.execute('UPDATE tasks SET ' + ','.join(k + '=?' for k in values) + ' WHERE id=?',
                   (*values.values(), task_id))


def paused(state):
    with database(state) as db:
        return bool(db.execute('SELECT paused FROM control WHERE id=1').fetchone()[0])


def set_pause(state, value):
    with database(state) as db:
        db.execute('UPDATE control SET paused=? WHERE id=1', (int(value),))


def claim(state, cfg, slot):
    """Keep the owned task or claim the next queued task for this slot."""
    with database(state) as db:
        db.execute('BEGIN IMMEDIATE')
        if db.execute('SELECT paused FROM control WHERE id=1').fetchone()[0]:
            return None
        owned = db.execute('SELECT * FROM tasks WHERE slot=?', (slot,)).fetchone()
        if owned:
            return dict(owned) if owned['status'] == 'running' else None
        row = db.execute("SELECT * FROM tasks WHERE status='queued' ORDER BY rowid LIMIT 1").fetchone()
        if row is None:
            return None
        worktree = str(Path(cfg['workspace']) / 'slots' / str(slot) / 'worktree')
        db.execute("UPDATE tasks SET status='running',slot=?,worktree=?,updated=? WHERE id=?",
                   (slot, worktree, time.time(), row['id']))
        return dict(db.execute('SELECT * FROM tasks WHERE id=?', (row['id'],)).fetchone())


def resume(state, task_id):
    with database(state) as db:
        row = db.execute('SELECT status FROM tasks WHERE id=?', (task_id,)).fetchone()
        if row is None or row['status'] != 'blocked':
            raise ValueError('resume requires a blocked task')
        db.execute("UPDATE tasks SET status='running',stalled=0,next_run=0,message='',updated=? WHERE id=?",
                   (time.time(), task_id))


def environment(cfg):
    # Avoid accidentally selecting the old stage handoff protocol in nested agents.
    """Build a worker environment while retaining its task identity."""
    task_identity = {'OPDEV_POOL_TASK', 'OPDEV_POOL_RECORDS'}
    env = {k: v for k, v in os.environ.items()
           if not k.startswith('OPDEV_') or k in task_identity}
    for key, value in cfg.get('environment', {}).items():
        if isinstance(value, dict):
            name = value.get('from_env')
            if not name or name not in os.environ:
                raise ValueError('missing environment variable for ' + key)
            value = os.environ[name]
        if not isinstance(value, str):
            raise ValueError('invalid environment value for ' + key)
        env[key] = value
    env['GIT_TERMINAL_PROMPT'] = '0'
    return env


def process(pid):
    try:
        fields = Path('/proc/' + str(pid) + '/stat').read_text(encoding='utf-8').rsplit(')', 1)[1].split()
        return {'pid': int(pid), 'state': fields[0], 'pgid': int(fields[2]), 'start': fields[19]}
    except (OSError, ValueError, IndexError):
        return None


def boot():
    return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='utf-8').strip()


def group_alive(record, exclude=None):
    """Check the recorded process group without confusing reused PIDs."""
    if not record or record.get('boot') != boot():
        return False
    leader = process(record['pid'])
    if leader and leader['start'] != record['start']:
        return False  # The kernel reused a stale worker PID.
    if leader and exclude != leader['pid'] and leader['state'] not in ('Z', 'X'):
        return True
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit() and int(entry.name) != exclude:
            proc = process(entry.name)
            if proc and proc['pgid'] == record['pgid'] and proc['state'] not in ('Z', 'X'):
                return True
    return False


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()
