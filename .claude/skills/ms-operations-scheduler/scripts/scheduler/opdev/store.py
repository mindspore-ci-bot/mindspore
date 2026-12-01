import json
from pathlib import Path
import sqlite3
import time

SCHEMA = '''
CREATE TABLE IF NOT EXISTS tasks (
 id TEXT PRIMARY KEY, spec TEXT NOT NULL, stage TEXT NOT NULL DEFAULT 'analyze',
 status TEXT NOT NULL DEFAULT 'queued', revision INTEGER NOT NULL DEFAULT 0,
 commit_sha TEXT, artifact TEXT, paused INTEGER NOT NULL DEFAULT 0,
 repairs INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL, updated REAL NOT NULL,
 last_error TEXT, priority INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS attempts (
 id TEXT PRIMARY KEY, task_id TEXT NOT NULL, stage TEXT NOT NULL, revision INTEGER NOT NULL,
 state TEXT NOT NULL, started REAL NOT NULL, finished REAL, pid INTEGER, proc_start TEXT,
 boot_id TEXT, resources TEXT NOT NULL, result TEXT, log TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS attempts_task ON attempts(task_id, started);
CREATE TABLE IF NOT EXISTS task_owners (
 task_id TEXT PRIMARY KEY, lane INTEGER NOT NULL, lease_slot TEXT UNIQUE,
 last_slot TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS events (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT NOT NULL,
 kind TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL);
'''


def connect(state):
    state = Path(state); state.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(state / 'state.sqlite', timeout=10)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA busy_timeout=10000')
    db.executescript(SCHEMA)
    return db


def rows(db, sql, params=()):
    return [dict(row) for row in db.execute(sql, params)]


def submit(db, spec):
    now = time.time()
    old = db.execute('SELECT spec FROM tasks WHERE id=?', (spec['id'],)).fetchone()
    text = json.dumps(spec, sort_keys=True)
    if old:
        if old['spec'] != text:
            raise ValueError('task already exists with different specification: ' + spec['id'])
        return False
    db.execute('INSERT INTO tasks(id,spec,created,updated,priority) VALUES(?,?,?,?,?)',
               (spec['id'], text, now, now, spec.get('priority', 0)))
    return True
