"""Durable logical Agent lanes and task-lifetime build reservations."""
import json
import os
import time
from pathlib import Path

from opdev.store import rows
from opdev.util import lock, resource_path, save


def enabled(config):
    return config.get('scheduling') == 'owned_sessions'


def event(db, task_id, kind, payload):
    db.execute('INSERT INTO events(task_id,kind,payload,created) VALUES(?,?,?,?)',
               (task_id, kind, json.dumps(payload, ensure_ascii=False), time.time()))


class Ownership:
    def __init__(self, config, db):
        self.config, self.db = config, db
        self.fds = {}

    def binding(self, task_id):
        row = self.db.execute('SELECT * FROM task_owners WHERE task_id=?', (task_id,)).fetchone()
        return dict(row) if row else None

    def lane(self, task):
        existing = self.binding(task['id'])
        if existing:
            return existing['lane']
        active = rows(self.db, "SELECT o.lane,t.stage,t.status FROM task_owners o JOIN tasks t "
                     "ON t.id=o.task_id WHERE t.status NOT IN ('done','blocked','awaiting_release')")
        # A new operator is admitted only into an empty lane, or while *all*
        # of that lane's existing tasks are actually compiling. Queued builds,
        # test/device waits and final-review waits do not grant another task.
        candidates = []
        for lane in range(self.config['agent_slots']):
            owners = [t for t in active if t['lane'] == lane]
            if not owners or all(t['stage'] == 'build' and t['status'] == 'running' for t in owners):
                candidates.append((len(owners), lane))
        return min(candidates)[1] if candidates else None

    def bind(self, task_id, lane):
        self.db.execute('INSERT OR IGNORE INTO task_owners(task_id,lane,created) VALUES(?,?,?)',
                        (task_id, lane, time.time()))

    def slots(self, task):
        binding = self.binding(task['id'])
        if binding and binding['lease_slot']:
            return [binding['lease_slot']]
        if task['stage'] != 'build' or task['status'] == 'awaiting_release':
            return [None]
        occupied = {r['lease_slot'] for r in rows(self.db, 'SELECT lease_slot FROM task_owners WHERE lease_slot IS NOT NULL')}
        free = [p for p in self.config['build_slots'] if p not in occupied]
        previous = binding['last_slot'] if binding else None
        if not previous and task.get('artifact'):
            manifest = Path(task['artifact']) / 'manifest.json'
            if manifest.exists():
                previous = json.loads(manifest.read_text()).get('build_slot')
        if previous in free:
            free.remove(previous)
            free.insert(0, previous)
        return free

    def acquire_slot(self, task_id, slot):
        if slot is None:
            return True
        if task_id in self.fds:
            return self.fds[task_id][0] == slot
        fd = lock(resource_path(self.config['locks'], 'build:' + str(Path(slot).resolve())))
        if fd is None:
            return False  # A surviving worker can still own this lease after daemon restart.
        self.fds[task_id] = (slot, fd)
        return True

    def reserve(self, task_id, slot):
        if slot is not None:
            self.db.execute('UPDATE task_owners SET lease_slot=?,last_slot=? WHERE task_id=?',
                            (slot, slot, task_id))

    def borrowed(self, task_id):
        item = self.fds.get(task_id)
        return {'build:' + str(Path(item[0]).resolve()): item[1]} if item else {}

    def release(self, task_id):
        item = self.fds.pop(task_id, None)
        if item:
            os.close(item[1])
        # Clears the exclusive lease but keeps last_slot as the preferred slot
        # if this operator later returns to build.
        self.db.execute('UPDATE task_owners SET lease_slot=NULL WHERE task_id=?', (task_id,))

    def restore(self):
        for row in rows(self.db, 'SELECT o.*,t.status FROM task_owners o JOIN tasks t ON t.id=o.task_id WHERE lease_slot IS NOT NULL'):
            active = self.db.execute("SELECT 1 FROM attempts WHERE task_id=? AND state='running'",
                                     (row['task_id'],)).fetchone()
            if row['status'] in ('done', 'blocked', 'awaiting_release') and not active:
                self.release(row['task_id'])
            else:
                self.acquire_slot(row['task_id'], row['lease_slot'])
        self.db.commit()

    def close(self):
        # Reservations remain in SQLite; surviving workers retain duplicated FDs.
        for _, fd in self.fds.values():
            os.close(fd)
        self.fds.clear()


def feedback(state, task, result):
    """Proposals are an outbox for the primary Agent, never automatic skill edits."""
    root = Path(state) / 'tasks' / task['id']
    record = root / 'task.json'
    error = None
    try:
        quality = json.loads(record.read_text()).get('quality', {}) if record.exists() else {}
        if not isinstance(quality, dict):
            raise ValueError('task quality must be an object')
    except (OSError, ValueError, AttributeError) as exc:
        quality, error = {}, str(exc)
    note = {'task': task['id'], 'revision': task['revision'], 'commit': task['commit_sha'],
            'outcome': result, 'retrospective': quality.get('retrospective', {}),
            'status': 'pending_primary_report', 'skill_changes_applied': False}
    if error:
        note['material_error'] = error
    save(root / 'feedback.json', note)
    return note
