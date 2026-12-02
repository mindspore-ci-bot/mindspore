import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from opdev.config import STAGES, flow, flow_for
from opdev.failure import blocking_resolution
from opdev.store import connect, rows
from opdev import lifecycle
from opdev.ownership import Ownership, enabled as owned_sessions, event, feedback
from opdev.util import alive, boot_id, group_alive, lock, proc_identity, resource_path, save


_NPU_CACHE = {'time': 0.0, 'value': {}}

# Failures the host itself caused and can resolve without touching source, plan or evidence.
# Only 'environment' qualifies, and even then the summary must name a host-owned cause below;
# a bare environment failure still needs a human/primary decision.
AUTO_RETRY_KINDS = frozenset({'build_config'})

# Summaries that name a host-side pin/configuration mismatch the host itself created and that
# pinning already resolved. A worker that merely disappeared is NOT here: an unexplained death
# must stay explicitly blocked so it is investigated rather than silently repeated
# (see tests/test_recovery.py::test_worker_loss_blocks_instead_of_silently_repeating).
AUTO_RETRY_SUMMARIES = (
    'configured runner/environment input changed',
    'thirdparty engine is not pinned',
    'machine configuration changed',
)


def npu_free_memory(cache_seconds=10):
    """Return {npu_id: free_hbm_mb} from npu-smi, caching briefly.

    A failed probe keeps the last successful value; before the first success it
    returns an empty map so dynamic scheduling does not guess a device.
    """
    now = time.time()
    if now - _NPU_CACHE['time'] <= cache_seconds:
        return _NPU_CACHE['value']
    # Throttle unsuccessful probes too, including before the first success.
    _NPU_CACHE['time'] = now
    try:
        completed = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True,
                                   timeout=8, check=False)
        text = completed.stdout
    except (OSError, subprocess.SubprocessError):
        return _NPU_CACHE['value']
    values = {}
    current = None
    for line in text.splitlines():
        match = re.match(r'^\|\s*(\d+)\s+(?:Ascend\s*)?(?:910[AB]\d*|950[A-Za-z0-9_-]*|A[256])\b', line)
        if match:
            current = int(match.group(1))
            continue
        if current is None:
            continue
        pairs = re.findall(r'(\d+)\s*/\s*(\d+)', line)
        if not pairs:
            continue
        used, total = map(int, pairs[-1])
        if total:
            values[current] = max(0, total - used)
        current = None
    if values:
        _NPU_CACHE.update(time=now, value=values)
        return values
    return _NPU_CACHE['value']


def eligible_devices(config, chip):
    excluded = set(config.get('quarantined_devices', []))
    configured = [x['id'] for x in config['devices']
                  if x['chip'] == chip and x['id'] not in excluded]
    policy = config.get('device_policy') or {}
    if not policy.get('dynamic'):
        return configured
    free = npu_free_memory(policy.get('cache_seconds', 10))
    if not free:
        # No measured device may be used until npu-smi answers.
        return []
    minimum = int(policy.get('min_free_mb', 9216))
    return [device for device in configured if free.get(device, 0) >= minimum]


class Scheduler:
    def __init__(self, config):
        self.config = config
        self.state = Path(config['state'])
        self.db = connect(self.state)
        self.children = {}
        self.stopping = False
        self.next_progress = 0.0
        self.ownership = Ownership(config, self.db) if owned_sessions(config) else None

    def resources(self, task, device, build_slot=None):
        result = ['task:' + json.loads(task['spec'])['worktree']]
        if task['stage'] == 'build' and self.config.get('build_mode', 'shared') == 'shared':
            result.append('build:' + str(Path(self.config['build_repo']).resolve()))
        if build_slot is not None:
            result.append('build:' + str(Path(build_slot).resolve()))
        if device is not None:
            result.append('device:' + str(device))
        return result

    def acquire(self, names, borrowed=None):
        fds = []
        for name in sorted(names):
            fd = os.dup(borrowed[name]) if borrowed and name in borrowed else lock(resource_path(self.config['locks'], name))
            if fd is None:
                for old in fds:
                    os.close(old)
                return None
            fds.append(fd)
        return fds

    def recover(self):
        for attempt in rows(self.db, "SELECT * FROM attempts WHERE state='running'"):
            try:
                self.recover_attempt(attempt)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                # Keep the resource claim until a later tick proves the process
                # group is gone. Bad task material must not stop other tasks.
                self.quarantine(attempt, {'status': 'blocked', 'failure_kind': 'environment',
                    'summary': 'Cannot read task/attempt material: ' + str(exc)})

    def quarantine(self, attempt, result):
        previous = json.loads(attempt.get('result') or '{}')
        if previous.get('resources_quarantined'):
            return
        detail = {'status': 'blocked', 'failure_kind': 'environment',
                  'summary': 'Resource reservation retained; inspect worker/process group: ' + result.get('summary', ''),
                  'attempt': attempt['id'], 'failed_stage': attempt['stage'],
                  'resources_quarantined': True, 'stage_result': result}
        detail['resolution'] = blocking_resolution({'stage': attempt['stage']}, detail)
        with self.db:
            # The attempt remains running as a resource claim, not an execution
            # verdict. All existing recovery/upgrade guards keep applying.
            self.db.execute('UPDATE attempts SET result=? WHERE id=?',
                            (json.dumps(detail), attempt['id']))
            self.db.execute("UPDATE tasks SET status='blocked',last_error=?,updated=? "
                            "WHERE id=? AND stage=? AND revision=?",
                            (json.dumps(detail), time.time(), attempt['task_id'], attempt['stage'], attempt['revision']))
            event(self.db, attempt['task_id'], 'resources_quarantined', detail)

    def recover_attempt(self, attempt):
        folder = self.state / 'attempts' / attempt['id']
        completion = folder / 'completion.json'
        # PID identity is saved by the dispatcher, before worker.py can import
        # or write its own identity. It also survives daemon restart.
        identity = {k: attempt.get(k) for k in ('pid', 'proc_start', 'boot_id')}
        identity_file = folder / 'worker.json'
        if identity_file.exists():
            identity = json.loads(identity_file.read_text())
        child = self.children.get(attempt['id'])
        worker_alive = bool(child and child.poll() is None) or bool(identity.get('pid') and alive(identity))
        if worker_alive:
            request_path = folder / 'request.json'
            request = json.loads(request_path.read_text()) if request_path.exists() else {}
            deadline = request.get('deadline')
            # Allow bounded session/process cleanup after the worker's alarm.
            # A stuck syscall must still be visible without releasing its locks.
            if deadline is not None and time.time() > deadline + 45:
                self.quarantine(attempt, {'status': 'failed', 'exit_code': 124,
                    'summary': 'Worker exceeded its total deadline and cleanup grace'})
            return
        group_exists = (identity.get('pid') and identity.get('boot_id') == boot_id()
                        and group_alive(identity['pid']))
        recorded = json.loads(attempt.get('result') or '{}')
        if group_exists:
            if completion.exists():
                self.quarantine(attempt, json.loads(completion.read_text()))
            elif time.time() - attempt['started'] > self.config.get('startup_grace', 15):
                self.quarantine(attempt, {'status': 'blocked', 'summary': 'Worker exited with surviving descendants'})
            return
        if recorded.get('resources_quarantined'):
            recorded['resources_quarantined'] = False
            self.complete(attempt, recorded)
        elif completion.exists():
            self.complete(attempt, json.loads(completion.read_text()))
        elif time.time() - attempt['started'] > self.config.get('startup_grace', 15):
            self.complete(attempt, {'status': 'blocked', 'failure_kind': 'environment',
                'summary': 'Worker interrupted without completion. Inspect log/processes, then resume explicitly.'})

    def block_material(self, task, exc):
        detail = {'status': 'blocked', 'failure_kind': 'environment', 'failed_stage': task['stage'],
                  'phase': 'task_material', 'summary': 'Repair task material before recovery: ' + str(exc)}
        detail['resolution'] = blocking_resolution(task, detail)
        with self.db:
            self.db.execute("UPDATE tasks SET status='blocked',last_error=?,updated=? WHERE id=? AND status='queued'",
                            (json.dumps(detail), time.time(), task['id']))
            event(self.db, task['id'], 'task_material_error', detail)

    def automatic_retry(self, task, stage, detail, attempt):
        """Requeue only failures the host caused and can resolve without changing evidence.

        Deliberately narrow: an auto-retry must never stand in for an operator fix or for a
        judgement call. The input identity is compared so a retry only repeats the *same* work;
        if any input changed, the queue keeps the explicit recovery requirement.
        """
        limit = self.config.get('max_auto_retries', 2)
        if limit <= 0:
            return None
        kind = detail.get('failure_kind')
        summary = str(detail.get('summary') or '').lower()
        # Only summaries that name a host-owned cause qualify. This keeps genuine environment
        # problems (dead device, missing dependency, provider outage) explicitly blocked.
        if not any(s in summary for s in AUTO_RETRY_SUMMARIES):
            return None
        if kind not in AUTO_RETRY_KINDS and kind != 'build_config':
            return None
        if detail.get('retry_exhausted'):
            return None
        # A pin/hash mismatch means the running engine may still disagree with the recorded
        # inputs. Re-queue only when the engine now verifies, otherwise an auto-retry would just
        # spin on the same mismatch.
        try:
            from opdev.thirdparty_worker import verify_engine
            verify_engine(self.config)
        except Exception:  # noqa: BLE001 - any verification failure means "do not auto-retry"
            detail['auto_retry_blocked'] = 'engine still does not verify'
            return None
        identity = detail.get('input_identity')
        # Count previous auto-retries for this task at this stage and revision.
        rows = self.db.execute(
            "SELECT result FROM attempts WHERE task_id=? AND stage=? AND revision=? AND id!=?",
            (task['id'], stage, task['revision'], attempt['id'])).fetchall()
        count = 0
        for (raw,) in rows:
            try:
                prior = json.loads(raw or '{}')
            except ValueError:
                continue
            if (prior.get('failure_kind') == kind and
                    prior.get('input_identity') == identity):
                count += 1
        if count >= limit:
            detail['auto_retry_exhausted'] = {'failure_kind': kind, 'count': count}
            return None
        detail['auto_retry_count'] = count + 1
        return {'stage': stage, 'status': 'queued'}

    def complete(self, attempt, result):
        task = dict(self.db.execute('SELECT * FROM tasks WHERE id=?', (attempt['task_id'],)).fetchone())
        if task['revision'] != attempt['revision'] or task['stage'] != attempt['stage']:
            with self.db:
                self.db.execute('UPDATE attempts SET state=?,finished=?,result=? WHERE id=?',
                    ('superseded', time.time(), json.dumps(result), attempt['id']))
            return
        status, stage = result.get('status'), task['stage']
        failed = status in ('failed', 'blocked')
        # The receipt's status is retained verbatim. Route by diagnosed boundary,
        # so an agent saying blocked cannot skip the operator repair loop.
        try:
            previous = json.loads(task.get('last_error') or '{}')
        except (ValueError, TypeError):
            previous = {}
        origin = previous.get('failed_stage', stage) if stage == 'triage' else stage
        error_record = {'attempt': attempt['id'], **result, 'failed_stage': origin}
        spec = json.loads(task['spec'])
        from opdev import thirdparty
        third = thirdparty.is_thirdparty(spec)
        stages = flow_for(self.config, spec)
        if result.get('failure_kind') == 'agent_transport':
            # Provider failure is neither operator evidence nor a reason to spend
            # another session on code triage. Keep the exact stage/revision and
            # artifact for an explicit retry; implementation repair budget is intact.
            values = {'status': 'blocked',
                      'last_error': json.dumps(error_record, ensure_ascii=False)}
        elif stage == 'triage':
            if (status == 'passed' and result.get('failure_kind') == 'shared_mechanism' and
                    result.get('mechanism_scope') == 'scoped'):
                # A scoped acceptance decision does not require another product commit/build.
                # One assessment retry per source revision; repeated failures need primary review.
                prior = self.db.execute(
                    "SELECT result FROM attempts WHERE task_id=? AND stage='triage' AND revision=? "
                    "AND state='passed' AND id!=?", (task['id'], task['revision'], attempt['id'])).fetchall()
                repeated = any(json.loads(r[0] or '{}').get('mechanism_scope') == 'scoped' for r in prior)
                failed_test = self.db.execute(
                    "SELECT result FROM attempts WHERE task_id=? AND stage='test' AND state IN ('failed','blocked') "
                    "ORDER BY started DESC LIMIT 1", (task['id'],)).fetchone()
                unchanged = False
                if failed_test and self.config.get('workflow_v2'):
                    old_identity = json.loads(failed_test[0] or '{}').get('input_identity')
                    unchanged = old_identity is not None and old_identity == lifecycle.inputs(self.config, task)
                values = {'status': 'blocked',
                          'last_error': json.dumps({**error_record,
                              'acceptance_retry_blocked': 'unchanged failed execution inputs' if unchanged else
                                  'repeat scoped assessment' if repeated else
                                  'missing frozen artifact' if not task['artifact'] else ''}, ensure_ascii=False)}
                if task['artifact'] and not repeated and not unchanged:
                    values.update(stage='test', status='queued')
            elif (status == 'passed' and result.get('failure_kind') == 'implementation'
                    and task['repairs'] < self.config['max_repairs']):
                values = {'stage': 'develop', 'status': 'queued', 'repairs': task['repairs'] + 1,
                          'last_error': json.dumps(error_record, ensure_ascii=False)}
            else:
                values = {'status': 'blocked', 'last_error': json.dumps(error_record, ensure_ascii=False)}
        elif failed and result.get('failure_kind') == 'review_material' and stage in ('analyze', 'review', 'deliver'):
            retry_stage = 'analyze' if stage == 'analyze' else 'review'
            material_stages = ('analyze',) if retry_stage == 'analyze' else ('review', 'deliver')
            prior = sum(
                json.loads(row[0] or '{}').get('failure_kind') == 'review_material'
                for row in self.db.execute(
                    "SELECT result FROM attempts WHERE task_id=? AND revision=? "
                    "AND stage IN (" + ','.join('?' for _ in material_stages) + ") "
                    "AND state IN ('failed','blocked')", (task['id'], task['revision'], *material_stages)))
            retry_limit = (self.config.get('max_analysis_retries', 2) if retry_stage == 'analyze'
                           else self.config.get('max_review_retries', 2))
            if prior < retry_limit:
                values = {'stage': retry_stage, 'status': 'queued',
                          'last_error': json.dumps(error_record, ensure_ascii=False)}
            else:
                values = {'status': 'blocked', 'last_error': json.dumps(error_record, ensure_ascii=False)}
        elif status == 'passed' and stage == 'probe':
            values = {'stage': result['return_stage'], 'status': 'queued',
                      'last_error': json.dumps({'failure_kind':'probe_observation','summary':result['summary'],
                          'probe_attempt':attempt['id'],'evidence':result.get('evidence',[])},ensure_ascii=False)}
        elif status == 'passed':
            next_stage = stages[stages.index(stage) + 1] if stage != 'deliver' else 'deliver'
            if stage == 'check' and task['artifact'] and not result.get('invalidate_artifact'):
                next_stage = 'review' if (self.config.get('workflow_v2') and
                    lifecycle.latest_valid(self.db, self.config, task, 'test')) else 'test'
            state = 'done' if stage == 'deliver' else 'queued'
            if next_stage == 'final_review':
                state = 'awaiting_review'
            if third and stage == 'deliver':
                # Thirdparty delivery stops at a local aggregate for the primary
                # agent. Nothing was pushed and no PR/Issue exists, so this is
                # neither native done nor a publishable state.
                next_stage, state = 'deliver', 'awaiting_release'
            values = {'stage': next_stage, 'status': state, 'last_error': None}
            if stage == 'develop':
                values.update(commit_sha=result['commit'], revision=task['revision'] + int(result['commit'] != task.get('commit_sha')),
                              artifact=result.get('artifact'))
            if stage == 'check' and result.get('invalidate_artifact'):
                values['artifact'] = None
            if stage == 'build':
                values['artifact'] = result['artifact']
            if (stage == 'check' and self.config.get('workflow_v2') and not third):
                from opdev.workflow import needs_design_review, design_packet
                if needs_design_review(self.config, task):
                    design_packet(self.config, task, next_stage)
                    values.update(stage='design_review', status='awaiting_design')
        elif (failed and result.get('failure_kind') == 'implementation'
              and stage in ('develop', 'check', 'build', 'test', 'review')
              and task['repairs'] < self.config['max_repairs']):
            values = {'stage': 'develop', 'status': 'queued', 'repairs': task['repairs'] + 1,
                      'last_error': json.dumps(error_record, ensure_ascii=False)}
        elif (failed and result.get('failure_kind', 'unclassified') in ('unclassified', 'shared_mechanism')
              and not third
              and not (result.get('failure_kind') == 'shared_mechanism' and result.get('mechanism_scope') == 'core')
              and stage in ('check', 'build', 'test', 'review') and 'triage' in self.config['stages']):
            values = {'stage': 'triage', 'status': 'queued',
                      'last_error': json.dumps(error_record, ensure_ascii=False)}
        else:
            values = {'status': 'blocked', 'last_error': json.dumps(error_record, ensure_ascii=False)}
        if values.get('status') == 'blocked':
            detail = json.loads(values['last_error'])
            kind = detail.get('failure_kind')
            if kind == 'implementation' and task['repairs'] >= self.config['max_repairs']:
                detail['retry_exhausted'] = True
            elif kind == 'review_material' and stage in ('analyze', 'review', 'deliver'):
                detail['retry_exhausted'] = True
            detail['resolution'] = blocking_resolution(task, detail)
            # Host-self-healing retries: only for failures that the host itself caused and can
            # resolve without any source, plan or evidence change. Anything that needs an
            # operator fix (implementation), an adapter fix (test_adapter/framework) or human
            # judgement stays explicitly blocked, as before. Each retry is bounded and recorded,
            # so a repeatedly-self-healing queue still surfaces instead of looping silently.
            auto = self.automatic_retry(task, stage, detail, attempt)
            if auto:
                values.update(**auto)
                detail['auto_retry'] = {'stage': auto['stage'], 'count': detail['auto_retry_count']}
            values['last_error'] = json.dumps(detail, ensure_ascii=False)
        values['updated'] = time.time()
        with self.db:
            self.db.execute('UPDATE attempts SET state=?,finished=?,result=? WHERE id=?',
                (status, time.time(), json.dumps(result, ensure_ascii=False), attempt['id']))
            self.db.execute('UPDATE tasks SET ' + ','.join(k + '=?' for k in values) + ' WHERE id=?',
                            (*values.values(), task['id']))
            if values.get('status') == 'awaiting_design':
                event(self.db, task['id'], 'needs_design_review', {'resume_stage': next_stage})
            if self.ownership:
                if stage == 'build':
                    event(self.db, task['id'], 'build_finished',
                          {'attempt': attempt['id'], 'status': status, 'next_stage': values.get('stage', stage),
                           'lane': self.ownership.binding(task['id'])['lane']})
                if values.get('status') == 'awaiting_review':
                    from opdev.review import prepare_packet
                    try:
                        packet = prepare_packet(self.config, self.db, task['id'])
                    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                        # A broken evidence packet must not stop unrelated operators.
                        # Keep the review gate and slot; explicit refresh is required.
                        packet = {'error': str(exc), 'action': 'repair evidence and refresh final review'}
                        self.db.execute('UPDATE tasks SET last_error=? WHERE id=?',
                                        (json.dumps(packet), task['id']))
                    event(self.db, task['id'], 'needs_primary_review', packet)
                if values.get('status') in ('done', 'blocked', 'awaiting_release'):
                    # The artifact is frozen; a later repair reacquires a slot.
                    self.ownership.release(task['id'])
                    note = feedback(self.state, task, result)
                    event(self.db, task['id'], values['status'], note)
        child=self.children.get(attempt['id'])
        if child is None or child.poll() is not None:
            self.children.pop(attempt['id'], None)

    def tick(self):
        # A singleton daemon is normal; BEGIN IMMEDIATE also protects CLI state updates.
        self.recover()
        for ident,child in list(self.children.items()):
            if child.poll() is not None:
                self.children.pop(ident,None)
        if self.ownership:
            self.ownership.restore()
        active = rows(self.db, "SELECT stage FROM attempts WHERE state='running'")
        reserved = {name for a in rows(self.db, "SELECT resources FROM attempts WHERE state='running'")
                    for name in json.loads(a['resources'])}
        counts = {stage: sum(a['stage'] == stage for a in active) for stage in STAGES}
        backlog = self.db.execute("SELECT count(*) FROM tasks WHERE stage IN ('check','build','test') AND status IN ('running','queued')").fetchone()[0]
        in_progress = self.db.execute("SELECT count(*) FROM tasks WHERE status='running' OR (status='queued' AND stage!='analyze')").fetchone()[0]
        candidates = rows(self.db, "SELECT * FROM tasks WHERE status='queued' AND paused=0 ORDER BY priority DESC, updated ASC")
        if self.ownership:
            # Returning builds and repairs keep precedence over the next stage
            # of a task taken while compiling. The active turn is never killed.
            candidates.sort(key=lambda t: (not bool((self.ownership.binding(t['id']) or {}).get('lease_slot')),
                                           -t['priority'], {'deliver': 0, 'review': 1}.get(t['stage'], 2), t['updated']))
        launched = 0
        device_choices = {}
        for task in candidates:
            stage = task['stage']
            if counts[stage] >= self.config['limits'].get(stage, 0):
                continue
            if stage == 'analyze' and not self.ownership and (in_progress >= self.config['max_active_tasks'] or backlog >= self.config['build_backlog']):
                continue
            if stage == 'develop' and not self.ownership and backlog >= self.config['build_backlog'] and not task['repairs']:
                continue
            spec = json.loads(task['spec'])
            if any(not self.db.execute("SELECT 1 FROM tasks WHERE id=? AND status='done'", (dep,)).fetchone()
                   for dep in spec['depends_on']):
                continue
            lane = self.ownership.lane(task) if self.ownership else None
            if self.ownership and lane is None:
                continue
            needs_device = self.config['stages'][stage].get('requires_device', stage in ('admit', 'test'))
            if self.config.get('workflow_v2') and stage in ('analyze', 'develop', 'review', 'triage'):
                needs_device = False  # Device work is a host job, not an entire model turn.
            if needs_device and spec['chip'] not in device_choices:
                device_choices[spec['chip']] = eligible_devices(self.config, spec['chip'])
            devices = device_choices[spec['chip']] if needs_device else [None]
            try:
                # Validate inputs before taking locks. In particular, a broken
                # test plan cannot leak descriptors or abort the dispatch loop.
                test_attempt = (lifecycle.latest_valid(self.db, self.config, task, 'test')
                                if self.config.get('workflow_v2') else None)
                slots = (self.ownership.slots(task) if self.ownership else
                         self.config['build_slots'] if stage == 'build' and self.config.get('build_mode') == 'slots' else [None])
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.block_material(task, exc)
                continue
            acquired, device, build_slot, names = None, None, None, None
            for candidate_slot in slots:
                for candidate_device in devices:
                    candidate_names = self.resources(task, candidate_device, candidate_slot)
                    if self.ownership and stage != 'build':
                        candidate_names.append('lane:' + str(lane))
                    if reserved.intersection(candidate_names):
                        continue
                    if self.ownership and not self.ownership.acquire_slot(task['id'], candidate_slot):
                        continue
                    candidate_fds = self.acquire(candidate_names, self.ownership.borrowed(task['id']) if self.ownership else None)
                    if candidate_fds is not None:
                        acquired, device, build_slot, names = (candidate_fds, candidate_device,
                                                               candidate_slot, candidate_names)
                        break
                    if self.ownership and not (self.ownership.binding(task['id']) or {}).get('lease_slot'):
                        self.ownership.release(task['id'])
                if acquired is not None:
                    break
            if acquired is None:
                continue
            attempt_id = uuid.uuid4().hex
            directory = self.state / 'attempts' / attempt_id
            directory.mkdir(parents=True)
            request = {'id': attempt_id, 'directory': str(directory), 'config': self.config, 'task': task,
                       'spec': spec, 'device': device, 'build_slot': build_slot, 'lock_fds': acquired,
                       'deadline': time.time() + self.config['stages'][stage].get('timeout', 1800)}
            previous_test = self.db.execute("SELECT id FROM attempts WHERE task_id=? AND revision=? AND stage='test' AND state='passed' ORDER BY started DESC LIMIT 1",
                                            (task['id'], task['revision'])).fetchone()
            if self.config.get('workflow_v2'):
                request['test_attempt'] = test_attempt
            else:
                request['test_attempt'] = previous_test['id'] if previous_test else None
            if self.ownership:
                request['owner_lane'] = lane
                request['session_file'] = str(self.state / 'tasks' / task['id'] / 'agent-session.json')
            save(directory / 'request.json', request)
            with self.db:
                changed = self.db.execute("UPDATE tasks SET status='running',updated=? WHERE id=? AND status='queued' AND paused=0 AND stage=? AND revision=?",
                    (time.time(), task['id'], stage, task['revision'])).rowcount
                if not changed:
                    for fd in acquired:
                        os.close(fd)
                    if self.ownership and not (self.ownership.binding(task['id']) or {}).get('lease_slot'):
                        self.ownership.release(task['id'])
                    continue
                if self.ownership:
                    self.ownership.bind(task['id'], lane)
                    self.ownership.reserve(task['id'], build_slot)
                self.db.execute('INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES(?,?,?,?,?,?,?,?)',
                    (attempt_id, task['id'], stage, task['revision'], 'running', time.time(), json.dumps(names), str(directory / 'command.log')))
            try:
                env = dict(os.environ)
                env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
                with (directory / 'worker.log').open('ab') as log:
                    process = subprocess.Popen([sys.executable, '-m', 'opdev.worker', str(directory / 'request.json')],
                        env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, pass_fds=tuple(acquired))
                self.children[attempt_id] = process
                with self.db:
                    self.db.execute('UPDATE attempts SET pid=?,proc_start=?,boot_id=? WHERE id=?',
                                    (process.pid, proc_identity(process.pid), boot_id(), attempt_id))
            except OSError as exc:
                self.complete({'id': attempt_id, 'task_id': task['id'], 'revision': task['revision'], 'stage': stage},
                              {'status': 'failed', 'summary': str(exc), 'failure_kind': 'environment'})
            finally:
                # Do not LOCK_UN: child holds the shared open-file description.
                for fd in acquired:
                    os.close(fd)
            counts[stage] += 1; launched += 1
            reserved.update(names)
            if stage == 'analyze':
                in_progress += 1
        if self.config.get('workflow_v2') and time.monotonic() >= self.next_progress:
            from opdev.workflow_cli import progress
            snapshot=progress(self.config,self.db)
            save(self.state/'progress.json',snapshot)
            with self.db:
                for item in snapshot['tasks']:
                    if not item.get('attention'):
                        continue
                    previous=self.db.execute("SELECT payload FROM events WHERE task_id=? AND kind='attention_required' ORDER BY seq DESC LIMIT 1",(item['id'],)).fetchone()
                    if not previous or json.loads(previous[0]).get('attempt')!=item.get('attempt'):
                        event(self.db,item['id'],'attention_required',item)
            self.next_progress=time.monotonic()+10
        return launched

    def serve(self, until_idle=False):
        fd = lock(self.state / 'scheduler.lock')
        if fd is None:
            raise ValueError('scheduler already running for this state')
        save(self.state / 'scheduler.json', {'pid': os.getpid(), 'proc_start': proc_identity(os.getpid()), 'boot_id': boot_id()})
        def stop(*unused):
            self.stopping = True
        old = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            while not self.stopping:
                launched = self.tick()
                running = self.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
                if until_idle and not running and not launched:
                    break
                time.sleep(self.config['poll_seconds'])
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
            os.close(fd)
            if self.ownership:
                self.ownership.close()
            self.db.close()
