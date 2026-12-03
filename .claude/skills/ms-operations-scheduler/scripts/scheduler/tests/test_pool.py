"""Offline task-pool supervision, delivery and cache-lifetime regressions."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import yaml

from opdev import agent, core
from opdev.cli import device_idle
from opdev.worker import consume, finish, prepare, require_idle_task, verify

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).with_name('fake_agent.py')


class PoolTest(unittest.TestCase):
    """Exercise isolated Git repositories and fake CLI worker sessions."""
    def setUp(self):
        # tearDown owns this asynchronous resource after the test assertions finish.
        # pylint: disable-next=consider-using-with
        self.temp = tempfile.TemporaryDirectory(prefix='opdev-pool-test-')
        self.root = Path(self.temp.name)
        self.state = self.root / 'state'
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        core.git(self.repo, 'init', '-q')
        (self.repo / 'source.txt').write_text('original\n', encoding='utf-8')
        core.git(self.repo, 'add', '.')
        core.git(self.repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '-qm', 'initial')
        self.base = core.git(self.repo, 'rev-parse', 'HEAD')
        skill = self.root / 'operator-skill'
        (skill / 'scripts').mkdir(parents=True)
        (skill / 'SKILL.md').write_text('fixture', encoding='utf-8')
        (skill / 'scripts/operator_task.py').write_text('''import json, pathlib, sys
p = pathlib.Path(sys.argv[sys.argv.index('--task') + 1])
r = json.loads(p.read_text())
(p.parent / 'check-delivered.json').write_text(json.dumps({'automated_checks_passed': r['ready']}))
print('fixture read-only delivery verification')
raise SystemExit(0 if r['ready'] else 1)
''', encoding='utf-8')
        fake = self.root / 'fake-agent'
        fake.write_text('#!' + sys.executable + '\n' + FAKE.read_text(encoding='utf-8').split('\n', 1)[1],
                        encoding='utf-8')
        fake.chmod(0o755)
        self.settings = {'version': 1, 'slots': 1, 'workspace': str(self.root / 'workspace'),
                         'operator_skill': str(skill), 'python': sys.executable,
                         'poll_seconds': .04, 'retry_seconds': .04, 'max_no_progress_turns': 3,
                         'devices': ['0'], 'devices_idle_only': False,
                         'device_lock_dir': str(self.root / 'device-locks'),
                         'agent': {'kind': 'codex', 'executable': str(fake)},
                         'environment': {'FIXTURE_ROOT': str(self.root), 'FIXTURE_BASE': self.base}}
        self.supervisors = []
        self.extra_children = []
        self.behaviors = {}

    def tearDown(self):
        for child in self.supervisors:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
        if self.state.exists():
            for record in self.state.glob('workers/*/process.json'):
                identity = core.read(record)
                if identity.get('state_dir') == str(self.state):
                    try:
                        os.killpg(identity['pgid'], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        for child in self.extra_children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        self.temp.cleanup()

    def init(self, slots=1, kind='codex'):
        self.settings['slots'] = slots
        self.settings['agent']['kind'] = kind
        file = self.root / 'machine.yaml'
        file.write_text(yaml.safe_dump(self.settings), encoding='utf-8')
        self.cfg = core.initialize(file, self.state)
        core.save(self.root / 'behaviors.json', self.behaviors)

    def submit(self, *ids):
        items = [{'id': name, 'operator': 'torch.' + name, 'instruction': 'fixture development',
                  'repo': str(self.repo), 'base': self.base,
                  'target_repo': 'mindspore/mindspore', 'target_branch': 'next_gen'} for name in ids]
        file = self.root / 'tasks.yaml'
        file.write_text(yaml.safe_dump(items), encoding='utf-8')
        return core.submit(self.state, file)

    def start(self):
        # tearDown owns this asynchronous resource after the test assertions finish.
        # pylint: disable-next=consider-using-with
        child = subprocess.Popen([sys.executable, '-m', 'opdev', 'run', '--state', str(self.state)],
                                 cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)},
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.supervisors.append(child)
        return child

    def wait(self, predicate, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(.03)
        logs = {str(p): p.read_text(encoding='utf-8')[-3000:] for p in self.state.glob('workers/*/worker.log')}
        self.fail('timed out: ' + str(core.tasks(self.state)) + '\n' + str(logs))
        return None

    def row(self, name):
        return next(r for r in core.tasks(self.state) if r['id'] == name)

    def done(self, name):
        return self.row(name)['status'] == 'done'

    def calls(self):
        file = self.root / 'calls.jsonl'
        return [json.loads(line) for line in file.read_text(encoding='utf-8').splitlines()] if file.exists() else []

    def test_eight_workers_hold_one_task_until_delivery_then_take_next(self):
        """Verify eight workers hold one task until delivery then take next."""
        names = ['task' + str(i) for i in range(9)]
        self.behaviors = {name: {'hold': True} for name in names[:8]}
        self.init(slots=8)
        self.submit(*names)
        self.start()
        self.wait(lambda: len(list(self.root.glob('*.started'))) == 8)
        running = [r for r in core.tasks(self.state) if r['status'] == 'running']
        self.assertEqual(len(running), 8)
        self.assertEqual(len({r['slot'] for r in running}), 8)
        self.assertEqual(self.row('task8')['status'], 'queued')
        first_slot = self.row('task0')['slot']
        (self.root / 'task0.release').touch()
        self.wait(lambda: self.done('task0') and self.done('task8'))
        self.assertEqual(len(list((self.state / 'tasks/task0/turns').iterdir())), 2)
        self.assertIn('/slots/' + str(first_slot) + '/', self.row('task8')['worktree'])
        calls = [r for r in self.calls() if r['task'] == 'task0']
        self.assertEqual([r['resume'] for r in calls], [False, True])
        for name in names[1:8]:
            (self.root / (name + '.release')).touch()
        self.wait(lambda: all(self.done(name) for name in names))
        self.assertTrue(all(r['pr_url'].endswith('/pull/12345') for r in core.tasks(self.state)))

    def test_many_productive_repairs_do_not_hit_a_global_retry_limit(self):
        self.behaviors = {'productive': {'continue_turns': 6}}
        self.init()
        self.submit('productive')
        self.start()
        self.wait(lambda: self.done('productive'))
        self.assertEqual(self.row('productive')['turns'], 7)

    def test_failed_delivery_returns_to_original_session(self):
        self.behaviors = {'delivery': {'mode': 'gate', 'continue_turns': 0}}
        self.init()
        self.submit('delivery')
        self.start()
        self.wait(lambda: self.done('delivery'))
        self.assertEqual(self.row('delivery')['turns'], 3)
        self.assertEqual([c['resume'] for c in self.calls()], [False, True, True])
        self.assertTrue((self.state / 'tasks/delivery/turns/1/verify.log').exists())

    def test_supervisor_restart_does_not_interrupt_or_duplicate_worker(self):
        """Verify supervisor restart does not interrupt or duplicate worker."""
        self.behaviors = {'restart': {'hold': True}}
        self.init()
        self.submit('restart')
        supervisor = self.start()
        self.wait((self.root / 'restart.started').exists)
        identity = core.read(self.state / 'workers/0/process.json')
        supervisor.terminate()
        supervisor.wait(timeout=5)
        self.assertTrue(core.group_alive(identity))
        self.start()
        time.sleep(.2)
        self.assertEqual(len(self.calls()), 1)
        (self.root / 'restart.release').touch()
        self.wait(lambda: self.done('restart'))
        self.assertEqual(core.read(self.state / 'workers/0/process.json')['pid'], identity['pid'])

    def test_worker_crash_keeps_live_cli_then_recovers_result(self):
        """Verify worker crash keeps live cli then recovers result."""
        self.behaviors = {'recover': {'hold': True, 'continue_turns': 0}}
        self.init()
        self.submit('recover')
        self.start()
        self.wait((self.root / 'recover.started').exists)
        identity = core.read(self.state / 'workers/0/process.json')
        os.kill(identity['pid'], signal.SIGKILL)
        time.sleep(.2)
        self.assertEqual(len(self.calls()), 1)
        self.assertTrue(core.group_alive(identity))
        (self.root / 'recover.release').touch()
        self.wait(lambda: self.done('recover'))
        self.assertEqual(len(self.calls()), 1)
        self.assertNotEqual(core.read(self.state / 'workers/0/process.json')['pid'], identity['pid'])

    def test_orphan_tool_retains_slot_even_without_inherited_lock(self):
        self.behaviors = {'a_orphan': {'mode': 'orphan', 'continue_turns': 0}}
        self.init()
        self.submit('a_orphan', 'b_next')
        self.start()
        self.wait((self.root / 'a_orphan.orphan').exists)
        time.sleep(.15)
        self.assertEqual(self.row('a_orphan')['status'], 'running')
        self.assertEqual(self.row('b_next')['status'], 'queued')
        self.wait(lambda: self.done('b_next'))

    def test_pause_then_unpause_keeps_same_session(self):
        """Verify pause then unpause keeps same session."""
        self.behaviors = {'pause': {'hold': True}}
        self.init()
        self.submit('pause')
        self.start()
        self.wait((self.root / 'pause.started').exists)
        core.set_pause(self.state, True)
        (self.root / 'pause.release').touch()
        time.sleep(.25)
        self.assertEqual(len(self.calls()), 1)
        self.assertIsNotNone(self.row('pause')['slot'])
        core.set_pause(self.state, False)
        self.wait(lambda: self.done('pause'))
        self.assertTrue(self.calls()[-1]['resume'])

    def test_blocked_task_does_not_borrow_another_operator(self):
        """Verify blocked task does not borrow another operator."""
        self.behaviors = {'a_blocked': {'mode': 'external'}}
        self.init()
        self.submit('a_blocked', 'b_next')
        self.start()
        self.wait(lambda: self.row('a_blocked')['status'] == 'blocked')
        self.assertEqual(self.row('b_next')['status'], 'queued')
        self.behaviors['a_blocked'] = {'continue_turns': 0}
        core.save(self.root / 'behaviors.json', self.behaviors)
        core.resume(self.state, 'a_blocked')
        self.wait(lambda: self.done('b_next'))
        self.assertEqual([c['resume'] for c in self.calls() if c['task'] == 'a_blocked'], [False, True])

    def test_no_progress_stops_only_that_lane(self):
        self.behaviors = {'a_stuck': {'mode': 'stall'}}
        self.init(slots=2)
        self.submit('a_stuck', 'b_good')
        self.start()
        self.wait(lambda: self.row('a_stuck')['status'] == 'blocked' and self.done('b_good'))
        self.assertEqual(self.row('a_stuck')['turns'], 3)

    def test_bad_json_is_retried_without_crashing_other_lane(self):
        self.behaviors = {'a_bad': {'mode': 'invalid'}}
        self.init(slots=2)
        self.submit('a_bad', 'b_good')
        self.start()
        self.wait(lambda: self.row('a_bad')['status'] == 'blocked' and self.done('b_good'))
        self.assertIn('valid result', self.row('a_bad')['message'])

    def test_transport_exit_resumes_recorded_session(self):
        self.behaviors = {'transport': {'mode': 'crash'}}
        self.init()
        self.submit('transport')
        self.start()
        self.wait(lambda: self.done('transport'))
        self.assertEqual([c['resume'] for c in self.calls()], [False, True])

    def test_opencode_session_continuation(self):
        self.init(kind='opencode')
        self.submit('opencode')
        self.start()
        self.wait(lambda: self.done('opencode'))
        self.assertEqual([c['resume'] for c in self.calls()], [False, True])

    def test_submission_is_idempotent_and_conflicting_batch_atomic(self):
        """Verify submission is idempotent and conflicting batch atomic."""
        self.init()
        self.submit('same')
        self.submit('same')
        file = self.root / 'tasks.yaml'
        spec = yaml.safe_load(file.read_text(encoding='utf-8'))[0]
        another = {**spec, 'id': 'new'}
        spec['instruction'] = 'changed scope'
        file.write_text(yaml.safe_dump([another, spec]), encoding='utf-8')
        with self.assertRaises(ValueError):
            core.submit(self.state, file)
        self.assertEqual([r['id'] for r in core.tasks(self.state)], ['same'])

    def test_submission_order_is_preserved_within_one_batch(self):
        self.init(slots=2)
        self.submit('z_first', 'a_second')
        self.assertEqual(core.claim(self.state, self.cfg, 0)['id'], 'z_first')
        self.assertEqual(core.claim(self.state, self.cfg, 1)['id'], 'a_second')
        self.assertEqual([r['id'] for r in core.tasks(self.state)], ['z_first', 'a_second'])

    def test_reject_old_state_without_modification(self):
        self.state.mkdir()
        (self.state / 'queue.sqlite3').write_text('old queue', encoding='utf-8')
        file = self.root / 'machine.yaml'
        file.write_text(yaml.safe_dump(self.settings), encoding='utf-8')
        with self.assertRaises(ValueError):
            core.initialize(file, self.state)
        self.assertEqual((self.state / 'queue.sqlite3').read_text(encoding='utf-8'), 'old queue')
        self.assertFalse((self.state / 'config.json').exists())

    def test_codex_permissions_and_exact_resume_are_explicit(self):
        self.init()
        cmd = agent.command(self.cfg, {'session': 'session-exact'}, self.root, 'context')
        self.assertIn('approval_policy="never"', cmd)
        self.assertIn('sandbox_mode="danger-full-access"', cmd)
        self.assertIn('resume', cmd)
        self.assertEqual(cmd[-2:], ['session-exact', '-'])
        self.assertNotIn('--last', cmd)

    def test_codex_model_and_effort_are_explicit_on_start_and_resume(self):
        self.init()
        self.cfg['agent'].update(model='gpt-6.1-sol', reasoning_effort='high')
        for row in ({}, {'session': 'session-exact'}):
            cmd = agent.command(self.cfg, row, self.root, 'context')
            self.assertEqual(cmd[cmd.index('--model') + 1], 'gpt-6.1-sol')
            self.assertIn('model_reasoning_effort="high"', cmd)

    def test_detached_task_tool_prevents_delivery_cleanup(self):
        """Verify detached task tool prevents delivery cleanup."""
        records = self.root / 'task/records'
        # tearDown owns this asynchronous resource after the test assertions finish.
        # pylint: disable-next=consider-using-with
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                                 env={**os.environ, 'OPDEV_POOL_TASK': 'task',
                                      'OPDEV_POOL_RECORDS': str(records)}, start_new_session=True)
        self.extra_children.append(child)
        time.sleep(.05)
        with self.assertRaisesRegex(ValueError, 'still running'):
            require_idle_task({'id': 'task'}, records.parent)
        child.terminate()
        child.wait(timeout=5)
        require_idle_task({'id': 'task'}, records.parent)

    def test_provider_limit_preserves_repair_budget_and_task_ownership(self):
        """Verify provider limit preserves repair budget and task ownership."""
        self.init()
        self.submit('quota')
        row = core.claim(self.state, self.cfg, 0)
        directory = prepare(self.state, row)
        row.update(session='session-quota', stalled=2, fingerprint='unchanged')
        core.update(self.state, row['id'], session=row['session'], stalled=2)
        turn = directory / 'turns/1'
        turn.mkdir(parents=True)
        core.save(turn / 'exit.json', {'code': 1})
        (turn / 'agent.jsonl').write_text(json.dumps({'type': 'turn.failed',
                    'error': {'message': "You've hit your usage limit."}}) + '\n', encoding='utf-8')
        with mock.patch('opdev.worker.fingerprint', return_value='unchanged'):
            consume(self.state, self.cfg, row, directory, turn, [])
        updated = core.tasks(self.state)[0]
        self.assertEqual(updated['status'], 'running')
        self.assertEqual(updated['stalled'], 2)
        self.assertEqual(updated['slot'], 0)
        self.assertIn('Provider capacity wait', updated['message'])
        self.assertGreater(updated['next_run'], time.time() + 590)

    def test_device_commands_serialize_and_release(self):
        """Verify device commands serialize and release."""
        self.init(slots=3)
        script = self.root / 'device.py'
        script.write_text('''import json, os, pathlib, sys, time
p = pathlib.Path(sys.argv[1])
p.write_text(json.dumps({'start': time.time(), 'device': os.environ['ASCEND_RT_VISIBLE_DEVICES']}))
time.sleep(.3)
r=json.loads(p.read_text()); r['end']=time.time(); p.write_text(json.dumps(r))
''', encoding='utf-8')
        for i in range(2):
            # tearDown owns this asynchronous resource after the test assertions finish.
            # pylint: disable-next=consider-using-with
            child = subprocess.Popen([sys.executable, '-m', 'opdev', 'device', '--state', str(self.state),
                                      '--', sys.executable, str(script),
                                      str(self.root / ('device' + str(i) + '.json'))],
                                     cwd=ROOT, env={**os.environ, 'PYTHONPATH': str(ROOT)})
            self.extra_children.append(child)
        for child in self.extra_children:
            self.assertEqual(child.wait(timeout=5), 0)
        intervals = sorted([core.read(self.root / ('device' + str(i) + '.json')) for i in range(2)],
                           key=lambda r: r['start'])
        self.assertLessEqual(intervals[0]['end'], intervals[1]['start'])
        self.assertEqual([r['device'] for r in intervals], ['0', '0'])

    def test_native_task_operator_may_omit_torch_namespace_only(self):
        """Verify native task operator may omit torch namespace only."""
        self.init()
        self.submit('alias')
        row = core.claim(self.state, self.cfg, 0)
        directory = prepare(self.state, row)
        spec = json.loads(row['spec'])
        spec['operator'] = 'torch.Tensor.unflatten'
        row['spec'] = json.dumps(spec)
        path = directory / 'records/task.json'
        record = {'operator': 'Tensor.unflatten', 'repo': row['worktree'],
                  'base_commit': spec['base'], 'target_repo': spec['target_repo'],
                  'target_branch': spec['target_branch'], 'workflow_contract': {'delivery_gate': 1},
                  'tests': {}, 'delivery': {'pr': 12345}, 'ready': True}
        core.save(path, record)
        turn = directory / 'turns/1'
        turn.mkdir(parents=True)
        url = verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        self.assertTrue(url.endswith('/pull/12345'))
        record['operator'] = 'Tensor.flatten'
        core.save(path, record)
        with self.assertRaisesRegex(ValueError, 'operator'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_waiting_device_command_picks_up_newly_allocated_device(self):
        """Verify waiting device command picks up newly allocated device."""
        self.init()
        fd = core.lock(Path(self.cfg['device_lock_dir']) / '0.lock')
        self.assertIsNotNone(fd)
        output = self.root / 'selected-device.txt'
        code = ("import os,pathlib;pathlib.Path(os.environ['DEVICE_TEST_OUTPUT'])"
                ".write_text(os.environ['OPDEV_POOL_DEVICE'])")
        env = {**os.environ, 'PYTHONPATH': str(ROOT), 'DEVICE_TEST_OUTPUT': str(output)}
        notice = self.root / 'device-wait.log'
        with notice.open('w', encoding='utf-8') as log:
            # tearDown owns this asynchronous resource after the test assertions finish.
            # pylint: disable-next=consider-using-with
            child = subprocess.Popen([sys.executable, '-m', 'opdev', 'device', '--state', str(self.state),
                                      '--', sys.executable, '-c', code], cwd=ROOT, env=env,
                                     stdout=subprocess.DEVNULL, stderr=log)
        self.extra_children.append(child)
        try:
            deadline = time.monotonic() + 5
            while (time.monotonic() < deadline and
                   'Waiting for an idle allocated NPU: 0' not in notice.read_text(encoding='utf-8')):
                time.sleep(.02)
            self.assertIn('Waiting for an idle allocated NPU: 0', notice.read_text(encoding='utf-8'))
            self.assertIsNone(child.poll())
            self.assertFalse(output.exists())
            cfg = core.config(self.state)
            cfg['devices'] = ['0', '1']
            core.save(self.state / 'config.json', cfg)
            self.assertEqual(child.wait(timeout=5), 0)
            self.assertEqual(output.read_text(encoding='utf-8'), '1')
        finally:
            os.close(fd)

    def test_orphan_device_command_keeps_task_identity_for_cleanup_guard(self):
        """Verify orphan device command keeps task identity for cleanup guard."""
        self.init()
        directory = self.root / 'task'
        ready = self.root / 'device-child.json'
        script = self.root / 'device-child.py'
        script.write_text("import os,time,json,pathlib\nos.setsid()\n"
                          "pathlib.Path(os.environ['DEVICE_READY']).write_text(json.dumps({'pid':os.getpid()}))\n"
                          "time.sleep(30)\n", encoding='utf-8')
        env = {**os.environ, 'PYTHONPATH': str(ROOT), 'DEVICE_READY': str(ready),
               'OPDEV_POOL_TASK': 'task', 'OPDEV_POOL_RECORDS': str(directory / 'records')}
        # tearDown owns this asynchronous resource after the test assertions finish.
        # pylint: disable-next=consider-using-with
        parent = subprocess.Popen([sys.executable, '-m', 'opdev', 'device', '--state', str(self.state),
                                   '--', sys.executable, str(script)], cwd=ROOT, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.extra_children.append(parent)
        detached = None
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and not ready.exists():
                time.sleep(.02)
            self.assertTrue(ready.exists())
            detached = json.loads(ready.read_text(encoding='utf-8'))['pid']
            parent.terminate()
            parent.wait(timeout=5)
            self.assertIsNotNone(core.process(detached))
            with self.assertRaisesRegex(ValueError, 'still running'):
                require_idle_task({'id': 'task'}, directory)
        finally:
            if detached is not None:
                try:
                    os.kill(detached, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    def test_native_mint_namespace_preserves_complete_api_identity(self):
        """Verify native mint namespace preserves complete api identity."""
        self.init()
        self.submit('mint-names')
        row = core.claim(self.state, self.cfg, 0)
        directory = prepare(self.state, row)
        spec = json.loads(row['spec'])
        path = directory / 'records/task.json'
        record = {'repo': row['worktree'], 'base_commit': spec['base'],
                  'target_repo': spec['target_repo'], 'target_branch': spec['target_branch'],
                  'workflow_contract': {'delivery_gate': 1}, 'tests': {},
                  'delivery': {'pr': 12345}, 'ready': True}
        turn = directory / 'turns/1'
        turn.mkdir(parents=True)
        for suffix in ('_fused_adamw_', 'empty_strided', 'optim.SparseAdam'):
            with self.subTest(api=suffix):
                spec['operator'] = 'torch.' + suffix
                row['spec'] = json.dumps(spec)
                record['operator'] = 'mint.' + suffix
                core.save(path, record)
                self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                                .endswith('/pull/12345'))
        for assigned, wrong in [('torch.empty_strided', 'mint.empty_permuted'),
                                ('torch._fused_adamw_', 'mint._fused_adam_'),
                                ('torch.embedding', 'mint.nn.functional.embedding'),
                                ('torch.Tensor.unflatten', 'mint.Tensor.unflatten')]:
            with self.subTest(assigned=assigned, wrong=wrong):
                spec['operator'] = assigned
                row['spec'] = json.dumps(spec)
                record['operator'] = wrong
                core.save(path, record)
                with self.assertRaisesRegex(ValueError, 'operator'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def source_binding_fixture(self):
        """Prepare a native task with an explicit source-to-target API binding."""
        self.init()
        self.submit('embedding')
        row = core.claim(self.state, self.cfg, 0)
        directory = prepare(self.state, row)
        path = directory / 'records/task.json'
        spec = json.loads(row['spec'])
        record = {'source_operator': 'torch.embedding', 'operator': 'mint.nn.functional.embedding',
                  'repo': row['worktree'], 'base_commit': spec['base'],
                  'target_repo': spec['target_repo'], 'target_branch': spec['target_branch'],
                  'workflow_contract': {'delivery_gate': 1}, 'tests': {},
                  'delivery': {'pr': 12345}, 'ready': True}
        turn = directory / 'turns/1'
        turn.mkdir(parents=True)
        return row, directory, path, record, turn

    def test_explicit_source_binding_preserves_target_for_native_gate(self):
        """Verify explicit source binding preserves target for native gate."""
        row, directory, path, record, turn = self.source_binding_fixture()
        checker = Path(self.cfg['operator_skill']) / 'scripts/operator_task.py'
        checker.write_text('''import json, pathlib, sys
p = pathlib.Path(sys.argv[sys.argv.index('--task') + 1])
r = json.loads(p.read_text())
(p.parent / 'check-delivered.json').write_text(json.dumps({
    'automated_checks_passed': r['ready'], 'operator': r['operator'], 'stage': sys.argv[-1]}))
raise SystemExit(0 if r['ready'] else 1)
''', encoding='utf-8')
        core.save(path, record)
        url = verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        self.assertTrue(url.endswith('/pull/12345'))
        checked = core.read(path.parent / 'check-delivered.json')
        self.assertEqual(checked['operator'], 'mint.nn.functional.embedding')
        self.assertEqual(checked['stage'], 'delivered')

    def test_different_target_without_explicit_source_stays_rejected(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        record.pop('source_operator')
        core.save(path, record)
        with self.assertRaisesRegex(ValueError, 'operator'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_explicit_source_must_match_exactly_even_for_legacy_target(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        record['operator'] = 'mint.embedding'
        for source in ('torch.nn.functional.embedding', 'embedding', 'mint.embedding',
                       '', ' ', None, False, 123, [], {}):
            with self.subTest(source=source):
                record['source_operator'] = source
                core.save(path, record)
                with self.assertRaisesRegex(ValueError, 'source_operator'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_explicit_binding_requires_nonempty_string_target(self):
        """Verify explicit binding requires nonempty string target."""
        row, directory, path, record, turn = self.source_binding_fixture()
        for target in ('', ' ', None, False, 123, [], {}):
            with self.subTest(target=target):
                record['operator'] = target
                core.save(path, record)
                with self.assertRaises(ValueError):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        record.pop('operator')
        core.save(path, record)
        with self.assertRaises(ValueError):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_explicit_binding_does_not_override_other_task_identity(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        for field in ('repo', 'base_commit', 'target_repo', 'target_branch'):
            with self.subTest(field=field):
                changed = dict(record, **{field: 'wrong'})
                core.save(path, changed)
                with self.assertRaisesRegex(ValueError, field):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_explicit_binding_keeps_review_and_report_path_gates(self):
        """Verify explicit binding keeps review and report path gates."""
        row, directory, path, record, turn = self.source_binding_fixture()
        for contract in (None, {}, {'delivery_gate': 0}):
            with self.subTest(contract=contract):
                record['workflow_contract'] = contract
                core.save(path, record)
                with self.assertRaisesRegex(ValueError, 'independent review'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        record['workflow_contract'] = {'delivery_gate': 1}
        record['tests'] = {'api': {'result_report': {'path': str(self.root / 'outside.json')}}}
        core.save(path, record)
        with self.assertRaisesRegex(ValueError, 'raw acceptance reports'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_explicit_binding_does_not_make_failed_native_gate_pass(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        record['ready'] = False
        core.save(path, record)
        with self.assertRaisesRegex(ValueError, 'delivery verification failed'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        self.assertFalse(core.read(path.parent / 'check-delivered.json')['automated_checks_passed'])

    def test_explicit_binding_keeps_head_stability_check(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        core.save(path, record)
        with mock.patch('opdev.worker.git', side_effect=[self.base, 'changed-head']):
            with self.assertRaisesRegex(ValueError, 'HEAD changed'):
                verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_delivery_identity_cannot_complete_another_task(self):
        """Verify delivery identity cannot complete another task."""
        self.init()
        self.submit('identity')
        row = core.claim(self.state, self.cfg, 0)
        directory = prepare(self.state, row)
        path = directory / 'records/task.json'
        core.save(path, {'operator': 'torch.someone_else'})
        turn = directory / 'turns/1'
        turn.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'operator'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        self.assertFalse((turn / 'verify.log').exists())

    def test_reject_unsupported_dependencies_instead_of_silently_ignoring(self):
        self.init()
        self.submit('original')
        path = self.root / 'tasks.yaml'
        spec = yaml.safe_load(path.read_text(encoding='utf-8'))[0]
        spec.update(id='dependent', depends_on=['original'])
        path.write_text(yaml.safe_dump([spec]), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unsupported task fields'):
            core.submit(self.state, path)
        self.assertEqual(len(core.tasks(self.state)), 1)

    def test_malformed_delivery_object_is_a_task_error(self):
        self.init()
        self.submit('malformed')
        row = core.claim(self.state, self.cfg, 0)
        directory = self.state / 'tasks/malformed'
        path = directory / 'records/task.json'
        core.save(path, [])
        with self.assertRaisesRegex(ValueError, 'JSON object'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, directory, [])

    def test_temporary_wait_automatically_resumes_same_session(self):
        self.behaviors = {'waiting': {'mode': 'wait'}}
        self.init()
        self.submit('waiting')
        self.start()
        self.wait(lambda: self.done('waiting'))
        self.assertEqual([c['resume'] for c in self.calls()], [False, True])

    def test_missing_device_does_not_execute_command(self):
        self.settings['devices'] = []
        self.init()
        marker = self.root / 'should-not-run'
        child = subprocess.run([sys.executable, '-m', 'opdev', 'device', '--state', str(self.state),
                                '--', sys.executable, '-c', 'open(' + repr(str(marker)) + ', "w").close()'],
                               cwd=ROOT, capture_output=True, check=False)
        self.assertEqual(child.returncode, 1)
        self.assertFalse(marker.exists())

    def test_device_entry_works_from_unrelated_cwd_without_pythonpath(self):
        self.settings['devices'] = []
        self.init()
        env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
        result = subprocess.run([sys.executable, str(ROOT / 'opdev/device_entry.py'),
                                 '--state', str(self.state), '--', '/bin/true'],
                                cwd=self.root, env=env, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertIn('no devices allocated', result.stderr)

    def test_device_probe_requires_explicit_idle_result(self):
        """Verify device probe requires explicit idle result."""
        cfg = {'devices_idle_only': True}
        response = subprocess.CompletedProcess([], 0, '| Process id |\n| No running processes found in NPU 7 |\n')
        with mock.patch('opdev.cli.subprocess.run', return_value=response):
            self.assertTrue(device_idle(cfg, '7'))
            self.assertFalse(device_idle(cfg, '0'))
        for response in (subprocess.CompletedProcess([], 0, 'incomplete output'),
                         subprocess.CompletedProcess([], 1, 'Process id\nNo running processes found in NPU 7 ')):
            with mock.patch('opdev.cli.subprocess.run', return_value=response):
                self.assertFalse(device_idle(cfg, '7'))
        with mock.patch('opdev.cli.subprocess.run', side_effect=subprocess.TimeoutExpired('npu-smi', 15)):
            self.assertFalse(device_idle(cfg, '7'))

    def test_session_id_mismatch_never_rebinds_task(self):
        """Verify session id mismatch never rebinds task."""
        self.init()
        self.submit('binding')
        row = core.claim(self.state, self.cfg, 0)
        core.update(self.state, 'binding', session='session-original')
        row.update(session='session-original', kind='codex')
        turn = self.state / 'tasks/binding/turns/1'
        turn.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'different session'):
            agent.remember(self.state, row, turn, 'session-unrelated')
        self.assertEqual(self.row('binding')['session'], 'session-original')

    def test_native_delivery_cannot_disable_review_gate(self):
        """Verify native delivery cannot disable review gate."""
        self.init()
        self.submit('review')
        row = core.claim(self.state, self.cfg, 0)
        row['worktree'] = str(self.repo)
        directory = self.state / 'tasks/review'
        path = directory / 'records/task.json'
        record = {'operator': 'torch.review', 'repo': str(self.repo), 'base_commit': self.base,
                  'target_repo': 'mindspore/mindspore', 'target_branch': 'next_gen',
                  'workflow_contract': {'delivery_gate': 0}}
        core.save(path, record)
        with self.assertRaisesRegex(ValueError, 'independent review'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, directory, [])

    def test_only_one_supervisor_can_own_state(self):
        self.init()
        self.start()
        self.wait((self.state / 'workers/0/process.json').exists)
        other = subprocess.run([sys.executable, '-m', 'opdev', 'run', '--state', str(self.state)],
                               cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
        self.assertEqual(other.returncode, 1)
        self.assertIn('already has a supervisor', other.stderr)

    def test_cleanup_and_checkout_build_cache_reuse_between_operators(self):
        """Verify cleanup and checkout build cache reuse between operators."""
        self.behaviors = {name: {'mode': 'cleanup', 'continue_turns': 0} for name in ('a_first', 'b_second')}
        self.init()
        self.submit('a_first', 'b_second')
        self.start()
        self.wait(lambda: self.done('b_second'))
        first, second = self.row('a_first'), self.row('b_second')
        self.assertEqual(first['worktree'], second['worktree'])
        checkout = Path(second['worktree'])
        self.assertTrue((checkout / 'build/cache-object.o').is_file())
        self.assertFalse((checkout / 'build/core.54321').exists())
        self.assertFalse((checkout / 'output').exists())
        self.assertEqual((self.root / 'a_first.cache-inode').read_text(encoding='utf-8'),
                         (self.root / 'b_second.cache-inode').read_text(encoding='utf-8'))
        for name in ('a_first', 'b_second'):
            self.assertFalse((checkout.parent / 'tmp' / name).exists())
            directory = self.state / 'tasks' / name
            self.assertTrue((directory / 'records/implementation.txt').exists())
            report = core.read(directory / 'cleanup.json')
            self.assertGreater(report['released_bytes'], 0)

    def build_tool_fixture(self, text):
        row, directory, path, record, turn = self.source_binding_fixture()
        core.save(path, record)
        cache = Path(row['worktree']) / 'build/mindspore/CMakeCache.txt'
        cache.parent.mkdir(parents=True)
        cache.write_text(text, encoding='utf-8')
        return row, directory, path, turn, cache

    def test_temporary_launcher_is_rejected_before_cleanup_or_delivery_marker(self):
        """Verify temporary launcher is rejected before cleanup or delivery marker."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        launcher = Path(row['worktree']).parent / 'tmp' / row['id'] / 'ccache'
        launcher.parent.mkdir(parents=True)
        launcher.write_text('temporary launcher', encoding='utf-8')
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(launcher) + ';--verbose\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'CMAKE_CXX_COMPILER_LAUNCHER=.*slot tmp'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        self.assertTrue(launcher.is_file())
        self.assertFalse((directory / 'delivery.json').exists())
        self.assertIsNone(self.row(row['id'])['delivery'])

    def test_deleted_old_task_tool_and_other_slot_tmp_are_rejected(self):
        row, directory, path, turn, cache = self.build_tool_fixture('')
        slot = Path(row['worktree']).parent
        for launcher in (slot / 'tmp/previous-task/ccache', slot.parent / '7/tmp/old-task/ccache'):
            with self.subTest(launcher=launcher):
                self.assertFalse(launcher.exists())
                cache.write_text('CMAKE_C_COMPILER_LAUNCHER:STRING=' + str(launcher) + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_stable_symlink_into_task_tmp_is_rejected_including_broken_target(self):
        """Verify stable symlink into task tmp is rejected including broken target."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        slot = Path(row['worktree']).parent
        target = slot / 'tmp/previous-task/ccache'
        target.parent.mkdir(parents=True)
        target.write_text('temporary tool', encoding='utf-8')
        launcher = slot / 'cache/tools/ccache'
        launcher.parent.mkdir(parents=True)
        launcher.symlink_to(target)
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(launcher) + '\n', encoding='utf-8')
        for present in (True, False):
            with self.subTest(target_exists=present):
                if not present:
                    target.unlink()
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        launcher.unlink()
        launcher.symlink_to(launcher)
        with self.assertRaisesRegex(ValueError, 'tool symlink cannot be resolved'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_missing_absolute_compiler_launcher_python_and_make_tools_are_rejected(self):
        row, directory, path, turn, cache = self.build_tool_fixture('')
        for field in ('CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER', 'CMAKE_ASM_COMPILER',
                      'CMAKE_C_COMPILER_LAUNCHER', 'CMAKE_CXX_COMPILER_AR',
                      'Python_EXECUTABLE', 'Python3_EXECUTABLE', '_Python3_EXECUTABLE',
                      'PYTHON_EXECUTABLE', 'CMAKE_MAKE_PROGRAM'):
            with self.subTest(field=field):
                cache.write_text(field + ':FILEPATH=' + str(self.root / 'missing-tool') + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, field + '=.*absolute tool is missing'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_stable_tools_and_launcher_list_survive_cleanup_without_cache_rewrites(self):
        """Verify stable tools and launcher list survive cleanup without cache rewrites."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        slot = Path(row['worktree']).parent
        tool = slot / 'cache/tools/compiler launcher;v1'
        tool.parent.mkdir(parents=True)
        tool.write_text('stable tool', encoding='utf-8')
        tool.chmod(0o755)
        launcher = str(tool).replace(';', r'\;')
        text = ('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + launcher + ';--log;' +
                str(self.root / 'not-a-program-argument') + '\n' +
                'CMAKE_CXX_COMPILER:FILEPATH=' + sys.executable + '\n' +
                'Python3_EXECUTABLE:FILEPATH=' + sys.executable + '\n' +
                'CMAKE_MAKE_PROGRAM:FILEPATH=' + sys.executable + '\n')
        cache.write_text(text, encoding='utf-8')
        inode = cache.stat().st_ino
        url = verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        row['delivery'] = json.dumps({'commit': self.base, 'pr_url': url})
        finish(self.state, row, directory)
        self.assertTrue(self.done(row['id']))
        self.assertTrue(tool.is_file())
        self.assertEqual(cache.read_text(encoding='utf-8'), text)
        self.assertEqual(cache.stat().st_ino, inode)

    def test_relative_programs_and_unrelated_cache_paths_do_not_require_scheduler_env(self):
        """Verify relative programs and unrelated cache paths do not require scheduler env."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        missing_tmp = str(Path(row['worktree']).parent / 'tmp/old-task/not-a-tool')
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=worker-only-ccache;--verbose\n'
                         'CMAKE_CXX_COMPILER:FILEPATH=worker-only-compiler\n'
                         'CMAKE_MAKE_PROGRAM:FILEPATH=../worker-only-make\n'
                         'Python3_EXECUTABLE:FILEPATH=worker-only-python\n'
                         'CMAKE_HOME_DIRECTORY:INTERNAL=' + missing_tmp + '\n'
                         'CMAKE_CXX_FLAGS:STRING=-I' + missing_tmp + '\n'
                         'CMAKE_CXX_COMPILER_VERSION:STRING=' + missing_tmp + '\n', encoding='utf-8')
        # No env.sh-sourced tool is visible to the scheduler, but this does not
        # prove the worker's relative program names are unavailable.
        with mock.patch('opdev.worker.shutil.which', return_value=None):
            self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                            .endswith('/pull/12345'))

    def test_relative_launcher_resolved_by_configured_path_cannot_hide_tmp(self):
        row, directory, path, turn, cache = self.build_tool_fixture('')
        launcher = Path(row['worktree']).parent / 'tmp/old-task/ccache'
        launcher.parent.mkdir(parents=True)
        launcher.write_text('temporary tool', encoding='utf-8')
        launcher.chmod(0o755)
        self.cfg['environment']['PATH'] = str(launcher.parent)
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=ccache;--verbose\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'slot tmp'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_launcher_env_list_checks_underlying_program_without_treating_options_as_tools(self):
        """Check known env options while keeping ordinary launcher arguments out of the tool set."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        launcher = Path(row['worktree']).parent / 'tmp/old-task/ccache'
        for prefix in ('env;CCACHE_DIR=/stable/cache;', 'cmake;-E;env;CCACHE_DIR=/stable/cache;--;',
                       'env;--unset=FOO;', 'cmake;-E;env;--unset=FOO;',
                       'env;-u;FOO;', 'cmake;-E;env;--modify;FOO=unset:;'):
            with self.subTest(prefix=prefix):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + prefix + str(launcher) + '\n',
                                 encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_no_cmake_cache_keeps_existing_delivery_protocol(self):
        row, directory, path, record, turn = self.source_binding_fixture()
        core.save(path, record)
        with mock.patch('opdev.worker.shutil.which', side_effect=AssertionError('no cache to inspect')):
            self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                            .endswith('/pull/12345'))
        self.assertTrue((directory / 'delivery.json').exists())

    def test_launcher_env_path_assignment_resolves_the_underlying_tool(self):
        """Verify launcher env path assignment resolves the underlying tool."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        slot = Path(row['worktree']).parent
        temporary = slot / 'tmp/old-task/worker-ccache'
        stable = slot / 'cache/tools/worker-ccache'
        for tool in (temporary, stable):
            tool.parent.mkdir(parents=True, exist_ok=True)
            tool.write_text('launcher', encoding='utf-8')
            tool.chmod(0o755)
        for prefix in ('env;', 'cmake;-E;env;'):
            with self.subTest(prefix=prefix):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + prefix +
                                 'PATH=' + str(temporary.parent) + ';worker-ccache\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + prefix +
                                 'PATH=' + str(stable.parent) + ';worker-ccache\n', encoding='utf-8')
                self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                                .endswith('/pull/12345'))
        temporary.unlink()
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=env;PATH=' +
                         str(temporary.parent) + ';worker-ccache\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'slot tmp'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_launcher_required_working_directory_must_survive_cleanup(self):
        """Verify launcher required working directory must survive cleanup."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        checkout = Path(row['worktree'])
        slot = checkout.parent
        temporary = slot / 'tmp/old-task'
        temporary.mkdir(parents=True)
        for prefix in ('env;--chdir=', 'env;-C;', 'cmake;-E;env;--chdir='):
            with self.subTest(prefix=prefix):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + prefix + str(temporary) +
                                 ';' + sys.executable + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        doomed = checkout / '.venv'
        doomed.mkdir()
        stable = slot / 'cache/tools'
        stable.mkdir(parents=True)
        link = stable / 'doomed-cwd'
        link.symlink_to(doomed, target_is_directory=True)
        for cwd in (doomed, link):
            with self.subTest(cwd=cwd):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=env;--chdir=' + str(cwd) +
                                 ';' + sys.executable + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'untracked/ignored checkout working directory'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        tracked = checkout / 'tracked-source/tool.py'
        tracked.parent.mkdir()
        tracked.write_text('tracked source', encoding='utf-8')
        core.git(checkout, 'add', 'tracked-source/tool.py')
        core.git(checkout, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '-qm', 'tracked directory fixture')
        for cwd in (stable, checkout, tracked.parent, cache.parent):
            with self.subTest(stable_cwd=cwd):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=env;--chdir=' + str(cwd) +
                                 ';' + sys.executable + '\n', encoding='utf-8')
                self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                                .endswith('/pull/12345'))

    def test_launcher_chdir_resolves_relative_program_and_path_entries(self):
        """Verify launcher chdir resolves relative program and path entries."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        slot = Path(row['worktree']).parent
        cwd = slot / 'cache/tools'
        temporary = slot / 'tmp/old-task'
        for folder in (cwd, temporary):
            folder.mkdir(parents=True)
            tool = folder / 'worker-ccache'
            tool.write_text('launcher', encoding='utf-8')
            tool.chmod(0o755)
        (cwd / 'temporary-tools').symlink_to(temporary, target_is_directory=True)
        for suffix in ('./temporary-tools/worker-ccache', 'PATH=temporary-tools;worker-ccache'):
            with self.subTest(suffix=suffix):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=env;-C;' + str(cwd) + ';' + suffix + '\n',
                                 encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'slot tmp'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        for suffix in ('./worker-ccache', 'PATH=.;worker-ccache'):
            with self.subTest(stable_suffix=suffix):
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=env;-C;' + str(cwd) + ';' + suffix + '\n',
                                 encoding='utf-8')
                self.assertTrue(verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                                .endswith('/pull/12345'))

    def test_checkout_tools_removed_by_git_clean_are_rejected_before_delivery(self):
        """Verify checkout tools removed by git clean are rejected before delivery."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        checkout = Path(row['worktree'])
        (checkout / '.gitignore').write_text('.venv/\n', encoding='utf-8')
        for relative in ('bin/compiler', '.venv/bin/python', '.build-tools/launcher'):
            with self.subTest(tool=relative):
                tool = checkout / relative
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.write_text('tool that cleanup would delete', encoding='utf-8')
                cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(tool) + '\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'untracked/ignored checkout tool'):
                    verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
                self.assertTrue(tool.is_file())
                self.assertFalse((directory / 'delivery.json').exists())

    def test_stable_tool_symlink_cannot_hide_untracked_checkout_target(self):
        """Verify stable tool symlink cannot hide untracked checkout target."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        target = Path(row['worktree']) / '.build-tools/launcher'
        target.parent.mkdir()
        target.write_text('tool that cleanup would delete', encoding='utf-8')
        link = Path(row['worktree']).parent / 'cache/tools/launcher'
        link.parent.mkdir(parents=True)
        link.symlink_to(target)
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(link) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'untracked/ignored checkout tool'):
            verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])

    def test_tracked_checkout_and_preserved_build_tools_survive_cleanup(self):
        """Verify tracked checkout and preserved build tools survive cleanup."""
        row, directory, path, turn, cache = self.build_tool_fixture('')
        checkout = Path(row['worktree'])
        tracked = checkout / 'bin/tracked-compiler'
        tracked.parent.mkdir()
        tracked.write_text('tracked source tool', encoding='utf-8')
        core.git(checkout, 'add', 'bin/tracked-compiler')
        core.git(checkout, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                 'commit', '-qm', 'tracked compiler fixture')
        launcher = checkout / 'build/tools/launcher'
        launcher.parent.mkdir()
        launcher.write_text('preserved build tool', encoding='utf-8')
        cache.write_text('CMAKE_CXX_COMPILER:FILEPATH=' + str(tracked) + '\n' +
                         'CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(launcher) + '\n', encoding='utf-8')
        url = verify(self.cfg, row, directory, {'task_record': str(path)}, turn, [])
        row['delivery'] = json.dumps({'commit': core.git(checkout, 'rev-parse', 'HEAD'), 'pr_url': url})
        finish(self.state, row, directory)
        self.assertTrue(self.done(row['id']))
        self.assertTrue(tracked.is_file())
        self.assertTrue(launcher.is_file())

    def test_temporary_build_tool_feedback_resumes_same_session_then_reuses_slot(self):
        """Verify temporary build tool feedback resumes same session then reuses slot."""
        self.behaviors = {'a_tools': {'mode': 'cache_tools', 'continue_turns': 0},
                          'b_next': {'continue_turns': 0}}
        fake = Path(self.settings['agent']['executable'])
        extra = '''if mode == 'cache_tools':
    build = Path.cwd() / 'build/mindspore'
    build.mkdir(parents=True, exist_ok=True)
    cache = build / 'CMakeCache.txt'
    temporary = Path(os.environ['TMPDIR']) / 'ccache'
    stable = Path.cwd().parent / 'cache/tools/ccache'
    obj = build / 'object.o'
    if count == 1:
        temporary.write_text('temporary launcher')
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(temporary) + ';--verbose\\n')
        obj.write_text('retained build object')
        (root / 'cache-object-inode').write_text(str(obj.stat().st_ino))
    else:
        feedback = {'message_received': 'CMAKE_CXX_COMPILER_LAUNCHER' in context and 'slot tmp' in context,
                    'delivery_saved': (records.parent / 'delivery.json').exists(),
                    'temporary_exists': temporary.is_file(), 'resuming': resuming}
        (root / 'tool-feedback.json').write_text(json.dumps(feedback))
        if not feedback['message_received'] or feedback['delivery_saved'] or not feedback['temporary_exists']:
            raise SystemExit('expected pre-delivery repair feedback')
        stable.parent.mkdir(parents=True, exist_ok=True)
        stable.write_text('stable launcher')
        cache.write_text('CMAKE_CXX_COMPILER_LAUNCHER:STRING=' + str(stable) + ';--verbose\\n')
'''
        fake_source = fake.read_text(encoding='utf-8').replace("if mode == 'cleanup':", extra + "if mode == 'cleanup':")
        fake.write_text(fake_source, encoding='utf-8')
        self.init()
        self.submit('a_tools', 'b_next')
        self.start()
        self.wait(lambda: self.done('b_next'))
        self.assertTrue(self.done('a_tools'))
        self.assertEqual(self.row('a_tools')['turns'], 2)
        self.assertEqual([c['resume'] for c in self.calls() if c['task'] == 'a_tools'], [False, True])
        self.assertEqual(core.read(self.root / 'tool-feedback.json'),
                         {'message_received': True, 'delivery_saved': False,
                          'temporary_exists': True, 'resuming': True})
        first, second = self.row('a_tools'), self.row('b_next')
        self.assertEqual(first['worktree'], second['worktree'])
        checkout = Path(second['worktree'])
        self.assertTrue((checkout.parent / 'cache/tools/ccache').is_file())
        self.assertFalse((checkout.parent / 'tmp/a_tools').exists())
        self.assertEqual(str((checkout / 'build/mindspore/object.o').stat().st_ino),
                         (self.root / 'cache-object-inode').read_text(encoding='utf-8'))

    def test_cleanup_failure_cannot_release_slot_and_can_retry_without_republishing(self):
        """Verify cleanup failure cannot release slot and can retry without republishing."""
        self.init()
        self.submit('cleanup')
        row = core.claim(self.state, self.cfg, 0)
        row['worktree'] = str(self.repo)
        row['delivery'] = json.dumps({'commit': self.base,
                                      'pr_url': 'https://gitcode.com/mindspore/mindspore/pull/12345'})
        core.update(self.state, row['id'], delivery=row['delivery'])
        with mock.patch('opdev.worker.cleanup', side_effect=OSError('temporary filesystem failure')):
            with self.assertRaises(OSError):
                finish(self.state, row, self.state / 'tasks/cleanup')
        self.assertEqual(self.row('cleanup')['status'], 'running')
        self.assertEqual(self.row('cleanup')['slot'], 0)
        with mock.patch('opdev.worker.cleanup') as cleaned:
            finish(self.state, row, self.state / 'tasks/cleanup')
        cleaned.assert_called_once()
        self.assertTrue(self.done('cleanup'))


if __name__ == '__main__':
    unittest.main()
