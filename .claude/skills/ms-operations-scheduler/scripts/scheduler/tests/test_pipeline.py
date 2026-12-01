import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import yaml
from opdev.cli import initialize, main
from opdev.scheduler import Scheduler
from opdev.store import connect, rows
from opdev.util import git, lock, resource_path
from opdev.artifact import freeze, verify

FIXTURE = str(Path(__file__).with_name('fixture_stage.py'))

class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo';self.repo.mkdir()
        for args in [('init','-q'),('config','user.email','fixture@example.invalid'),('config','user.name','Fixture')]:git(self.repo,*args)
        (self.repo/'value.py').write_text("VALUE = 'base'\n")
        git(self.repo,'add','.');git(self.repo,'commit','-qm','initial')
        self.base = git(self.repo,'rev-parse','HEAD')
        self.state = self.root/'state'
        self.config={'version':1,'state':str(self.state),'repo':str(self.repo),'build_repo':str(self.repo),
            'worktrees':str(self.root/'worktrees'),'locks':str(self.root/'locks'), 'poll_seconds':.05,
            'limits':{'analyze':2,'develop':2,'check':2,'build':1,'test':2,'review':2,'deliver':1},
            'devices':[], 'max_active_tasks':8,'build_backlog':4,'max_repairs':1,
            'startup_grace':.1,'artifact':{'kind':'directory','source':str(self.repo/'package')},
            'stages':{name:{'argv':[sys.executable,FIXTURE], 'timeout':10} for name in
                      ('analyze','develop','check','build','test','review','deliver')}}
        self.config['stages']['test']['requires_device']=False
        # init uses >=0.1 polling; lower it only in the runtime fixture after validation.
        disk=dict(self.config,poll_seconds=.1)
        cfg=self.root/'config.yaml';cfg.write_text(yaml.safe_dump(disk))
        engine = Path(__file__).resolve().parents[1] / 'opdev'
        inputs = {p: p.read_bytes() for p in engine.glob('*.py')}
        receipt = initialize(cfg)
        self.assertEqual(Path(receipt['config']), self.state/'config.json')
        self.assertEqual(inputs, {p: p.read_bytes() for p in inputs}, 'init modified engine inputs')
        self.config=json.loads((self.state/'config.json').read_text())
    def cli(self,*args):
        with contextlib.redirect_stdout(io.StringIO()):
            return main(['--state',str(self.state),*args])
    def submit(self, names):
        doc={'tasks':[{'id':n,'operator':'mint.'+n,'mode':'repair','base':self.base} for n in names]}
        p=self.root/'tasks.yaml';p.write_text(yaml.safe_dump(doc));self.assertEqual(self.cli('submit',str(p)),0)
    def finish(self,scheduler=None,seconds=20):
        s=scheduler or Scheduler(self.config)
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            launched=s.tick()
            running=s.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0]
            queued=s.db.execute("SELECT count(*) FROM tasks WHERE status='queued' AND paused=0").fetchone()[0]
            if not running and not queued:break
            time.sleep(.05)
        else:self.fail('pipeline stalled: '+str(rows(s.db,'SELECT id,stage,status,last_error FROM tasks')))
        return s
    def test_two_operators_overlap_build_and_test_without_version_mixing(self):
        self.submit(['a','b']);s=self.finish()
        tasks=rows(s.db,'SELECT * FROM tasks');self.assertTrue(all(t['status']=='done' for t in tasks),tasks)
        attempts=rows(s.db,'SELECT * FROM attempts')
        builds=[a for a in attempts if a['stage']=='build'];tests=[a for a in attempts if a['stage']=='test']
        self.assertEqual(len(builds),2)
        builds.sort(key=lambda x:x['started']);self.assertLessEqual(builds[0]['finished'],builds[1]['started'])
        self.assertTrue(any(b['started']<t['finished'] and t['started']<b['finished'] and b['task_id']!=t['task_id'] for b in builds for t in tests))
        for t in tasks:verify(t['artifact'],t)
        if os.environ.get('OPDEV_TEST_REPORT'):
            Path(os.environ['OPDEV_TEST_REPORT']).write_text(json.dumps({'tasks': tasks, 'attempts': attempts,
                'build_serial': True, 'build_test_overlap': True, 'runtime_isolation': True}, indent=2))
        s.db.close()
    def test_four_isolated_worktrees_build_concurrently_without_switching_main(self):
        self.assertEqual(self.cli('configure-worktree-build', '--parallel', '4',
                                  '--reason', 'isolated build rollout'), 0)
        self.config = json.loads((self.state / 'config.json').read_text())
        self.assertEqual(self.config['build_mode'], 'worktree')
        self.assertEqual(self.config['limits']['build'], 4)
        self.assertEqual(self.config['limits']['develop'], 4)
        self.submit(['a', 'b', 'c', 'd'])
        s = self.finish(seconds=30)
        tasks = rows(s.db, 'SELECT * FROM tasks')
        self.assertEqual({t['status'] for t in tasks}, {'done'})
        self.assertEqual(git(self.repo, 'rev-parse', 'HEAD'), self.base)
        builds = rows(s.db, "SELECT * FROM attempts WHERE stage='build'")
        self.assertEqual(len(builds), 4)
        self.assertTrue(any(a['started'] < b['finished'] and b['started'] < a['finished']
                            for i, a in enumerate(builds) for b in builds[i + 1:]))
        for task in tasks:
            manifest = verify(task['artifact'], task)
            self.assertEqual(manifest['artifact_source'],
                             str(self.root / 'worktrees' / task['id'] / 'package'))
            self.assertEqual(manifest['tree'], git(self.root / 'worktrees' / task['id'],
                                                  'rev-parse', 'HEAD^{tree}'))
        s.db.close()
    def test_fixed_build_slots_reuse_full_build_directory_across_tasks(self):
        self.assertEqual(self.cli('configure-worktree-build', '--parallel', '4',
                                  '--reason', 'enable isolated builds'), 0)
        self.assertEqual(self.cli('configure-build-slots', '--count', '2',
                                  '--reason', 'retain incremental build state'), 0)
        self.config = json.loads((self.state / 'config.json').read_text())
        self.assertEqual(self.config['build_mode'], 'slots')
        self.submit(['a', 'b', 'c', 'd', 'e'])
        s = self.finish(seconds=40)
        tasks = rows(s.db, 'SELECT * FROM tasks')
        self.assertEqual({task['status'] for task in tasks}, {'done'})
        builds = rows(s.db, "SELECT * FROM attempts WHERE stage='build'")
        self.assertEqual(len(builds), 5)
        slot_paths = set(self.config['build_slots'])
        self.assertEqual(len(slot_paths), 2)
        for task in tasks:
            manifest = verify(task['artifact'], task)
            self.assertIn(manifest['build_slot'], slot_paths)
            self.assertEqual(manifest['artifact_source'],
                             str(Path(manifest['build_slot']) / 'package'))
            self.assertEqual((Path(task['artifact']) / 'runtime/value.py').read_text(),
                             'VALUE = ' + repr(task['id']) + '\n')
        self.assertTrue(any(int((Path(task['artifact']) / 'runtime/build-count.txt').read_text()) > 1
                            for task in tasks))
        for index, left in enumerate(builds):
            left_slot = next(x for x in json.loads(left['resources']) if x.startswith('build:'))
            for right in builds[index + 1:]:
                right_slot = next(x for x in json.loads(right['resources']) if x.startswith('build:'))
                if left_slot == right_slot:
                    self.assertTrue(left['finished'] <= right['started'] or
                                    right['finished'] <= left['started'])
        self.assertEqual(git(self.repo, 'rev-parse', 'HEAD'), self.base)
        s.db.close()
    def test_migration_pauses_legacy_tasks_and_requires_admission(self):
        self.submit(['old'])
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='check',repairs=2 WHERE id='old'")
        db.close()
        self.config['runtime'] = 'mindspore'
        saved = json.loads((self.state / 'config.json').read_text())
        saved['runtime'] = 'mindspore'
        (self.state / 'config.json').write_text(json.dumps(saved))
        self.assertEqual(self.cli('configure-worktree-build', '--parallel', '4',
                                  '--reason', 'safe migration'), 0)
        db = connect(self.state)
        task = db.execute("SELECT stage,paused FROM tasks WHERE id='old'").fetchone()
        self.assertEqual(tuple(task), ('check', 1))
        db.close()
        self.assertEqual(self.cli('resume', 'old'), 2)
        self.assertEqual(self.cli('revise', 'old', '--reason', 'reassess PTA baseline'), 0)
        db = connect(self.state)
        task = db.execute("SELECT stage,paused,repairs FROM tasks WHERE id='old'").fetchone()
        self.assertEqual(tuple(task), ('analyze', 0, 0))
        self.assertEqual(len(list((self.state / 'tasks' / 'old').glob('manual-revise-*.json'))), 1)
        db.close()
    def test_manual_revision_retains_verified_artifact_for_reuse_gate(self):
        self.submit(['old'])
        scheduler = self.finish()
        before = dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='old'").fetchone())
        scheduler.db.close()
        self.assertTrue(before['artifact'])
        self.assertEqual(self.cli('revise', 'old', '--reason', 'review another input case'), 0)
        db = connect(self.state)
        after = dict(db.execute("SELECT * FROM tasks WHERE id='old'").fetchone())
        self.assertEqual(after['artifact'], before['artifact'])
        self.assertEqual((after['stage'], after['repairs']), ('develop', 0))
        db.close()
    def test_build_input_retry_requires_exact_failure_and_changed_runner(self):
        self.submit(['old'])
        worktree = self.root / 'worktrees' / 'old'
        worktree.parent.mkdir()
        git(self.repo, 'worktree', 'add', '-b', 'fixture-old', str(worktree), self.base)
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='queued',revision=1,commit_sha=? WHERE id='old'",
                       (self.base,))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,finished,resources,log) VALUES('build-old','old','build',1,'failed',100,102,'[]','build.log')")
        db.close()
        task_dir = self.state / 'tasks' / 'old'
        (task_dir / 'runs').mkdir(parents=True)
        (task_dir / 'runs/error.log').write_text('CMakeCache.txt directory belongs to another checkout')
        input_path = str((Path(__file__).resolve().parents[1] / 'opdev/cli.py').resolve())
        receipt = {'created_at': 101, 'before': {'commit': self.base},
                   'commands': [{'exit_code': 1, 'log': 'runs/error.log',
                                 'input_hashes': {input_path: 'old-sha'}}]}
        (task_dir / 'runs/101-build.json').write_text(json.dumps(receipt))
        self.assertEqual(self.cli('retry-build-inputs', 'old', '--reason', 'local source seeding fixed',
                                  '--signature', 'wrong diagnosis signature'), 2)
        self.assertEqual(self.cli('retry-build-inputs', 'old', '--reason', 'local source seeding fixed',
                                  '--signature', 'CMakeCache.txt directory'), 0)
        db = connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status FROM tasks WHERE id='old'").fetchone()),
                         ('build', 'queued'))
        db.close()
    def test_admission_stage_precedes_development_when_configured(self):
        self.config['stages']['admit'] = {'argv': [sys.executable, FIXTURE],
                                          'requires_device': False, 'timeout': 10}
        self.config['limits']['admit'] = 2
        self.submit(['a'])
        s = self.finish()
        stages = [x['stage'] for x in rows(s.db, 'SELECT stage FROM attempts ORDER BY started')]
        self.assertEqual(stages, ['analyze', 'admit', 'develop', 'check', 'build',
                                  'test', 'review', 'deliver'])
        s.db.close()
    def test_invalid_analysis_material_is_retried_twice_then_blocked(self):
        self.submit(['old'])
        scheduler = Scheduler(self.config)
        for index in range(3):
            attempt = 'analyze-' + str(index)
            with scheduler.db:
                scheduler.db.execute("UPDATE tasks SET stage='analyze',status='running' WHERE id='old'")
                scheduler.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES(?,?,?,?,?,?,?,?)",
                                     (attempt, 'old', 'analyze', 0, 'running', index, '[]', 'fixture.log'))
            scheduler.complete({'id': attempt, 'task_id': 'old', 'revision': 0,
                                'stage': 'analyze'},
                               {'status': 'failed', 'failure_kind': 'review_material',
                                'summary': 'invalid admission plan'})
            row = scheduler.db.execute("SELECT stage,status FROM tasks WHERE id='old'").fetchone()
            self.assertEqual(tuple(row), ('analyze', 'queued' if index < 2 else 'blocked'))
        scheduler.db.close()
    def test_successful_check_skips_build_when_verified_artifact_was_reused(self):
        self.submit(['a'])
        s = Scheduler(self.config)
        with s.db:
            s.db.execute("UPDATE tasks SET stage='check',status='running',revision=2,commit_sha=?,artifact=? WHERE id='a'",
                         (self.base, '/frozen/artifact'))
            s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('check-a','a','check',2,'running',0,'[]','fixture.log')")
        s.complete({'id':'check-a','task_id':'a','revision':2,'stage':'check'},
                   {'status':'passed','summary':'checked reused artifact'})
        task = dict(s.db.execute("SELECT stage,status,artifact FROM tasks WHERE id='a'").fetchone())
        self.assertEqual(task, {'stage':'test','status':'queued','artifact':'/frozen/artifact'})
        s.db.close()
    def test_inflight_limit_counts_analysis_across_ticks(self):
        self.submit(['a', 'b']);self.config['max_active_tasks'] = 1
        s = Scheduler(self.config)
        s.tick();s.tick()
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0], 1)
        s = self.finish(s)
        self.assertTrue(all(t['status'] == 'done' for t in rows(s.db, 'SELECT status FROM tasks')))
        s.db.close()
    def test_failed_operator_returns_to_develop_and_old_artifact_is_not_reused(self):
        self.submit(['a']);db=connect(self.state);row=dict(db.execute('SELECT * FROM tasks').fetchone());spec=json.loads(row['spec']);spec['fail_once']=True
        with db:db.execute('UPDATE tasks SET spec=?',(json.dumps(spec),))
        db.close();s=self.finish();task=dict(s.db.execute('SELECT * FROM tasks').fetchone())
        self.assertEqual((task['status'],task['revision'],task['repairs']),('done',2,1))
        tests=rows(s.db,"SELECT * FROM attempts WHERE stage='test'");self.assertEqual([x['state'] for x in tests],['failed','passed'])
        artifacts=list((self.state/'artifacts').glob('*/manifest.json'));self.assertEqual(len(artifacts),2)
        s.db.close()
    def test_pause_does_not_cancel_inflight_and_restart_adopts_worker(self):
        self.submit(['a']);s=Scheduler(self.config);s.tick();self.cli('pause','a')
        children = list(s.children.values())
        s.db.close();s=Scheduler(self.config)
        for _ in range(100):
            s.tick();time.sleep(.02)
            task=dict(s.db.execute('SELECT * FROM tasks').fetchone())
            if task['status']!='running':break
        self.assertEqual(task['stage'],'develop');self.assertEqual(task['paused'],1)
        self.assertEqual(len(rows(s.db,'SELECT * FROM attempts')),1)
        [p.wait(timeout=3) for p in children]
        self.cli('resume','a');s=self.finish(s);self.assertEqual(s.db.execute('SELECT status FROM tasks').fetchone()[0],'done');s.db.close()
    def test_unavailable_device_waits_without_claiming_pass(self):
        self.submit(['a']);self.config['stages']['test']['requires_device']=True
        s=Scheduler(self.config)
        for _ in range(200):
            s.tick();time.sleep(.02)
            t=dict(s.db.execute('SELECT * FROM tasks').fetchone())
            if t['stage']=='test' and t['status']=='queued':break
        self.assertEqual(t['status'],'queued');self.assertEqual(t['stage'],'test')
        self.assertFalse(rows(s.db,"SELECT * FROM attempts WHERE stage='test'"));s.db.close()
    def test_development_requires_lease_when_npu_probes_are_enabled(self):
        self.submit(['a'])
        self.config['stages']['develop']['requires_device'] = True
        s = Scheduler(self.config)
        for _ in range(200):
            s.tick();time.sleep(.02)
            task = dict(s.db.execute('SELECT * FROM tasks').fetchone())
            if task['stage'] == 'develop' and task['status'] == 'queued':
                break
        self.assertEqual((task['stage'], task['status']), ('develop', 'queued'))
        self.assertFalse(rows(s.db, "SELECT * FROM attempts WHERE stage='develop'"))
        s.db.close()
    def test_configure_development_probes_requires_stopped_service_and_devices(self):
        self.assertEqual(self.cli('configure-develop-npu', '--reason', 'same-input NPU probes'), 2)
        saved = json.loads((self.state / 'config.json').read_text())
        saved['devices'] = [{'id': 5, 'chip': 'A2'}]
        (self.state / 'config.json').write_text(json.dumps(saved))
        self.assertEqual(self.cli('configure-develop-npu', '--reason', 'same-input NPU probes'), 0)
        saved = json.loads((self.state / 'config.json').read_text())
        self.assertTrue(saved['stages']['develop']['requires_device'])
        self.assertEqual(self.cli('configure-develop-npu', '--reason', 'duplicate'), 2)
    def test_external_build_lock_prevents_checkout(self):
        self.submit(['a']);s=Scheduler(self.config)
        fd=lock(resource_path(self.config['locks'],'build:'+str(self.repo.resolve())))
        try:
            for _ in range(200):
                s.tick();time.sleep(.02)
                t=dict(s.db.execute('SELECT * FROM tasks').fetchone())
                if t['stage']=='build' and t['status']=='queued':break
            self.assertEqual(git(self.repo,'rev-parse','HEAD'),self.base)
            self.assertFalse(rows(s.db,"SELECT * FROM attempts WHERE stage='build'"))
        finally:os.close(fd)
        s=self.finish(s);self.assertEqual(s.db.execute('SELECT status FROM tasks').fetchone()[0],'done');s.db.close()
    def test_submit_is_idempotent_and_dependency_cycle_rejected(self):
        self.submit(['a']);self.submit(['a']);db=connect(self.state);self.assertEqual(db.execute('SELECT count(*) FROM tasks').fetchone()[0],1);db.close()
        p=self.root/'cycle.yaml';p.write_text(yaml.safe_dump({'tasks':[{'id':'x','operator':'mint.x','mode':'new','base':self.base,'depends_on':['y']},{'id':'y','operator':'mint.y','mode':'new','base':self.base,'depends_on':['x']}]}))
        self.assertEqual(self.cli('submit',str(p)),2)
    def tearDown(self):
        # Test artifacts are intentionally read-only; temporary cleanup needs owner writes.
        for p in self.root.rglob('*'):
            if p.is_dir() and not p.is_symlink():p.chmod(0o700)

if __name__=='__main__':unittest.main()
