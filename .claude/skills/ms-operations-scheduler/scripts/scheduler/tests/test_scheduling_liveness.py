"""Task isolation, bounded workers and safe resource retention; no models/devices."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import yaml
from tests import test_pipeline as fixture
from opdev.scheduler import Scheduler, _NPU_CACHE, npu_free_memory
from opdev.store import rows
from opdev.util import alive, boot_id, digest, group_alive, lock, proc_identity, resource_path, save, git
from opdev.workflow_cli import progress
from opdev import thirdparty


class SchedulingLiveness(unittest.TestCase):
    setUp = fixture.Pipeline.setUp
    cli = fixture.Pipeline.cli
    submit = fixture.Pipeline.submit

    def scheduler(self, owned=False):
        if owned:
            self.config.update(scheduling='owned_sessions', build_mode='slots', agent_slots=1,
                               build_slots=[str(self.root/'slot')], workflow_v2=False)
        scheduler = Scheduler(self.config)
        self.addCleanup(scheduler.db.close)
        if scheduler.ownership:
            self.addCleanup(scheduler.ownership.close)
        def stop_children():
            for child in list(scheduler.children.values()):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
        self.addCleanup(stop_children)
        return scheduler

    def attempt(self, scheduler, stage='analyze', resources=()):
        folder = self.state/'attempts/audit'
        folder.mkdir(parents=True, exist_ok=True)
        with scheduler.db:
            scheduler.db.execute("UPDATE tasks SET stage=?,status='running' WHERE id='a'", (stage,))
            scheduler.db.execute('INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) '
                                 'VALUES(?,?,?,?,?,?,?,?)', ('audit','a',stage,0,'running',time.time()-60,
                                 json.dumps(resources),str(folder/'command.log')))
        return folder

    def test_bad_feedback_cannot_roll_back_failure_or_stop_other_tasks(self):
        self.submit(['a','b'])
        scheduler=self.scheduler(owned=True)
        folder=self.attempt(scheduler)
        root=self.state/'tasks/a';root.mkdir(parents=True)
        (root/'task.json').write_text('{"quality":')
        save(folder/'completion.json',{'status':'failed','failure_kind':'environment','summary':'bad task file'})
        scheduler.recover()
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'blocked')
        self.assertIn('material_error',json.loads((root/'feedback.json').read_text()))
        self.assertEqual(scheduler.tick(),1)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='b'").fetchone()[0],'running')

    def test_bad_plan_isolated_before_resource_acquisition(self):
        self.submit(['a','b'])
        self.config['workflow_v2']=True
        scheduler=self.scheduler()
        root=self.state/'tasks/a';root.mkdir(parents=True)
        (root/'test-plan.json').write_text('{')
        self.assertEqual(scheduler.tick(),1)
        tasks=rows(scheduler.db,'SELECT id,status FROM tasks ORDER BY id')
        self.assertEqual(tasks,[{'id':'a','status':'blocked'},{'id':'b','status':'running'}])
        fd=lock(resource_path(self.config['locks'],'task:'+str(self.root/'worktrees/a')))
        self.assertIsNotNone(fd)
        os.close(fd)

    def test_total_deadline_includes_git_admin_wait(self):
        self.submit(['a'])
        self.config['stages']['analyze']['timeout']=.2
        scheduler=self.scheduler()
        fd=lock(resource_path(self.config['locks'],'git-admin:'+self.config['repo']))
        self.assertIsNotNone(fd)
        self.addCleanup(os.close,fd)
        scheduler.tick()
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            scheduler.recover()
            row=scheduler.db.execute('SELECT state,result FROM attempts').fetchone()
            if row['state']!='running':break
            time.sleep(.025)
        self.assertEqual(row['state'],'failed',dict(row))
        result=json.loads(row['result'])
        self.assertEqual((result['phase'],result['exit_code']),('deadline',124))
        self.assertEqual(scheduler.db.execute('SELECT status FROM tasks').fetchone()[0],'blocked')

    def test_total_deadline_cannot_be_swallowed_by_operation_error_handlers(self):
        directory=self.root/'deadline-attempt';directory.mkdir()
        request=directory/'request.json'
        save(request,{'id':'deadline','config':{'stages':{'build':{'timeout':.1}}},
                      'task':{'id':'a','revision':0,'stage':'build'}})
        code=('import sys,time\nfrom opdev import worker\n'
              'def operation(request):\n'
              ' try: time.sleep(10)\n'
              ' except Exception: return {"status":"passed","summary":"swallowed"}\n'
              'worker.execute=operation\nworker.main()\n')
        child=subprocess.Popen([sys.executable,'-c',code,str(request)],start_new_session=True,
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            output,error=child.communicate(timeout=3)
        except BaseException:
            os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=3)
            raise
        self.assertEqual(child.returncode,0,error.decode())
        result=json.loads((directory/'completion.json').read_text())
        self.assertEqual((result['status'],result['phase'],result['exit_code']),('failed','deadline',124))

    def test_wrong_plan_shape_isolated_from_unrelated_tasks(self):
        self.submit(['a','b']);self.config['workflow_v2']=True
        scheduler=self.scheduler()
        root=self.state/'tasks/a';root.mkdir(parents=True)
        save(root/'test-plan.json',[])
        self.assertEqual(scheduler.tick(),1)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'blocked')
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='b'").fetchone()[0],'running')

    def test_live_child_without_identity_is_not_declared_dead(self):
        self.submit(['a'])
        scheduler=self.scheduler()
        self.attempt(scheduler)
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        scheduler.children['audit']=child
        scheduler.recover()
        self.assertEqual(scheduler.db.execute('SELECT status FROM tasks').fetchone()[0],'running')
        child.terminate();child.wait(timeout=3)
        scheduler.recover()
        self.assertEqual(scheduler.db.execute('SELECT status FROM tasks').fetchone()[0],'blocked')

    def test_restart_uses_dispatcher_identity_before_worker_identity(self):
        self.submit(['a'])
        scheduler=self.scheduler()
        self.attempt(scheduler)
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        self.addCleanup(lambda: child.poll() is None and child.kill())
        with scheduler.db:
            scheduler.db.execute('UPDATE attempts SET pid=?,proc_start=?,boot_id=?',
                                 (child.pid,proc_identity(child.pid),boot_id()))
        try:
            scheduler.recover()
            self.assertEqual(scheduler.db.execute('SELECT status FROM tasks').fetchone()[0],'running')
        finally:
            child.terminate();child.wait(timeout=3)

    def test_missing_start_identity_cannot_make_a_dead_pid_alive(self):
        self.assertFalse(alive({'pid':999999999,'proc_start':None,'boot_id':boot_id()}))

    def test_unresponsive_worker_is_reported_without_releasing_resources(self):
        self.submit(['a']);scheduler=self.scheduler()
        folder=self.attempt(scheduler,resources=['device:0'])
        save(folder/'request.json',{'deadline':time.time()-46})
        child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
        scheduler.children['audit']=child
        scheduler.recover()
        task=dict(scheduler.db.execute('SELECT * FROM tasks').fetchone())
        self.assertEqual(task['status'],'blocked')
        self.assertTrue(json.loads(task['last_error'])['resources_quarantined'])
        self.assertIsNone(child.poll())
        self.assertEqual(scheduler.db.execute('SELECT state FROM attempts').fetchone()[0],'running')

    def test_quarantine_reports_timeout_and_holds_lease_until_group_exits(self):
        self.submit(['a','b'])
        scheduler=self.scheduler(owned=True)
        task=dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        slot=self.config['build_slots'][0]
        scheduler.ownership.bind('a',0)
        self.assertTrue(scheduler.ownership.acquire_slot('a',slot))
        scheduler.ownership.reserve('a',slot);scheduler.db.commit()
        folder=self.attempt(scheduler,resources=['lane:0','build:'+slot])
        pidfile=self.root/'descendant.pid'
        code=('import subprocess,sys,pathlib,time;'
              'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);'
              'pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(.1)')
        leader=subprocess.Popen([sys.executable,'-c',code,str(pidfile)],start_new_session=True)
        identity={'pid':leader.pid,'proc_start':proc_identity(leader.pid),'boot_id':boot_id()}
        def stop_group():
            try:os.killpg(leader.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            leader.wait(timeout=3)
        self.addCleanup(stop_group)
        leader.wait(timeout=3)
        self.assertTrue(group_alive(leader.pid))
        save(folder/'worker.json',identity)
        save(folder/'completion.json',{'status':'failed','failure_kind':'agent_timeout',
                                      'summary':'deadline exceeded','exit_code':124})
        scheduler.recover();scheduler.ownership.restore()
        task=dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertEqual(task['status'],'blocked')
        self.assertTrue(json.loads(task['last_error'])['resources_quarantined'])
        self.assertEqual(scheduler.ownership.binding('a')['lease_slot'],slot)
        self.assertIsNone(lock(resource_path(self.config['locks'],'build:'+slot)))
        self.assertEqual(scheduler.tick(),0)
        self.assertEqual(self.cli('resume','a'),2)
        self.assertEqual(self.cli('revise','a','--reason','unsafe while child lives'),2)
        stop_group()
        deadline=time.monotonic()+3
        while group_alive(leader.pid) and time.monotonic()<deadline:time.sleep(.025)
        scheduler.recover()
        self.assertEqual(scheduler.db.execute("SELECT state FROM attempts WHERE id='audit'").fetchone()[0],'blocked')
        self.assertIsNone(scheduler.ownership.binding('a')['lease_slot'])
        self.assertEqual(self.cli('resume','a'),0)

    def test_missing_log_raises_attention_after_grace(self):
        self.submit(['a'])
        scheduler=self.scheduler();self.attempt(scheduler)
        with patch('opdev.workflow_cli.time.time',return_value=time.time()+3600):
            snapshot=progress(self.config,scheduler.db)
        self.assertIsNotNone(snapshot['tasks'][0]['attention'])

    def test_failed_device_probe_is_cached_even_before_first_success(self):
        old=dict(_NPU_CACHE);self.addCleanup(_NPU_CACHE.update,old)
        _NPU_CACHE.update(time=0,value={})
        with patch('opdev.scheduler.subprocess.run',side_effect=subprocess.TimeoutExpired('npu-smi',8)) as probe:
            self.assertEqual(npu_free_memory(),{})
            self.assertEqual(npu_free_memory(),{})
            self.assertEqual(probe.call_count,1)

    def test_waiting_tasks_share_one_device_snapshot_per_tick(self):
        self.submit(['a','b','c','d','e','f'])
        scheduler=self.scheduler()
        self.config.update(devices=[{'id':0,'chip':'A2'}],device_policy={'dynamic':True,'cache_seconds':0})
        self.config['stages']['test']['requires_device']=True
        with scheduler.db:scheduler.db.execute("UPDATE tasks SET stage='test'")
        with patch('opdev.scheduler.eligible_devices',return_value=[]) as probe:
            self.assertEqual(scheduler.tick(),0)
            self.assertEqual(probe.call_count,1)

    def release_fixture(self):
        self.config['sources']={'fla_npu':{'repo':str(self.repo),'commit':self.base}}
        save(self.state/'config.json',self.config)
        specs=[{'id':'a','mode':'new','base':self.base,'task_kind':'thirdparty',
                'operator':'fla_npu.ops.fixture','review_mode':'manual_thirdparty',
                'upstream':{'snapshot':'fla_npu','commit':self.base},
                'delivery':{'mode':'local_ready','allow_new_pr':False}},
               {'id':'b','mode':'new','operator':'mint.fixture','base':self.base,'depends_on':['a']}]
        path=self.root/'release-tasks.yaml';path.write_text(yaml.safe_dump({'tasks':specs}))
        self.assertEqual(self.cli('submit',str(path)),0)
        scheduler=self.scheduler()
        spec=json.loads(scheduler.db.execute("SELECT spec FROM tasks WHERE id='a'").fetchone()[0])
        git(self.repo,'worktree','add','--detach',spec['worktree'],self.base)
        root=self.state/'tasks/a'
        thirdparty.local_ready(root,spec,self.base,['value.py'],'test.json','review.json')
        with scheduler.db:
            scheduler.db.execute("UPDATE tasks SET stage='deliver',status='awaiting_release',commit_sha=?,revision=1 WHERE id='a'",(self.base,))
            for stage in ('test','review','deliver'):
                scheduler.db.execute('INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) '
                                     'VALUES(?,?,?,?,?,?,?,?)',(stage,'a',stage,1,'passed',time.time(),'[]','fixture.log'))
        evidence=self.root/'integration-test.json';save(evidence,{'verdict':'passed','integration_commit':self.base})
        report={'schema':1,'task':'a','revision':1,'commit':self.base,
                'local_ready_sha256':digest(root/'local-ready.json'),
                'integration':{'repo':str(self.repo),'commit':self.base},
                'evidence':[{'path':str(evidence),'sha256':digest(evidence)}]}
        report_path=self.root/'release-report.json';save(report_path,report)
        return scheduler,report_path,report,evidence

    def test_confirmed_integration_unblocks_dependencies(self):
        scheduler,path,report,evidence=self.release_fixture()
        self.assertEqual(scheduler.tick(),0)
        self.assertEqual(self.cli('confirm-release','a','--report',str(path),'--reason','integration verified'),0)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'done')
        self.assertEqual(scheduler.tick(),1)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='b'").fetchone()[0],'running')
        note=json.loads((self.state/'tasks/a/release-confirmation.json').read_text())
        self.assertFalse(note['remote_verified_by_scheduler'])

    def test_stale_release_report_cannot_finish_task(self):
        scheduler,path,report,evidence=self.release_fixture()
        report['revision']=0;save(path,report)
        self.assertEqual(self.cli('confirm-release','a','--report',str(path),'--reason','stale'),2)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'awaiting_release')

    def test_changed_integration_evidence_cannot_finish_task(self):
        scheduler,path,report,evidence=self.release_fixture()
        evidence.write_text('changed after review')
        self.assertEqual(self.cli('confirm-release','a','--report',str(path),'--reason','changed evidence'),2)
        self.assertEqual(scheduler.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0],'awaiting_release')

    def test_operator_worker_cannot_confirm_its_release(self):
        scheduler,path,report,evidence=self.release_fixture()
        with patch.dict(os.environ,OPDEV_TASK='a'):
            self.assertEqual(self.cli('confirm-release','a','--report',str(path),'--reason','self approval'),2)


if __name__=='__main__':
    unittest.main()
