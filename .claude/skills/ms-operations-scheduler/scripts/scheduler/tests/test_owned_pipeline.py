import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from tests import test_pipeline as fixture
from opdev.scheduler import Scheduler
from opdev.review import decide, verify_approval
from opdev.store import rows, connect
from opdev.util import git, lock, resource_path


class OwnedPipeline(unittest.TestCase):
    setUp = fixture.Pipeline.setUp
    cli = fixture.Pipeline.cli
    submit = fixture.Pipeline.submit

    def owned(self, agents=2, slots=2):
        self.assertEqual(self.cli('configure-worktree-build','--parallel',str(slots),'--reason','fixture'),0)
        self.assertEqual(self.cli('configure-owned-sessions','--agents',str(agents),'--build-slots',str(slots),'--reason','fixture'),0)
        self.config=json.loads((self.state/'config.json').read_text())
        self.config['poll_seconds']=.02

    def scheduler(self):
        scheduler=Scheduler(self.config)
        self.addCleanup(scheduler.db.close)
        self.addCleanup(scheduler.ownership.close)
        def drain_children():
            for process in scheduler.children.values():
                if process.poll() is None:
                    try:process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        import signal
                        os.killpg(process.pid,signal.SIGTERM);process.wait(timeout=5)
        self.addCleanup(drain_children)
        return scheduler

    def until(self,scheduler,predicate,timeout=35):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            scheduler.tick()
            if predicate():return
            time.sleep(.025)
        self.fail('owned pipeline stalled: '+str(rows(scheduler.db,'SELECT id,stage,status,last_error FROM tasks')))

    def approve(self,scheduler,task_id):
        report=self.root/(task_id+'-primary-review.md');report.write_text('Checked exact source, tests, PR materials and skill feedback.')
        return decide(self.config,scheduler.db,task_id,'approve',report,'fixture primary review')

    def test_build_wait_runs_another_task_and_returns_at_safe_boundary(self):
        self.owned(agents=1,slots=2)
        build=self.root/'slow-build.py'
        build.write_text('import time,runpy\ntime.sleep(.8)\nrunpy.run_path('+repr(fixture.FIXTURE)+')\n')
        analyze=self.root/'analyze.py'
        analyze.write_text('import json,os,time,runpy\nh=json.load(open(os.environ["OPDEV_HANDOFF"]))\n'
                           'if h["task"]["id"]=="b":time.sleep(1.2)\nrunpy.run_path('+repr(fixture.FIXTURE)+')\n')
        self.config['stages']['build']['argv']=[sys.executable,str(build)]
        self.config['stages']['analyze']['argv']=[sys.executable,str(analyze)]
        self.submit(['a','b','c']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT 1 FROM tasks WHERE id='a' AND status='awaiting_review'").fetchone())
        a=s.ownership.binding('a');self.assertIsNotNone(a['lease_slot'])
        self.assertIsNone(lock(resource_path(self.config['locks'],'build:'+a['lease_slot'])))
        self.assertEqual(s.ownership.binding('b')['lane'],a['lane'])
        attempts=rows(s.db,'SELECT * FROM attempts')
        find=lambda task,stage:next(x for x in attempts if x['task_id']==task and x['stage']==stage)
        self.assertLess(find('b','analyze')['started'],find('a','build')['finished'])
        self.assertGreaterEqual(find('a','test')['started'],find('b','analyze')['finished'])
        later = [x for x in attempts if x['task_id']=='b' and x['stage']=='develop']
        if later:self.assertGreaterEqual(later[0]['started'],find('a','review')['finished'])
        self.assertIsNone(s.ownership.binding('c'))
        self.approve(s,'a')
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='done')
        self.assertIsNone(s.ownership.binding('a')['lease_slot'])

    def test_eight_lanes_eight_slots_and_final_review_gate(self):
        self.owned(8,8);self.submit(['op'+str(i) for i in range(8)]);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT count(*) FROM tasks WHERE status='awaiting_review'").fetchone()[0]==8,timeout=50)
        owners=rows(s.db,'SELECT * FROM task_owners')
        self.assertEqual(len({r['lane'] for r in owners}),8)
        self.assertEqual(len({r['lease_slot'] for r in owners}),8)
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE stage='deliver'").fetchone()[0],0)
        for row in owners:self.approve(s,row['task_id'])
        self.until(s,lambda:s.db.execute("SELECT count(*) FROM tasks WHERE status='done'").fetchone()[0]==8)
        self.assertEqual(s.db.execute('SELECT count(*) FROM task_owners WHERE lease_slot IS NOT NULL').fetchone()[0],0)
        for row in owners:
            self.assertTrue((self.state/'tasks'/row['task_id']/'feedback.json').exists())
        events=rows(s.db,'SELECT * FROM events')
        self.assertEqual(sum(r['kind']=='needs_primary_review' for r in events),8)

    def test_lease_survives_restart_and_is_released_on_explicit_block(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        slot=s.ownership.binding('a')['lease_slot']
        s.ownership.close()
        restarted=self.scheduler();restarted.tick()
        self.assertEqual(restarted.ownership.binding('a')['lease_slot'],slot)
        self.assertIsNone(lock(resource_path(self.config['locks'],'build:'+slot)))
        with restarted.db:
            restarted.db.execute("UPDATE tasks SET status='blocked' WHERE id='a'")
        restarted.tick()
        self.assertIsNone(restarted.ownership.binding('a')['lease_slot'])
        fd=lock(resource_path(self.config['locks'],'build:'+slot));self.assertIsNotNone(fd);os.close(fd)

    def test_changed_material_cannot_be_delivered_with_old_approval(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        self.approve(s,'a');verify_approval(self.config,'a')
        report=self.root/'a-primary-review.md';report.write_text('Changed after approval')
        with self.assertRaisesRegex(ValueError,'report changed'):verify_approval(self.config,'a')

    def test_fixed_owner_is_retained_across_block_and_resume(self):
        self.owned(2,2);self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        lane=s.ownership.binding('a')['lane']
        with s.db:s.db.execute("UPDATE tasks SET status='blocked',stage='review' WHERE id='a'")
        s.tick();self.assertEqual(self.cli('resume','a'),0)
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        self.assertEqual(s.ownership.binding('a')['lane'],lane)

    def test_repair_keeps_same_slot_and_owner(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        row=s.db.execute("SELECT spec FROM tasks WHERE id='a'").fetchone();spec=json.loads(row['spec']);spec['fail_once']=True
        with s.db:s.db.execute("UPDATE tasks SET spec=? WHERE id='a'",(json.dumps(spec),))
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        builds=rows(s.db,"SELECT resources FROM attempts WHERE stage='build'")
        self.assertEqual(len(builds),2)
        slots=[next(n for n in json.loads(a['resources']) if n.startswith('build:')) for a in builds]
        self.assertEqual(slots[0],slots[1])
        self.assertEqual(s.db.execute("SELECT repairs FROM tasks WHERE id='a'").fetchone()[0],1)

    def test_operator_worker_cannot_approve_its_own_review(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        with patch.dict(os.environ,OPDEV_TASK='a'):
            with self.assertRaisesRegex(ValueError,'cannot approve'):self.approve(s,'a')

    def test_changed_test_revision_invalidates_approval_packet(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        with s.db:s.db.execute("UPDATE tasks SET revision=revision+1 WHERE id='a'")
        with self.assertRaisesRegex(ValueError,'current-revision passed'):self.approve(s,'a')

    def test_invalid_review_packet_does_not_stop_scheduler_or_release_slot(self):
        self.owned(1,1);self.submit(['a']);s=self.scheduler()
        with patch('opdev.review.prepare_packet',side_effect=ValueError('source changed after review')):
            self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        task=dict(s.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertIn('source changed',task['last_error'])
        self.assertIsNotNone(s.ownership.binding('a')['lease_slot'])
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE state='running'").fetchone()[0],0)
        from opdev.review import prepare_packet
        prepare_packet(self.config,s.db,'a')
        self.approve(s,'a')
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='done')
