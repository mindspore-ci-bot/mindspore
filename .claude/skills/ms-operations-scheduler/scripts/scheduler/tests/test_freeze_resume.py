"""A real temporary Git/package flow resumes freezing without recompilation."""
import json
import unittest
from tests import test_owned_pipeline as fixture
from opdev import workflow
from opdev.util import digest, save


class FreezeResume(unittest.TestCase):
    setUp=fixture.OwnedPipeline.setUp
    cli=fixture.OwnedPipeline.cli
    submit=fixture.OwnedPipeline.submit
    owned=fixture.OwnedPipeline.owned
    scheduler=fixture.OwnedPipeline.scheduler
    until=fixture.OwnedPipeline.until

    def test_frozen_evidence_retry_does_not_run_build_again(self):
        self.owned(1,1);self.config['workflow_v2']=True;save(self.state/'config.json',self.config)
        self.submit(['a']);s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_design')
        root=self.state/'tasks/a';task=dict(s.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        worktree=__import__('pathlib').Path(json.loads(task['spec'])['worktree'])
        plan={key:'fixture source alignment' for key in workflow.PLAN_FIELDS}
        plan['root_cause']={'facts':['fixture'],'hypotheses':[],'verification':['fixture'],'conclusion':'fixture','unresolved':[]}
        plan['evidence']=[{'path':str(worktree/'value.py'),'sha256':digest(worktree/'value.py')}]
        save(root/'implementation-plan.json',plan)
        save(root/'build-evidence.json',{'files':[str(worktree/'missing-generated.cc')]})
        workflow.design_packet(self.config,task,'build')
        report=self.root/'design.md';report.write_text('Verified fixture source alignment')
        workflow.approve_design(self.config,s.db,task,report,'fixture')
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='blocked')
        task=dict(s.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertEqual(json.loads(task['last_error'])['failure_kind'],'artifact_freeze')
        save(root/'build-evidence.json',{'files':[str(worktree/'value.py')]})
        self.assertEqual(self.cli('recover','a','--reason','correct generated evidence path'),0)
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='a'").fetchone()[0]=='awaiting_review')
        builds=list(s.db.execute("SELECT result FROM attempts WHERE task_id='a' AND stage='build' ORDER BY started"))
        self.assertEqual(len(builds),2)
        self.assertTrue(json.loads(builds[-1][0])['freeze_only'])
        slot=__import__('pathlib').Path(s.ownership.binding('a')['lease_slot'])
        self.assertEqual((slot/'build-count.txt').read_text(),'1')
