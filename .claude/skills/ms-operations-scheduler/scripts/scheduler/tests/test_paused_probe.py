import argparse,json,sys,tempfile,unittest
from pathlib import Path
from opdev.store import connect,submit
from opdev.util import git,digest,save
from opdev.workflow_cli import handle
class QueuePausedProbe(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);repo=self.root/'repo';repo.mkdir()
  for args in [('init','-q'),('config','user.name','Fixture'),('config','user.email','f@example.invalid')]:git(repo,*args)
  p=repo/'probe.py';p.write_text('pass');git(repo,'add','.');git(repo,'commit','-qm','base')
  self.cfg={'state':str(self.root/'state'),'locks':str(self.root/'locks'),'stages':{'probe':{}}}
  db=connect(self.cfg['state']);submit(db,{'id':'op','worktree':str(repo)});db.execute("update tasks set stage='triage',status='queued',paused=1,commit_sha=?",(git(repo,'rev-parse','HEAD'),));db.commit();db.close()
  self.plan=self.root/'plan.json';save(self.plan,{'argv':[sys.executable,str(p)],'inputs':[{'path':str(p),'sha256':digest(p)}],'timeout':60})
  self.args=argparse.Namespace(command='queue-probe',task='op',plan=str(self.plan),reason='requested unmodified-wheel comparison')
 def test_paused_queue_is_a_safe_boundary(self):
  result=handle(self.args,self.cfg);self.assertEqual(result['return_stage'],'triage');db=connect(self.cfg['state']);self.assertEqual(tuple(db.execute('select stage,status,paused from tasks').fetchone()),('probe','queued',0));db.close()
 def test_unpaused_queue_is_not_a_stopped_boundary(self):
  db=connect(self.cfg['state']);db.execute('update tasks set paused=0');db.commit();db.close()
  with self.assertRaisesRegex(ValueError,'stopped'):handle(self.args,self.cfg)
 def test_running_stage_is_rejected(self):
  db=connect(self.cfg['state']);db.execute("update tasks set status='running'");db.commit();db.close()
  with self.assertRaises(ValueError):handle(self.args,self.cfg)
 def test_changed_probe_inputs_still_rejected(self):
  data=json.loads(self.plan.read_text());data['inputs'][0]['sha256']='wrong';save(self.plan,data)
  with self.assertRaisesRegex(ValueError,'changed'):handle(self.args,self.cfg)
