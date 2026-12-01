import json
import unittest
import test_pipeline as fixture
from opdev.scheduler import Scheduler
from opdev import lifecycle

class ScopedRouting(unittest.TestCase):
 setUp=fixture.Pipeline.setUp
 cli=fixture.Pipeline.cli
 submit=fixture.Pipeline.submit
 def prepare(self):
  self.submit(['a']);s=Scheduler(self.config);s.config['stages']['triage']={'argv':[]}
  with s.db:
   s.db.execute("UPDATE tasks SET stage='triage',status='running',revision=1,repairs=1,artifact='frozen' WHERE id='a'")
   s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('triage1','a','triage',1,'running',1,'[]','triage.log')")
  return s,dict(s.db.execute("select * from attempts where id='triage1'").fetchone())
 def test_scoped_routes_to_test_without_spending_repairs(self):
  s,a=self.prepare();self.addCleanup(s.db.close)
  s.complete(a,{'status':'passed','failure_kind':'shared_mechanism','mechanism_scope':'scoped'})
  self.assertEqual(tuple(s.db.execute("select stage,status,revision,repairs,artifact from tasks").fetchone()),('test','queued',1,1,'frozen'))
 def test_repeated_scoped_failure_stops_without_rebuild_loop(self):
  s,a=self.prepare();self.addCleanup(s.db.close)
  result={'status':'passed','failure_kind':'shared_mechanism','mechanism_scope':'scoped'}
  s.complete(a,result)
  with s.db:
   s.db.execute("UPDATE tasks SET stage='triage',status='running' WHERE id='a'")
   s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('triage2','a','triage',1,'running',2,'[]','triage.log')")
  s.complete(dict(s.db.execute("select * from attempts where id='triage2'").fetchone()),result)
  row=s.db.execute('select status,repairs,last_error from tasks').fetchone()
  self.assertEqual((row[0],row[1]),('blocked',1));self.assertEqual(json.loads(row[2])['acceptance_retry_blocked'],'repeat scoped assessment')
 def test_core_still_blocks(self):
  s,a=self.prepare();self.addCleanup(s.db.close)
  s.complete(a,{'status':'blocked','failure_kind':'shared_mechanism','mechanism_scope':'core'})
  self.assertEqual(s.db.execute('select status from tasks').fetchone()[0],'blocked')
 def test_unchanged_failed_inputs_do_not_trigger_assessment_rerun(self):
  s,a=self.prepare();self.addCleanup(s.db.close);s.config['workflow_v2']=True
  task=dict(s.db.execute("select * from tasks where id='a'").fetchone())
  identity=lifecycle.inputs(s.config,task)
  with s.db:
   s.db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,finished,resources,log,result) VALUES('oldtest','a','test',1,'failed',0,1,'[]','test.log',?)",(json.dumps({'input_identity':identity}),))
  s.complete(a,{'status':'passed','failure_kind':'shared_mechanism','mechanism_scope':'scoped'})
  row=s.db.execute('select stage,status,last_error from tasks').fetchone()
  self.assertEqual((row[0],row[1]),('triage','blocked'))
  self.assertEqual(json.loads(row[2])['acceptance_retry_blocked'],'unchanged failed execution inputs')
