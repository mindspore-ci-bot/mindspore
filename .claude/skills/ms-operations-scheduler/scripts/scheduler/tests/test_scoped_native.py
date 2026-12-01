import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from opdev.project_stage import scoped_native_deferments
from opdev.util import digest

class NativeScope(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.p=Path(self.tmp.name)
  self.task={'base_commit':'base','public_mechanism_status':'scoped_deferred','public_mechanism_cases':[{'id':'gap','condition':{'mode':'KBK'}}]}
  art=self.p/'artifact';(art/'runtime').mkdir(parents=True);lib=art/'runtime/lib.so';lib.write_text('library')
  self.manifest=self.write('artifact/manifest.json',{'commit':'base','files':{'lib.so':{'sha256':digest(lib)}}})
  self.runtime=self.write('runtime.json',{'artifact':str(art),'loaded_artifacts':[{'path':str(lib),'sha256':digest(lib)}]})
  self.before=self.xml('before.xml','old gap');self.after=self.xml('after.xml','current gap')
  self.summary={'verdict':'passed_with_deferred','whole_suite_passed':False,'effective_checks':1,'raw_junit':str(self.after),'runtime_reports':['current-runtime.json'],'deferred_cases':[{'id':'gap','case':'broken','condition':{'mode':'KBK'},'error_signature':'current gap','baseline_error_signature':'old gap'}],'native_baseline':{'manifest':self.ref(self.manifest),'runtime':self.ref(self.runtime),'junit':self.ref(self.before)}}
 def ref(self,p):return {'path':str(p),'sha256':digest(p)}
 def write(self,name,d):
  p=self.p/name;p.write_text(json.dumps(d));return p
 def xml(self,name,error):
  p=self.p/name;p.write_text('<testsuite><testcase name="ok"/><testcase name="broken">'+('<failure message="'+error+'"/>' if error else '')+'</testcase></testsuite>');return p
 def check(self):return scoped_native_deferments(self.summary,self.task,self.p)
 def test_known_base_failure(self):self.assertEqual(self.check(),['gap'])
 def test_regression_rejected(self):
  self.xml('before.xml','');self.summary['native_baseline']['junit']=self.ref(self.before)
  with self.assertRaisesRegex(ValueError,'regression'):self.check()
 def allow_kbk_regression(self):
  self.xml('before.xml','');self.summary['native_baseline']['junit']=self.ref(self.before)
  self.task['mode']='repair'
  proof=self.write('diagnosis.json',{'cause':'graph lowering','attempt':'isolation'})
  self.task['public_mechanism_cases'][0].update(classification='kbk_public_mechanism_regression',
   mechanism='graph lowering',root_cause='missing graph mechanism',repair_attempts='tried isolation',
   reason='shared graph support needed',impact='one KBK case',unaffected_core_path='PyNative passed',
   evidence=[self.ref(proof)])
 def test_diagnosed_kbk_regression_allowed(self):
  self.allow_kbk_regression();self.assertEqual(self.check(),['gap'])
 def test_kbk_regression_without_attempt_is_rejected(self):
  self.allow_kbk_regression();self.task['public_mechanism_cases'][0].pop('repair_attempts')
  with self.assertRaisesRegex(ValueError,'attempted repair'):self.check()
 def test_pynative_regression_remains_blocked(self):
  self.allow_kbk_regression();self.task['public_mechanism_cases'][0]['condition']['mode']='PyNative'
  self.summary['deferred_cases'][0]['condition']['mode']='PyNative'
  with self.assertRaisesRegex(ValueError,'regression'):self.check()
 def test_development_commit_not_base(self):
  d=json.loads(self.manifest.read_text());d['commit']='development';self.manifest.write_text(json.dumps(d));self.summary['native_baseline']['manifest']=self.ref(self.manifest)
  with self.assertRaisesRegex(ValueError,'unmodified'):self.check()
 def test_changed_junit_rejected(self):
  self.xml('before.xml','different')
  with self.assertRaisesRegex(ValueError,'changed'):self.check()
 def test_changed_failure_rejected(self):
  self.xml('after.xml','unexpected')
  with self.assertRaisesRegex(ValueError,'signature changed'):self.check()
 def test_bad_origin_rejected(self):
  d=json.loads(self.runtime.read_text());d['origin_error']='wrong library';self.runtime.write_text(json.dumps(d));self.summary['native_baseline']['runtime']=self.ref(self.runtime)
  with self.assertRaisesRegex(ValueError,'origin'):self.check()
 def test_missing_base_rejected(self):
  self.summary['native_baseline'].pop('junit')
  with self.assertRaises(KeyError):self.check()

if __name__=='__main__':unittest.main()
