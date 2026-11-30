import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import quality_contracts as q

class MethodIdentity(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.task={'operator':'mint.x','tests':{'pta':{'effective_checks':2}}}
  self.spec={'status':'reviewed','kind':'numerical','whole_suite_passed':True,'exceptions':[]}
  self.row={'case':'TestX.test_x','status':'passed','events':[{'status':'passed','comparisons':[{'passed':True,'numerical_validation':True,'dtype_check':'passed','shape_check':'passed'}]}]}
 def run_rows(self,rows):
  p=self.root/'methods.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
  self.spec['raw_reports']=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]
  return q.validate_acceptance(self.root,self.task,self.spec)
 def test_same_name_different_files(self):
  self.assertEqual(self.run_rows([dict(self.row,source='a.py'),dict(self.row,source='b.py')])['methods'],2)
 def test_duplicate_same_file_rejected(self):
  with self.assertRaisesRegex(ValueError,'duplicate method'):self.run_rows([dict(self.row,source='a.py')]*2)
 def test_ambiguous_legacy_exception_rejected(self):
  self.spec['exceptions']=[{'case':'TestX.test_x'}]
  with self.assertRaisesRegex(ValueError,'ambiguous'):self.run_rows([dict(self.row,source='a.py'),dict(self.row,source='b.py')])
 def test_wrong_exception_source_rejected(self):
  self.spec['exceptions']=[{'case':'TestX.test_x','source':'wrong.py'}]
  with self.assertRaisesRegex(ValueError,'unknown'):self.run_rows([dict(self.row,source='a.py'),dict(self.row,source='b.py')])
if __name__=='__main__':unittest.main()
