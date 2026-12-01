import json
import os
from pathlib import Path
import tempfile
import unittest
from opdev.test_assets import prepare,publish,sha,task_config
from opdev.util import git


class OwnedAssets(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);self.repo=self.root/'tests-repo';self.repo.mkdir()
        for args in [('init','-q'),('config','user.email','fixture@example.invalid'),('config','user.name','Fixture')]:git(self.repo,*args)
        (self.repo/'tests').mkdir();(self.repo/'tests/base.py').write_text('VALUE = 1\n')
        git(self.repo,'add','.');git(self.repo,'commit','-qm','base tests');git(self.repo,'branch','-m','test/parity')
        self.base=git(self.repo,'rev-parse','HEAD')
        self.config={'state':str(self.root/'state'),'locks':str(self.root/'locks'),
                     'test_assets':{'repo':str(self.repo),'branch':'test/parity','allowed_prefixes':['tests/']}}

    def plan(self,task_id,value,path=None,before=None):
        root=self.root/'state/tasks'/task_id;root.mkdir(parents=True,exist_ok=True)
        source=root/'payload.py';source.write_text(value)
        plan={'changes':[{'path':path or 'tests/'+task_id+'.py','source':str(source),'before_sha256':before,'sha256':sha(source.read_bytes())}]}
        (root/'test-assets-plan.json').write_text(json.dumps(plan))
        return {'id':task_id,'operator':'mint.'+task_id}

    def test_private_test_commit_then_single_commit_on_shared_test_branch(self):
        task=self.plan('a','print("a")\n');receipt=prepare(self.config,task)
        (self.repo/'untracked-report.log').write_text('leave this report alone')
        self.assertEqual(git(self.repo,'rev-parse','HEAD'),self.base)
        self.assertEqual(git(receipt['draft_repo'],'rev-list','--count',self.base+'..HEAD'),'1')
        self.assertEqual(Path(receipt['snapshot'],'tests/a.py').read_text(),'print("a")\n')
        self.assertEqual(os.stat(Path(receipt['snapshot'],'tests/base.py')).st_ino,
                         os.stat(self.root/'state/sources/parity'/self.base/'tests/base.py').st_ino)
        self.assertFalse(publish(self.config,'a'))
        self.assertEqual(git(self.repo,'rev-parse','HEAD'),receipt['commit'])
        self.assertFalse(publish(self.config,'a'))
        self.assertEqual(git(self.repo,'rev-list','--count',self.base+'..HEAD'),'1')
        self.assertEqual((self.repo/'untracked-report.log').read_text(),'leave this report alone')

    def test_two_operators_publish_without_overwrite_and_require_integrated_retest(self):
        a=prepare(self.config,self.plan('a','a\n'));b=prepare(self.config,self.plan('b','b\n'))
        self.assertFalse(publish(self.config,'a'))
        self.assertTrue(publish(self.config,'b'))
        self.assertEqual(git(self.repo,'rev-list','--count',self.base+'..HEAD'),'2')
        self.assertEqual((self.repo/'tests/a.py').read_text(),'a\n');self.assertEqual((self.repo/'tests/b.py').read_text(),'b\n')
        snapshot=Path(task_config(self.config,'b')['source_snapshots']['parity'])
        self.assertTrue((snapshot/'tests/a.py').exists())
        self.assertFalse(publish(self.config,'b'))
        self.assertEqual(git(self.repo,'rev-list','--count',self.base+'..HEAD'),'2')

    def test_same_file_conflict_preserves_shared_branch(self):
        original=(self.repo/'tests/base.py').read_bytes()
        a=prepare(self.config,self.plan('a','a\n','tests/base.py',sha(original)))
        b=prepare(self.config,self.plan('b','b\n','tests/base.py',sha(original)))
        publish(self.config,'a');head=git(self.repo,'rev-parse','HEAD')
        with self.assertRaisesRegex(ValueError,'concurrent test asset edit'):publish(self.config,'b')
        self.assertEqual(git(self.repo,'rev-parse','HEAD'),head)
        self.assertEqual(git(self.repo,'status','--porcelain'),'')

    def test_repair_amends_only_own_unpublished_test_commit(self):
        a=prepare(self.config,self.plan('a','before\n'))
        b=prepare(self.config,self.plan('a','after\n'))
        self.assertNotEqual(a['commit'],b['commit'])
        self.assertEqual(git(b['draft_repo'],'rev-list','--count',self.base+'..HEAD'),'1')
        publish(self.config,'a')
        self.plan('a','another change\n')
        with self.assertRaisesRegex(ValueError,'published operator test commit changed'):prepare(self.config,{'id':'a','operator':'mint.a'})

    def test_no_change_plan_has_no_empty_commit(self):
        root=self.root/'state/tasks/a';root.mkdir(parents=True)
        (root/'test-assets-plan.json').write_text(json.dumps({'changes':[],'reason':'existing YAML covers target'}))
        r=prepare(self.config,{'id':'a','operator':'mint.a'})
        self.assertFalse(r['changed']);self.assertEqual(r['commit'],self.base)
        self.assertFalse(publish(self.config,'a'))
