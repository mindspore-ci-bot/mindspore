import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from tests import test_owned_pipeline as fixture
from opdev.util import git
from opdev.test_assets import sha
from opdev.test_process import verify_parity_sources
from opdev.review import decide


class OwnedIntegration(unittest.TestCase):
    setUp=fixture.OwnedPipeline.setUp
    cli=fixture.OwnedPipeline.cli
    submit=fixture.OwnedPipeline.submit
    owned=fixture.OwnedPipeline.owned
    scheduler=fixture.OwnedPipeline.scheduler
    until=fixture.OwnedPipeline.until
    approve=fixture.OwnedPipeline.approve

    def test_test_branch_advance_requires_new_test_and_new_primary_review(self):
        self.owned(2,2)
        # Separate test repository, matching the production two-branch model.
        repo=self.root/'parity';repo.mkdir()
        for args in [('init','-q'),('config','user.email','fixture@example.invalid'),('config','user.name','Fixture')]:git(repo,*args)
        (repo/'README.md').write_text('fixture');git(repo,'add','.');git(repo,'commit','-qm','test baseline');git(repo,'branch','-m','test/parity')
        self.config['test_assets']={'repo':str(repo),'branch':'test/parity','allowed_prefixes':['tests/']}
        self.config['stages']['test_assets']={'argv':[sys.executable,'-m','opdev.test_assets'],'timeout':10,'requires_device':False}
        self.config['limits']['test_assets']=1
        self.submit(['a','b'])
        for name in ('a','b'):
            root=self.state/'tasks'/name;root.mkdir(parents=True,exist_ok=True)
            source=root/'payload.yaml';source.write_text(name+': {}\n')
            (root/'test-assets-plan.json').write_text(json.dumps({'changes':[{'path':'tests/'+name+'.yaml','source':str(source),'before_sha256':None,'sha256':sha(source.read_bytes())}]}))
        s=self.scheduler()
        self.until(s,lambda:s.db.execute("SELECT count(*) FROM tasks WHERE status='awaiting_review'").fetchone()[0]==2)
        self.assertEqual(self.approve(s,'a')['stage'],'deliver')
        result=self.approve(s,'b');self.assertEqual(result['stage'],'test')
        self.assertFalse((self.state/'tasks/b/primary-review-approval.json').exists())
        self.until(s,lambda:s.db.execute("SELECT status FROM tasks WHERE id='b'").fetchone()[0]=='awaiting_review')
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE task_id='b' AND stage='build'").fetchone()[0],1)
        self.assertEqual(s.db.execute("SELECT count(*) FROM attempts WHERE task_id='b' AND stage='test'").fetchone()[0],2)
        self.assertEqual(self.approve(s,'b')['stage'],'deliver')
        self.until(s,lambda:s.db.execute("SELECT count(*) FROM tasks WHERE status='done'").fetchone()[0]==2)
        self.assertEqual(git(repo,'rev-list','--count','HEAD'),'3')

    def test_runtime_rejects_import_from_old_test_framework(self):
        expected=self.root/'snapshot';expected.mkdir()
        module=types.ModuleType('tests.st.pta_parity.fixture');module.__file__=str(self.root/'old/tests/st/pta_parity/fixture.py')
        with patch.dict(os.environ,OPDEV_PARITY_SNAPSHOT=str(expected)),patch.dict(sys.modules,{'tests.st.pta_parity.fixture':module}):
            with self.assertRaisesRegex(ValueError,'outside task test snapshot'):verify_parity_sources()
        path=expected/'tests/st/pta_parity/fixture.py';path.parent.mkdir(parents=True);path.write_text('VALUE=1')
        module.__file__=str(path)
        with patch.dict(os.environ,OPDEV_PARITY_SNAPSHOT=str(expected)),patch.dict(sys.modules,{'tests.st.pta_parity.fixture':module}):
            self.assertIn(str(path),verify_parity_sources()['parity_modules'])
