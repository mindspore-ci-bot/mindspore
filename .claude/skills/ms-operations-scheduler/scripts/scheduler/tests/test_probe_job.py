import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from opdev import probe
from opdev.util import digest, git, save


class ProbeJob(unittest.TestCase):
    def test_diagnostic_failure_is_observation_not_acceptance(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);repo=root/'repo';repo.mkdir()
            for args in [('init','-q'),('config','user.email','a@b.c'),('config','user.name','Fixture')]:git(repo,*args)
            source=repo/'probe.py';source.write_text('print("observed result")\nraise SystemExit(3)\n')
            git(repo,'add','.');git(repo,'commit','-qm','fixture')
            task={'id':'op','revision':1,'commit_sha':git(repo,'rev-parse','HEAD'),'artifact':None}
            config={'state':str(root),'python':sys.executable};directory=root/'attempt';directory.mkdir()
            plan={'argv':['{python}',str(source)],'inputs':[{'path':str(source),'sha256':digest(source)}]}
            save(root/'tasks/op/queued-probe.json',{'revision':1,'source_commit':task['commit_sha'],'plan':plan,'return_stage':'develop'})
            request=directory/'request.json';result=directory/'result.json'
            save(request,{'task':task,'config':config,'spec':{'worktree':str(repo)},'directory':str(directory),'device':0})
            with patch.dict(os.environ,OPDEV_REQUEST=str(request),OPDEV_RESULT=str(result)):
                probe.main()
            outcome=json.loads(result.read_text())
            self.assertEqual(outcome['probe_exit_code'],3)
            self.assertFalse(outcome['acceptance_pass'])
            self.assertEqual(outcome['return_stage'],'develop')
