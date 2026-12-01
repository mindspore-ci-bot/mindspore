import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from opdev.worker import commit_development, archive_generated_test_files
from opdev.util import git


class HostCommit(unittest.TestCase):
    def test_archives_known_test_output_without_hiding_unknown_source(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)/'repo';repo.mkdir()
            subprocess.run(['git','-C',str(repo),'init','-q'],check=True)
            taskfile = Path(directory)/'task.json'
            taskfile.write_text(json.dumps({'scope': {'op.py': 'operator'}}))
            (repo/'mem_peak.txt').write_text('fixture peak')
            (repo/'unknown.py').write_text('must remain visible')
            attempt = Path(directory)/'attempt';attempt.mkdir()
            archived = archive_generated_test_files(repo, taskfile, attempt)
            self.assertEqual([item['name'] for item in archived], ['mem_peak.txt'])
            self.assertFalse((repo/'mem_peak.txt').exists())
            self.assertTrue((attempt/'generated-test-files/mem_peak.txt').is_file())
            self.assertTrue((repo/'unknown.py').exists())

    def test_commits_only_declared_files_and_amends_on_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)/'repo';repo.mkdir()
            for command in [('init','-q'),('config','user.name','Fixture'),
                            ('config','user.email','fixture@example.invalid')]:
                subprocess.run(['git','-C',str(repo),*command],check=True)
            (repo/'op.py').write_text('x=0\n')
            subprocess.run(['git','-C',str(repo),'add','op.py'],check=True)
            subprocess.run(['git','-C',str(repo),'commit','-qm','initial'],check=True)
            base=git(repo,'rev-parse','HEAD')
            spec={'base':base,'mode':'repair','operator':'mint.op'}
            taskfile=Path(directory)/'task.json';taskfile.write_text(json.dumps({'scope':{'op.py':'operator'}}))
            (repo/'op.py').write_text('x=1\n')
            first=commit_development(repo,{},spec,taskfile)
            self.assertNotEqual(first,base)
            (repo/'op.py').write_text('x=2\n')
            second=commit_development(repo,{},spec,taskfile)
            self.assertNotEqual(second,first)
            self.assertEqual(git(repo,'rev-list','--count',base+'..HEAD'),'1')
            (repo/'other.py').write_text('unrelated')
            with self.assertRaisesRegex(ValueError,'outside declared'):
                commit_development(repo,{},spec,taskfile)
            self.assertEqual(git(repo,'rev-parse','HEAD'),second)
