"""Offline protocol tests, including the installed operator skill's real init CLI."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch
from opdev.artifact import freeze
from opdev.agent import SCHEMA

import test_pipeline as fixture
from opdev import project_stage, skill_stage
from opdev.scheduler import Scheduler
from opdev.store import connect, rows
from opdev.util import git, save


class Bridge(fixture.Pipeline):
    def test_agent_response_schema_requires_every_property(self):
        self.assertEqual(set(SCHEMA['properties']), set(SCHEMA['required']))

    def test_readonly_lint_failure_returns_to_operator_development(self):
        task_path = self.root / 'operator-task' / 'task.json'
        task_path.parent.mkdir()
        handoff = {'stage': 'check', 'operator_task_json': str(task_path), 'skill': str(self.root / 'skill')}
        save(self.root / 'handoff.json', handoff)
        result_path = self.root / 'stage-result.json'
        def run(command, **kwargs):
            if 'lint' in command:
                save(task_path.parent / 'runs' / 'format-lint.json',
                     {'created_at': time.time(),
                      'details': {'unformatted_cpp': ['mindspore/ops/infer/ops_func_impl/op.cc']}})
                return subprocess.CompletedProcess(command, 1)
            return subprocess.CompletedProcess(command, 0)
        with patch.dict(os.environ, OPDEV_HANDOFF=str(self.root / 'handoff.json'),
                        OPDEV_RESULT=str(result_path)), \
             patch('opdev.skill_stage.subprocess.run', side_effect=run):
            self.assertEqual(skill_stage.main(), 0)
        result = json.loads(result_path.read_text())
        self.assertEqual((result['status'], result['failure_kind']), ('failed', 'implementation'))
        self.assertIn('op.cc', result['summary'])

    def test_retry_after_parity_contract_update_reuses_frozen_artifact(self):
        self.submit(['a'])
        self.config['sources'] = {'parity': {'repo': str(self.repo), 'commit': self.base}}
        self.config['source_snapshots'] = {'parity': 'old-snapshot'}
        save(self.state / 'config.json', self.config)
        (self.repo / 'contract.py').write_text('metadata=1')
        subprocess.run(['git', '-C', str(self.repo), 'add', 'contract.py'], check=True)
        subprocess.run(['git', '-C', str(self.repo), 'commit', '-qm', 'metadata contract'], check=True)
        commit = git(self.repo, 'rev-parse', 'HEAD')
        self.assertEqual(self.cli('upgrade-source', 'parity', commit, '--reason', 'metadata contract'), 0)
        source = self.root / 'package';source.mkdir();(source / 'value.py').write_text('value=1')
        with patch('opdev.artifact.git', return_value='tree'):
            artifact = freeze(dict(self.config, artifact={'kind': 'directory', 'source': str(source)}),
                              {'id': 'a', 'revision': 1, 'commit_sha': self.base}, 'a-test')
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=?,last_error=? WHERE id='a'",
                       (self.base, artifact, json.dumps({'failure_kind': 'shared_mechanism'})))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('test-fail','a','test',1,'failed',0,'[]','fixture.log')")
        db.close()
        folder = self.state / 'attempts/test-fail';folder.mkdir(parents=True)
        save(folder / 'request.json', {'config': {'source_snapshots': {'parity': 'old-snapshot'}}})
        self.assertEqual(self.cli('retry-test-parity-update', 'a', '--reason', 'contract corrected'), 0)
        db = connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status,revision,artifact FROM tasks WHERE id='a'").fetchone()),
                         ('test', 'queued', 1, artifact))
        db.close()

    def test_upgrade_engine_refreshes_pinned_skill_inputs(self):
        from opdev.util import digest
        skill = self.root / 'skill';skill.mkdir()
        source = skill / 'SKILL.md';source.write_text('before')
        self.config['skill'] = str(skill)
        self.config['input_hashes'][str(source.resolve())] = digest(source)
        save(self.state / 'config.json', self.config)
        source.write_text('after')
        self.assertEqual(self.cli('upgrade-engine', '--reason', 'skill reviewed'), 0)
        updated = json.loads((self.state / 'config.json').read_text())
        self.assertEqual(updated['input_hashes'][str(source.resolve())], digest(source))

    def test_upgrade_engine_requires_exact_reviewed_new_file(self):
        from opdev.util import digest
        engine = self.root / 'engine'; engine.mkdir()
        entry = engine / 'cli.py'; entry.write_text('old')
        added = engine / 'gitcode_issue.py'; added.write_text('reviewed')
        self.config['input_hashes'] = {str(entry.resolve()): digest(entry)}
        self.config['inputs'] = []
        self.config['skill'] = ''
        save(self.state / 'config.json', self.config)
        with patch('opdev.cli.__file__', str(entry)):
            self.assertEqual(self.cli('upgrade-engine', '--reason', 'reviewed issue handler'), 2)
            self.assertEqual(self.cli('upgrade-engine', '--reason', 'reviewed issue handler',
                                      '--allow-new', str(added)), 0)
        updated = json.loads((self.state / 'config.json').read_text())
        self.assertEqual(updated['input_hashes'][str(added.resolve())], digest(added))

    def test_retry_after_pinned_input_upgrade(self):
        from opdev.util import digest
        self.submit(['a'])
        source = self.root / 'input.py';source.write_text('new input')
        self.config['input_hashes'][str(source.resolve())] = digest(source)
        save(self.state / 'config.json', self.config)
        package = self.root / 'package';package.mkdir();(package / 'value.py').write_text('value=1')
        with patch('opdev.artifact.git', return_value='tree'):
            artifact = freeze(dict(self.config, artifact={'kind': 'directory', 'source': str(package)}),
                              {'id': 'a', 'revision': 1, 'commit_sha': self.base}, 'a-test')
        error = {'summary': 'configured runner/environment input changed: ' + str(source.resolve())}
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=?,last_error=? WHERE id='a'",
                       (self.base, artifact, json.dumps(error)))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('test-fail','a','test',1,'failed',1,'[]','test.log')")
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('triage-fail','a','triage',1,'failed',2,'[]','triage.log')")
        db.close()
        self.assertEqual(self.cli('retry-test-inputs', 'a', '--reason', 'pinned skill input updated'), 0)
        db = connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status,revision,artifact FROM tasks WHERE id='a'").fetchone()),
                         ('test', 'queued', 1, artifact))
        db.close()

    def test_source_upgrade_and_exact_test_failure_retry(self):
        self.submit(['a'])
        self.config['sources']={'parity':{'repo':str(self.repo),'commit':self.base}}
        self.config['source_snapshots']={'parity':'old-snapshot'}
        save(self.state/'config.json',self.config)
        (self.repo/'new.py').write_text('test asset')
        subprocess.run(['git','-C',str(self.repo),'add','new.py'],check=True)
        subprocess.run(['git','-C',str(self.repo),'commit','-qm','test asset'],check=True)
        new_commit=git(self.repo,'rev-parse','HEAD')
        self.assertEqual(self.cli('upgrade-source','parity',new_commit,'--reason','missing package files'),0)
        updated=json.loads((self.state/'config.json').read_text())
        self.assertEqual(updated['sources']['parity']['commit'],new_commit)
        task={'id':'a','revision':1,'commit_sha':self.base}
        source=self.root/'package';source.mkdir();(source/'value.py').write_text('value=1')
        with patch('opdev.artifact.git',return_value='tree'):
            artifact=freeze(dict(self.config,artifact={'kind':'directory','source':str(source)}),task,'a-test')
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=? WHERE id='a'",(self.base,artifact))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('test-fail','a','test',1,'failed',0,'[]','fixture.log')")
        db.close()
        folder=self.state/'attempts/test-fail';folder.mkdir(parents=True)
        (folder/'failed.log').write_text("ModuleNotFoundError: No module named 'tests.st.pta_parity'\n")
        self.assertEqual(self.cli('retry-test-source','a','--reason','package entries added'),0)
        db=connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status,revision FROM tasks WHERE id='a'").fetchone()),('test','queued',1))
        db.close()

    def test_retry_runtime_import_error_requires_latest_attempt(self):
        self.submit(['a'])
        task={'id':'a','revision':1,'commit_sha':self.base}
        source=self.root/'package';source.mkdir();(source/'value.py').write_text('value=1')
        with patch('opdev.artifact.git',return_value='tree'):
            artifact=freeze(dict(self.config,artifact={'kind':'directory','source':str(source)}),task,'a-test')
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=? WHERE id='a'",(self.base,artifact))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('old','a','test',1,'failed',1,'[]','old.log')")
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('latest','a','test',1,'failed',2,'[]','latest.log')")
        db.close()
        old=self.state/'attempts/old';old.mkdir(parents=True)
        (old/'old.log').write_text("ModuleNotFoundError: No module named 'torch_npu._C'\n")
        self.assertEqual(self.cli('retry-test-runtime','a','--reason','wrong latest log'),2)
        latest=self.state/'attempts/latest';latest.mkdir(parents=True)
        (latest/'nested').mkdir()
        (latest/'nested/error.log').write_text("ModuleNotFoundError: No module named 'torch_npu._C'\n")
        self.assertEqual(self.cli('retry-test-runtime','a','--reason','exclude PTA snapshot from import path'),0)
        db=connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status FROM tasks WHERE id='a'").fetchone()),('test','queued'))
        db.close()

    def test_pta_source_is_not_imported_as_torch_npu_runtime(self):
        from opdev.worker import test_pythonpath
        paths=test_pythonpath({'source_snapshots': {'pta':'/source/pta','parity':'/source/parity'},
                               'runtime_pythonpath':['/cann/python']}, '/frozen/runtime').split(os.pathsep)
        self.assertEqual(paths[:3], ['/frozen/runtime','/source/parity','/cann/python'])
        self.assertNotIn('/source/pta',paths)

    def test_failed_test_logs_follows_exact_attempt_receipt(self):
        from opdev.cli import failed_test_logs
        task=self.state/'tasks/a';runs=task/'runs';runs.mkdir(parents=True)
        (runs/'matched.log').write_text("ModuleNotFoundError: No module named 'tests.st.pta_parity'\n")
        (runs/'old.log').write_text('old error\n')
        save(runs/'1-pta.json', {'commands':[{'argv':['--output',str(self.state/'attempts/latest/pta')],
                                            'log':'runs/matched.log'}]})
        save(runs/'2-pta.json', {'commands':[{'argv':['--output',str(self.state/'attempts/older/pta')],
                                            'log':'runs/old.log'}]})
        logs=failed_test_logs(self.state,'a','latest')
        self.assertEqual(logs,[runs/'matched.log'])

    def test_retry_local_registry_requires_package_repair_and_exact_error(self):
        self.submit(['a'])
        task={'id':'a','revision':1,'commit_sha':self.base}
        source=self.root/'package';source.mkdir();(source/'value.py').write_text('value=1')
        with patch('opdev.artifact.git',return_value='tree'):
            artifact=freeze(dict(self.config,artifact={'kind':'directory','source':str(source)}),task,'a-test')
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=? WHERE id='a'",(self.base,artifact))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('latest','a','test',1,'failed',2,'[]','latest.log')")
        db.close()
        folder=self.state/'attempts/latest';folder.mkdir(parents=True)
        (folder/'failure.log').write_text('ValueError: Unregistered operators: mint.a\n')
        self.assertEqual(self.cli('retry-test-local-registry','a','--reason','no package markers'),2)
        local=self.state/'tasks/a/parity/tests/st';local.mkdir(parents=True)
        (local.parent/'__init__.py').write_text('')
        (local/'__init__.py').write_text('')
        self.assertEqual(self.cli('retry-test-local-registry','a','--reason','local registry package repaired'),0)

    def test_retry_registry_schema_requires_corrected_task_yaml(self):
        self.submit(['a'])
        task={'id':'a','revision':1,'commit_sha':self.base}
        source=self.root/'package';source.mkdir();(source/'value.py').write_text('value=1')
        with patch('opdev.artifact.git',return_value='tree'):
            artifact=freeze(dict(self.config,artifact={'kind':'directory','source':str(source)}),task,'a-test')
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='blocked',revision=1,commit_sha=?,artifact=? WHERE id='a'",(self.base,artifact))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('latest','a','test',1,'failed',2,'[]','latest.log')")
        db.close()
        folder=self.state/'attempts/latest';folder.mkdir(parents=True)
        (folder/'failure.log').write_text('ValueError: Acceptance must be required, not_required or unspecified\n')
        self.assertEqual(self.cli('retry-test-registry-schema','a','--reason','not yet repaired'),2)
        yaml_dir=self.state/'tasks/a/parity-registry/operators';yaml_dir.mkdir(parents=True)
        (yaml_dir/'mint.a.yaml').write_text('acceptance:\n  backward: not_required\n')
        self.assertEqual(self.cli('retry-test-registry-schema','a','--reason','acceptance value corrected'),0)

    def test_quarantined_device_is_excluded_and_can_be_restored(self):
        from opdev.scheduler import eligible_devices
        self.config['devices']=[{'id':5,'chip':'A2'},{'id':7,'chip':'A2'}]
        save(self.state/'config.json',self.config)
        self.assertEqual(self.cli('quarantine-device','5','--reason','external process occupies memory'),0)
        updated=json.loads((self.state/'config.json').read_text())
        self.assertEqual(eligible_devices(updated,'A2'),[7])
        self.assertEqual(self.cli('restore-device','5','--reason','memory available again'),0)
        restored=json.loads((self.state/'config.json').read_text())
        self.assertEqual(eligible_devices(restored,'A2'),[5,7])

    def test_retry_environment_build_checks_original_log_and_commit(self):
        self.submit(['a'])
        worktree=self.root/'worktrees/a'
        subprocess.run(['git','-C',str(self.repo),'worktree','add','-qb','codex/opdev-a',str(worktree),self.base],check=True)
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='queued',revision=1,commit_sha=? WHERE id='a'",(self.base,))
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES('failed-build','a','build',1,'failed',0,'[]','fixture.log')")
        db.close()
        folder=self.state/'tasks/a';runs=folder/'runs';runs.mkdir(parents=True)
        (runs/'build.log').write_text('CONDA_BACKUP_CXX: unbound variable\n')
        save(runs/'1-build.json',{'commands':[{'log':'runs/build.log','exit_code':1}]})
        self.assertEqual(self.cli('retry-environment-build','a','--reason','activation order fixed'),0)
        db=connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status,revision FROM tasks WHERE id='a'").fetchone()),
                         ('build','queued',1))
        db.close()

    def test_host_commit_recovery_advances_only_git_permission_block(self):
        self.submit(['a'])
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='develop',status='blocked',last_error=? WHERE id='a'",
                       (json.dumps({'failure_kind':'environment','summary':'Git 元数据只读: index.lock', 'attempt':'old'}),))
        db.close()
        task_path = self.state/'tasks/a'
        save(task_path/'task.json', {'scope': {'value.py':'operator source'}})
        save(task_path/'test-plan.json', {'runs':[]})
        save(task_path/'build-evidence.json', {'files':[]})
        worktree = self.root/'worktrees/a'
        subprocess.run(['git','-C',str(self.repo),'worktree','add','-qb','codex/opdev-a',str(worktree),self.base],check=True)
        (worktree/'value.py').write_text("VALUE = 'a'\n")
        self.assertEqual(self.cli('recover-develop-git','a'),0)
        db = connect(self.state)
        task = dict(db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertEqual((task['stage'],task['status'],task['revision']),('check','queued',1))
        self.assertEqual(task['commit_sha'],subprocess.check_output(['git','-C',str(worktree),'rev-parse','HEAD'],text=True).strip())
        db.close()

    def test_host_commit_recovery_saves_only_known_pytest_reports(self):
        self.submit(['a'])
        db=connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='develop',status='blocked',last_error=? WHERE id='a'",
                       (json.dumps({'failure_kind':'unclassified',
                                    'summary':"agent changes outside declared operator scope: ['mem_peak.txt', 'tests_mark_info.txt']",
                                    'attempt':'old'}),))
        db.close()
        task_path=self.state/'tasks/a'
        save(task_path/'task.json',{'scope':{'value.py':'operator source'}})
        save(task_path/'test-plan.json',{'runs':[]})
        save(task_path/'build-evidence.json',{'files':[]})
        worktree=self.root/'worktrees/a'
        subprocess.run(['git','-C',str(self.repo),'worktree','add','-qb','codex/opdev-a',str(worktree),self.base],check=True)
        (worktree/'value.py').write_text('VALUE = 1\n')
        (worktree/'mem_peak.txt').write_text('peak evidence\n')
        (worktree/'tests_mark_info.txt').write_text('mark evidence\n')
        self.assertEqual(self.cli('recover-develop-scope','a'),0)
        self.assertFalse((worktree/'mem_peak.txt').exists())
        self.assertTrue((task_path/'side-effects/old/mem_peak.txt').is_file())
        db=connect(self.state)
        self.assertEqual(tuple(db.execute("SELECT stage,status FROM tasks WHERE id='a'").fetchone()),('check','queued'))
        db.close()

    def test_engine_upgrade_records_hash_change(self):
        config_file=self.state/'config.json'
        config=json.loads(config_file.read_text())
        path=str(Path(__file__).resolve().parents[1]/'opdev/worker.py')
        config['input_hashes'][path]='old-version-hash'
        save(config_file,config)
        self.assertEqual(self.cli('upgrade-engine','--reason','fixture version update'),0)
        updated=json.loads(config_file.read_text())
        self.assertNotEqual(updated['input_hashes'][path],'old-version-hash')
        self.assertEqual(len(list((self.state/'upgrades').glob('*.json'))),1)

    def configure_triage(self, diagnosed='implementation'):
        self.submit(['a'])
        self.config['stages']['triage'] = {'argv': [sys.executable, fixture.FIXTURE], 'timeout': 10}
        self.config['limits']['triage'] = 1
        db = connect(self.state)
        row = dict(db.execute('SELECT * FROM tasks').fetchone())
        spec = json.loads(row['spec'])
        spec.update(fail_once=True, failure_kind='unclassified', diagnosed_kind=diagnosed)
        with db:
            db.execute('UPDATE tasks SET spec=?', (json.dumps(spec),))
        db.close()

    def test_unknown_failure_is_diagnosed_before_repair(self):
        self.configure_triage()
        s = self.finish()
        task = dict(s.db.execute('SELECT * FROM tasks').fetchone())
        self.assertEqual((task['status'], task['revision']), ('done', 2))
        stages = [a['stage'] for a in rows(s.db, 'SELECT stage FROM attempts ORDER BY started')]
        self.assertEqual(stages[stages.index('triage') + 1], 'develop')
        s.db.close()

    def test_shared_mechanism_diagnosis_blocks_without_repair(self):
        self.configure_triage('shared_mechanism')
        s = self.finish()
        task = dict(s.db.execute('SELECT * FROM tasks').fetchone())
        self.assertEqual((task['status'], task['stage'], task['repairs']), ('blocked', 'triage', 0))
        s.db.close()

    def test_scoped_mechanism_diagnosis_without_artifact_blocks(self):
        self.submit(['a'])
        db = connect(self.state)
        with db:
            db.execute("UPDATE tasks SET stage='triage',status='running' WHERE id='a'")
            db.execute("INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) "
                       "VALUES('scoped-triage','a','triage',0,'running',0,'[]','triage.log')")
        attempt = dict(db.execute("SELECT * FROM attempts WHERE id='scoped-triage'").fetchone())
        db.close()
        scheduler = Scheduler(self.config)
        scheduler.complete(attempt, {'status': 'passed', 'failure_kind': 'shared_mechanism',
                                     'mechanism_scope': 'scoped', 'summary': 'complex32 only',
                                     'evidence': ['methods.jsonl']})
        task = dict(scheduler.db.execute("SELECT * FROM tasks WHERE id='a'").fetchone())
        self.assertEqual((task['stage'], task['status'], task['repairs']), ('triage', 'blocked', 0))
        scheduler.db.close()

    def test_real_skill_init_owns_creation_of_evidence_directory(self):
        skill = Path(os.environ['OPDEV_OPERATOR_SKILL']).expanduser() if os.environ.get('OPDEV_OPERATOR_SKILL') else Path(__file__).resolve().parents[4] / 'ms-operator-dev'
        if not skill.is_dir():
            self.skipTest('operator skill is not installed')
        task_json = self.root / 'evidence' / 'task.json'
        result_path = self.root / 'agent-result.json'
        handoff = {'stage': 'analyze', 'operator_task_json': str(task_json), 'skill': str(skill),
                   'task': {'worktree': str(self.repo), 'base': self.base, 'operator': 'mint.fixture', 'mode': 'repair'}}
        save(self.root/'handoff.json', handoff)
        real_run = subprocess.run
        def run(command, **kwargs):
            if command[1:3] == ['-m', 'opdev.agent']:
                self.assertTrue(task_json.is_file())
                save(result_path, {'status': 'blocked', 'summary': 'fixture stops before model execution'})
                return subprocess.CompletedProcess(command, 0)
            return real_run(command, **kwargs)
        with patch.dict(os.environ, OPDEV_HANDOFF=str(self.root/'handoff.json'), OPDEV_RESULT=str(result_path)), \
             patch('opdev.skill_stage.subprocess.run', side_effect=run), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(skill_stage.main(), 0)
        self.assertEqual(json.loads(task_json.read_text())['operator'], 'mint.fixture')

    def test_review_host_retry_reuses_agent_result_for_same_commit(self):
        task_path = self.root / 'review-task' / 'task.json'
        save(task_path, {'operator': 'mint.fixture'})
        result = {'status': 'passed', 'summary': 'local review completed',
                  'failure_kind': 'unclassified', 'mechanism_scope': 'none', 'evidence': []}
        save(task_path.parent / 'review-agent-result.json', {'commit': 'reviewed-head', 'result': result})
        handoff = {'stage': 'review', 'commit': 'reviewed-head', 'operator_task_json': str(task_path),
                   'skill': '/fixture', 'task': {'worktree': str(self.repo)}}
        save(self.root / 'handoff.json', handoff)
        output = self.root / 'review-result.json'
        with patch.dict(os.environ, OPDEV_HANDOFF=str(self.root / 'handoff.json'),
                        OPDEV_RESULT=str(output)), \
             patch('opdev.skill_stage.ensure_issue', return_value={'number': 123}), \
             patch('opdev.skill_stage.subprocess.run',
                   return_value=subprocess.CompletedProcess([], 0)) as runner:
            self.assertEqual(skill_stage.main(), 0)
        self.assertTrue(all('opdev.agent' not in call.args[0] for call in runner.call_args_list))
        self.assertIn('Issue #123 verified', json.loads(output.read_text())['summary'])

    def test_new_operator_does_not_invent_native_regression_requirement(self):
        task_path = self.state/'tasks/a/task.json'
        save(task_path, {'tests': {'pta': {'required': True}, 'atk': {'required': True}, 'api': {'required': True}}})
        plan = {'runs': []}
        for kind in ('pta', 'atk', 'api'):
            summary = self.root/(kind + '.json')
            save(summary, {'verdict': 'passed', 'effective_checks': 1, 'runtime_reports': [kind+'-runtime.json']})
            plan['runs'].append({'kind': kind, 'argv': ['fixture'], 'summary': str(summary)})
        save(task_path.parent/'test-plan.json', plan)
        request = {'config': dict(self.config, skill='/fixture'), 'task': {'id': 'a', 'stage': 'test', 'artifact': 'frozen'},
                   'spec': {'worktree': str(self.repo), 'mode': 'new'}, 'directory': str(self.root)}
        save(self.root/'request.json', request)
        result = self.root/'result.json'
        with patch.dict(os.environ, OPDEV_REQUEST=str(self.root/'request.json'), OPDEV_RESULT=str(result)), \
             patch('opdev.project_stage.subprocess.run', return_value=subprocess.CompletedProcess([], 0)):
            self.assertEqual(project_stage.main(), 0)
        recorded = json.loads(result.read_text())
        self.assertNotIn('effective_checks', recorded)
        self.assertEqual(len(recorded['category_results']), 3)
        self.assertTrue(all(row['count'] == 1 for row in recorded['category_results'].values()))

    def test_scoped_failure_continues_only_with_exact_raw_case(self):
        attempt = self.root / 'attempt'
        attempt.mkdir()
        report = attempt / 'methods.jsonl'
        passed = {'case': 'Case.float32', 'status': 'passed', 'events': [{'status': 'passed'}]}
        failed = {'case': 'Case.complex32', 'status': 'parity_failure', 'events': [
            {'status': 'mismatch', 'args': [{'tensor': True, 'dtype': 'complex32', 'shape': [2]}],
             'error': 'complex32 dtype unavailable'}]}
        report.write_text(json.dumps(passed) + '\n' + json.dumps(failed) + '\n')
        condition = {'dtype': 'complex32'}
        task = {'public_mechanism_status': 'scoped_deferred', 'public_mechanism_cases': [
            {'id': 'complex32-type', 'condition': condition}]}
        summary = {'effective_checks': 1, 'runtime_reports': ['runtime.json'], 'raw_reports': [str(report)],
                   'deferred_cases': [{'id': 'complex32-type', 'case': 'Case.complex32',
                                       'condition': condition, 'error_signature': 'complex32 dtype unavailable'}]}
        self.assertEqual(project_stage.scoped_deferments(summary, task, attempt), ['complex32-type'])
        summary['deferred_cases'][0]['condition'] = {'dtype': 'float32'}
        with self.assertRaises(ValueError):
            project_stage.scoped_deferments(summary, task, attempt)
        summary['deferred_cases'][0]['condition'] = condition
        report.write_text(report.read_text() + json.dumps({'case': 'Case.unknown', 'status': 'parity_failure',
                                                             'events': [{'status': 'mismatch'}]}) + '\n')
        with self.assertRaises(ValueError):
            project_stage.scoped_deferments(summary, task, attempt)

    def test_api_scoped_deferment_requires_exact_original_junit_failure(self):
        attempt = self.root / 'api-attempt'
        attempt.mkdir()
        junit = attempt / 'junit.xml'
        junit.write_text('<testsuite><testcase name="core"/><testcase name="cpu-float32">'
                         '<failure message="Invalid sync host to device">trace</failure>'
                         '</testcase></testsuite>')
        condition = {'dtype': 'float32', 'device': 'CPU'}
        task = {'public_mechanism_status': 'scoped_deferred',
                'public_mechanism_cases': [{'id': 'cpu-view', 'condition': condition}]}
        summary = {'verdict': 'passed_with_deferred', 'effective_checks': 1,
                   'whole_suite_passed': False, 'runtime_reports': ['runtime.json'],
                   'raw_junit': str(junit),
                   'deferred_cases': [{'id': 'cpu-view', 'case': 'cpu-float32',
                                       'error_signature': 'Invalid sync host to device'}]}
        self.assertEqual(project_stage.scoped_api_deferments(summary, task, attempt), ['cpu-view'])
        summary['deferred_cases'][0]['error_signature'] = 'different failure'
        with self.assertRaisesRegex(ValueError, 'signature changed'):
            project_stage.scoped_api_deferments(summary, task, attempt)
        summary['deferred_cases'][0]['error_signature'] = 'Invalid sync host to device'
        junit.write_text(junit.read_text().replace('</testsuite>',
                         '<testcase name="unplanned"><failure message="other"/></testcase></testsuite>'))
        with self.assertRaisesRegex(ValueError, 'differ from planned'):
            project_stage.scoped_api_deferments(summary, task, attempt)

    def test_nonzero_pta_runner_with_reviewed_deferment_continues_to_review(self):
        attempt = self.root / 'partial-attempt'
        attempt.mkdir()
        raw = attempt / 'methods.jsonl'
        raw.write_text('\n'.join(map(json.dumps, [
            {'case': 'Case.float32', 'status': 'passed', 'events': [{'status': 'passed'}]},
            {'case': 'Case.complex32', 'status': 'parity_failure', 'events': [
                {'status': 'mismatch', 'args': [{'tensor': True, 'dtype': 'complex32', 'shape': [2]}],
                 'error': 'complex32 dtype unavailable'}]}])) + '\n')
        condition = {'dtype': 'complex32'}
        task_path = self.state / 'tasks/a/task.json'
        save(task_path, {'public_mechanism_status': 'scoped_deferred',
                         'public_mechanism_cases': [{'id': 'complex32-type', 'condition': condition}],
                         'tests': {'pta': {'required': True}, 'atk': {'required': False},
                                   'api': {'required': False}}})
        summary = attempt / 'pta-summary.json'
        save(summary, {'verdict': 'passed_with_deferred', 'effective_checks': 1,
                       'runtime_reports': ['runtime.json'], 'raw_reports': [str(raw)],
                       'deferred_cases': [{'id': 'complex32-type', 'case': 'Case.complex32',
                                           'condition': condition,
                                           'error_signature': 'complex32 dtype unavailable'}]})
        save(task_path.parent / 'test-plan.json', {'runs': [
            {'kind': 'pta', 'argv': ['fixture'], 'summary': str(summary)}]})
        request = {'config': dict(self.config, skill='/fixture'),
                   'task': {'id': 'a', 'stage': 'test', 'artifact': 'frozen'},
                   'spec': {'worktree': str(self.repo), 'mode': 'new'}, 'directory': str(attempt)}
        save(attempt / 'request.json', request)
        result = attempt / 'result.json'
        with patch.dict(os.environ, OPDEV_REQUEST=str(attempt / 'request.json'), OPDEV_RESULT=str(result)), \
             patch('opdev.project_stage.subprocess.run', return_value=subprocess.CompletedProcess([], 1)):
            self.assertEqual(project_stage.main(), 0)
        self.assertEqual(json.loads(result.read_text())['deferred_cases'], ['complex32-type'])
        self.assertEqual(json.loads(result.read_text())['status'], 'passed')


for name in list(fixture.Pipeline.__dict__):
    if name.startswith('test_'):
        setattr(Bridge, name, None)
