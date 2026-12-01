import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import yaml

from opdev import config, machine, portable_build
from opdev.scheduler import npu_free_memory, _NPU_CACHE
from opdev.util import git, save


class MachineConfig(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir="/tmp");self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.profile={'version':2,'paths':{'root':'./workspace','repo':'${paths.root}/ms','python':'/usr/bin/python3',
            'state':'${paths.root}/state','worktrees':'${paths.root}/worktrees','locks':'${paths.root}/locks','skill':'${paths.root}/skill'},
            'resources':{'chip':'A5','devices':[0,1],'agents':2,'build_slots':2,'tests':2},
            'agent':{'kind':'opencode','executable':'opencode','model':'my-provider/my-model','environment':{'MODEL_API_KEY':{'from_env':'TEST_OPDEV_KEY'}}},
            'testing':{'parity':{'repo':'${paths.root}/tests','branch':'test/parity'},'atk':{'enabled':False}},
            'sources':{},'runtime':{},'build':{'args':['-e','ascend'],'jobs':4}}
        self.path=self.root/'machine.yaml'
    def write(self):self.path.write_text(yaml.safe_dump(self.profile))
    def test_relative_roots_and_derived_slots_are_independent_of_cwd(self):
        self.write();data=config.load(self.path)
        self.assertEqual(data['repo'],str(self.root/'workspace/ms'))
        self.assertEqual(data['build_slots'][1],str(self.root/'workspace/state/build-slots/slot-1'))
        self.assertEqual(data['stages']['test']['argv'][0],'/usr/bin/python3')
        self.assertEqual(data['default_chip'],'A5')
        self.assertNotIn(str(Path.home()),json.dumps(data))
        self.assertEqual(data['agent']['model'],'my-provider/my-model')
    def test_virtualenv_python_symlink_is_not_replaced_by_base_python(self):
        link=self.root/'venv/bin/python';link.parent.mkdir(parents=True);link.symlink_to(os.sys.executable)
        self.profile['paths']['python']=str(link);self.write()
        self.assertEqual(config.load(self.path)['python'],str(link))
    def test_explicit_slot_root_survives_queue_changes_and_export(self):
        self.profile['paths']['build_slot_root']='${paths.root}/fixed-slots'
        self.write();first=config.load(self.path)
        self.profile['paths']['state']='${paths.root}/another-state';self.write()
        second=config.load(self.path)
        self.assertEqual(first['build_slots'],second['build_slots'])
        exported=machine.export_profile(second)
        self.assertEqual(exported['paths']['build_slot_root'],str(self.root/'workspace/fixed-slots'))
    def test_cycle_and_unknown_reference_fail_early(self):
        self.profile['paths']['repo']='${paths.repo}';self.write()
        with self.assertRaisesRegex(ValueError,'Cyclic'):config.load(self.path)
        self.profile['paths']['repo']='${paths.typo}';self.write()
        with self.assertRaisesRegex(ValueError,'Unknown'):config.load(self.path)
    def test_literal_secret_is_refused_and_reference_not_resolved_into_config(self):
        self.write()
        with patch.dict(os.environ,TEST_OPDEV_KEY='private-test-value'):
            data=config.load(self.path);env=machine.agent_environment(data['agent'])
        self.assertEqual(env['MODEL_API_KEY'],'private-test-value')
        self.assertNotIn('private-test-value',json.dumps(data))
        self.profile['agent']['environment']['MODEL_API_KEY']='private-test-value';self.write()
        with self.assertRaisesRegex(ValueError,'from_env'):config.load(self.path)
    def test_machine_environment_sources_paths_without_persisting_full_path(self):
        setup=self.root/'setup env.sh';setup.write_text('export ASCEND_HOME_PATH="/fixture/cann"\nexport LOCAL_SETUP_DONE=1\n')
        self.profile['runtime']={'setup_scripts':[str(setup)],'prepend_path':['${paths.root}/bin']}
        self.write();data=config.load(self.path);env=machine.activate(data)
        self.assertEqual(env['LOCAL_SETUP_DONE'],'1')
        self.assertEqual(env['ASCEND_HOME_PATH'],'/fixture/cann')
        self.assertNotIn('PATH',data['environment'])
    def test_new_tasks_default_to_machine_chip(self):
        repo=self.root/'workspace/ms';repo.mkdir(parents=True)
        for args in [('init','-q'),('config','user.email','a@b.c'),('config','user.name','Fixture')]:git(repo,*args)
        (repo/'value').write_text('fixture');git(repo,'add','.');git(repo,'commit','-qm','initial')
        self.write();data=config.load(self.path);data['default_base']='HEAD'
        taskfile=self.root/'tasks.yaml';taskfile.write_text('tasks:\n- {id: new-op, mode: new, operator: mint.example}\n')
        task=config.tasks(taskfile,data)[0]
        self.assertEqual(task['chip'],'A5')
    def test_unknown_agent_keyword_and_atk_missing_source_are_rejected(self):
        self.profile['agent']['modle']='typo';self.write()
        with self.assertRaisesRegex(ValueError,'Unknown agent'):config.load(self.path)
        self.profile['agent'].pop('modle');self.profile['testing']['atk']['enabled']=True;self.write()
        with self.assertRaisesRegex(ValueError,'ATK'):config.load(self.path)
    def test_a5_smi_names_are_not_filtered_as_910_only(self):
        output='| 0 Ascend950PR |\n| 0 0 0 / 0 100 / 64000 |\n| 1 910B4 |\n| 0 0 0 / 0 200 / 64000 |\n'
        old=dict(_NPU_CACHE)
        try:
            _NPU_CACHE.update(time=0,value={})
            with patch('opdev.scheduler.subprocess.run',return_value=subprocess.CompletedProcess([],0,stdout=output)):
                self.assertEqual(npu_free_memory(0),{0:63900,1:63800})
        finally:_NPU_CACHE.update(old)
    def test_portable_build_invokes_official_build_and_selects_fresh_wheel(self):
        repo=self.root/'ms';repo.mkdir()
        for args in [('init','-q'),('config','user.email','a@b.c'),('config','user.name','Fixture')]:git(repo,*args)
        (repo/'build.sh').write_text('#!/bin/bash\nmkdir -p output\nprintf wheel > output/mindspore-fixture.whl\n')
        git(repo,'add','.');git(repo,'commit','-qm','initial')
        data={'python':'/usr/bin/python3','state':str(self.root/'state'),'machine_build':{'args':['-e','ascend'],'jobs':3},'machine_runtime':{}}
        result=portable_build.build(data,repo)
        self.assertEqual(result.read_text(),'wheel')
        receipt=json.loads((repo/'.opdev/package/build.json').read_text())
        self.assertEqual(receipt['official_command'],['bash','build.sh','-e','ascend','-j','3'])
    def test_export_omits_captured_path_and_snapshots(self):
        self.write();data=config.load(self.path)
        data['environment'].update(PATH='/old/machine',API_KEY='never-export')
        data['source_snapshots']={'pta':'/old/generated/path'}
        exported=machine.export_profile(data)
        self.assertNotIn('source_snapshots',exported)
        self.assertNotIn('PATH',exported['runtime']['variables'])
        self.assertNotIn('never-export',json.dumps(exported))

class Preflight(unittest.TestCase):
    setUp=MachineConfig.setUp
    write=MachineConfig.write
    def test_missing_pins_and_agent_env_are_reported_before_launch(self):
        self.write();result=machine.check(self.path)
        self.assertFalse(result['passed'])
        self.assertTrue(any('sources.pta' in error for error in result['errors']))
        self.assertTrue(any('TEST_OPDEV_KEY' in error for error in result['errors']))

class ProfileInitialization(unittest.TestCase):
    setUp=MachineConfig.setUp
    write=MachineConfig.write

    def test_machine_init_uses_profile_and_builds_source_snapshots(self):
        from opdev.cli import main
        import contextlib,io
        repo=self.root/'workspace/ms';repo.mkdir(parents=True)
        (self.root/'workspace/skill').mkdir()
        for args in [('init','-q'),('config','user.email','a@b.c'),('config','user.name','Fixture')]:git(repo,*args)
        (repo/'source.txt').write_text('fixture');git(repo,'add','.');git(repo,'commit','-qm','initial')
        commit=git(repo,'rev-parse','HEAD')
        self.profile['sources']={name:{'repo':str(repo),'commit':commit} for name in ('pta','op_plugin','parity')}
        self.write()
        with patch.dict(os.environ),contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--machine',str(self.path),'init']),0)
        saved=json.loads((self.root/'workspace/state/config.json').read_text())
        self.assertEqual(saved['default_chip'],'A5')
        self.assertEqual(set(saved['source_snapshots']),{'pta','op_plugin','parity'})
        self.assertEqual(saved['environment']['PTA_PARITY_EXPECT_TORCH_NPU_COMMIT'],commit)
        self.assertNotIn('PATH',saved['environment'])

class SourceOverrides(unittest.TestCase):
    def test_explicit_existing_runtime_roots_are_preserved(self):
        data={'environment':{'PTA_PARITY_PTA_ROOT':'/explicit/verified-checkout'},'sources':{'pta':{'commit':'a'*40}},
              'source_snapshots':{'pta':'/frozen/source'},'runtime_pythonpath':[]}
        machine.runtime_defaults(data)
        self.assertEqual(data['environment']['PTA_PARITY_PTA_ROOT'],'/explicit/verified-checkout')
        self.assertEqual(data['environment']['OPDEV_PTA_SOURCE'],'/frozen/source')
