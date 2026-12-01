"""Boundary tests for the third-party entry; these are not operator accuracy tests."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import yaml

from tests import test_pipeline as fixture
from opdev import config, thirdparty, thirdparty_stage, thirdparty_worker
from opdev.scheduler import Scheduler
from opdev.store import submit
from opdev.util import git, save, digest
from opdev.worker import commit_development


class ThirdpartyEntry(unittest.TestCase):
    setUp = fixture.Pipeline.setUp

    def spec(self, name='third'):
        return {'id': name, 'operator': 'fla_npu.ops.ascendc.example', 'mode': 'new',
                'task_kind': 'thirdparty', 'review_mode': 'manual_thirdparty',
                'base': self.base, 'worktree': str(self.repo), 'chip': 'A2',
                'depends_on': [], 'upstream': {'snapshot': 'fla_npu', 'commit': self.base},
                'delivery': {'mode': 'append_existing_pr', 'pr_url': 'https://example.invalid/pr/1',
                             'allow_new_pr': False}}

    def test_mixed_flow_skips_only_thirdparty_native_gates(self):
        cfg = dict(self.config, scheduling='owned_sessions', test_assets={'repo': 'x'})
        cfg['stages'] = dict(cfg['stages'], admit={})
        self.assertIn('admit', config.flow_for(cfg, {}))
        self.assertIn('test_assets', config.flow_for(cfg, {}))
        self.assertIn('final_review', config.flow_for(cfg, {}))
        self.assertEqual(config.flow_for(cfg, self.spec()), thirdparty.STAGES)

    def test_legacy_spec_remains_identical_and_resubmittable(self):
        doc = {'tasks': [{'id': 'legacy', 'operator': 'mint.example', 'mode': 'new', 'base': self.base}]}
        path = self.root / 'tasks.yaml'; path.write_text(yaml.safe_dump(doc))
        old = config.tasks(path, self.config)[0]
        self.assertNotIn('task_kind', old)
        from opdev.store import connect
        db = connect(self.state)
        self.addCleanup(db.close)
        with db:
            self.assertTrue(submit(db, old))
            self.assertFalse(submit(db, config.tasks(path, self.config)[0]))

    def test_bad_kind_and_mismatched_source_do_not_fall_back(self):
        path = self.root / 'tasks.yaml'
        item = self.spec(); item['task_kind'] = 'thirdparty_typo'
        path.write_text(yaml.safe_dump({'tasks': [item]}))
        with self.assertRaisesRegex(ValueError, 'unknown task_kind'):
            config.tasks(path, self.config)
        item = self.spec(); path.write_text(yaml.safe_dump({'tasks': [item]}))
        with self.assertRaisesRegex(ValueError, 'frozen source'):
            config.tasks(path, self.config)

    def test_fresh_queue_pins_all_entry_modules_missing_pin_rejected(self):
        thirdparty_worker.verify_engine(self.config)
        cfg = dict(self.config, input_hashes=dict(self.config['input_hashes']))
        del cfg['input_hashes'][str(Path(thirdparty.__file__).resolve())]
        with self.assertRaisesRegex(thirdparty.ThirdpartyError, 'not pinned'):
            thirdparty_worker.verify_engine(cfg)

    def test_worker_dispatch_precedes_native_path(self):
        from opdev import worker
        with patch('opdev.thirdparty_worker.execute', return_value={'sentinel': True}) as route:
            request = {'config': {}, 'task': {}, 'spec': self.spec()}
            self.assertEqual(worker.execute(request), {'sentinel': True})
            route.assert_called_once_with(request)

    def test_skill_entry_never_initializes_native_task(self):
        from opdev import skill_stage
        handoff = self.root / 'handoff.json'; request = self.root / 'request.json'
        save(handoff, {'task': self.spec()}); save(request, {'spec': self.spec()})
        with patch.dict(os.environ, OPDEV_HANDOFF=str(handoff), OPDEV_REQUEST=str(request)), \
                patch('opdev.thirdparty_stage.main', return_value=0) as route, \
                patch('subprocess.run', side_effect=AssertionError('native command invoked')):
            self.assertEqual(skill_stage.main(), 0)
            route.assert_called_once()

    def test_actual_host_worker_uses_thirdparty_command(self):
        spec = self.spec(); task = {'id': spec['id'], 'stage': 'analyze', 'revision': 0,
                                   'commit_sha': None, 'artifact': None, 'spec': json.dumps(spec)}
        directory = self.root / 'attempt'; directory.mkdir()
        cfg = dict(self.config, skill='/unused/skill')
        request = {'config': cfg, 'task': task, 'spec': spec, 'directory': str(directory),
                   'device': None, 'lock_fds': [], 'id': 'attempt'}
        save(directory / 'request.json', request)
        def run(argv, cwd, env, *args):
            self.assertEqual(argv[-1], 'opdev.thirdparty_stage')
            h = json.loads(Path(env['OPDEV_HANDOFF']).read_text())
            self.assertEqual(Path(h['operator_task_json']).name, 'thirdparty-plan.json')
            save(env['OPDEV_RESULT'], {'status': 'blocked', 'failure_kind': 'environment',
                                     'summary': 'structural fixture, no model or NPU executed'})
            return 0
        with patch('opdev.worker.run', side_effect=run), \
                patch('opdev.worker.prepare_submodules') as dependencies:
            outcome = thirdparty_worker.execute(request)
        dependencies.assert_called_once_with(cfg, self.repo)
        self.assertEqual(outcome['status'], 'blocked')
        self.assertFalse((self.state / 'tasks' / spec['id'] / 'task.json').exists())

    def test_host_creates_one_operator_commit_without_pta_wording(self):
        spec = self.spec()
        (self.repo / 'value.py').write_text('VALUE = 42\n')
        plan = self.root / 'thirdparty-plan.json'; save(plan, {'scope': {'value.py': 'operator change'}})
        sha = commit_development(self.repo, {}, spec, plan)
        self.assertEqual(len(git(self.repo, 'rev-list', self.base + '..' + sha).splitlines()), 1)
        self.assertNotIn('PTA', git(self.repo, 'log', '-1', '--format=%s'))

    def test_timeout_does_not_reuse_a_passing_or_partial_agent_receipt(self):
        spec = self.spec(); directory = self.root / 'timeout-attempt'; directory.mkdir()
        task = {'id': spec['id'], 'stage': 'analyze', 'revision': 0,
                'commit_sha': None, 'artifact': None, 'spec': json.dumps(spec)}
        request = {'config': dict(self.config, skill='/unused'), 'task': task, 'spec': spec,
                   'directory': str(directory), 'device': None, 'lock_fds': [], 'id': 'timeout'}
        save(directory / 'request.json', request)
        receipts = [json.dumps({'status': 'passed', 'failure_kind': 'review_material',
                                'summary': 'not host accepted'}), '{"status":']
        for receipt in receipts:
            def run(argv, cwd, env, *args):
                Path(env['OPDEV_RESULT']).write_text(receipt)
                return 124
            with patch('opdev.worker.run', side_effect=run), \
                    patch('opdev.thirdparty_worker.stop_timed_out_session',
                          return_value={'verified_idle': True}) as cleanup:
                outcome = thirdparty_worker.execute(request)
            cleanup.assert_called_once_with(request)
            self.assertEqual(outcome['status'], 'failed')
            self.assertEqual(outcome['failure_kind'], 'agent_timeout')
            self.assertIn('host deadline', outcome['summary'])
        scheduler = Scheduler(self.config); self.addCleanup(scheduler.db.close)
        with scheduler.db: submit(scheduler.db, spec)
        self.finish(scheduler, spec, 'analyze', outcome)
        row = scheduler.db.execute('SELECT stage,status FROM tasks WHERE id=?', (spec['id'],)).fetchone()
        self.assertEqual(tuple(row), ('analyze', 'blocked'))

    def test_timeout_interrupt_verifies_the_exact_remote_session_is_idle(self):
        directory = self.root / 'timeout'; directory.mkdir()
        spec = self.spec(); binding = self.root / 'agent-session.json'
        sid = 'ses_timeout_original'
        save(binding, {'task': spec['id'], 'worktree': spec['worktree'], 'kind': 'opencode',
                       'session_id': sid, 'settings': {'executable': 'opencode'}})
        request = {'directory': str(directory), 'config': {}, 'task': {'stage': 'develop'},
                   'session_file': str(binding), 'spec': spec}
        outputs = ['{"interrupted":true}', json.dumps({'data': {'id': sid, 'time': {'busy': 2, 'idle': 1}}}),
                   json.dumps({'data': {'id': sid, 'time': {'busy': 2, 'idle': 3}}})]
        with patch('opdev.thirdparty_worker.subprocess.run',
                   side_effect=[SimpleNamespace(returncode=0, stdout=s) for s in outputs]) as api, \
                patch('opdev.thirdparty_worker.time.sleep'):
            record = thirdparty_worker.stop_timed_out_session(request)
        self.assertTrue(record['verified_idle'])
        self.assertEqual(api.call_count, 3)
        self.assertTrue(all('sessionID=' + sid in call.args[0] for call in api.call_args_list))
        self.assertEqual(json.loads((directory / 'timeout-session.json').read_text()), record)

    def test_review_timeout_stops_the_fresh_reviewer_not_the_developer(self):
        directory = self.root / 'review-timeout'; directory.mkdir()
        sid = 'ses_fresh_reviewer'
        (directory / 'opencode.log').write_text(json.dumps({'sessionID': sid}) + '\n')
        binding = self.root / 'developer.json'
        save(binding, {'task': self.spec()['id'], 'worktree': str(self.repo), 'kind': 'opencode',
                       'session_id': 'ses_developer'})
        request = {'directory': str(directory), 'config': {'agent': {'kind': 'opencode'}},
                   'task': {'stage': 'review'}, 'session_file': str(binding), 'spec': self.spec()}
        outputs = ['{"interrupted":true}', json.dumps({'data': {'id': sid, 'time': {'busy': 2, 'idle': 3}}})]
        with patch('opdev.thirdparty_worker.subprocess.run',
                   side_effect=[SimpleNamespace(returncode=0, stdout=s) for s in outputs]) as api:
            record = thirdparty_worker.stop_timed_out_session(request)
        self.assertTrue(record['verified_idle'])
        self.assertTrue(all('sessionID=' + sid in call.args[0] for call in api.call_args_list))

    def test_timeout_cannot_confirm_idle_on_a_different_session(self):
        directory = self.root / 'wrong-session'; directory.mkdir()
        sid = 'ses_actual_reviewer'
        (directory / 'opencode.log').write_text(json.dumps({'sessionID': sid}) + '\n')
        request = {'directory': str(directory), 'config': {'agent': {'kind': 'opencode'}},
                   'task': {'stage': 'review'}, 'spec': self.spec()}
        outputs = ['{"interrupted":true}', json.dumps({'data': {'id': 'ses_unrelated', 'time': {'idle': 3}}})]
        with patch('opdev.thirdparty_worker.subprocess.run',
                   side_effect=[SimpleNamespace(returncode=0, stdout=s) for s in outputs]):
            record = thirdparty_worker.stop_timed_out_session(request)
        self.assertFalse(record['verified_idle'])
        self.assertIn('different session', record['error'])

    def test_timeout_missing_timing_does_not_prove_remote_idle(self):
        directory = self.root / 'missing-timing'; directory.mkdir()
        sid = 'ses_missing_timing'
        (directory / 'opencode.log').write_text(json.dumps({'sessionID': sid}) + '\n')
        request = {'directory': str(directory), 'config': {'agent': {'kind': 'opencode'}},
                   'task': {'stage': 'review'}, 'spec': self.spec()}
        outputs = ['{"interrupted":true}', json.dumps({'data': {'id': sid}})]
        with patch('opdev.thirdparty_worker.subprocess.run',
                   side_effect=[SimpleNamespace(returncode=0, stdout=s) for s in outputs]):
            record = thirdparty_worker.stop_timed_out_session(request)
        self.assertFalse(record['verified_idle'])
        self.assertIn('no execution timing', record['error'])

    def finish(self, scheduler, spec, stage, result):
        db = scheduler.db
        attempt = {'id': spec['id'] + '-' + stage, 'task_id': spec['id'], 'stage': stage, 'revision': 0}
        with db:
            db.execute("UPDATE tasks SET stage=?,status='running',commit_sha=? WHERE id=?",
                       (stage, self.base, spec['id']))
            db.execute('INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) '
                       'VALUES(?,?,?,?,?,?,?,?)', (attempt['id'], spec['id'], stage, 0, 'running',
                                                 time.time(), '[]', '/unused/log'))
        scheduler.complete(attempt, result)

    def test_scheduler_advances_thirdparty_analyze_to_develop(self):
        cfg = dict(self.config, stages=dict(self.config['stages'], admit={}))
        scheduler = Scheduler(cfg); self.addCleanup(scheduler.db.close)
        spec = self.spec()
        with scheduler.db: submit(scheduler.db, spec)
        self.finish(scheduler, spec, 'analyze', {'status': 'passed', 'summary': 'structural stage fixture'})
        row = scheduler.db.execute('SELECT stage,status FROM tasks WHERE id=?', (spec['id'],)).fetchone()
        self.assertEqual(tuple(row), ('develop', 'queued'))

    def test_one_lane_one_slot_can_release_two_operator_results(self):
        slot = str(self.root / 'slot')
        cfg = dict(self.config, scheduling='owned_sessions', build_mode='slots',
                   agent_slots=1, build_slots=[slot])
        scheduler = Scheduler(cfg)
        self.addCleanup(scheduler.db.close); self.addCleanup(scheduler.ownership.close)
        for name in ('first', 'second'):
            spec = self.spec(name)
            with scheduler.db: submit(scheduler.db, spec)
            row = dict(scheduler.db.execute('SELECT * FROM tasks WHERE id=?', (name,)).fetchone())
            self.assertEqual(scheduler.ownership.lane(row), 0)
            scheduler.ownership.bind(name, 0)
            self.assertIn(slot, scheduler.ownership.slots(dict(row, stage='build')))
            self.assertTrue(scheduler.ownership.acquire_slot(name, slot))
            scheduler.ownership.reserve(name, slot)
            self.finish(scheduler, spec, 'deliver', {'status': 'passed', 'summary': 'local ready fixture'})
            self.assertEqual(scheduler.db.execute('SELECT status FROM tasks WHERE id=?', (name,)).fetchone()[0],
                             'awaiting_release')
            self.assertIsNone(scheduler.ownership.binding(name)['lease_slot'])
            self.assertEqual(scheduler.ownership.binding(name)['last_slot'], slot)

    def test_missing_numerical_or_pytest_evidence_cannot_pass(self):
        from opdev.thirdparty_test import pytest_checks, paired_checks
        path = self.root / 'empty.xml'; path.write_text('<testsuite/>')
        with self.assertRaises(thirdparty.ThirdpartyError): pytest_checks(path)
        with self.assertRaises(thirdparty.ThirdpartyError):
            paired_checks(self.root, {'atk': 1}, '/unused', self.repo, 'fla_npu.example', {},
                          {'logical': 0, 'physical': 1})

    def test_append_policy_never_claims_remote_delivery(self):
        note = thirdparty.local_ready(self.root, self.spec(), self.base, ['value.py'], 'test', 'review')
        self.assertFalse(note['pushed'])
        self.assertFalse(note['new_pr_allowed'])
        self.assertEqual(note['status'], 'local_ready')

    def test_recovery_does_not_enter_native_admission_or_test_assets(self):
        from opdev.lifecycle import recovery_stage
        task = {'spec': json.dumps(self.spec()), 'stage': 'check'}
        self.assertEqual(recovery_stage(task, {'failure_kind': 'test_assets'}), 'develop')
        task['stage'] = 'analyze'
        self.assertEqual(recovery_stage(task, {'failure_kind': 'build_config'}), 'analyze')
        with self.assertRaisesRegex(ValueError, 'no native triage'):
            recovery_stage(task, {'failure_kind': 'unclassified'})

    def test_frozen_overlay_exposes_only_a_safe_adapter_alias(self):
        from opdev import thirdparty_build
        package = self.repo / 'mindspore/python/mindspore'
        (package / 'msa_thirdparty').mkdir(parents=True)
        (package / 'msadapter').mkdir()
        for name in ('__init__.py', '_extension.py'):
            (package / 'msa_thirdparty' / name).write_text('# loader fixture\n')
        (package / 'msadapter/__init__.py').write_text('# adapter fixture\n')
        (package / 'contextvars.py').write_text('raise RuntimeError("stdlib shadowed")\n')
        sdk = self.root / 'sdk.py'; sdk.write_text('# sdk fixture\n')
        lib = self.root / 'core.so'; lib.write_bytes(b'protocol-only core fixture')
        bridge = self.root / '_ms_ops.cpython-test.so'; bridge.write_bytes(b'protocol-only bridge fixture')
        task = {'id': 'fixture', 'revision': 0, 'commit_sha': self.base}
        core = {'path': str(sdk), 'sha256': digest(sdk), 'version': 'fixture',
                'libraries': [{'path': str(lib), 'sha256': digest(lib)}]}
        artifact, manifest = thirdparty_build.freeze(self.config, task, self.spec(), {'id': 'fixture'},
                                                     [bridge], core, {'scope': 'layout test only'})
        thirdparty_build.verify(artifact, task, self.spec())
        aliases = Path(artifact) / manifest['overlay']['adapter_path']
        self.assertEqual([p.name for p in aliases.iterdir()], ['msadapter'])
        self.assertEqual((aliases / 'msadapter').resolve(), (package / 'msadapter').resolve())
        self.assertTrue((Path(artifact) / manifest['overlay']['mindspore_path']).is_dir())
        # The source package's same-named stdlib file must not be exposed.
        from importlib.machinery import PathFinder
        self.assertIsNone(PathFinder.find_spec('contextvars', [str(aliases)]))

    def test_readonly_worker_rejects_untracked_implementation(self):
        spec = self.spec(); directory = self.root / 'attempt'; directory.mkdir()
        task = {'id': spec['id'], 'stage': 'analyze', 'revision': 0,
                'commit_sha': None, 'artifact': None, 'spec': json.dumps(spec)}
        request = {'config': dict(self.config, skill='/unused'), 'task': task, 'spec': spec,
                   'directory': str(directory), 'device': None, 'lock_fds': [], 'id': 'attempt'}
        save(directory / 'request.json', request)
        def run(argv, cwd, env, *args):
            (self.repo / 'untracked_impl.py').write_text('VALUE=1\n')
            save(env['OPDEV_RESULT'], {'status': 'blocked', 'summary': 'fixture'})
            return 0
        with patch('opdev.worker.run', side_effect=run), \
                self.assertRaisesRegex(thirdparty.ThirdpartyError, 'untracked source'):
            thirdparty_worker.execute(request)

    def test_passing_pytest_cannot_use_an_upstream_only_dut(self):
        from opdev.thirdparty_test import pytest_runtime
        upstream = self.root / 'upstream.py'; upstream.write_text('# real upstream fixture\n')
        report = self.root / 'runtime.json'
        save(report, {'api': str(upstream), 'api_sha256': digest(upstream)})
        with self.assertRaisesRegex(thirdparty.ThirdpartyError, 'MSAdapter library API'):
            pytest_runtime(report, self.spec(), '/unused', {}, 'contract')

    def test_valid_thirdparty_submit_requires_pinned_engine(self):
        path = self.root / 'tasks.yaml'; path.write_text(yaml.safe_dump({'tasks': [self.spec()]}))
        cfg = dict(self.config, sources={'fla_npu': {'repo': str(self.repo), 'commit': self.base}})
        self.assertEqual(config.tasks(path, cfg)[0]['task_kind'], 'thirdparty')
        cfg['input_hashes'] = {}
        with self.assertRaisesRegex(thirdparty.ThirdpartyError, 'not pinned'):
            config.tasks(path, cfg)

    def test_native_retry_cannot_reclassify_a_thirdparty_task(self):
        from argparse import Namespace
        from opdev.cli import guard_native_task_command
        from opdev.store import connect
        db = connect(self.state)
        with db: submit(db, self.spec())
        db.close()
        with self.assertRaisesRegex(ValueError, 'native-only task command'):
            guard_native_task_command(self.config, Namespace(command='retry-test-source', task='third'))
        guard_native_task_command(self.config, Namespace(command='recover', task='third'))

    def test_approved_dependency_prefix_is_not_operator_scope(self):
        (self.repo / 'dependency.py').write_text('# another authorized operator\n')
        git(self.repo, 'add', 'dependency.py'); git(self.repo, 'commit', '-qm', 'dependency')
        parent = git(self.repo, 'rev-parse', 'HEAD')
        spec = self.spec(); spec['commit_policy'] = {'expected_count': 2, 'prefix': [parent]}
        (self.repo / 'value.py').write_text('VALUE=2\n')
        plan = self.root / 'thirdparty-plan.json'; save(plan, {'scope': {'value.py': 'this operator'}})
        commit = commit_development(self.repo, {}, spec, plan)
        self.assertEqual(thirdparty_stage.operator_files(spec, self.repo, commit), ['value.py'])
        self.assertEqual(git(self.repo, 'rev-parse', 'HEAD^'), parent)

    def test_static_check_executes_the_real_scope_loop(self):
        spec = self.spec()
        name = 'tests/msadapter/st/thirdparty/fla_npu/test_example.py'
        path = self.repo / name; path.parent.mkdir(parents=True); path.write_text('VALUE=1\n')
        git(self.repo, 'add', name); git(self.repo, 'commit', '-qm', 'operator fixture')
        commit = git(self.repo, 'rev-parse', 'HEAD')
        root = self.root / 'record'; root.mkdir()
        save(root / 'thirdparty-plan.json', {'task_kind': 'thirdparty', 'review_mode': 'manual_thirdparty',
                                            'scope': {name: 'operator fixture'}})
        with patch('opdev.thirdparty_stage.validate'):
            result = thirdparty_stage.check(self.config, {'commit_sha': commit}, spec,
                                             {'operator_task_json': str(root/'thirdparty-plan.json'), 'task': spec})
        self.assertEqual(result['status'], 'passed')

    def test_execution_identity_tracks_scope_and_external_files_not_notes(self):
        path = self.root / 'runner.py'; path.write_text('VALUE=1\n')
        plan = {'notes': 'first prose', 'test': {'categories': [{'inputs': [{'path': str(path)}],
                                                               'expected_groups': {'atk': 1}}]}}
        first = thirdparty.execution_fingerprint(plan, 'test')
        plan['notes'] = 'wording only'
        self.assertEqual(first, thirdparty.execution_fingerprint(plan, 'test'))
        plan['test']['categories'][0]['expected_groups']['atk'] = 2
        self.assertNotEqual(first, thirdparty.execution_fingerprint(plan, 'test'))
        scoped = thirdparty.execution_fingerprint(plan, 'test')
        path.write_text('VALUE=2\n')
        self.assertNotEqual(scoped, thirdparty.execution_fingerprint(plan, 'test'))


    def test_bridge_cache_survives_attempt_changes_and_requires_real_launcher(self):
        from opdev import thirdparty_build
        spec = self.spec(); task = {'id': spec['id'], 'revision': 0, 'commit_sha': self.base}
        first = thirdparty_build._values(self.config, task, spec,
                                        {'directory': str(self.root / 'attempt1'), 'build_slot': str(self.repo)})
        second = thirdparty_build._values(self.config, task, spec,
                                         {'directory': str(self.root / 'attempt2'), 'build_slot': str(self.repo)})
        self.assertEqual(first['build_cache'], second['build_cache'])
        self.assertNotEqual(first['bridge'], second['bridge'])
        cfg = dict(self.config, machine_build={'ccache': {'enabled': True, 'executable': '/usr/bin/true',
                                                        'config_file': '/fixture/ccache.conf'}})
        env = thirdparty_build.build_environment(cfg, first)
        self.assertEqual(env['CCACHE_BASEDIR'], str(self.repo.resolve()))
        path = Path(first['build_cache']); path.mkdir(parents=True)
        cache = path / 'CMakeCache.txt'
        cache.write_text('WORKTREE:PATH=' + str(self.repo) + '\n')
        with self.assertRaisesRegex(thirdparty.ThirdpartyError, 'ccache launcher'):
            thirdparty_build.verify_cache(first, env)
        cache.write_text('WORKTREE:PATH=' + str(self.repo) + '\nCMAKE_CXX_COMPILER_LAUNCHER:STRING=/usr/bin/true\n')
        self.assertEqual(thirdparty_build.verify_cache(first, env)['directory'], first['build_cache'])
        cache.write_text('WORKTREE:PATH=/wrong/source\nCMAKE_CXX_COMPILER_LAUNCHER:STRING=/usr/bin/true\n')
        with self.assertRaisesRegex(thirdparty.ThirdpartyError, 'reserved fixed slot'):
            thirdparty_build.verify_cache(first, env)

    def test_interrupted_submodule_checkout_is_restored_to_the_pinned_commit(self):
        from opdev import worker
        (self.repo / '.gitmodules').write_text('# dependency preparation fixture\n')
        cfg = dict(self.config, build_mode='slots')
        with patch('opdev.worker.git', return_value='+abcdef metadef (heads/master)\n'), \
                patch('opdev.worker.subprocess.run') as command:
            worker.prepare_submodules(cfg, self.repo)
        command.assert_called_once_with(['git', '-C', str(self.repo), 'submodule', 'update', '--init',
                                         'metadef', 'dvm'], check=True)


if __name__ == '__main__':
    unittest.main()
