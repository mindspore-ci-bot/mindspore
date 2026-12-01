"""Failed receipts must route to repair without becoming acceptance evidence."""
import json
from pathlib import Path
import tempfile
import time
import unittest

from opdev.agent import SCHEMA, context_text
from opdev.failure import FAILURE_KINDS, blocking_resolution, classify
from opdev.scheduler import Scheduler
from opdev.store import submit
from opdev.workflow_cli import progress


class BlockingPolicy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = {'state': str(self.root), 'max_repairs': 2,
                       'max_analysis_retries': 2, 'max_review_retries': 2,
                       'stages': {'triage': {}}}
        self.scheduler = Scheduler(self.config)
        self.addCleanup(self.scheduler.db.close)
        with self.scheduler.db:
            submit(self.scheduler.db, {'id': 'op', 'operator': 'mint.op',
                                      'mode': 'repair', 'worktree': str(self.root / 'worktree')})
            self.scheduler.db.execute("UPDATE tasks SET commit_sha='source',artifact='frozen' WHERE id='op'")
        self.serial = 0

    def complete(self, stage, result):
        self.serial += 1
        attempt = {'id': 'a' + str(self.serial), 'task_id': 'op', 'stage': stage, 'revision': 0}
        with self.scheduler.db:
            self.scheduler.db.execute("UPDATE tasks SET stage=?,status='running' WHERE id='op'", (stage,))
            self.scheduler.db.execute(
                'INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log) VALUES(?,?,?,?,?,?,?,?)',
                (attempt['id'], 'op', stage, 0, 'running', time.time(), '[]', 'fixture.log'))
        self.scheduler.complete(attempt, result)
        self.assertEqual(json.loads(self.scheduler.db.execute(
            'SELECT result FROM attempts WHERE id=?', (attempt['id'],)).fetchone()[0]), result)
        return dict(self.scheduler.db.execute("SELECT * FROM tasks WHERE id='op'").fetchone())

    def failure(self, kind, status='blocked', **kwargs):
        return dict(status=status, failure_kind=kind, summary='exact failed boundary', evidence=[], **kwargs)

    def test_blocked_implementation_is_repaired_and_original_receipt_stays_blocked(self):
        task = self.complete('test', self.failure('implementation'))
        self.assertEqual((task['stage'], task['status'], task['repairs']), ('develop', 'queued', 1))
        self.assertEqual((task['artifact'], task['commit_sha'], task['revision']), ('frozen', 'source', 0))
        self.assertEqual(self.scheduler.db.execute('SELECT state FROM attempts').fetchone()[0], 'blocked')

    def test_develop_failure_uses_the_same_bounded_repair_loop(self):
        self.complete('develop', self.failure('implementation'))
        self.complete('develop', self.failure('implementation', 'failed'))
        task = self.complete('develop', self.failure('implementation'))
        error = json.loads(task['last_error'])
        self.assertEqual((task['status'], task['repairs']), ('blocked', 2))
        self.assertTrue(error['resolution']['retry_exhausted'])

    def test_code_repair_keeps_the_existing_owner_and_build_slot(self):
        from opdev.ownership import Ownership
        from opdev.util import lock, resource_path
        self.config.update(scheduling='owned_sessions', agent_slots=1,
                           locks=str(self.root / 'locks'), build_slots=[str(self.root / 'slot')])
        ownership = Ownership(self.config, self.scheduler.db)
        self.scheduler.ownership = ownership
        self.addCleanup(ownership.close)
        with self.scheduler.db:
            ownership.bind('op', 0)
            self.assertTrue(ownership.acquire_slot('op', str(self.root / 'slot')))
            ownership.reserve('op', str(self.root / 'slot'))
        task = self.complete('test', self.failure('implementation'))
        self.assertEqual((task['stage'], task['status']), ('develop', 'queued'))
        self.assertEqual(ownership.binding('op')['lease_slot'], str(self.root / 'slot'))
        self.assertIsNone(lock(resource_path(self.config['locks'], 'build:' + str(self.root / 'slot'))))

    def test_blocked_material_retries_are_bounded_without_build_invalidation(self):
        for i in range(3):
            task = self.complete('review', self.failure('review_material'))
            self.assertEqual(task['status'], 'queued' if i < 2 else 'blocked')
            self.assertEqual((task['stage'], task['artifact'], task['repairs']), ('review', 'frozen', 0))
        self.assertTrue(json.loads(task['last_error'])['resolution']['retry_exhausted'])

    def test_material_cap_includes_failed_delivery_and_ignores_provider_errors(self):
        self.complete('review', self.failure('agent_transport'))
        self.complete('review', self.failure('agent_transport'))
        task = self.complete('deliver', self.failure('review_material'))
        self.assertEqual((task['status'], task['stage']), ('queued', 'review'))
        self.complete('review', self.failure('review_material', 'failed'))
        task = self.complete('deliver', self.failure('review_material'))
        self.assertEqual(task['status'], 'blocked')

    def test_unknown_test_failure_enters_diagnosis_but_never_passes(self):
        task = self.complete('test', self.failure('unclassified'))
        self.assertEqual((task['stage'], task['status']), ('triage', 'queued'))
        task = self.complete('triage', self.failure('review_material', 'passed'))
        error = json.loads(task['last_error'])
        self.assertEqual(task['status'], 'blocked')
        self.assertEqual(error['failed_stage'], 'test')
        self.assertEqual(error['resolution']['recover_to'], 'review')

    def test_explicit_core_failure_does_not_run_redundant_triage(self):
        task = self.complete('test', self.failure('shared_mechanism', mechanism_scope='core'))
        self.assertEqual((task['stage'], task['status']), ('test', 'blocked'))

    def test_external_blockers_have_action_and_do_not_spend_operator_repairs(self):
        expected = {'agent_transport': 'review', 'agent_timeout': 'review',
                    'delivery': 'deliver', 'environment': 'review',
                    'test_assets': 'test_assets', 'test_adapter': 'test',
                    'test_framework': 'test', 'acceptance_validator': 'review',
                    'runtime_origin': 'test', 'build_config': 'build', 'artifact_freeze': 'build'}
        for kind, recovery in expected.items():
            with self.subTest(kind=kind):
                task = self.complete('review', self.failure(kind))
                error = json.loads(task['last_error'])
                self.assertEqual((task['status'], task['repairs'], task['artifact']), ('blocked', 0, 'frozen'))
                self.assertEqual(error['resolution']['recover_to'], recovery)
                view = progress(self.config, self.scheduler.db)
                self.assertEqual(view['primary_actions'][0]['task'], 'op')
                self.assertEqual(view['tasks'][0]['resolution']['recover_to'], recovery)

    def test_delivery_issue_recovery_keeps_its_exact_phase(self):
        task = self.complete('review', self.failure('delivery', phase='issue'))
        self.assertEqual(json.loads(task['last_error'])['resolution']['recover_to'], 'review')

    def test_historical_blockers_are_visible_without_rewriting_state(self):
        original = json.dumps({'failure_kind': 'environment', 'failed_stage': 'admit'})
        with self.scheduler.db:
            self.scheduler.db.execute("UPDATE tasks SET stage='triage',status='blocked',last_error=? WHERE id='op'", (original,))
        view = progress(self.config, self.scheduler.db)
        self.assertEqual(view['tasks'][0]['resolution']['recover_to'], 'admit')
        self.assertEqual(self.scheduler.db.execute('SELECT last_error FROM tasks').fetchone()[0], original)

    def test_model_and_host_use_the_same_failure_vocabulary(self):
        self.assertEqual(SCHEMA['properties']['failure_kind']['enum'], list(FAILURE_KINDS))
        for kind in ('test_framework', 'acceptance_validator', 'artifact_freeze'):
            self.assertIn(kind, SCHEMA['properties']['failure_kind']['enum'])
        prompt = context_text({'workflow_v2': True, 'stage': 'develop'})
        self.assertIn('source_only', prompt)
        self.assertIn('failed/implementation', prompt)

    def test_standalone_parity_import_failure_is_an_adapter_error(self):
        (self.root / 'process.log').write_text("ModuleNotFoundError: No module named 'pta_parity'")
        self.assertEqual(classify({}, self.root), 'test_adapter')

    def test_unknown_boundaries_have_no_implicit_development_recovery(self):
        resolution = blocking_resolution({'stage': 'test'}, {'failure_kind': 'unclassified'})
        self.assertIsNone(resolution['recover_to'])


class SkillUpgrade(unittest.TestCase):
    def setUp(self):
        from opdev.store import connect
        from opdev.util import digest, save
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / 'state'
        self.old = self.root / 'old-skill'
        self.old.mkdir()
        self.new = self.root / 'new-skill'
        (self.new / 'scripts').mkdir(parents=True)
        (self.new / 'SKILL.md').write_text('current rules')
        (self.new / 'scripts/operator_task.py').write_text('# current checker')
        db = connect(self.state)
        with db:
            submit(db, {'id': 'old', 'operator': 'mint.op', 'mode': 'repair'})
        db.close()
        self.config = {'state': str(self.state), 'skill': str(self.old),
                       'input_hashes': {str(p.resolve()): digest(p)
                                        for p in Path(__file__).parents[1].joinpath('opdev').glob('*.py')}}
        self.config['input_hashes'][str(self.old / 'SKILL.md')] = 'old-digest'
        save(self.state / 'config.json', self.config)
        self.original = (self.state / 'config.json').read_bytes()

    def test_explicit_rename_retires_only_old_skill_and_preserves_task_state(self):
        import sqlite3
        from opdev.cli import upgrade_engine
        db = sqlite3.connect(self.state / 'state.sqlite')
        before = db.execute('SELECT * FROM tasks').fetchall()
        preview = upgrade_engine(self.config, 'reviewed rename', skill=self.new, dry_run=True)
        self.assertEqual((self.state / 'config.json').read_bytes(), self.original)
        self.assertFalse((self.state / 'upgrades').exists())
        self.assertIn(str(self.old / 'SKILL.md'), preview['removed'])
        result = upgrade_engine(self.config, 'reviewed rename', skill=self.new)
        current = json.loads((self.state / 'config.json').read_text())
        self.assertEqual(current['skill'], str(self.new))
        self.assertNotIn(str(self.old / 'SKILL.md'), current['input_hashes'])
        self.assertIn(str(self.new / 'scripts/operator_task.py'), current['input_hashes'])
        self.assertEqual(db.execute('SELECT * FROM tasks').fetchall(), before)
        db.close()
        backup = Path(result['backup'])
        self.assertEqual((backup / 'config.json').read_bytes(), self.original)
        with sqlite3.connect(backup / 'state.sqlite') as saved:
            self.assertEqual(saved.execute('SELECT * FROM tasks').fetchall(), before)
        self.assertFalse(result['tasks_resumed'])

    def test_missing_legacy_skill_does_not_silently_disappear_without_explicit_option(self):
        from opdev.cli import upgrade_engine
        with self.assertRaisesRegex(ValueError, 'explicitly replace'):
            upgrade_engine(self.config, 'not yet approved')
        self.assertEqual((self.state / 'config.json').read_bytes(), self.original)

    def test_arbitrary_non_skill_missing_inputs_cannot_be_erased_by_skill_upgrade(self):
        from opdev.cli import upgrade_engine
        self.config['input_hashes'][str(self.root / 'missing-runner.py')] = 'missing'
        with self.assertRaisesRegex(ValueError, 'pinned inputs missing'):
            upgrade_engine(self.config, 'rename only', skill=self.new)
        self.assertEqual((self.state / 'config.json').read_bytes(), self.original)

    def test_incomplete_skill_cannot_be_installed(self):
        from opdev.cli import upgrade_engine
        with self.assertRaisesRegex(ValueError, 'requires SKILL.md'):
            upgrade_engine(self.config, 'invalid install', skill=self.old)


class PrimaryFormatReview(unittest.TestCase):
    setUp = BlockingPolicy.setUp

    def prepare(self):
        from opdev.util import save
        self.config.update(primary_review_scope='pr_issue_format', workflow_v2=True)
        root = self.root / 'tasks/op'
        root.mkdir(parents=True)
        (root / 'pr.md').write_text('Chinese PR body in repository template')
        (root / 'issue.md').write_text('Feature Issue body')
        report = self.root / 'primary-format-review.md'
        report.write_text('PR and Issue format checked against operator skill; existing test report referenced.')
        manifest = self.root / 'artifact/manifest.json'
        save(manifest, {'files': {}})
        with self.scheduler.db:
            self.scheduler.db.execute("UPDATE tasks SET artifact=?,stage='final_review',status='awaiting_review' WHERE id='op'", (str(manifest.parent),))
            for stage in ('test', 'review'):
                self.scheduler.db.execute(
                    'INSERT INTO attempts(id,task_id,stage,revision,state,started,resources,log,result) VALUES(?,?,?,?,?,?,?,?,?)',
                    (stage, 'op', stage, 0, 'passed', time.time(), '[]', 'fixture.log', '{}'))
        return root, report

    def test_format_packet_and_approval_do_not_dispatch_or_rerun_tests(self):
        from unittest.mock import patch
        from opdev.review import prepare_packet, decide, verify_approval
        root, report = self.prepare()
        with patch('opdev.review.git', return_value='source'), \
                patch('opdev.lifecycle.latest_valid', side_effect=lambda db, cfg, task, stage: stage):
            packet = prepare_packet(self.config, self.scheduler.db, 'op')
            self.assertEqual(packet['review']['scope'], 'pr_issue_format')
            self.assertEqual(set(packet['review']['documents']), {'pr.md', 'issue.md'})
            before = self.scheduler.db.execute('SELECT count(*) FROM attempts').fetchone()[0]
            result = decide(self.config, self.scheduler.db, 'op', 'approve', report, 'format checked')
            self.assertEqual(result['stage'], 'deliver')
            self.assertEqual(self.scheduler.db.execute('SELECT count(*) FROM attempts').fetchone()[0], before)
            verify_approval(self.config, 'op')
        approval = json.loads((root / 'primary-review-approval.json').read_text())
        self.assertEqual(approval['review_scope'], 'pr_issue_format')

    def test_wording_changes_return_only_to_review_and_preserve_artifact(self):
        from unittest.mock import patch
        from opdev.review import prepare_packet, decide
        root, report = self.prepare()
        with patch('opdev.review.git', return_value='source'), \
                patch('opdev.lifecycle.latest_valid', side_effect=lambda db, cfg, task, stage: stage):
            prepare_packet(self.config, self.scheduler.db, 'op')
            with self.assertRaisesRegex(ValueError, 'not develop'):
                decide(self.config, self.scheduler.db, 'op', 'request-changes', report, 'format', 'develop')
            result = decide(self.config, self.scheduler.db, 'op', 'request-changes', report, 'fix headings')
        self.assertEqual(result['stage'], 'review')
        task = self.scheduler.db.execute('SELECT artifact,repairs FROM tasks').fetchone()
        self.assertEqual((task['artifact'], task['repairs']), (str(self.root / 'artifact'), 0))

    def test_no_primary_implementation_gate_in_format_mode(self):
        from unittest.mock import patch
        from opdev.workflow import needs_design_review
        with patch('opdev.workflow.design_material', side_effect=AssertionError('must not start implementation review')):
            self.assertFalse(needs_design_review({'primary_review_scope': 'pr_issue_format'}, {}))

    def test_format_mode_still_rejects_stale_execution_evidence(self):
        from unittest.mock import patch
        from opdev.review import prepare_packet
        self.prepare()
        with patch('opdev.review.git', return_value='changed-source'):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                prepare_packet(self.config, self.scheduler.db, 'op')

    def test_machine_profile_preserves_explicit_primary_scope(self):
        import yaml
        from tests.test_machine_config import MachineConfig
        from opdev import config, machine
        fixture = MachineConfig('test_export_omits_captured_path_and_snapshots')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.profile['review'] = {'primary_scope': 'pr_issue_format'}
        fixture.write()
        compiled = config.load(fixture.path)
        self.assertEqual(compiled['primary_review_scope'], 'pr_issue_format')
        self.assertEqual(machine.export_profile(compiled)['review']['primary_scope'], 'pr_issue_format')
        fixture.profile['review']['primary_scope'] = 'silently_skip_tests'
        fixture.write()
        with self.assertRaisesRegex(ValueError, 'review.primary_scope'):
            config.load(fixture.path)
