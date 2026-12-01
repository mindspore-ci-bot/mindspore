import json
import os
from pathlib import Path
import tempfile
import unittest

from opdev import delivery, facts
from opdev.util import digest, git, save


SKILL = Path(os.environ['OPDEV_OPERATOR_SKILL']).expanduser() if os.environ.get('OPDEV_OPERATOR_SKILL') else Path(__file__).resolve().parents[4] / 'ms-operator-dev'
TEMPLATE = '''**What type of PR is this?**
/kind <label>
----
**What does this PR do / why do we need it**:
----
**Which issue(s) this PR fixes**:
Fixes #
----
**Test Plan and Test result**:
----
**Self-checklist**:
- [ ] **设计**：设计评审
- [ ] **测试**：用例覆盖
- [ ] **验证**：验证结果
- [ ] **接口**：接口变更
- [ ] **文档**：文档变更
'''


class Delivery(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_different_count_units_are_never_added(self):
        summary = self.root / 'summary.json'
        save(summary, {'verdict': 'passed', 'effective_checks': 9, 'count_unit': 'passed_methods'})
        categories = [facts.category(json.loads(summary.read_text()), 'pta', summary)]
        save(summary, {'verdict': 'passed', 'effective_checks': 163, 'count_unit': 'passed_tests'})
        categories.append(facts.category(json.loads(summary.read_text()), 'native', summary))
        # Counts are rendered per category; this fixture tests protocol rather than evidence reuse.
        path = facts.publish(self.root, {'id': 'op'}, categories)
        result = json.loads(path.read_text())
        self.assertEqual(result['schema'], 2)
        self.assertNotIn('effective_checks', result)
        self.assertEqual([c['count_unit'] for c in result['categories']], ['passed_methods', 'passed_tests'])

    def test_legacy_report_unit_remains_unknown(self):
        path = self.root / 'legacy.json'
        save(path, {'effective_checks': 52})
        result = facts.category(json.loads(path.read_text()), 'native', path)
        self.assertEqual(result['count_unit'], 'legacy_unspecified')

    def test_critical_error_is_not_masked_by_pr_format_error(self):
        report = {'errors': [
            {'code': 'PR_FORMAT', 'detail': 'missing section', 'failure_kind': 'review_material', 'repair_stage': 'review'},
            {'code': 'ARTIFACT_ORIGIN', 'detail': 'wrong library', 'failure_kind': 'runtime_origin', 'repair_stage': 'test'}]}
        result = delivery.select_failure(report, 'review')
        self.assertEqual((result['failure_kind'], result['repair_stage']), ('runtime_origin', 'test'))
        self.assertEqual(len(result['findings']), 2)
        self.assertEqual(delivery.select_failure({}, 'review')['failure_kind'], 'acceptance_validator')

    def fixture(self):
        repo = self.root / 'repo'
        repo.mkdir()
        for args in [('init', '-q'), ('config', 'user.name', 'Fixture'), ('config', 'user.email', 'f@example.invalid')]:
            git(repo, *args)
        (repo / '.gitcode').mkdir()
        (repo / '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md').write_text(TEMPLATE)
        (repo / 'op.py').write_text('before')
        git(repo, 'add', '.')
        git(repo, 'commit', '-qm', 'base')
        base = git(repo, 'rev-parse', 'HEAD')
        (repo / 'op.py').write_text('after')
        git(repo, 'add', '.')
        git(repo, 'commit', '-qm', 'feat: fixture op')
        junit = self.root / 'native.xml'
        junit.write_text('<testsuite><testcase name="forward" classname="T"/></testsuite>')
        ref = {'path': str(junit), 'sha256': digest(junit)}
        modes = {'status': 'reviewed', 'rows': [
            {'mode': 'PyNative', 'previously_supported': False, 'basis': [ref], 'required': True,
             'requirements': [{'id': 'forward', 'covers': ['changed_behavior'], 'report': ref,
                               'selector': {'kind': 'junit', 'classname': 'T', 'name': 'forward'}}]},
            {'mode': 'KBK', 'previously_supported': False, 'basis': [ref], 'required': False, 'reason': 'new PyNative task'}]}
        task = {'operator': 'mint.fixture', 'mode': 'new', 'repo': str(repo), 'base_commit': base,
                'api_changed': True, 'public_mechanism_status': 'not_required', 'public_mechanism_cases': [],
                'quality': {'execution_modes': modes}, 'docs': {'en': [], 'zh': []},
                'delivery': {'issue': '', 'pr_body': 'pr.md'}}
        plan = {'api': {'after': 'mindspore.mint.fixture(input)', 'pytorch': 'torch.fixture(input)',
                        'official_documentation': 'https://example.invalid/fixture', 'differences': '一致'},
                'delivery': {'functional_differences': 'fixture function', 'implementation': 'fixture native path',
                             'remaining_differences': 'KBK 未验证'}}
        save(self.root / 'task.json', task)
        save(self.root / 'implementation-plan.json', plan)
        summary = self.root / 'summary.json'
        save(summary, {'effective_checks': 1, 'count_unit': 'passed_methods', 'verdict': 'passed'})
        facts.publish(self.root, {'id': 'op', 'commit_sha': git(repo, 'rev-parse', 'HEAD'), 'artifact': 'frozen'},
                      [facts.category(json.loads(summary.read_text()), 'pta', summary)])
        return task

    @unittest.skipUnless((SKILL / 'scripts/paired_results.py').is_file(), 'operator skill is required')
    def test_renderer_uses_template_and_refuses_silent_manual_overwrite(self):
        task = self.fixture()
        body = delivery.render(self.root, SKILL, {'chip': 'A2', 'artifact': 'frozen'})
        self.assertIn('### 1. 算子定义与接口', body)
        self.assertIn('1（passed_methods）', body)
        self.assertIn('| A5 | 未分配 | 未验证 |', body)
        self.assertNotIn('<!--', body)
        self.assertNotIn('全部通过', body)
        import operator_task
        # Simulate only the verified host Issue-link update, preserving all other content.
        task['delivery']['issue'] = '123'
        save(self.root / 'task.json', task)
        (self.root / 'pr.md').write_text(body.replace('Fixes #\n', 'Fixes #123\n'))
        verified_body = delivery.render(self.root, SKILL, {'chip': 'A2'})
        operator_task.validate_pr_body(task, verified_body)
        with (self.root / 'pr.md').open('a') as stream:
            stream.write('manual remote content must survive\n')
        with self.assertRaisesRegex(ValueError, 'edited outside'):
            delivery.render(self.root, SKILL)

    @unittest.skipUnless((SKILL / 'scripts/paired_results.py').is_file(), 'operator skill is required')
    def test_renderer_rejects_changed_original_summary(self):
        self.fixture()
        save(self.root / 'summary.json', {'effective_checks': 999, 'verdict': 'passed'})
        with self.assertRaisesRegex(ValueError, 'report changed'):
            delivery.render(self.root, SKILL)

    @unittest.skipUnless((SKILL / 'scripts/paired_results.py').is_file(), 'operator skill is required')
    def test_v2_implementation_uses_canonical_cause_not_duplicate_summary(self):
        task = self.fixture()
        task['workflow_contract'] = {'material_schema': 2}
        save(self.root / 'task.json', task)
        path = self.root / 'implementation-plan.json'
        plan = json.loads(path.read_text())
        plan['root_cause'] = {'conclusion': 'canonical native infer fix'}
        plan['delivery']['implementation'] = 'stale duplicate must not be used'
        save(path, plan)
        body = delivery.render(self.root, SKILL, {'chip': 'A2'})
        self.assertIn('canonical native infer fix', body)
        self.assertNotIn('stale duplicate', body)


if __name__ == '__main__':
    unittest.main()
