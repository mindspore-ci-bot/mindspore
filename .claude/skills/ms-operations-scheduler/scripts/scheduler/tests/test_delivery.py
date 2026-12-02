import json
import os
from pathlib import Path
import tempfile
import sys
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
        if (SKILL / 'scripts/pr_description.py').is_file():
            # New companion versions require structured materials and original
            # per-case reports. Keep this fixture valid for both supported APIs.
            sys.path.insert(0, str(SKILL / 'scripts'))
            import pr_description
            task['delivery']['issue'] = '123'
            task['tests'] = {kind: {'required': kind == 'native'} for kind in ('pta','atk','native','api')}
            task['tests']['native']['result_report'] = ref
            task['quality'].update(acceptance={'native_junit': ref}, chip_coverage={'validation_chips':['A2']})
            description = {'schema':1, 'route':'native', 'purpose':'新增 fixture 计算接口。',
                'api':{'MindSpore 接口':['mindspore.mint.fixture(input)'],
                       '上游接口':['torch.fixture(input)'], '上游依据':'PyTorch 2.8.0 / torch_npu 2.8.0',
                       '返回值':'返回计算结果', '原地行为':'不修改输入'},
                'implementation':{key:'fixture native path' for key in pr_description.IMPLEMENTATION['native']},
                'differences':[], 'documentation':{key:'不涉及' for key in pr_description.DOCS},
                'environment':{key:'1.0.0' for key in pr_description.ENVIRONMENT['native']},
                'results':[], 'checklist':{'接口':False}}
            for chip in ('A2','A5'):
                for suite in pr_description.SUITES['native']:
                    row={'chip':chip,'suite':suite,'state':'未验证','reason':'fixture 不执行此范围'}
                    if chip == 'A2' and suite == 'MS 原生回归':
                        row={'chip':chip,'suite':suite,'state':'已执行','reports':[{**ref,'format':'junit'}]}
                    description['results'].append(row)
            plan['delivery']['description'] = description
            save(self.root / 'task.json', task)
            save(self.root / 'implementation-plan.json', plan)
        return task

    @unittest.skipUnless((SKILL / 'scripts/paired_results.py').is_file(), 'operator skill is required')
    def test_renderer_uses_template_and_refuses_silent_manual_overwrite(self):
        task = self.fixture()
        body = delivery.render(self.root, SKILL, {'chip': 'A2', 'artifact': 'frozen'})
        if (SKILL / 'scripts/pr_description.py').is_file():
            self.assertIn('| A2 | MS 原生回归 | 1 | 1 | 0 | 0 | 1/1（100.00%） |', body)
            self.assertIn('| A5 | MS 原生回归 | 未验证 |', body)
        else:
            self.assertIn('### 1. 算子定义与接口', body)
            self.assertIn('1（passed_methods）', body)
            self.assertIn('| A5 | 未分配 | 未验证 |', body)
        self.assertNotIn('<!--', body)
        self.assertNotIn('全部通过', body)
        import operator_task
        # Simulate only the verified host Issue-link update, preserving all other content.
        old_issue = task['delivery']['issue']
        task['delivery']['issue'] = '456'
        save(self.root / 'task.json', task)
        (self.root / 'pr.md').write_text(body.replace('Fixes #' + old_issue + '\n', 'Fixes #456\n'))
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
        if 'description' in plan['delivery']:
            plan['delivery']['description']['implementation']['主要计算路径'] = plan['root_cause']['conclusion']
        save(path, plan)
        body = delivery.render(self.root, SKILL, {'chip': 'A2'})
        self.assertIn('canonical native infer fix', body)
        self.assertNotIn('stale duplicate', body)


if __name__ == '__main__':
    unittest.main()
