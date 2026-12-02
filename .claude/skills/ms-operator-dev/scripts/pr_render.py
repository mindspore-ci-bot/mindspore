"""Shared PR renderer for standalone and scheduler tasks; no opdev dependency."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import uuid

import operator_config
from evidence_io import digest


def fingerprint(value):
    """Verify fingerprint."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save(path, value):
    """Verify save."""
    path = Path(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.render.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def git(repo, *args):
    """Verify git."""
    completed = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True, check=False)
    if completed.returncode:
        raise ValueError('git failed while preparing PR: ' + ' '.join(args[:2]))
    return completed.stdout.rstrip('\n')


CHANGE_TITLES = {
    'repair': ('接口变更', '功能差异', '实现与剩余差异', '执行模式支持', '文档主要变更'),
    'new': ('算子定义与接口', '实现与功能差异', '执行模式支持', '文档主要变更'),
}
TEST_TITLES = ('环境与基线', '对拍方法', '验证硬件与结果', '新增用例与存量回归')


def change_sections(mode):
    """Verify change sections."""
    return tuple('### ' + str(i) + '. ' + title for i, title in enumerate(CHANGE_TITLES[mode], 1))


def test_sections():
    """Verify sections."""
    return tuple('### ' + str(i) + '. ' + title for i, title in enumerate(TEST_TITLES, 1))



def task_material(task):
    """Verify task material."""
    return {k: task.get(k) for k in ('operator', 'mode', 'base_commit', 'api_changed', 'docs',
            'public_mechanism_status', 'public_mechanism_cases', 'tests', 'analysis', 'quality')}


def _text(value):
    """Verify  text."""
    if isinstance(value, list):
        return '\n'.join('- ' + _text(x) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _cell(value):
    """Verify  cell."""
    return _text(value).replace('|', '\\|').replace('\n', '；')


def test_pr_footer(semantic):
    """Render verified test-repository references after the repository template."""
    references = semantic.get('test_prs', {})
    if not isinstance(references, dict) or set(references) - {'pta', 'atk'}:
        raise ValueError('delivery.test_prs must map pta/atk to test PR references')
    lines = []
    for kind, label in (('pta', 'PTA / ms-pta-parity'), ('atk', 'ATK / MindsporeOpTest')):
        if kind not in references:
            continue
        item = references[kind]
        if not isinstance(item, dict):
            raise ValueError('invalid test PR reference: ' + kind)
        url, commit = item.get('url'), item.get('commit')
        if not isinstance(url, str) or not re.fullmatch(
                r'https://[A-Za-z0-9.-]+(?::\d+)?/[A-Za-z0-9_./-]+/'
                r'(?:pull|pulls|merge_requests)/[1-9]\d*', url):
            raise ValueError('test PR requires an HTTPS pull request URL: ' + kind)
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
            raise ValueError('test PR requires the verified full test commit: ' + kind)
        lines.append('- ' + label + '：[测试 PR](' + url + ')；已验测试提交：`' + commit + '`。')
    return '\n### 对拍测试仓 PR\n\n' + '\n'.join(lines) + '\n' if lines else ''


def render(root, skill=None, context=None, *, output=None, plan_override=None, plan_path=None, replace_sha256=None):
    """Generate the fixed PR body from canonical materials and bound original reports."""
    root = Path(root)
    skill = Path(skill) if skill else Path(__file__).resolve().parents[1]
    context = context or {}
    task = json.loads((root / 'task.json').read_text(encoding='utf-8'))
    plan_file = Path(plan_path) if plan_path else root / 'implementation-plan.json'
    plan = plan_override if plan_override is not None else json.loads(plan_file.read_text(encoding='utf-8'))
    semantic = plan.get('delivery', {})
    for field in ('functional_differences', 'remaining_differences'):
        if not isinstance(semantic.get(field), str) or not semantic[field].strip():
            raise ValueError('missing semantic delivery decision: ' + field)
    footer = test_pr_footer(semantic)
    material_v2 = task.get('workflow_contract', {}).get('material_schema') == 2
    implementation = plan.get('root_cause', {}).get('conclusion') if material_v2 else (
        semantic.get('implementation') or plan.get('root_cause', {}).get('conclusion'))
    if not isinstance(implementation, str) or not implementation.strip():
        raise ValueError('missing canonical root-cause conclusion')
    facts = json.loads((root / 'acceptance-facts.json').read_text(encoding='utf-8'))
    identity = {k: v for k, v in facts.items() if k != 'fingerprint'}
    if facts.get('fingerprint') != fingerprint(identity):
        raise ValueError('acceptance facts changed after execution')
    if facts.get('commit') != git(task['repo'], 'rev-parse', 'HEAD'):
        raise ValueError('acceptance facts belong to a different source commit')
    if context.get('artifact') and facts.get('artifact') != context['artifact']:
        raise ValueError('acceptance facts belong to a different artifact')
    for category in facts['categories']:
        if digest(category['summary']) != category['sha256']:
            raise ValueError('acceptance category report changed')
    sys.path.insert(0, str(skill / 'scripts'))
    import paired_results
    import execution_contracts
    import delivery_protocol
    quality = delivery_protocol.quality_view(root, task)
    modes = execution_contracts.modes(root, task, quality['execution_modes'])
    interface = '无'
    if task.get('api_changed') or task['mode'] == 'new':
        api = plan.get('api', {})
        fields = ['after', 'pytorch', 'official_documentation', 'differences']
        if task['mode'] == 'repair':
            fields.append('before')
        if any(not isinstance(api.get(key), str) or not api[key].strip() for key in fields):
            raise ValueError('missing public API signatures/documentation/differences')
        interface = ''
        for key, label in [('before', '修改前'), ('after', 'MindSpore 接口'), ('pytorch', 'PyTorch 官方接口')]:
            if key in api:
                interface += label + '：\n\n```python\n' + api[key] + '\n```\n\n'
        interface += '官方文档：' + api['official_documentation'] + '\n\n接口差异：' + api['differences']
    remaining = implementation + '\n\n剩余差异：' + semantic['remaining_differences']
    if plan.get('backward'):
        remaining += '\n\n反向与高阶：' + _text(plan['backward'])
    if task.get('public_mechanism_status') == 'scoped_deferred':
        remaining += '\n\n### 公共机制延期场景\n\n部分通过；下列场景未计入通过。\n\n'
        remaining += '| 延期 ID | 精确条件 | 影响与后续机制 |\n|---|---|---|\n'
        for case in task['public_mechanism_cases']:
            detail = case['impact'] + '；' + case['mechanism']
            if case.get('classification') == 'kbk_public_mechanism_regression':
                detail += ('；修改前通过、修改后失败；根因：' + case['root_cause'] +
                           '；已尝试修复：' + case['repair_attempts'] + '；延期原因：' + case['reason'])
            remaining += ('| ' + _cell(case['id']) + ' | ' + _cell(case['condition']) + ' | '
                          + _cell(detail) + ' |\n')
    mode_table = '| 执行模式 | 原支持情况 | 本轮验证 |\n|---|---|---|\n'
    for mode in ('PyNative', 'KBK'):
        row = next(x for x in quality['execution_modes']['rows'] if x['mode'] == mode)
        previous = '不适用' if task['mode'] == 'new' else ('支持' if row['previously_supported'] else '不支持')
        result = str(modes[mode]['checks']) + ' 项执行证据通过' if modes[mode]['required'] else '未纳入本轮，未验证'
        if modes[mode].get('deferred_checks'):
            result += ('；' + str(modes[mode]['deferred_checks']) +
                       ' 项新增失败因图模式公共机制限制延期，未计入通过（' +
                       '、'.join(modes[mode]['deferred_ids']) + '）')
        mode_table += '| ' + mode + ' | ' + previous + ' | ' + result + ' |\n'
    docs = '\n'.join('- ' + label + '：' + ('、'.join(task['docs'].get(key, [])) or '无变更')
                     for key, label in [('en', '英文'), ('zh', '中文')])
    values = ([interface, semantic['functional_differences'], remaining, mode_table, docs]
              if task['mode'] == 'repair' else
              [interface, semantic['functional_differences'] + '\n\n' + remaining, mode_table, docs])
    body_changes = '\n\n'.join(title + '\n\n' + text for title, text in zip(change_sections(task['mode']), values))
    pairs = {}
    for chip in ('A2', 'A5'):
        receipt = root / ('pta-pair-' + chip + '.json')
        if receipt.exists():
            recorded = json.loads(receipt.read_text(encoding='utf-8'))
            if ((recorded['operator'], recorded['base'], recorded['tree'], recorded['chip']) !=
                    (task['operator'], task['base_commit'], git(task['repo'], 'rev-parse', 'HEAD^{tree}'), chip)):
                raise ValueError('stale paired method receipt')
            result = paired_results.compute(task['operator'], **recorded['directories'])
            if result != recorded['result']:
                raise ValueError('paired raw reports changed')
            pairs[chip] = paired_results.cell(result)
    result_table = '| 硬件类型 | 实际芯片 | PTA 对拍 | ATK |\n|---|---|---|---|\n'
    for chip in ('A2', 'A5'):
        actual = context.get('chip') == chip
        pta = pairs.get(chip, '未验证')
        if task['mode'] == 'new' and actual:
            pta_fact = next((c for c in facts['categories'] if c['category'] == 'pta'), None)
            if pta_fact:
                pta = str(pta_fact['effective_checks']) + '（' + pta_fact.get('count_unit', '旧报告未标注单位') + '）'
        atk_fact = next((c for c in facts['categories'] if c['category'] == 'atk'), None)
        atk = (str(atk_fact['effective_checks']) + '（'
               + atk_fact.get('count_unit', '旧报告未标注单位') + '）') if actual and atk_fact else '未执行'
        model = _cell(context.get('chip_model', chip) if actual else '未分配')
        result_table += '| ' + chip + ' | ' + model + ' | ' + pta + ' | ' + atk + ' |\n'
    counts = '| 验收类别 | 数量 | 单位 |\n|---|---:|---|\n'
    counts += ''.join('| ' + c['category'] + ' | ' + str(c['effective_checks']) + ' | '
                      + c.get('count_unit', '旧报告未标注单位') + ' |\n' for c in facts['categories'])
    changed = git(task['repo'], 'diff', '--name-only', task['base_commit'] + '...HEAD').splitlines()
    native = [p for p in changed if p.startswith('tests/') and p.endswith('.py')]
    versions = 'MS 基线：' + task['base_commit'] + '；当前版本：' + facts['commit']
    for name, value in context.get('sources', {}).items():
        versions += '；' + name + ' 源码：' + str(value.get('commit', '未记录'))
    for name, version in context.get('versions', {}).items():
        versions += '；' + str(name) + '：' + str(version)
    comparison = semantic.get('comparison_method') or (
        '沿用冻结测试仓的输入、比较规则及阈值；分别核对前向、dtype、shape、已登记的反向和异常契约。未执行范围不计通过。')
    regressions = ('\n'.join('- ' + p for p in native) or '未新增本仓测试文件。')
    regressions += '\n\n具体结果见上表；剩余范围：' + semantic['remaining_differences']
    test_values = [versions, comparison, result_table + '\n' + counts, regressions]
    tests = '\n\n'.join(title + '\n\n' + value for title, value in zip(test_sections(), test_values))
    template_path = operator_config.template_file(task, 'pr_template', '.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md')
    template = git(task['repo'], 'show', task['base_commit'] + ':' + template_path)
    template = re.sub(r'<!--.*?-->', '', template, flags=re.S)
    headers = re.findall(r'^\*\*[^\n]+', template, re.M)
    if len(headers) != 5:
        raise ValueError('unrecognized repository PR template; review before rendering')
    issue = str(task['delivery'].get('issue', ''))
    if issue and not re.fullmatch(r'[A-Za-z0-9_-]+', issue):
        raise ValueError('invalid real Issue number')
    # A first draft can precede Issue creation. Pre-push still requires its verified number.
    sections = ['/kind ' + ('bug' if task['mode'] == 'repair' else 'feature'), body_changes,
                'Fixes #' + issue, tests]
    checklist = template.split(headers[-1], 1)[1].strip()
    supplied = {c['category'] for c in facts['categories']}
    required = {name for name, item in task.get('tests', {}).items()
                if name in ('pta', 'atk', 'api', 'native') and item.get('required') is not False}
    evidence_passed = bool(facts['categories']) and required <= supplied and all(
        c.get('verdict') in ('passed', 'passed_with_deferred') for c in facts['categories'])
    for label, passed in [('测试', evidence_passed), ('验证', evidence_passed),
                          ('接口', bool(task.get('api_changed'))),
                          ('文档', bool(task['docs']['en'] or task['docs']['zh']))]:
        if passed:
            checklist = re.sub(r'^- \[ \]( \*\*' + label + r'\*\*)', r'- [x]\1', checklist, flags=re.M)
    sections.append(checklist)
    body = '\n\n----\n\n'.join(header + '\n\n' + value for header, value in zip(headers, sections)) + '\n'
    body += footer
    destination = Path(output) if output is not None else root / task['delivery']['pr_body']
    receipt_path = root / 'rendered-pr.json'
    if output is None and destination.exists():
        receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
        expected = receipt.get('sha256')
        old_body = re.sub(r'^Fixes #' + re.escape(issue) + r'[ \t]*$',
                          'Fixes #' + str(receipt.get('issue', '')), destination.read_text(encoding='utf-8'), flags=re.M)
        issue_only = (issue != str(receipt.get('issue', ''))
                      and hashlib.sha256(old_body.encode()).hexdigest() == expected)
        if expected != digest(destination) and not issue_only:
            if replace_sha256 != digest(destination):
                raise ValueError('PR was edited outside its semantic source; '
                                 'preserve it and reconcile before rendering')
            archive = root / 'audit' / ('pr-before-' + replace_sha256 + '.md')
            archive.parent.mkdir(exist_ok=True)
            archive.write_bytes(destination.read_bytes())
    destination.write_text(body, encoding='utf-8')
    if output is None:
        save(receipt_path, {'sha256': digest(destination), 'plan_sha256': digest(plan_file),
                            'plan_path': str(plan_file.resolve()),
                            'source_tree': git(task['repo'], 'rev-parse', 'HEAD^{tree}'),
                            'generator_sha256': digest(__file__),
                            'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
                            'facts_sha256': digest(root / 'acceptance-facts.json'),
                            'task_material_fingerprint': fingerprint(task_material(task)), 'issue': issue})
    return body
