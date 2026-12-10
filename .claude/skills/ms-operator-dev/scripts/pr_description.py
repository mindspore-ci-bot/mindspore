"""Render the two fixed PR descriptions from fields and original case reports."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from string import Template
from xml.etree import ElementTree

from pta_reports import expected_scope, manifest_records, manifest_source, method_rows


ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    'native': ('PTA 对拍', 'MindsporeOpTest', 'MS 原生回归', '公开 API'),
    'thirdparty': ('上游用例对拍', 'MSAdapter 原生回归', '公开接口与依赖检查'),
}
API = {
    'native': ('MindSpore 接口', '上游接口', '上游依据', '返回值', '原地行为'),
    'thirdparty': ('三方库', '上游依据', '上游接口', 'MSAdapter 接口', '导入方式', '返回值', '原地行为'),
}
IMPLEMENTATION = {
    'native': ('主要计算路径', 'A2', 'A5', 'PyNative', 'KBK（图模式）', '一阶反向', '高阶反向', '代码依赖'),
    'thirdparty': ('主要计算路径', '必需依赖', 'A2', 'A5', '代码依赖'),
}
ENVIRONMENT = {
    'native': ('MindSpore', 'PyTorch', 'torch_npu', 'CANN', 'Driver', 'A2 实际芯片', 'A5 实际芯片'),
    'thirdparty': ('MindSpore / MSAdapter', '上游三方库', 'PyTorch', 'torch_npu', '三方原生算子包',
                   'CANN', 'Driver', 'ATK 运行时', 'A2 实际芯片', 'A5 实际芯片'),
}
DOCS = ('英文文档', '中文文档', '文档检查', '接口评审', 'Doc 仓同步')
TEST_SOURCES = ('测试形式', '上游用例及必要参考实现', 'MSAdapter 测试入口', 'MSAdapter 自有回归', '执行命令', '比较标准')
PASSED = {'passed', 'metadata_only', 'declared_unsupported', 'matched_contract'}
FAILED = {'failed', 'failure', 'error', 'parity_failure', 'deferred_mismatch'}
UNFINISHED = {'skipped', 'blocked', 'not_run', 'process_failure', 'needs_fresh_process',
              'upstream_skip', 'upstream_error'}


def ensure(condition, message):
    """Reject incomplete or ambiguous inputs instead of guessing a conclusion."""
    if not condition:
        raise ValueError(message)


def text(value):
    """A field is one value; headings, placeholders and draft prose are forbidden."""
    ensure(isinstance(value, str) and value.strip(), 'description field must be nonempty text')
    ensure('\n' not in value and '\r' not in value, 'description fields must be single paragraphs')
    for marker in ('{{', '}}', '<!--', '-->', '待正式发布', '待创建后', '本地草稿', '项执行证据通过'):
        ensure(marker not in value, 'unfinished/internal description field: ' + marker)
    return value.replace('|', '\\|')


def table(headers, rows):
    """Keep all tables deterministic and escape cell separators."""
    lines = [headers, ['---'] * len(headers)] + list(rows)
    return '\n'.join('| ' + ' | '.join(str(c) for c in row) + ' |' for row in lines)


def fields(values, names):
    """Do not accept extra fields that would become redundant sections."""
    ensure(isinstance(values, dict) and set(values) == set(names), 'wrong fixed fields: ' + ', '.join(names))
    return table(('项目', '内容'), [(name, text(values[name])) for name in names])


def read_report(root, reference, bindings):
    """Bind every original input, including baselines, to its actual bytes."""
    ensure(isinstance(reference, dict), 'case report reference is required')
    path = (root / reference['path']).resolve()
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    ensure(sha == reference.get('sha256'), 'case report changed: ' + str(path))
    bindings[str(path)] = sha
    return data.decode('utf-8')


def cases(root, references, bindings, manifest_role="baseline"):
    """Read case identities; numeric comparison totals never become case counts."""
    ensure(isinstance(references, list) and references, 'original case reports are required')
    result = {}
    seen_reports = set()
    frozen_scope = set()
    for ref in references:
        identity = str((root / ref['path']).resolve())
        ensure(identity not in seen_reports, 'duplicate original report, including namespace aliases')
        seen_reports.add(identity)
        raw = read_report(root, ref, bindings)
        manifest = json.loads(read_report(root, ref['manifest'], bindings)) if ref.get('manifest') else None
        records = manifest_records(manifest, manifest_role, ref['manifest']['path']) if manifest is not None else None
        collection = json.loads(read_report(root, ref['collection'], bindings)) if ref.get('collection') else None
        kind = ref.get('format')
        namespace = ref.get('namespace', '')
        if kind == 'junit':
            tree = ElementTree.fromstring(raw)
            ensure(not any(int(n.get('errors', '0')) for n in tree.iter() if n.tag in ('testsuite', 'testsuites')),
                   'JUnit collection errors require a real case report, not an empty denominator')
            for suite in tree.iter():
                if suite.tag not in ('testsuite', 'testsuites'):
                    continue
                children = list(suite.iter('testcase'))
                actual = {'tests': len(children),
                          'failures': sum(c.find('failure') is not None for c in children),
                          'skipped': sum(c.find('skipped') is not None for c in children)}
                ensure(all(key not in suite.attrib or int(suite.get(key)) == count
                           for key, count in actual.items()), 'JUnit summary differs from original case records')
            rows = []
            for node in tree.iter('testcase'):
                status = ('failed' if node.find('failure') is not None or node.find('error') is not None else
                          'skipped' if node.find('skipped') is not None else 'passed')
                rows.append({'case': node.get('classname', '') + '.' + node.get('name', ''), 'status': status})
        elif kind == 'jsonl':
            rows = method_rows(raw, manifest_role, ref['path']) if manifest is not None else [
                json.loads(line) for line in raw.splitlines() if line.strip()]
        elif kind in ('json', 'api'):
            value = json.loads(raw)
            rows = (method_rows(raw, manifest_role, ref['path'], ref.get('key', 'rows')) if manifest is not None else
                    value[ref.get('key', 'rows')] if isinstance(value, dict) else value)
            if kind == 'api':
                # JUnit is the outer verification of the scenario ledger, not
                # another set of successful scenarios. Preserve missing negative
                # cases, but never count the aggregate core test a second time.
                verification = cases(root, [ref['verification']], bindings)
                rows = [dict(row) for row in rows]
                for checked in verification.values():
                    if checked['status'] in PASSED:
                        continue
                    method = checked['case'].rsplit('.', 1)[-1]
                    argument = method.split('[', 1)[1][:-1] if '[' in method and method.endswith(']') else method
                    matching = [row for row in rows if row['case'] in (method, argument)]
                    if matching:
                        ensure(len(matching) == 1 and matching[0]['status'] in FAILED | UNFINISHED,
                               'API ledger contradicts the original JUnit failure')
                    else:
                        rows.append(dict(checked, case='junit::' + checked['case']))
        elif kind == 'atk_log':
            # An all-pass original runner log proves both executions produced
            # comparable outputs. A failed log cannot identify upstream success;
            # it needs separate per-case upstream/MS records instead.
            ensure(not re.search(r'✗|CRASH-INTERNAL|\bFAIL\b', raw),
                   'failed ATK log needs separate original upstream and mapped case reports')
            ids = re.findall(r'✓\s+id=(\d+)\b', raw)
            ensure(ids, 'ATK log has no passed case identities')
            summary = re.findall(r'== 结果:\s*(\d+)/(\d+) PASS \(skip (\d+)\) ==', raw)
            ensure(len(summary) == 1 and tuple(map(int, summary[0])) == (len(ids), len(ids), 0)
                   and not re.search(r'\bskip\s+id=|✓[^\n]*(?:ERROR|双端.*拒绝|both.*error)', raw, re.I),
                   'ATK log must be complete, all-pass and skip-free; provide independent case reports otherwise')
            rows = [{'case': i, 'status': 'passed'} for i in ids]
        else:
            raise ValueError('unsupported original case report format')
        ensure(isinstance(rows, list) and rows, 'empty original case report')
        if records is not None:
            frozen_scope.update(namespace + source + '::' + case for source, case in
                                expected_scope(records, manifest_role, rows, collection))
        for row in rows:
            case = str(row['case']).removeprefix('__main__.')
            identity = namespace + row.get('source', '') + '::' + case
            ensure(identity not in result, 'duplicate case identity: ' + identity)
            ensure(isinstance(row.get('status'), str), 'case status is required')
            row = dict(row)
            if manifest is not None:
                source = manifest_source(records, row, manifest_role, collection)
                if manifest_role == 'baseline':
                    row['_original_source_sha256'] = source['upstream_sha256']
                    row['_case_origin'] = source.get('source_repo')
            result[identity] = row
    ensure(not frozen_scope or result.keys() == frozen_scope,
           'method scope differs from complete collection/manifest')
    return result


def row_counts(root, row, comparison, bindings):
    """Join by exact case/source identity and freeze the upstream-success denominator."""
    mapped = cases(root, row['reports'], bindings, manifest_role='mapped')
    excluded = Counter()
    eligible = mapped
    if comparison:
        upstream = cases(root, row['upstream_reports'], bindings)
        ensure(upstream.keys() == mapped.keys(), 'upstream/mapped case scope differs')
        eligible = {}
        for identity, original in upstream.items():
            if original.get('_original_source_sha256'):
                ensure(mapped[identity].get('upstream_sha256') == original['_original_source_sha256'],
                       'original/mapped PTA source version differs')
            if original['status'] not in PASSED:
                ensure(original['status'] in FAILED | UNFINISHED | {'expected_failure'}, 'unknown upstream status')
                excluded['原测失败' if original['status'] in FAILED else '原测跳过或未执行'] += 1
                continue
            # Only independent original coverage decides this exclusion, never
            # the mapped observation (even when the mapped method says passed).
            if original.get('target_called') is False:
                excluded['未命中目标接口'] += 1
                continue
            eligible[identity] = dict(mapped[identity], _case_origin=original.get('_case_origin'))
    counts = Counter()
    failures = {}
    for identity, current in eligible.items():
        if current.get('_case_origin') == 'parity':
            counts['parity_owned'] += 1
        status = current['status']
        if status in PASSED:
            if comparison and current.get('events') is not None:
                from method_results import target_pass
                ensure(row.get('target'), 'mapped method events require the actual public target')
                ensure(target_pass(current, row['target']), 'passed method lacks public target evidence')
            counts['passed'] += 1
        elif status in FAILED:
            counts['failed'] += 1
            failures[identity] = '失败'
        else:
            ensure(status in UNFINISHED | {'no_target_call', 'excluded_out', 'excluded_unmapped', 'upstream_failure'},
                   'unknown mapped case status: ' + status)
            counts['unfinished'] += 1
            failures[identity] = '未完成'
    ensure(eligible, 'no upstream-success comparable cases; use an explicit unverified row with reason')
    return len(eligible), counts, excluded, failures


def results(root, data, bindings, difference_ids):
    """Require every failed/unfinished case to have exactly one reason."""
    route = data['route']
    expected = [(chip, suite) for chip in ('A2', 'A5') for suite in SUITES[route]]
    indexed = {(r['chip'], r['suite']): r for r in data['results']}
    ensure(len(indexed) == len(data['results']) and set(indexed) == set(expected), 'missing/duplicate result rows')
    output, explanations, exclusions = [], [], []
    unverified = {}
    for chip, suite in expected:
        row = indexed[chip, suite]
        state = row.get('state')
        if state in ('未验证', '不适用'):
            ensure(not row.get('reports') and not row.get('upstream_reports'),
                   'unverified row must not conceal reports')
            reason = text(row['reason'])
            output.append([chip, suite] + [state] * 5)
            unverified.setdefault((chip, state, reason), []).append(suite)
            continue
        ensure(state == '已执行', 'invalid result state')
        comparison = suite in ('PTA 对拍', 'MindsporeOpTest', '上游用例对拍')
        n, count, excluded, failed = row_counts(root, row, comparison, bindings)
        output.append([chip, suite, n, count['passed'], count['failed'], count['unfinished'],
                       f"{count['passed']}/{n}（{100 * count['passed'] / n:.2f}%）"])
        if excluded:
            exclusions.append(chip + '／' + suite + '：' + '、'.join(k + ' ' + str(v) + ' 项' for k, v in excluded.items())
                              + '，未纳入对拍分母。')
        if count['parity_owned']:
            exclusions.append(chip + '／' + suite + '：' + str(count['parity_owned']) +
                              ' 项为测试仓自有对拍用例，不代表上游原始方法覆盖。')
        explained = set()
        for issue in row.get('issues', []):
            ids = issue['cases']
            ensure(isinstance(ids, list) and ids and len(set(ids)) == len(ids), 'invalid issue case identities')
            ensure(set(ids) <= failed.keys() and not set(ids) & explained, 'issue must match failed cases exactly once')
            states = {failed[i] for i in ids}
            ensure(len(states) == 1, 'group failed and unfinished cases separately')
            ensure(issue['category'] in ('产品', '测试框架', '上游', '环境'), 'invalid failure category')
            references = set(re.findall(r'\bD[1-9]\d*\b', issue['reason']))
            ensure(references <= difference_ids, 'failure references a missing behavior difference')
            ensure(issue['category'] != '产品' or references, 'product failure must reference a remaining difference')
            explanations.append([chip, suite, states.pop(), len(ids), text(issue['condition']),
                                 issue['category'] + '：' + text(issue['reason']), text(issue['resolution'])])
            explained.update(ids)
        ensure(explained == failed.keys(), 'every failed/unfinished case needs a reason')
    for (chip, state, reason), suites in reversed(list(unverified.items())):
        label = '全部测试集' if len(suites) == len(SUITES[route]) else '、'.join(suites)
        explanations.insert(0, [chip, label, state, '—', '全部', reason, '待补验' if state == '未验证' else '不适用'])
    return (table(('硬件', '测试集', '有效用例数', '通过', '失败', '未完成', '通过率'), output),
            '\n\n'.join(exclusions) or '上游排除情况：无。',
            table(('硬件', '测试集', '状态', '数量', '失败场景', '原因', '处理状态'), explanations)
            if explanations else '本轮已执行范围内，无失败或未完成项。')


def signatures(api):
    """Validate real Python signatures, not prose or overload union pseudocode."""
    for key in ('MindSpore 接口', 'MSAdapter 接口', '上游接口'):
        if key not in api:
            continue
        values = api[key]
        ensure(isinstance(values, list) and values, 'public signatures must be a nonempty list')
        for value in values:
            text(value)
            ensure(re.match(r'^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\(', value), 'invalid public signature')
            try:
                ast.parse('def f(' + value.split('(', 1)[1] + ':\n    pass\n')
            except SyntaxError as exc:
                raise ValueError('invalid public signature: ' + value) from exc


def validate_body(body, route, mode='new'):
    """The publication checker uses the same assets as the renderer."""
    asset = (ROOT / 'assets' / ('pr-' + route + '.md')).read_text(encoding='utf-8')
    asset = asset.replace('$interface_title', '新增接口' if mode == 'new' else '接口变更')
    expected = re.findall(r'^### .+$', asset, re.M)
    actual = re.findall(r'^### .+$', body, re.M)
    ensure(actual == expected, 'PR headings/order differ from the fixed template')
    for marker in ('{{', '}}', '待正式发布', '项执行证据通过', 'numeric_checks', '性能验证', '已验测试提交：'):
        ensure(marker not in body, 'PR contains draft/internal/redundant output: ' + marker)
    if route == 'thirdparty':
        for label in ('PyNative', 'KBK（图模式）', '一阶反向', '高阶反向'):
            ensure(not re.search(r'^\|\s*' + re.escape(label) + r'\s*\|', body, re.M),
                   'thirdparty template must not add execution/gradient support rows')


def test_pr_footer(semantic, table_only=False):
    """Keep verified SHAs internally; publish only repository names and PR links."""
    references = semantic.get('test_prs', {})
    if not isinstance(references, dict) or set(references) - {'pta', 'atk'}:
        raise ValueError('delivery.test_prs must map pta/atk to test PR references')
    rows = []
    for kind, label in (('pta', 'ms-pta-parity'), ('atk', 'MindsporeOpTest')):
        item = references.get(kind)
        if item is None and kind not in references:
            rows.append('| ' + label + ' | 无修改 |')
            continue
        if not isinstance(item, dict):
            raise ValueError('invalid test PR reference: ' + kind)
        url, commit = item.get('url'), item.get('commit')
        if not isinstance(url, str) or not re.fullmatch(
                r'https://[A-Za-z0-9.-]+(?::\d+)?/[A-Za-z0-9_./-]+/'
                r'(?:pull|pulls|merge_requests)/[1-9]\d*', url):
            raise ValueError('test PR requires an HTTPS pull request URL: ' + kind)
        if not isinstance(commit, str) or not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
            raise ValueError('test PR requires the verified full test commit: ' + kind)
        rows.append('| ' + label + ' | [测试 PR](' + url + ') |')
    value = '| 测试仓 | PR |\n|---|---|\n' + '\n'.join(rows) + '\n'
    return value if table_only else '\n### 对拍测试仓 PR\n\n' + value


def render(data, repository_template, issue, mode='new', root=None, test_prs=None):
    """Return the exact body and source bindings; do not publish or run tests."""
    root = Path(root or '.')
    ensure(data.get('schema') == 1 and data.get('route') in SUITES, 'use fixed description schema 1 and route')
    route = data['route']
    allowed = {'schema', 'route', 'purpose', 'api', 'implementation', 'differences', 'documentation',
               'environment', 'results', 'checklist'}
    if route == 'thirdparty':
        allowed |= {'test_sources', 'cpu_diagnostic'}
    ensure(set(data) == allowed, 'unexpected/missing fixed description fields')
    ensure(mode in ('new', 'repair'), 'invalid PR mode')
    ensure(re.fullmatch(r'[A-Za-z0-9_-]+', str(issue)), 'real Issue identity is required')
    api = dict(data['api'])
    signatures(api)
    names = API[route]
    if mode == 'repair':
        names = ('修改前接口',) + names
    for key in ('MindSpore 接口', 'MSAdapter 接口', '上游接口'):
        if key in api:
            api[key] = '<br>'.join('`' + value + '`' for value in api[key])
    ensure(not re.search(r'\b[0-9a-fA-F]{40}\b|/blob/(?:master|main|[0-9a-fA-F]{40})/', api['上游依据']),
           'upstream basis must use actual release versions, not a source commit or moving branch')
    ensure(re.search(r'\d+\.\d+', api['上游依据']), 'upstream release version is required')
    differences = []
    ids = set()
    for item in data['differences']:
        ensure(set(item) == {'id', 'condition', 'upstream', 'current', 'reason'},
               'invalid remaining behavior difference')
        ensure(re.fullmatch(r'D[1-9]\d*', item['id']) and item['id'] not in ids, 'duplicate difference ID')
        ids.add(item['id'])
        differences.append([text(item[k]) for k in ('id', 'condition', 'upstream', 'current', 'reason')])
    bindings = {}
    outcome, exclusions, failures = results(root, data, bindings, ids)
    template = re.sub(r'<!--.*?-->', '', repository_template, flags=re.S)
    headers = re.findall(r'^\*\*[^\n]+', template, re.M)
    ensure(len(headers) == 5, 'unrecognized repository PR template')
    checklist = template.split(headers[-1], 1)[1].strip()
    # Preserve only the repository's actual checklist items, not surrounding guidance.
    checklist = '\n'.join(re.findall(r'^- \[[ xX]\].*$', checklist, re.M))
    ensure(checklist, 'repository self-checklist is required')
    flags = data['checklist']
    labels = set(re.findall(r'^- \[[ xX]\] \*\*([^*]+)\*\*', checklist, re.M))
    ensure(isinstance(flags, dict) and set(flags) <= labels and all(isinstance(v, bool) for v in flags.values()),
           'self-checklist accepts only real repository labels and boolean values')
    for label in labels:
        checklist = re.sub(r'^- \[[ xX]\]( \*\*' + re.escape(label) + r'\*\*)',
                           '- [' + ('x' if flags.get(label) else ' ') + r']\1', checklist, flags=re.M)
    variables = dict(zip(('type_header', 'change_header', 'issue_header', 'test_header', 'checklist_header'), headers))
    variables.update(kind='/kind ' + ('feature' if mode == 'new' else 'bug'), issue=str(issue), checklist=checklist,
                     interface_title='新增接口' if mode == 'new' else '接口变更', purpose=text(data['purpose']),
                     api=fields(api, names), implementation=fields(data['implementation'], IMPLEMENTATION[route]),
                     differences=table(('编号', '输入条件或影响范围', '上游行为', '本 PR 后行为', '原因'), differences)
                     if differences else '本轮已验证范围内，未发现与上游的行为差异。',
                     documentation=fields(data['documentation'], DOCS),
                     environment=fields(data['environment'], ENVIRONMENT[route]),
                     results=outcome, exclusions=exclusions, failures=failures)
    if route == 'native':
        footer = test_pr_footer({'test_prs': {} if test_prs is None else test_prs}, table_only=True)
        variables['test_prs'] = footer
    else:
        ensure(not test_prs, 'thirdparty tests belong in this PR, not external test PR fields')
        variables.update(test_sources=fields(data['test_sources'], TEST_SOURCES),
                         cpu_diagnostic=text(data['cpu_diagnostic']))
    asset = ROOT / 'assets' / ('pr-' + route + '.md')
    body = Template(asset.read_text(encoding='utf-8')).substitute(variables).rstrip() + '\n'
    validate_body(body, route, mode)
    for name in (Path(__file__), ROOT / 'scripts/method_results.py', asset):
        bindings[str(name)] = hashlib.sha256(name.read_bytes()).hexdigest()
    return body, bindings


def main():
    """Preview either route without imposing native operator task gates on thirdparty."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materials', required=True)
    parser.add_argument('--repository-template', required=True)
    parser.add_argument('--issue', required=True)
    parser.add_argument('--mode', choices=('new', 'repair'), default='new')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.materials).resolve()
    material = json.loads(path.read_text(encoding='utf-8'))
    repository_template = Path(args.repository_template).read_text(encoding='utf-8')
    body, bindings = render(material['delivery']['description'], repository_template,
                            args.issue, args.mode, path.parent, material['delivery'].get('test_prs'))
    Path(args.output).write_text(body, encoding='utf-8')
    Path(args.output + '.sources.json').write_text(json.dumps(bindings, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
