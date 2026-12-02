"""Thirdparty agent stages: analyze, develop, independent check, review, deliver.

The native skill_stage path is untouched: worker.py dispatches here only when the
task spec carries ``task_kind: thirdparty``.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from opdev import lifecycle
from opdev.util import digest, git, save
from opdev.thirdparty import (ThirdpartyError, delivery_policy, library, load_plan, local_ready,
                              operator_module, save_plan, single_commit, validate, TEST_ROOT,
                              execution_fingerprint)

CPP_SUFFIXES = {'.cpp', '.cc', '.c', '.h', '.hpp'}


def root_of(handoff):
    return Path(handoff['operator_task_json']).parent


def scaffold(spec):
    """Analyze gets the exact schema, never an empty native task.json."""
    upstream = spec.get('upstream') or {}
    return {'schema': 1, 'task_kind': 'thirdparty', 'review_mode': 'manual_thirdparty',
            'operator': spec.get('operator'), 'mode': spec.get('mode'),
            'base': spec.get('base'),
            'upstream_chain': {'snapshot': upstream.get('snapshot'), 'commit': upstream.get('commit'),
                               'python_entry': '', 'bridge': '', 'aclnn': '', 'opp': '', 'source': []},
            'native_provider': {'kind': '', 'artifacts': [], 'symbols': [], 'evidence': {}},
            'abi': {'workspace_symbol': '', 'execute_symbol': '', 'workspace_signature': '',
                    'execute_signature': '', 'workspace_type': '', 'stream': '', 'evidence': {}},
            'api': {'forward': {'signature': ''}, 'backward': 'not_applicable',
                    'dtypes': [], 'shapes': [], 'modes': []},
            'bridge': {'target': 'msa_thirdparty', 'python_module': '', 'registration': ''},
            'scope': {},
            'public_mechanism': {'scope': 'none', 'cases': []},
            'build': {'kind': 'sdk_bridge', 'argv': [], 'inputs': [], 'bridge_output': {}, 'sdk_probe': {},
                      'full_wheel_built': False},
            'test': {'definition': '', 'categories': []},
            'notes': 'Fill every field from the fixed upstream source and real installed artifacts. '
                     'Leave future-stage sections empty rather than inventing results.',
            'progress': {'done': [], 'open': ['fill the frozen upstream chain, provider, ABI, API and scope'],
                         'source_only': ['nothing executed before the build/test stages']}}


def changed_files(worktree, base, commit):
    raw = git(worktree, 'diff', '--no-renames', '--name-only', '-z', base + '..' + commit)
    return sorted(name for name in raw.split('\0') if name)


def operator_files(spec, worktree, commit):
    """Approved dependency commits are ancestors, not this operator's scope."""
    prefix = (spec.get('commit_policy') or {}).get('prefix', [])
    return changed_files(worktree, prefix[-1] if prefix else spec['base'], commit)


def run_agent():
    return subprocess.run([sys.executable, '-m', 'opdev.agent'], check=False).returncode


# ------------------------------------------------------------------- check

def syntax_check(worktree, files):
    """Static, read-only verification. No native before-code/behavior gate."""
    import ast
    problems = []
    for name in files:
        path = Path(worktree) / name
        if path.suffix == '.py':
            try:
                ast.parse(path.read_text(), filename=str(path))
            except (SyntaxError, ValueError, OSError) as exc:
                problems.append('python syntax: ' + name + ': ' + str(exc))
    return problems


def format_check(worktree, files, executable):
    """Read-only C/C++ format comparison; never rewrites committed source."""
    cpp = [name for name in files if (Path(worktree) / name).suffix in CPP_SUFFIXES]
    if not cpp:
        return []
    problems = []
    planned = []
    for name in cpp:
        path = Path(worktree) / name
        formatted = subprocess.run([executable, '-style=file', str(path)], capture_output=True,
                                   text=True, check=False)
        if formatted.returncode:
            problems.append('clang-format failed: ' + name + ': ' + formatted.stderr.strip()[:200])
        elif formatted.stdout != path.read_text():
            problems.append('unformatted C/C++ source: ' + name)
        planned.append(str(path))
    return problems


def check(config, task, spec, handoff):
    plan, _ = load_plan(root_of(handoff))
    validate(plan, spec, handoff.get('source_snapshots', {}), 'check')
    worktree = handoff['task']['worktree']
    base, commit = spec['base'], task['commit_sha']
    single_commit(spec, worktree, base, commit)
    files = operator_files(spec, worktree, commit)
    scope = set(plan['scope'])
    if not set(files) <= scope:
        raise ThirdpartyError('changed files are outside the declared thirdparty scope: ' +
                              ','.join(sorted(set(files) - scope)), 'implementation', 'scope')
    if not files:
        raise ThirdpartyError('thirdparty operator has no changed files', 'implementation', 'scope')
    for name in sorted(scope):
        if name.startswith(TEST_ROOT) and not (Path(worktree) / name).is_file():
            raise ThirdpartyError('declared operator test asset is absent: ' + name,
                                  'test_assets', 'test_asset')
    problems = syntax_check(worktree, files)
    if problems:
        raise ThirdpartyError('; '.join(problems), 'implementation', 'static_check')
    cpp = [name for name in files if (Path(worktree) / name).suffix in CPP_SUFFIXES]
    if cpp:
        formatter = shutil.which('clang-format')
        if not formatter:
            raise ThirdpartyError('clang-format is unavailable; C/C++ format compliance cannot be verified',
                                  'environment', 'clang_format')
        problems = format_check(worktree, files, formatter)
        if problems:
            raise ThirdpartyError('; '.join(problems), 'implementation', 'format')
    return {'status': 'passed',
            'summary': 'thirdparty static check passed: schema, single commit, scope, syntax' +
                       (', format' if cpp else ''),
            'mechanism_scope': 'none', 'evidence': [str(root_of(handoff) / 'thirdparty-plan.json')],
            'checked_files': files}


# ------------------------------------------------------------------ review

def developer_session(handoff):
    if not handoff.get('session_file'):
        return None
    path = Path(handoff['session_file'])
    return json.loads(path.read_text()).get('session_id') if path.is_file() else None


def _log_event_session(path):
    try:
        for line in Path(path).read_text(errors='replace').splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get('sessionID'):
                yield event['sessionID']
    except OSError:
        return


def verify_review(root, task, handoff, session_id):
    """A developer session may not certify its own work."""
    path = Path(root) / 'thirdparty-review.json'
    if not path.is_file():
        raise ThirdpartyError('review needs thirdparty-review.json from a separate reviewer',
                              'review_material', 'review_record')
    record = json.loads(path.read_text())
    if record.get('task_kind') != 'thirdparty':
        raise ThirdpartyError('review record must declare task_kind=thirdparty',
                              'review_material', 'review_record')
    if record.get('commit') != task['commit_sha']:
        raise ThirdpartyError('review record was not produced for the current commit',
                              'review_material', 'review_record')
    reviewer = record.get('reviewer')
    if not isinstance(reviewer, dict) or not reviewer.get('session_id') or not reviewer.get('kind'):
        raise ThirdpartyError('review record needs reviewer kind and session id',
                              'review_material', 'review_record')
    if reviewer.get('kind') != 'independent_agent':
        raise ThirdpartyError('the developing session cannot certify its own change',
                              'review_material', 'review_independence')
    if session_id and reviewer['session_id'] == session_id:
        raise ThirdpartyError('reviewer session is the developing session',
                              'review_material', 'review_independence')
    report = reviewer.get('report') or {}
    ok = bool(report.get('path'))
    if ok:
        path_ref = Path(report['path'])
        ok = path_ref.is_file() and report.get('sha256') and digest(path_ref) == report['sha256'] and \
            path_ref.read_text().strip()
    if not ok:
        raise ThirdpartyError('review record needs a nonempty report bound by sha256',
                              'review_material', 'review_record')
    independent = reviewer.get('kind') == 'independent_agent'
    if independent:
        log = reviewer.get('log') or {}
        log_path = Path(log.get('path', ''))
        if not log_path.is_file() or not log.get('sha256') or digest(log_path) != log['sha256']:
            raise ThirdpartyError('independent review needs the reviewer attempt log',
                                  'review_material', 'review_independence')
        observed = set(_log_event_session(log_path))
        if reviewer['session_id'] not in observed:
            raise ThirdpartyError('reviewer session does not appear in its own attempt log',
                                  'review_material', 'review_independence')
        if session_id and session_id in observed:
            raise ThirdpartyError('review attempt log belongs to the developing session',
                                  'review_material', 'review_independence')
    findings = record.get('findings')
    if not isinstance(findings, list):
        raise ThirdpartyError('review record needs a findings list', 'review_material', 'review_record')
    if any(not isinstance(item, dict) for item in findings):
        raise ThirdpartyError('each review finding must be structured', 'review_material', 'review_record')
    unresolved = [item for item in findings if item.get('status') not in
                  ('fixed', 'excluded')]
    if unresolved:
        raise ThirdpartyError('unresolved review findings: ' + json.dumps(unresolved, ensure_ascii=False),
                              'implementation', 'review_findings')
    for item in findings:
        if item.get('status') == 'excluded' and not item.get('evidence'):
            raise ThirdpartyError('excluded finding needs evidence', 'review_material', 'review_record')
    verification = {'reviewer': reviewer['kind'], 'session_id': reviewer['session_id'],
                    'independent': independent, 'commit': task['commit_sha'],
                    'report': report.get('path'), 'findings': len(findings),
                    'verified_at_commit': True}
    save(path, {**record, 'verification': verification})
    return verification


def independent_review(config, task, spec, handoff):
    """Start a fresh reviewer session, and bind its actual log/ID on the host."""
    from opdev.agent import run_opencode, SCHEMA
    root = root_of(handoff)
    settings = config.get('agent', {})
    if settings.get('kind') != 'opencode':
        raise ThirdpartyError('thirdparty independent review currently requires opencode',
                              'environment', 'review_agent')
    findings = root / 'independent-findings.json'
    findings.unlink(missing_ok=True)
    reviewer_handoff = dict(handoff)
    reviewer_handoff.pop('session_file', None)
    prompt = ('你是独立代码审核agent，与开发会话独立。只读核对当前算子的代码、固定上游契约、'
              '三方skill遵循情况及已有构建/测试证据。不改代码、不构建、不运行NPU、不发布。'
              '一次列全实质问题，未执行和不支持如实记录，不重复开发流程。'
              '将审核报告写为任务目录的independent-review.md；将审核结论写到 '
              + str(findings) + '，格式为 {"findings":[{"status":"open或excluded",'
              '"problem":"具体问题","evidence":["实际来源"]}]}。'
              '无问题时findings为空。excluded必须有证据。不要自行声明会话ID或日志SHA，由宿主绑定。'
              '审核完成写OPDEV_RESULT，schema如下。发现实现问题用failed/implementation，'
              '缺材料用failed/review_material；无问题才passed。\n'
              + json.dumps(SCHEMA, ensure_ascii=False) + '\n'
              + json.dumps(reviewer_handoff, ensure_ascii=False))
    run_opencode(reviewer_handoff, prompt, settings)
    result = json.loads(Path(os.environ['OPDEV_RESULT']).read_text())
    if result.get('status') != 'passed':
        return result
    report = root / 'independent-review.md'
    log = Path(os.environ['OPDEV_ATTEMPT']) / 'opencode.log'
    ids = set(_log_event_session(log))
    if len(ids) != 1 or not findings.is_file() or not report.is_file() or not report.read_text().strip():
        raise ThirdpartyError('independent reviewer did not produce a report, findings and one real session ID',
                              'review_material', 'review_independence')
    record = {'task_kind': 'thirdparty', 'commit': task['commit_sha'],
              'findings': json.loads(findings.read_text()).get('findings'),
              'reviewer': {'kind': 'independent_agent', 'session_id': next(iter(ids)),
                           'report': {'path': str(report), 'sha256': digest(report)},
                           'log': {'path': str(log), 'sha256': digest(log)}}}
    save(root / 'thirdparty-review.json', record)
    return result


# ----------------------------------------------------------------- deliver

def deliver(config, task, spec, handoff):
    root = root_of(handoff)
    from opdev.thirdparty_build import verify
    verify(task['artifact'], task, spec)
    worktree = spec['worktree']
    policy = delivery_policy(spec)
    commit = git(worktree, 'rev-parse', 'HEAD')
    if commit != task['commit_sha']:
        raise ThirdpartyError('source changed after review', 'delivery', 'source')
    chain = single_commit(spec, worktree, spec['base'], commit)
    message = git(worktree, 'log', '-1', '--format=%s', commit)
    if 'PTA' in message:
        raise ThirdpartyError('thirdparty commit message must not mention PTA: ' + message,
                              'review_material', 'commit_message')
    test_path = root / 'thirdparty-test.json'
    if not test_path.is_file():
        raise ThirdpartyError('delivery needs the thirdparty test receipt', 'review_material', 'test_receipt')
    test_receipt = json.loads(test_path.read_text())
    if test_receipt.get('commit') != commit or test_receipt.get('passed') is not True:
        raise ThirdpartyError('test receipt does not certify this commit', 'runtime_origin', 'test_receipt')
    plan, _ = load_plan(root)
    if test_receipt.get('test_plan_fingerprint') != execution_fingerprint(plan, 'test') or \
            test_receipt.get('build_plan_fingerprint') != execution_fingerprint(plan, 'build'):
        raise ThirdpartyError('executable plan changed after acceptance; rerun the affected stage',
                              'runtime_origin', 'test_receipt')
    if digest(Path(task['artifact']) / 'manifest.json') != test_receipt.get('artifact_manifest_sha256'):
        raise ThirdpartyError('accepted artifact manifest changed', 'runtime_origin', 'test_receipt')
    review_path = root / 'thirdparty-review.json'
    review = json.loads(review_path.read_text()) if review_path.is_file() else {}
    if not review.get('verification', {}).get('verified_at_commit'):
        raise ThirdpartyError('delivery needs the verified independent review', 'review_material',
                              'review_independence')
    verify_review(root, task, handoff, developer_session(handoff))
    changed = operator_files(spec, worktree, commit)
    return local_ready(root, spec, commit, changed, str(test_path), str(review_path))


# --------------------------------------------------------------------- main

def main():
    handoff = json.loads(Path(os.environ['OPDEV_HANDOFF']).read_text())
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    config, task, spec = request['config'], request['task'], request['spec']
    root = root_of(handoff)
    result_path = Path(os.environ['OPDEV_RESULT'])
    try:
        session_id = None
        if handoff.get('session_file'):
            session = Path(handoff['session_file'])
            session_id = json.loads(session.read_text()).get('session_id') if session.is_file() else None
        stage = handoff['stage']
        if stage in ('analyze', 'develop'):
            if stage == 'analyze' and not (root / 'thirdparty-plan.json').is_file():
                save_plan(root, scaffold(spec))
            if run_agent():
                return 0  # The agent recorded its own transport/environment failure.
            agent_result = json.loads(result_path.read_text()) if result_path.is_file() else {}
            if agent_result.get('status') != 'passed':
                return 0
        plan, _ = load_plan(root)
        if stage == 'analyze':
            validate(plan, spec, handoff.get('source_snapshots', {}), 'analyze')
            outcome = {'status': 'passed', 'mechanism_scope': 'none',
                       'summary': 'thirdparty analyze: frozen upstream chain, provider, ABI, API, scope recorded',
                       'evidence': [str(root / 'thirdparty-plan.json'),
                                    *(ref['path'] for ref in plan['upstream_chain']['source'])]}
        elif stage == 'develop':
            validate(plan, spec, handoff.get('source_snapshots', {}), 'develop')
            dirty = git(spec['worktree'], 'status', '--porcelain')
            head = git(spec['worktree'], 'rev-parse', 'HEAD')
            base = spec['base']
            commits = git(spec['worktree'], 'rev-list', '--count', base + '..' + head).strip()
            # Either the agent left uncommitted work for the host to commit, or it already
            # committed its own operator commit. Both are valid; an unchanged worktree is not.
            if not dirty and commits == '0':
                raise ThirdpartyError('develop finished without source or test changes',
                                      'implementation', 'scope')
            outcome = {'status': 'passed', 'mechanism_scope': 'none',
                       'summary': 'thirdparty develop: implementation and tests prepared; host commits next',
                       'evidence': [str(root / 'thirdparty-plan.json')]}
        elif stage == 'check':
            outcome = check(config, task, spec, handoff)
        elif stage == 'review':
            review_result = independent_review(config, task, spec, handoff)
            if review_result.get('status') != 'passed':
                save(result_path, review_result)
                return 0
            outcome = {'status': 'passed', 'mechanism_scope': 'none',
                       'summary': 'thirdparty independent review verified',
                       'evidence': [str(root / 'thirdparty-review.json')],
                       'review': verify_review(root, task, handoff, session_id)}
        elif stage == 'deliver':
            ready = deliver(config, task, spec, handoff)
            outcome = {'status': 'passed', 'mechanism_scope': 'none',
                       'summary': 'thirdparty local_ready aggregate prepared for primary integration; '
                                  'nothing pushed, no PR or Issue created',
                       'evidence': [str(root / 'local-ready.json')], 'local_ready': ready}
        elif stage == 'triage':
            raise ThirdpartyError('thirdparty has no triage route: native triage reads PTA/parity evidence',
                                  'review_material', 'triage_unsupported')
        else:
            raise ThirdpartyError('thirdparty stage is not supported by this route: ' + stage,
                                  'review_material', 'stage_unsupported')
        save(result_path, outcome)
        return 0
    except ThirdpartyError as exc:
        save(result_path, exc.result('blocked' if exc.kind == 'environment' else 'failed',
                                     [str(root / 'thirdparty-plan.json')]))
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
