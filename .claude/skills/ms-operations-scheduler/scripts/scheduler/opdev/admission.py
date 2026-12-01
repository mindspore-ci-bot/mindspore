"""Run the frozen PTA source and adapter admission gate before operator development."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess

from opdev.util import format_argv, save


class AdmissionBlocked(ValueError):
    def __init__(self, message, kind='environment'):
        super().__init__(message)
        self.kind = kind


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected(case, method):
    if case == method:
        return True
    if '.' not in case or '.' not in method:
        return False
    case_class, case_method = case.rsplit('.', 1)
    source_class, source_method = method.rsplit('.', 1)
    # PyTorch device instantiation rewrites the class and appends _npu plus
    # a dtype suffix. Restrict the suffix so test_isin cannot absorb the
    # distinct test_isin_different_dtypes source method.
    if case_class not in (source_class, source_class + 'PRIVATEUSE1', source_class + 'NPU'):
        return False
    return case_method == source_method + '_npu' or case_method.startswith(source_method + '_npu_')


def source_methods(path):
    tree = ast.parse(path.read_text())
    return {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}


def inspect_plan(plan, snapshots):
    sources = plan.get('sources')
    if not isinstance(sources, list) or not sources:
        raise AdmissionBlocked('admission requires frozen PTA source files and methods')
    selected_methods = []
    for item in sources:
        snapshot = snapshots.get(item.get('snapshot'))
        if not snapshot:
            raise AdmissionBlocked('unknown frozen source snapshot: ' + str(item.get('snapshot')))
        root = Path(snapshot).resolve()
        path = (root / item.get('path', '')).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.suffix != '.py':
            raise AdmissionBlocked('missing or invalid frozen PTA source: ' + str(path))
        if sha256(path) != item.get('sha256'):
            raise AdmissionBlocked('frozen source hash changed: ' + str(path))
        defined = source_methods(path)
        methods = item.get('methods')
        if not isinstance(methods, list) or not methods:
            raise AdmissionBlocked('selected PTA methods missing: ' + str(path))
        kinds = item.get('method_kinds', {})
        if (not item.get('target_api') or set(kinds) != set(methods) or
                any(kind not in ('numerical', 'metadata', 'exception', 'negative', 'contract', 'layout', 'random')
                    for kind in kinds.values())):
            raise AdmissionBlocked('selected methods need target API and test-kind classification')
        if not any(kind in ('numerical', 'metadata', 'exception', 'negative', 'contract') for kind in kinds.values()):
            raise AdmissionBlocked('selected methods have no numeric or API contract check')
        if any(m.split('.')[-1] not in defined for m in methods) and not item.get('dynamic_reason'):
            raise AdmissionBlocked('selected PTA method missing from frozen source: ' + str(path))
        selected_methods.extend(methods)
    adapter = plan.get('adapter', {})
    if adapter.get('status') not in ('supported', 'partial'):
        raise AdmissionBlocked('adapter cannot express this task input', 'shared_mechanism')
    for name in adapter.get('evidence', []):
        if not Path(name).is_file():
            raise AdmissionBlocked('adapter evidence missing: ' + str(name))
    if adapter['status'] == 'partial' and not (adapter.get('deferred') and adapter.get('authorization')):
        raise AdmissionBlocked('partial adapter needs exact deferred cases and user scope', 'shared_mechanism')
    baseline = plan.get('baseline', {})
    if not isinstance(baseline.get('argv'), list) or not baseline['argv'] or not baseline.get('reports'):
        raise AdmissionBlocked('original PTA baseline command/reports missing')
    return selected_methods, baseline


def run(request, plan):
    config, spec = request['config'], request['spec']
    methods, baseline = inspect_plan(plan, config.get('source_snapshots', {}))
    if plan.get('schema') == 2:
        from opdev.task_material import preflight
        try:
            readiness = preflight(plan, spec)
        except ValueError as exc:
            raise AdmissionBlocked(str(exc), 'test_assets') from exc
    else:
        readiness = None  # Do not retroactively upgrade legacy admission evidence.
    directory = Path(request['directory'])
    values = {'attempt': directory, 'worktree': spec['worktree'], 'operator': spec['operator'],
              'device': request.get('device', ''), 'python': config.get('python', os.sys.executable),
              **config.get('source_snapshots', {})}
    argv = format_argv(baseline['argv'], values)
    cwd = Path(format_argv([baseline.get('cwd', '{attempt}')], values)[0])
    with (directory / 'admission-baseline.log').open('wb') as log:
        result = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=False)
    rows = []
    read_reports = set()
    for pattern in baseline['reports']:
        expanded = format_argv([pattern], values)[0]
        for path in sorted(Path('/').glob(expanded.lstrip('/'))):
            if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
                raise AdmissionBlocked('baseline report outside attempt directory')
            if path.name != 'methods.jsonl':
                continue  # A runner may also list summary.json as supporting evidence.
            if path.resolve() in read_reports:
                continue
            read_reports.add(path.resolve())
            try:
                rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
            except json.JSONDecodeError as exc:
                raise AdmissionBlocked('invalid methods.jsonl report: ' + str(path)) from exc
    if not rows:
        raise AdmissionBlocked('original PTA baseline collected no methods; exit=' + str(result.returncode))
    statuses = {}
    for method in methods:
        matches = [row for row in rows if selected(row.get('case', ''), method)]
        if not matches:
            raise AdmissionBlocked('selected PTA method absent from original baseline: ' + method)
        statuses[method] = [row.get('status') for row in matches]
    runnable = sum('passed' in values for values in statuses.values())
    if runnable == 0:
        raise AdmissionBlocked('all selected original PTA methods failed or skipped on target chip')
    report = {'source_methods': methods, 'statuses': statuses, 'passed_methods': runnable,
              'baseline_exit': result.returncode, 'adapter': plan['adapter'], 'ms_preflight': readiness}
    save(Path(config['state']) / 'tasks' / request['task']['id'] / 'admission-result.json', report)
    return {'status': 'passed', 'failure_kind': 'unclassified',
            'summary': 'PTA admission: ' + str(runnable) + ' runnable methods; failed/skipped methods remain unverified',
            'evidence': [str(directory / 'admission-baseline.log')]}


def main():
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    task_dir = Path(request['config']['state']) / 'tasks' / request['task']['id']
    try:
        plan = json.loads((task_dir / 'admission-plan.json').read_text())
        outcome = run(request, plan)
    except AdmissionBlocked as exc:
        outcome = {'status': 'blocked', 'failure_kind': exc.kind, 'summary': str(exc),
                   'evidence': [str(task_dir / 'admission-plan.json')]}
    save(os.environ['OPDEV_RESULT'], outcome)


if __name__ == '__main__':
    main()
