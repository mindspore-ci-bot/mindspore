"""Thirdparty acceptance: fixed upstream categories, real dual-end ATK, honest denominators.

Numerals come only from the runner receipts. Every category must produce a
positive denominator; nothing is inferred from agent narration.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree

from opdev.util import digest, format_argv, git, save
from opdev.thirdparty import ThirdpartyError, is_thirdparty, load_plan, validate, execution_fingerprint
from opdev import thirdparty_build

RESULT = 'thirdparty-test.json'
BRIDGE = 'bridge/'


def _bridge_entries(manifest):
    """Resolve the real ABI-suffixed extension name recorded at freeze time."""
    files = manifest.get('files') or {}
    names = [name for name in files if name.startswith(BRIDGE) and
             Path(name).name.startswith('_ms_ops') and name.endswith('.so')]
    if not names:
        raise ThirdpartyError('bridge artifact records no _ms_ops extension',
                              'runtime_origin', 'atk_extension')
    return names


def allocated_device(request):
    """The worker exports ASCEND_RT_VISIBLE_DEVICES=<physical>; the runner sees logical 0."""
    physical = request.get('device')
    env = os.environ.get('ASCEND_RT_VISIBLE_DEVICES')
    if env is not None and str(env).strip() not in ('', str(physical)):
        raise ThirdpartyError('worker device export differs from the allocated NPU: ' +
                              str(env) + ' vs ' + str(physical), 'environment', 'device_identity')
    logical = os.environ.get('DEVICE_ID', '0')
    if str(logical) != '0':
        raise ThirdpartyError('visible device mapping requires logical DEVICE_ID=0, got ' + str(logical),
                              'environment', 'device_identity')
    return {'physical': physical, 'logical': 0,
            'visible_devices': env if env is not None else str(physical),
            'binding': 'ASCEND_RT_VISIBLE_DEVICES=<physical>; runner --device must stay logical 0'}


def paired_checks(output, expected, artifact, worktree, operator, manifest, device):
    """Validate the PR's shared ATK runner receipts; never re-derive accuracy here."""
    root = Path(output)
    run_path, summary_path = root / 'run.json', root / 'summary.json'
    if not run_path.is_file() or not summary_path.is_file():
        raise ThirdpartyError('paired run lacks run.json/summary.json: ' + str(root),
                              'test_assets', 'atk_receipt')
    run = json.loads(run_path.read_text())
    summary = json.loads(summary_path.read_text())
    if run.get('status') != 'passed':
        raise ThirdpartyError('paired run status is ' + str(run.get('status')),
                              'test_framework', 'atk_receipt')
    phases = [phase.get('phase') for phase in run.get('phases', [])]
    if phases != ['prepare', 'torch_npu', 'msadapter', 'compare'] or \
            any(phase.get('exit_code') != 0 for phase in run['phases']):
        raise ThirdpartyError('paired run did not complete all four isolated phases',
                              'test_framework', 'atk_receipt')
    if summary.get('baseline') != 'real upstream torch_npu':
        raise ThirdpartyError('ATK summary does not name the real torch_npu baseline',
                              'test_framework', 'atk_baseline')
    groups = summary.get('groups')
    if not isinstance(groups, dict) or groups != {name: {'total': count, 'passed': count}
                                                  for name, count in expected.items()}:
        raise ThirdpartyError('paired case scope differs from the declared groups: ' + json.dumps(groups),
                              'test_framework', 'atk_scope')
    total, passed = summary.get('total'), summary.get('passed')
    if type(total) is not int or total <= 0 or passed != total or \
            sum(item['total'] for item in groups.values()) != total:
        raise ThirdpartyError('paired run has no positive, fully passing denominator',
                              'test_framework', 'atk_scope')
    manifest_path = root / 'paired-cases.json'
    if not manifest_path.is_file() or digest(manifest_path) != run.get('manifest_sha256'):
        raise ThirdpartyError('paired case manifest changed after preparation',
                              'runtime_origin', 'atk_manifest')
    rows = json.loads(manifest_path.read_text())
    if len({row.get('id') for row in rows}) != len(rows) or len(rows) != total:
        raise ThirdpartyError('paired manifest ids are duplicated or differ from the summary',
                              'test_framework', 'atk_scope')
    cases = summary.get('cases', [])
    if len(cases) != total or {c.get('id') for c in cases} != {c.get('id') for c in rows} or \
            any(c.get('result') is not True for c in cases):
        raise ThirdpartyError('paired per-case results disagree with the summary or case manifest',
                              'test_framework', 'atk_scope')
    for name, sha in run.get('sources', {}).items():
        if not Path(name).is_file() or digest(name) != sha:
            raise ThirdpartyError('paired executable source changed: ' + name,
                                  'runtime_origin', 'atk_source')
    bridge = _bridge_entries(manifest)[0]
    extension = (Path(artifact) / manifest['overlay']['extension_file']).resolve()
    run_device = run.get('device')
    if run_device != device['logical']:
        raise ThirdpartyError('paired run used device ' + str(run_device) +
                              ' instead of the allocated logical device 0',
                              'environment', 'device_identity')
    info = {}
    for backend in ('torch_npu', 'msadapter'):
        info_path = root / (backend + '-runtime.json')
        if not info_path.is_file():
            raise ThirdpartyError('paired run lacks ' + backend + ' runtime provenance',
                                  'runtime_origin', 'atk_runtime')
        record = json.loads(info_path.read_text())
        info[backend] = record
        api = Path(record.get('api', ''))
        if not api.is_file() or digest(api) != record.get('api_sha256'):
            raise ThirdpartyError(backend + ' API source is missing or changed: ' + str(api),
                                  'runtime_origin', 'atk_runtime')
        if record.get('device') != device['logical']:
            raise ThirdpartyError(backend + ' end ran on device ' + str(record.get('device')),
                                  'environment', 'device_identity')
        if backend == 'torch_npu':
            if 'msa_thirdparty' in api.parts or 'msadapter' in api.parts:
                raise ThirdpartyError('the reference end ran MSAdapter instead of torch_npu',
                                      'runtime_origin', 'atk_runtime')
        else:
            if not api.resolve().is_relative_to(Path(worktree).resolve()):
                raise ThirdpartyError('the adapter end did not import the operator worktree',
                                      'runtime_origin', 'atk_runtime')
            if Path(record.get('extension', '')).resolve() != extension or \
                    not Path(extension).is_file() or digest(extension) != record.get('extension_sha256'):
                raise ThirdpartyError('adapter used a different bridge extension than the frozen artifact',
                                      'runtime_origin', 'atk_extension')
    cann = info['torch_npu'].get('cann')
    if not cann or cann != info['msadapter'].get('cann'):
        raise ThirdpartyError('paired ends used different CANN paths', 'runtime_origin', 'atk_native')
    return total, {'output': str(root), 'summary': str(summary_path), 'run': str(run_path),
                   'manifest_sha256': run['manifest_sha256'], 'baseline': summary['baseline'],
                   'groups': groups, 'operator': operator, 'extension': bridge,
                   'extension_sha256': info['msadapter']['extension_sha256'],
                   'cann': cann, 'device': device}


def pytest_checks(junit_path):
    path = Path(junit_path)
    if not path.is_file():
        raise ThirdpartyError('pytest category produced no junit report: ' + str(path),
                              'test_framework', 'junit')
    cases = list(ElementTree.parse(path).iter('testcase'))
    passed, failures, skipped = 0, [], []
    for case in cases:
        if [child for child in case if child.tag in ('failure', 'error')]:
            failures.append(case.get('name') or '?')
        elif any(child.tag == 'skipped' for child in case):
            skipped.append(case.get('name') or '?')
        else:
            passed += 1
    if failures or not passed:
        raise ThirdpartyError('pytest category has failures or no passing case: ' +
                              json.dumps({'passed': passed, 'failed': failures, 'skipped': skipped}),
                              'implementation', 'pytest_result')
    return passed, {'junit': str(path), 'passed': passed, 'skipped': skipped}


def paired_output(parent, started):
    """The shared runner creates one fresh random child, not a fixed directory."""
    parent = Path(parent)
    candidates = [parent] if (parent / 'run.json').is_file() else [p.parent for p in parent.glob('*/run.json')]
    fresh = [p for p in candidates if (p / 'run.json').stat().st_mtime_ns >= started]
    if len(fresh) != 1:
        raise ThirdpartyError('expected one fresh paired output, found ' + str(len(fresh)) + ': ' + str(parent),
                              'test_framework', 'atk_output')
    return fresh[0]


def pytest_runtime(path, spec, artifact, manifest, check_kind):
    """JUnit alone could be an upstream-only run, so verify the actual DUT binding."""
    path = Path(path)
    if not path.is_file():
        raise ThirdpartyError('ordinary pytest lacks DUT runtime provenance', 'runtime_origin', 'pytest_runtime')
    data = json.loads(path.read_text())
    api = Path(data.get('api', '')).resolve()
    package = Path(spec['worktree']) / 'mindspore/python/mindspore/msa_thirdparty'
    library = spec['operator'].split('.')[0]
    if not api.is_file() or not api.is_relative_to((package / library).resolve()) or \
            digest(api) != data.get('api_sha256'):
        raise ThirdpartyError('ordinary pytest did not bind the requested MSAdapter library API',
                              'runtime_origin', 'pytest_runtime')
    if check_kind == 'numerical':
        expected = (Path(artifact) / manifest['overlay']['extension_file']).resolve()
        if Path(data.get('extension', '')).resolve() != expected or \
                digest(expected) != data.get('extension_sha256'):
            raise ThirdpartyError('ordinary numerical pytest used another bridge',
                                  'runtime_origin', 'pytest_runtime')
        if Path(data.get('mindspore', '')).resolve() != Path(manifest['external_sdk']['path']).resolve():
            raise ThirdpartyError('ordinary numerical pytest used another MindSpore SDK',
                                  'runtime_origin', 'pytest_runtime')
        if data.get('device') != 0 or data.get('device_type') != 'npu':
            raise ThirdpartyError('ordinary numerical pytest lacks actual logical npu:0 output verification',
                                  'runtime_origin', 'pytest_runtime')
    return {'path': str(path), 'sha256': digest(path), 'api': str(api), 'check_kind': check_kind}


def run(config, task, spec, request):
    root = Path(config['state']) / 'tasks' / task['id']
    directory = Path(request['directory'])
    artifact = task.get('artifact')
    if not artifact:
        raise ThirdpartyError('thirdparty test needs the frozen bridge artifact', 'artifact_freeze', 'artifact')
    manifest = thirdparty_build.verify(artifact, task, spec)
    plan, _ = load_plan(root)
    validate(plan, spec, config.get('source_snapshots', {}), 'test')
    if manifest.get('build_plan_fingerprint') != execution_fingerprint(plan, 'build'):
        raise ThirdpartyError('build declaration changed; rebuild before testing', 'build_config', 'build_input')
    test_fingerprint = execution_fingerprint(plan, 'test')
    if git(spec['worktree'], 'rev-parse', 'HEAD') != task['commit_sha']:
        raise ThirdpartyError('test source changed after build', 'implementation', 'source')
    device = allocated_device(request)
    overlay = manifest['overlay']
    bridge = _bridge_entries(manifest)[0]
    values = {'worktree': spec['worktree'], 'attempt': str(directory), 'artifact': artifact,
              'python': config.get('python', sys.executable), 'device': str(device['logical']),
              'physical_device': str(device['physical']), 'task_id': task['id'],
              'commit': task.get('commit_sha') or '', 'revision': task['revision'],
              # The shared common runner consumes these three exactly:
              # msadapter from the worktree, an msa_thirdparty-only MS overlay, logical device 0.
              'adapter': str(Path(artifact) / overlay['adapter_path']),
              'mindspore_path': str(Path(artifact) / overlay['mindspore_path']),
              'extension': str((Path(artifact) / overlay['extension_file']).resolve()),
              # Plan argv may reference the task chip (e.g. --thirdparty-chip); it must be the
              # spec's real chip, never a literal placeholder left for the child process.
              'chip': spec.get('chip') or config.get('default_chip'),
              'bridge': bridge}
    categories, reports = [], []
    for item in plan['test']['categories']:
        kind, ident = item['kind'], item['id']
        for ref in item.get('inputs', []):
            path = Path(format_argv([ref['path']], values)[0])
            if not path.is_file() or digest(path) != ref['sha256']:
                raise ThirdpartyError('test input is missing or changed: ' + str(path),
                                      'test_assets', 'test_input')
        argv = format_argv(item['argv'], values)
        cwd = format_argv([item.get('cwd', '{attempt}')], values)[0]
        started = time.time_ns()
        with (directory / (ident + '.log')).open('wb') as log:
            completed = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=item.get('timeout', 7200), check=False)
        if completed.returncode:
            raise ThirdpartyError('test category ' + ident + ' failed with exit ' + str(completed.returncode),
                                  'implementation' if kind == 'pytest' else 'test_framework', 'test_run')
        if kind == 'atk':
            output = paired_output(format_argv([item['output']], values)[0], started)
            count, detail = paired_checks(output, item['expected_groups'],
                                          artifact, spec['worktree'], spec['operator'], manifest, device)
            unit = 'numeric_checks'
            reports.append(detail['summary'])
        else:
            junit = Path(format_argv([item['junit']], values)[0])
            if not junit.is_file() or junit.stat().st_mtime_ns < started:
                raise ThirdpartyError('pytest produced no fresh JUnit report', 'test_framework', 'junit')
            count, detail = pytest_checks(junit)
            runtime = Path(format_argv([item['runtime_report']], values)[0])
            if not runtime.is_file() or runtime.stat().st_mtime_ns < started:
                raise ThirdpartyError('pytest produced no fresh DUT runtime provenance',
                                      'runtime_origin', 'pytest_runtime')
            detail['runtime'] = pytest_runtime(runtime, spec, artifact, manifest, item['check_kind'])
            reports.append(str(runtime))
            unit = 'passed_tests'
        categories.append({'id': ident, 'kind': kind, 'count': count, 'unit': unit, 'detail': detail})
    if not categories:
        raise ThirdpartyError('no positive acceptance checks were produced', 'acceptance_validator',
                              'effective_checks')
    core = manifest['external_sdk']
    for entry in core.get('libraries', []):
        path = Path(entry['path'])
        if not path.is_file() or digest(path) != entry.get('sha256'):
            raise ThirdpartyError('installed MindSpore core library changed: ' + str(path),
                                  'environment', 'sdk_core')
    receipt = {'schema': 1, 'task_kind': 'thirdparty', 'operator': spec['operator'],
               'test_plan_fingerprint': test_fingerprint,
               'build_plan_fingerprint': manifest['build_plan_fingerprint'],
               'artifact_manifest_sha256': digest(Path(artifact) / 'manifest.json'),
               'commit': task['commit_sha'], 'artifact': artifact,
               'bridge': {'name': _bridge_entries(manifest)[0],
                          'sha256': manifest['files'][_bridge_entries(manifest)[0]]['sha256']},
               'sdk_core': {k: core[k] for k in ('path', 'sha256', 'version', 'libraries')},
               'device': device, 'verified_categories': len(categories), 'passed': True,
               'categories': categories, 'runtime_reports': reports, 'full_wheel_built': False,
               'scope': {'chips_executed': [spec.get('chip')],
                         'chips_unverified': [chip for chip in ('A2', 'A5') if chip != spec.get('chip')],
                         'boundary': 'SDK bridge artifact only; installed MindSpore core verified separately'}}
    if execution_fingerprint(plan, 'test') != test_fingerprint:
        raise ThirdpartyError('test inputs changed during execution', 'test_framework', 'test_input')
    save(root / RESULT, receipt)
    return receipt


def main():
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    config, task, spec = request['config'], request['task'], request['spec']
    if not is_thirdparty(spec):
        raise SystemExit('thirdparty_test is not a native stage')
    try:
        receipt = run(config, task, spec, request)
        save(os.environ['OPDEV_RESULT'], {
            'status': 'passed', 'mechanism_scope': 'none',
            'summary': 'thirdparty acceptance completed; separate denominators in categories: ' +
                       ','.join(c['id'] for c in receipt['categories']),
            'artifact': receipt['artifact'],
            'runtime_reports': receipt['runtime_reports'],
            'category_results': {c['id']: {'count': c['count'], 'unit': c['unit']}
                                 for c in receipt['categories']},
            'evidence': [str(Path(config['state']) / 'tasks' / task['id'] / RESULT),
                         *receipt['runtime_reports']]})
    except ThirdpartyError as exc:
        save(os.environ['OPDEV_RESULT'], exc.result('blocked' if exc.kind == 'environment' else 'failed',
                                                    [str(Path(request['directory']) / 'test.log')]))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
