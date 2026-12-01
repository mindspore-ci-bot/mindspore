"""Versioned test launcher: configuration in, original reports and provenance out.

Never imports device frameworks in the parent or rewrites a failed assertion.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import yaml

from opdev.util import format_argv, save


def compile_plan(definition, destination):
    """Compile operator-specific data into the existing test-plan protocol."""
    definition = Path(definition).resolve()
    data = yaml.safe_load(definition.read_text())
    if not isinstance(data, dict) or data.get('schema') != 1:
        raise ValueError('test definition requires schema=1')
    plan = {'runs': [], 'smoke': []}
    for group in plan:
        seen = set()
        for index, item in enumerate(data.get(group, [])):
            kind = item.get('kind')
            if kind not in ('pta', 'native', 'api', 'atk') or kind in seen:
                raise ValueError('one definition per category and group is required')
            seen.add(kind)
            mode = item.get('mode')
            if mode not in ('pytest', 'script', 'module'):
                raise ValueError('unknown test definition mode')
            if mode == 'pytest' and (not item.get('nodes') or kind == 'pta'):
                raise ValueError('pytest needs native/API nodes; PTA needs its frozen comparison runner')
            if mode in ('script', 'module') and (not item.get(mode) or not item.get('summary')):
                raise ValueError('checked script/module must produce its own typed summary')
            if not item.get('inputs'):
                raise ValueError('declare source/config/nested test inputs')
            codes = item.get('accepted_exit_codes', [0])
            if (not isinstance(codes, list) or not codes or
                    any(type(code) is not int or code < 0 for code in codes)):
                raise ValueError('accepted_exit_codes needs explicit nonnegative process exits')
            if item.get('device_target') not in (None, 'Ascend', 'CPU', 'GPU'):
                raise ValueError('invalid test device target')
            if item.get('orchestrates_children') and mode == 'pytest':
                raise ValueError('pytest is a real test process, not a controller')
            argv = ['{python}', '-m', 'opdev.task_runner', '--definition', str(definition),
                    '--group', group, '--index', str(index), '--artifact', '{artifact}',
                    '--attempt', '{attempt}', '--worktree', '{worktree}', '--device', '{device}']
            # Snapshot paths are resolved by the host, not guessed by an agent.
            for name in data.get('sources', []):
                if not isinstance(name, str) or not name.isidentifier():
                    raise ValueError('invalid source snapshot name')
                argv += ['--source', name, '{' + name + '}']
            run = {'kind': kind, 'argv': argv, 'cwd': '{attempt}',
                   'summary': '{attempt}/' + group + '-' + kind + '-host.json',
                   'inputs': [str(definition), *item['inputs']]}
            if item.get('count_unit') or mode == 'pytest':
                run['count_unit'] = item.get('count_unit', 'passed_tests')
            if kind == 'pta':
                if not item.get('registry'):
                    raise ValueError('PTA definition requires committed registry')
                run['registry'] = item['registry']
                if run['registry'] not in run['inputs']:
                    run['inputs'].append(run['registry'])
            plan[group].append(run)
    if not plan['runs']:
        raise ValueError('empty complete test scope')
    save(destination, plan)
    return plan


def run_item(item, values, group):
    kind = item['kind']
    directory = Path(values['attempt']) / (group + '-' + kind)
    directory.mkdir(parents=True, exist_ok=True)
    report = directory / 'runtime.json'
    env = dict(os.environ)
    controller = item.get('orchestrates_children') is True
    # This is the actual child invocation, not a warmup or a second model session.
    child = [values['python'], '-m', 'opdev.test_process', '--artifact', values['artifact'],
             '--report', str(report)]
    if item.get('device_target'):
        env.update(DEVICE_TARGET=item['device_target'], DEVICE_ID='0', MS_TEST_DEVICE_ID='0')
        child += ['--device-target', item['device_target']]
    if item['mode'] == 'pytest':
        junit = directory / 'junit.xml'
        args = format_argv(item['nodes'] + item.get('args', []), values)
        child += ['--module', 'pytest', '--', '-q', *args, '--junitxml=' + str(junit)]
    else:
        target = format_argv([item[item['mode']]], values)[0]
        arguments = format_argv(item.get('args', []), values)
        if controller:
            child = ([values['python'], target] if item['mode'] == 'script' else
                     [values['python'], '-m', target]) + arguments
        else:
            child += ['--' + item['mode'], target, '--', *arguments]
    cwd = Path(format_argv([item.get('cwd', '{attempt}')], values)[0])
    with (directory / 'child.log').open('wb') as output:
        proc = subprocess.run(child, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                              timeout=item.get('timeout', 3600), check=False)
    origin = {} if controller else (json.loads(report.read_text()) if report.exists() else
                                    {'origin_error': 'missing runtime report'})
    if origin.get('origin_error') or proc.returncode not in item.get('accepted_exit_codes', [0]):
        return {'verdict': 'failed', 'failure_kind': 'runtime_origin' if origin.get('origin_error') else 'unclassified',
                'effective_checks': 0, 'exit_code': proc.returncode,
                'runtime_reports': [] if controller else [str(report)]}
    if item['mode'] == 'pytest':
        cases = list(ElementTree.parse(junit).getroot().iter('testcase'))
        passed = sum(not any(x.tag in ('failure', 'error', 'skipped') for x in case) for case in cases)
        failures = sum(any(x.tag in ('failure', 'error') for x in case) for case in cases)
        return {'verdict': 'passed' if passed and not failures else 'failed', 'effective_checks': passed,
                'count_unit': 'passed_tests', 'passed': passed, 'failed': failures,
                'skipped': len(cases) - passed - failures, 'raw_junit': str(junit),
                'runtime_reports': [str(report)], 'exit_code': proc.returncode}
    summary = Path(format_argv([item['summary']], values)[0]).resolve()
    if not summary.is_relative_to(Path(values['attempt']).resolve()):
        raise ValueError('child summary must be inside current attempt')
    result = json.loads(summary.read_text())
    if result.get('verdict') not in ('passed', 'passed_with_deferred', 'failed'):
        raise ValueError('child summary lacks an explicit verdict')
    if type(result.get('effective_checks')) is not int or result['effective_checks'] < 0:
        raise ValueError('child summary lacks explicit effective checks')
    if controller and not result.get('runtime_reports'):
        raise ValueError('test controller must supply actual child-process runtime reports')
    # Preserve raw totals/units. The parent project stage still validates scoped exceptions.
    result['runtime_reports'] = list(dict.fromkeys([*result.get('runtime_reports', []),
                                                   *([] if controller else [str(report)])]))
    result['child_summary'] = str(summary)
    result['exit_code'] = proc.returncode
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--definition', required=True)
    p.add_argument('--compile', dest='destination')
    p.add_argument('--group', default='runs', choices=('runs', 'smoke'))
    p.add_argument('--index', type=int, default=0)
    for key in ('artifact', 'attempt', 'worktree', 'device'):
        p.add_argument('--' + key)
    p.add_argument('--source', nargs=2, action='append', default=[])
    args = p.parse_args()
    if args.destination:
        compile_plan(args.definition, args.destination)
        return 0
    data = yaml.safe_load(Path(args.definition).read_text())
    if not isinstance(data, dict) or data.get('schema') != 1:
        raise ValueError('test definition requires schema=1')
    values = {key: getattr(args, key) for key in ('artifact', 'attempt', 'worktree', 'device')}
    values.update(dict(args.source), python=sys.executable)
    item = data[args.group][args.index]
    output = Path(args.attempt) / (args.group + '-' + item['kind'] + '-host.json')
    try:
        result = run_item(item, values, args.group)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        result = {'verdict': 'failed', 'failure_kind': 'environment', 'effective_checks': 0,
                  'error': str(exc), 'runtime_reports': []}
    save(output, result)
    return 0 if result['verdict'] in ('passed', 'passed_with_deferred') else 1


if __name__ == '__main__':
    raise SystemExit(main())
