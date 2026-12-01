"""Explicit build and test runners, recording receipts in the existing operator skill."""
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

from opdev.util import digest, format_argv, save
from opdev.failure import classify
from opdev import lifecycle, facts


def _tensor_dtypes(value):
    if isinstance(value, dict):
        if 'dtype' in value and ('shape' in value or value.get('tensor')):
            yield str(value['dtype'])
        for key, child in value.items():
            if key not in ('error', 'traceback'):
                yield from _tensor_dtypes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _tensor_dtypes(child)


def _condition_matches(event, condition):
    if set(condition) - {'dtype', 'dtypes', 'phase', 'devices', 'kwargs'}:
        return False
    actual_dtypes = set(_tensor_dtypes(event.get('args', [])))
    if 'dtype' in condition:
        if not isinstance(condition['dtype'], str) or condition['dtype'] not in actual_dtypes:
            return False
    if 'dtypes' in condition:
        allowed = condition['dtypes']
        if ('dtype' in condition or not isinstance(allowed, list) or not allowed or
                any(not isinstance(value, str) or not value for value in allowed) or
                len(set(allowed)) != len(allowed) or not actual_dtypes or
                not actual_dtypes.issubset(set(allowed))):
            return False
    if 'phase' in condition and event.get('phase') != condition['phase']:
        return False
    if 'devices' in condition:
        devices = {str(item.get('ms_device', '')).split(':')[0] for item in event.get('inputs', [])}
        if devices != set(condition['devices']):
            return False
    if 'kwargs' in condition:
        kwargs = condition['kwargs']
        if not isinstance(kwargs, dict) or not kwargs or any(event.get('kwargs', {}).get(k) != v
                                                       for k, v in kwargs.items()):
            return False
    return True


def _authorized_out_event(event):
    """Recognize the frozen observer's explicit out exclusion, never a target failure."""
    if event.get('status') != 'excluded_out':
        return False
    kwargs = event.get('kwargs')
    if isinstance(kwargs, dict):
        return kwargs.get('out') is not None
    # common/case.py tracing branch emits this sparse record only for out != None.
    # Do not accept arbitrary sparse exclusions or reinterpret blocked/mismatch events.
    return (kwargs is None and event.get('phase') == 'pta_tracing' and
            event.get('error') == 'out= outside phase-one scope')


def scoped_deferments(summary, task_doc, directory):
    """Accept only named case-local failures with raw method evidence and a usable core path."""
    if task_doc.get('public_mechanism_status') != 'scoped_deferred':
        raise ValueError('partial result requires scoped_deferred task decision')
    planned = {item['id']: item for item in task_doc.get('public_mechanism_cases', [])}
    listed = summary.get('deferred_cases', [])
    reports = summary.get('raw_reports', [])
    if not planned or not listed or not reports or summary.get('effective_checks', 0) <= 0:
        raise ValueError('partial result needs exact deferred cases, raw reports and effective checks')
    if not summary.get('runtime_reports'):
        raise ValueError('partial result needs runtime-origin evidence')
    by_case = {}
    ids = set()
    for item in listed:
        case = item.get('case', '').removeprefix('__main__.')
        ident = item.get('id')
        if not case or case in by_case or ident not in planned or not item.get('error_signature'):
            raise ValueError('duplicate or unplanned deferred method')
        if item.get('condition') != planned[ident].get('condition'):
            raise ValueError('deferred condition differs from task plan')
        by_case[case] = item
        ids.add(ident)
    if ids != set(planned):
        raise ValueError('some planned deferred cases lack a raw method')
    rows = {}
    for name in reports:
        path = Path(name).resolve()
        if path.name != 'methods.jsonl' or not path.is_file() or not path.is_relative_to(directory.resolve()):
            raise ValueError('partial result raw report missing or outside attempt')
        for line in path.read_text().splitlines():
            row = json.loads(line)
            case = row['case'].removeprefix('__main__.')
            if case in rows:
                raise ValueError('duplicate method in partial reports: ' + case)
            rows[case] = row
    if not rows or not any(row['status'] == 'passed' for row in rows.values()):
        raise ValueError('partial result has no passing core-path method')
    other = {}
    for item in task_doc.get('quality', {}).get('acceptance', {}).get('exceptions', []):
        case = item.get('case', '').removeprefix('__main__.')
        if item.get('category') != 'shared_mechanism_deferred' and case:
            other[case] = item
    nonpassing = {case for case, row in rows.items() if row['status'] != 'passed'}
    if nonpassing != set(by_case) | (nonpassing & set(other)):
        raise ValueError('raw nonpassing methods differ from declared deferments and reviewed exceptions')
    for case in nonpassing & set(other):
        if case in by_case or rows[case]['status'] != other[case].get('raw_status'):
            raise ValueError('overlapping or changed non-deferred exception: ' + case)
    for case, item in by_case.items():
        failures = [event for event in rows[case].get('events', [])
                    if event.get('status') != 'passed' and not _authorized_out_event(event)]
        if not failures or any(item['error_signature'] not in json.dumps(event, ensure_ascii=False) or
                               not _condition_matches(event, item['condition']) for event in failures):
            raise ValueError('deferred failure signature/condition changed: ' + case)
    return sorted(ids)


def scoped_api_deferments(summary, task_doc, directory):
    """Verify every deferred API failure against the original JUnit result."""
    if task_doc.get('public_mechanism_status') != 'scoped_deferred':
        raise ValueError('API partial result requires scoped_deferred task decision')
    planned = {item['id']: item for item in task_doc.get('public_mechanism_cases', [])}
    listed = summary.get('deferred_cases', [])
    report = summary.get('raw_junit')
    if not planned or not listed or not report or summary.get('whole_suite_passed') is not False or \
            summary.get('effective_checks', 0) <= 0 or not summary.get('runtime_reports'):
        raise ValueError('API partial result needs planned cases, original JUnit, passing core and runtime origin')
    path = Path(report).resolve()
    if not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError('API JUnit is outside this test attempt or missing')
    cases = list(ElementTree.parse(path).iter('testcase'))
    failures = {}
    passed = 0
    for case in cases:
        name = case.get('name', '')
        bad = [child for child in case if child.tag in ('failure', 'error')]
        if bad:
            if not name or name in failures or len(bad) != 1:
                raise ValueError('invalid or duplicate failed API testcase')
            failures[name] = (bad[0].get('message') or '') + '\n' + (bad[0].text or '')
        elif not any(child.tag == 'skipped' for child in case):
            passed += 1
    if not passed or not failures:
        raise ValueError('API partial result has no passing core or no raw failure')
    declared = {}
    ids = set()
    for item in listed:
        if not isinstance(item, dict):
            raise ValueError('API deferred case needs structured identity')
        ident, name, signature = item.get('id'), item.get('case'), item.get('error_signature')
        if ident not in planned or not name or name in declared or not signature:
            raise ValueError('duplicate or unplanned API deferred case')
        if item.get('condition', planned[ident]['condition']) != planned[ident]['condition']:
            raise ValueError('API deferred condition differs from task plan')
        declared[name] = item
        ids.add(ident)
    if ids != set(planned) or set(declared) != set(failures):
        raise ValueError('API JUnit failures differ from planned deferred cases')
    for name, item in declared.items():
        if item['error_signature'] not in failures[name]:
            raise ValueError('API deferred failure signature changed: ' + name)
    return sorted(ids)


def scoped_native_deferments(summary, task_doc, directory):
    """Keep failures visible, allowing diagnosed KBK mechanism regressions only."""
    ids = scoped_api_deferments(summary, task_doc, directory)
    def read_evidence(ref):
        path = Path(ref['path']).resolve()
        if not path.is_file() or digest(path) != ref.get('sha256'):
            raise ValueError('native baseline evidence missing or changed')
        return path
    baseline = summary.get('native_baseline') or {}
    manifest_path = read_evidence(baseline['manifest'])
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('commit') != task_doc['base_commit']:
        raise ValueError('native baseline is not the unmodified task base')
    runtime = json.loads(read_evidence(baseline['runtime']).read_text())
    artifact = manifest_path.parent
    if runtime.get('origin_error') or runtime.get('artifact') != str(artifact) or not runtime.get('loaded_artifacts'):
        raise ValueError('native baseline lacks verified runtime origin')
    for loaded in runtime['loaded_artifacts']:
        path = Path(loaded['path']).resolve()
        if not path.is_relative_to(artifact / 'runtime'):
            raise ValueError('native baseline loaded another artifact')
        record = manifest['files'].get(str(path.relative_to(artifact / 'runtime')), {})
        if record.get('sha256') != loaded.get('sha256') or digest(path) != loaded['sha256']:
            raise ValueError('native baseline library hash differs from manifest')
    before = {}
    for case in ElementTree.parse(read_evidence(baseline['junit'])).iter('testcase'):
        name = case.get('name', '')
        if not name or name in before:
            raise ValueError('ambiguous native baseline testcase')
        before[name] = case
    after = list(ElementTree.parse(summary['raw_junit']).iter('testcase'))
    if set(before) != {case.get('name') for case in after}:
        raise ValueError('native baseline and current test scope differ')
    for item in summary['deferred_cases']:
        case = before[item['case']]
        errors = [x for x in case if x.tag in ('failure', 'error')]
        if not errors:
            planned = [entry for entry in task_doc.get('public_mechanism_cases', [])
                       if entry.get('id') == item['id']]
            entry = planned[0] if len(planned) == 1 else {}
            if (case.find('skipped') is not None or task_doc.get('mode') != 'repair' or
                    entry.get('classification') != 'kbk_public_mechanism_regression' or
                    entry.get('condition', {}).get('mode') != 'KBK'):
                raise ValueError('native regression or untested base cannot be deferred: ' + item['case'])
            for key in ('mechanism', 'root_cause', 'repair_attempts', 'reason', 'impact', 'unaffected_core_path'):
                if not isinstance(entry.get(key), str) or not entry[key].strip():
                    raise ValueError('KBK regression needs diagnosis and attempted repair: ' + key)
            if not entry.get('evidence'):
                raise ValueError('KBK regression needs source and diagnosis evidence')
            for proof in entry['evidence']:
                read_evidence(dict(proof, path=str(directory / proof['path'])))
            continue
        signature = item.get('baseline_error_signature')
        if not signature or not any(signature in ((x.get('message') or '') + '\n' + (x.text or '')) for x in errors):
            raise ValueError('native baseline failure signature not reviewed')
    return ids


def main():
    request = json.loads(Path(os.environ['OPDEV_REQUEST']).read_text())
    config, task, spec = request['config'], request['task'], request['spec']
    from opdev import thirdparty
    if thirdparty.is_thirdparty(spec):
        # Thirdparty build/test have their own receipts; native runners are never used.
        if task['stage'] == 'build':
            from opdev import thirdparty_build
            return thirdparty_build.main()
        if task['stage'] == 'test':
            from opdev import thirdparty_test
            return thirdparty_test.main()
        raise ValueError('thirdparty stage has no project runner: ' + task['stage'])
    directory = Path(request['directory'])
    task_path = Path(config['state']) / 'tasks' / task['id'] / 'task.json'
    tool = Path(config['skill']) / 'scripts/operator_task.py'
    build_repo = (request.get('build_slot') or spec['worktree']
                  if config.get('build_mode') in ('worktree', 'slots') else config['build_repo'])
    values = {'worktree': spec['worktree'], 'build_repo': build_repo, 'task_json': task_path,
              'artifact': task.get('artifact') or '', 'attempt': directory,
              'device': request.get('device', ''), 'python': config.get('python', sys.executable)}
    values.update(config.get('source_snapshots', {}))
    if task['stage'] == 'build':
        command = format_argv(config['build_command'], values)
        try:
            subprocess.run([sys.executable, str(tool), 'run', '--task', str(task_path), '--kind', 'build',
                            '--source-repo', build_repo, '--cwd', build_repo, '--', *command], check=True)
        except subprocess.CalledProcessError as exc:
            kind = classify({}, directory)
            save(os.environ['OPDEV_RESULT'], {'status': 'blocked' if kind != 'unclassified' else 'failed',
                 'failure_kind': kind, 'summary': 'build command failed with exit ' + str(exc.returncode),
                 'evidence': [str(directory / 'command.log')]})
            return 0
        save(os.environ['OPDEV_RESULT'], {'status':'passed', 'summary':'official build command completed; artifact freeze follows'})
    else:
        # Agent authors this per-operator plan during development. No device subprocess is generated by the scheduler.
        plan_path = task_path.parent / 'test-plan.json'
        plan = json.loads(plan_path.read_text())
        reports, deferred, categories = [], [], []
        task_doc = json.loads(task_path.read_text())
        seen = set()
        entries = [(True, item) for item in plan.get('smoke', [])] + [(False, item) for item in plan['runs']]
        for is_smoke, item in entries:
            kind = item['kind']
            if kind not in ('pta','atk','native','api') or (not is_smoke and kind in seen):
                raise ValueError('one complete runner per acceptance category is required')
            if not is_smoke:
                seen.add(kind)
            command = format_argv(item['argv'], values)
            cwd = format_argv([item.get('cwd','{attempt}')], values)[0]
            # Immutable operator worktree supplies source identity; actual imported runtime is proven separately.
            summary_path = Path(format_argv([item['summary']], values)[0])
            checkpoint_kind = ('smoke-' if is_smoke else '') + kind
            key = lifecycle.checkpoint_key(config, task, item, values) if config.get('workflow_v2') else None
            cached = lifecycle.read_checkpoint(task_path.parent, checkpoint_kind, key) if config.get('workflow_v2') else None
            if cached:
                summary_path = Path(cached['summary']['path'])
                summary = json.loads(summary_path.read_text())
                exit_code = 0
            else:
                run_env=dict(os.environ)
                if item.get('registry'):
                    run_env['OPDEV_EXPECTED_REGISTRY']=format_argv([item['registry']],values)[0]
                completed = subprocess.run([sys.executable, str(tool), 'run', '--task', str(task_path), '--kind', kind,
                                            '--source-repo', spec['worktree'], '--cwd', cwd, '--', *command], env=run_env, check=False)
                exit_code = completed.returncode
                summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            partial = kind in ('pta', 'api', 'native') and summary.get('verdict') == 'passed_with_deferred'
            if summary.get('deferred_cases') and not partial:
                save(os.environ['OPDEV_RESULT'], {'status': 'failed', 'failure_kind': 'unclassified',
                     'summary': 'deferred cases require passed_with_deferred verdict: ' + kind,
                     'evidence': [str(summary_path)]})
                return 0
            if partial and not cached:
                try:
                    validator = {'pta': scoped_deferments, 'api': scoped_api_deferments,
                                 'native': scoped_native_deferments}[kind]
                    deferred.extend(validator(summary, task_doc, directory))
                except (KeyError, TypeError, ValueError, ElementTree.ParseError) as exc:
                    save(os.environ['OPDEV_RESULT'], {'status': 'failed', 'failure_kind': 'unclassified',
                         'summary': 'invalid scoped deferment: ' + str(exc), 'evidence': [str(summary_path)]})
                    return 0
            if exit_code and not partial:
                summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
                failure_kind = summary.get('failure_kind') or classify(summary, directory)
                save(os.environ['OPDEV_RESULT'], {'status': 'blocked' if failure_kind == 'environment' else 'failed',
                     'failure_kind': failure_kind, 'summary': 'test category ' + kind + ' failed with exit ' + str(exit_code),
                     'evidence': [str(summary_path) if summary_path.is_file() else str(directory / 'command.log')]})
                return 0
            if (summary.get('verdict') != 'passed' and not partial) or summary.get('effective_checks',0) <= 0:
                failure_kind = summary.get('failure_kind') or classify(summary, directory)
                save(os.environ['OPDEV_RESULT'], {'status': 'blocked' if failure_kind == 'environment' else 'failed',
                     'failure_kind': failure_kind, 'summary': 'unassessed/nonpassing acceptance category: ' + kind,
                     'evidence': [str(summary_path)]})
                return 0
            runtime_reports = format_argv(summary.get('runtime_reports', []), values)
            if config.get('runtime') == 'mindspore':
                from opdev.runtime_evidence import verify_reports
                verify_reports(config, task, runtime_reports, registry=format_argv([item['registry']],values)[0] if item.get('registry') else None)
            evidence_files = [summary_path, *runtime_reports, *summary.get('raw_reports', [])]
            if summary.get('raw_junit'):
                evidence_files.append(summary['raw_junit'])
            observed_unit = summary.get('count_unit', summary.get('effective_check_unit'))
            declared_unit = item.get('count_unit')
            if observed_unit and declared_unit and observed_unit != declared_unit:
                raise ValueError('reported and declared count units differ: ' + kind)
            typed_summary = dict(summary)
            if declared_unit and not observed_unit:
                typed_summary['count_unit'] = declared_unit
            category_facts = facts.category(typed_summary, kind, summary_path)
            category_facts['count_unit_source'] = 'report' if observed_unit else 'test-plan' if declared_unit else 'unspecified'
            if config.get('workflow_v2') and not cached:
                lifecycle.write_checkpoint(task_path.parent, checkpoint_kind, key, {'path': str(summary_path)}, evidence_files)
            if not is_smoke:
                categories.append(category_facts)
                if cached:
                    deferred.extend(item['id'] for item in summary.get('deferred_cases', []) if isinstance(item, dict))
            reports.extend(runtime_reports)
        expected = ('pta', 'atk', 'native', 'api') if spec['mode'] == 'repair' else ('pta', 'atk', 'api')
        required = {k for k in expected if task_doc['tests'].get(k,{}).get('required') is not False}
        required.update(k for k in ('pta', 'atk', 'native', 'api')
                        if task_doc['tests'].get(k, {}).get('required') is True)
        if not required <= seen:
            raise ValueError('missing required categories: ' + ','.join(sorted(required-seen)))
        facts_path = facts.publish(directory, task, categories)
        if task_doc.get('workflow_contract', {}).get('material_schema') == 2:
            pta_facts = next((row for row in categories if row['category'] == 'pta'), None)
            if pta_facts:
                task_doc['quality']['acceptance']['count_unit'] = pta_facts['count_unit']
                save(task_path, task_doc)
        import shutil
        for name in ('acceptance-facts.json','acceptance-facts.md'):
            shutil.copy2(directory/name,task_path.parent/name)
        save(os.environ['OPDEV_RESULT'], {'status':'passed', 'evidence': [str(facts_path)], 'fact_receipt': str(facts_path),
             'summary':'declared acceptance categories completed' + (' with scoped deferments' if deferred else ''),
             'category_results': {c['category']: {'count': c['effective_checks'],
                                  'unit': c['count_unit']} for c in categories}, 'deferred_cases':deferred,
             'artifact':task['artifact'], 'runtime_reports':reports})
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
