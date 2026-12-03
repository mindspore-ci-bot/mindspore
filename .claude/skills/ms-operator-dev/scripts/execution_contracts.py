"""Offline mode/build checks over existing reports; never imports a framework."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from evidence_io import digest

def require(value, message):
    if not value:
        raise ValueError(message)

def ref(root, item):
    path = (root / item['path']).resolve()
    require(path.is_file() and digest(path) == item['sha256'], 'changed evidence: ' + str(path))
    return path

def kbk_regression_case(root, task, ident):
    """Only diagnosed graph-mechanism regressions may remain as reported failures."""
    require(task.get('mode') == 'repair' and task.get('public_mechanism_status') == 'scoped_deferred',
            'KBK regression deferment is limited to scoped repair tasks')
    matches = [case for case in task.get('public_mechanism_cases', []) if case.get('id') == ident]
    require(len(matches) == 1, 'KBK regression needs an exact scoped case')
    case = matches[0]
    require(case.get('classification') == 'kbk_public_mechanism_regression' and
            case.get('condition', {}).get('mode') == 'KBK',
            'native regression is not a diagnosed KBK public-mechanism limitation')
    for key in ('mechanism', 'root_cause', 'repair_attempts', 'reason', 'impact', 'unaffected_core_path'):
        require(isinstance(case.get(key), str) and case[key].strip(),
                'KBK regression needs diagnosis and attempted repair: ' + key)
    require(case.get('evidence'), 'KBK regression needs source and diagnosis evidence')
    for item in case['evidence']:
        ref(root, item)
    return case

def plan(root, task, spec):
    """Validate the declared mode baselines and required regression coverage."""
    require(spec.get('status') in ('planned', 'reviewed'), 'execution modes not planned')
    rows = spec.get('rows', [])
    require({r.get('mode') for r in rows} == {'PyNative', 'KBK'} and len(rows) == 2,
            'record PyNative and KBK exactly once')
    for row in rows:
        require(isinstance(row.get('previously_supported'), bool) and row.get('basis'),
                'mode baseline support/source evidence missing')
        for item in row['basis']:
            ref(root, item)
        required = row['mode'] == 'PyNative' or (
            task['mode'] == 'repair' and row['previously_supported']) or row.get('required') is True
        if required:
            require(row.get('requirements'), 'missing mode regression/changed-behavior plan before coding')
        else:
            require(row.get('reason'), 'explain mode outside current scope')
    return rows

def modes(root, task, spec):
    """Verify observed execution modes against the reviewed requirements."""
    require(spec.get('status') == 'reviewed', 'execution modes not reviewed')
    rows = plan(root, task, spec)
    parsed = {}
    checked = {}
    for row in rows:
        mode = row['mode']
        require(isinstance(row.get('previously_supported'), bool), 'record original mode support: ' + mode)
        require(row.get('basis'), 'mode support needs source/baseline evidence: ' + mode)
        for item in row['basis']:
            ref(root, item)
        required = mode == 'PyNative' or (
            task['mode'] == 'repair' and row['previously_supported']) or row.get('required') is True
        requirements = row.get('requirements', [])
        if not required:
            require(row.get('reason'), 'explain mode outside current scope: ' + mode)
            checked[mode] = {'required': False, 'checks': 0}
            continue
        require(requirements, 'missing mode regression/changed-behavior evidence: ' + mode)
        ids = set()
        covered = set()
        deferred = []
        for item in requirements:
            require(item.get('id') and item['id'] not in ids, 'missing/duplicate mode requirement')
            ids.add(item['id'])
            require(item.get('covers') and set(item['covers']) <= {'regression', 'changed_behavior'},
                    'classify mode requirement as regression/changed_behavior')
            covered.update(item['covers'])
            path = ref(root, item['report'])
            kind = item['selector']['kind']
            key = (path, kind)
            if key not in parsed:
                parsed[key] = ET.parse(path).getroot() if kind == 'junit' else json.loads(
                    path.read_text(encoding="utf-8"))
            report = parsed[key]
            if item.get('deferred_id'):
                require(mode == 'KBK', 'PyNative failures cannot use the KBK regression exception')
                kbk_regression_case(root, task, item['deferred_id'])
                require(kind == 'junit', 'KBK regression requires original native JUnit evidence')
                acceptance = task.get('quality', {}).get('acceptance', {})
                require(item['report'] == acceptance.get('native_junit') and
                        any(row.get('id') == item['deferred_id'] and row.get('case') == item['selector']['name']
                            for row in acceptance.get('native_deferred', [])),
                        'KBK regression must match the native failure and original report')
                baseline = acceptance.get('native_baseline', {})
                manifest = json.loads(ref(root, baseline['manifest']).read_text(encoding='utf-8'))
                require(manifest.get('commit') == task.get('base_commit'),
                        'native baseline is not the unmodified task base')
                before = ET.parse(ref(root, baseline['junit'])).getroot()
                original = [x for x in before.iter('testcase')
                            if x.get('name') == item['selector']['name'] and
                            x.get('classname') == item['selector']['classname']]
                require(len(original) == 1 and not any(original[0].find(k) is not None
                        for k in ('failure', 'error', 'skipped')),
                        'native regression or untested base cannot be deferred')
                # Full native acceptance also validates runtime origin and the complete test scope.
                require(acceptance.get('whole_suite_passed') is False,
                        'KBK regression must remain a partial result')
                selected = [x for x in report.iter('testcase')
                            if x.get('name') == item['selector']['name'] and
                            x.get('classname') == item['selector']['classname']]
                require(len(selected) == 1 and any(selected[0].find(k) is not None
                        for k in ('failure', 'error')) and selected[0].find('skipped') is None,
                        'KBK deferred case must remain a real failure')
                deferred.append(item['deferred_id'])
                continue
            if kind == 'junit':
                selected = [x for x in report.iter('testcase')
                            if x.get('name') == item['selector']['name']
                            and x.get('classname') == item['selector']['classname']]
                require(len(selected) == 1 and not any(selected[0].find(k) is not None
                        for k in ('failure', 'error', 'skipped')), 'mode case not passed: ' + item['id'])
            else:
                require(kind == 'rows', 'unknown execution report selector')
                selected = [x for x in report['rows'] if x.get('mode') == mode
                            and x.get('input') == item['selector']['input']]
                require(len(selected) == 1 and selected[0].get('status') == 'passed'
                        and selected[0].get('comparisons'), 'mode comparison absent/failed: ' + item['id'])
        # Repair only changes PyNative. KBK proves preservation of existing
        # behavior, rather than requiring the new PyNative contract in graphs.
        expected = {'regression'} if task['mode'] == 'repair' and mode == 'KBK' else {'changed_behavior'}
        if task['mode'] == 'repair' and row['previously_supported']:
            expected.add('regression')
        require(expected <= covered, 'missing regression or changed-behavior scope: ' + mode)
        checked[mode] = {'required': True, 'checks': len(ids) - len(deferred)}
        if deferred:
            checked[mode].update(deferred_checks=len(deferred), deferred_ids=sorted(set(deferred)))
    return checked

def build(root, spec):
    """Verify build identity, inputs and recorded output artifacts."""
    require(spec.get('status') == 'reviewed', 'build provenance pending')
    records = sorted((root / 'runs').glob('*-build.json'))
    require(records, 'build provenance needs a command receipt')
    record = json.loads(records[-1].read_text(encoding="utf-8"))
    seen = set()
    while record.get('details', {}).get('reuse'):
        item = record['details']['reuse']
        path = ref(root, {'path': item['receipt'], 'sha256': item['sha256']})
        require(path not in seen, 'cyclic build reuse')
        seen.add(path)
        record = json.loads(path.read_text(encoding="utf-8"))
    require(spec.get('source_tree') == record['after']['tree'],
            'build provenance source tree differs from original build')
    require(spec.get('source_tree') == record['after']['tree'], 'build provenance belongs to a different source tree')
    for key in ('inputs', 'artifacts', 'runtime_reports'):
        require(spec.get(key), 'missing build evidence: ' + key)
    for item in spec['inputs']:
        ref(root, item)
    require(spec.get('generation') in ('required', 'not_applicable'), 'review generated-source involvement')
    if spec['generation'] == 'required':
        require(spec.get('generated'), 'missing changed generated/merged source proof')
    else:
        require(spec.get('reason'), 'explain why generated source is not involved')
    for item in spec.get('generated', []):
        ref(root, item)
    artifacts = {str(ref(root, x)): x['sha256'] for x in spec['artifacts']}
    loaded = {}
    for item in spec['runtime_reports']:
        data = json.loads(ref(root, item).read_text(encoding="utf-8"))
        # Written by the actual test process from loaded library paths, not inferred from cwd.
        require(data.get('loaded_artifacts'), 'runtime process did not report loaded artifacts')
        for entry in data['loaded_artifacts']:
            path = str(Path(entry['path']).resolve())
            if path in loaded:
                require(loaded[path] == entry['sha256'], 'mixed runtime artifact versions')
            loaded[path] = entry['sha256']
    require(all(loaded.get(p) == sha for p, sha in artifacts.items()), 'built/loaded artifact hashes differ')
    # Semantic probes supplement hashes: stale merged source must not be accepted merely by hashing it.
    probes = spec.get('probes', [])
    require(probes, 'record changed-code probe or targeted runtime result')
    for probe in probes:
        require(probe.get('reason'), 'explain how probe proves the target change')
        path = ref(root, probe['file'])
        require(probe.get('contains') or probe.get('absent'), 'empty build probe')
        # Source/log probes only. Large so files are hashed in streaming chunks above.
        require(path.stat().st_size <= 16 * 1024 * 1024, 'probe a small merged-source excerpt or runtime report')
        text = path.read_text(encoding="utf-8")
        require(all(x in text for x in probe.get('contains', [])) and
                all(x not in text for x in probe.get('absent', [])), 'target change probe failed')
    return {'artifacts': len(artifacts), 'probes': len(probes)}
