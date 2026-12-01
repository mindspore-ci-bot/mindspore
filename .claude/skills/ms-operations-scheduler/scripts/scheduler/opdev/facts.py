"""Host-generated acceptance facts. Unknown detail remains unknown, never inferred."""
from pathlib import Path
from opdev.lifecycle import fingerprint
from opdev.util import digest, save

OUTCOMES = {'passed', 'failed', 'upstream_failed', 'deferred', 'skipped', 'not_run'}
CHECKS = {'numeric', 'dtype', 'shape', 'gradient', 'exception', 'metadata'}


def validate_rows(rows):
    ids = set()
    counts = {k: 0 for k in OUTCOMES}
    for row in rows:
        # Parameterization and source identity must survive aggregation.
        fields = ('source_repo', 'upstream', 'upstream_sha256', 'method', 'mode', 'chip')
        if any(not row.get(k) for k in fields):
            raise ValueError('acceptance row lacks full source/method/mode/chip identity')
        ident = tuple(row[k] for k in fields) + (row.get('call_id'),)
        if ident in ids:
            raise ValueError('duplicate acceptance identity: ' + str(ident))
        ids.add(ident)
        status = row.get('status')
        if status not in OUTCOMES:
            raise ValueError('unknown acceptance outcome')
        checks = row.get('checks', [])
        if any(c.get('kind') not in CHECKS or type(c.get('passed')) is not bool for c in checks):
            raise ValueError('invalid typed acceptance check')
        if status == 'passed' and (not checks or not all(c['passed'] for c in checks)):
            raise ValueError('passing outcome lacks successful target checks')
        if status != 'passed' and row.get('count_as_pass'):
            raise ValueError('excluded/deferred outcome cannot count as pass')
        counts[status] += 1
    return counts


def compare_rows(before, after):
    validate_rows(before); validate_rows(after)
    def identity(row):
        return tuple(row.get(k) for k in ('source_repo','upstream','upstream_sha256','method','mode','chip','call_id'))
    old, new = {identity(r): r for r in before}, {identity(r): r for r in after}
    if old.keys() != new.keys():
        raise ValueError('before/after acceptance scope differs')
    excluded = {'upstream_failed', 'deferred', 'skipped', 'not_run'}
    eligible = [key for key in old if old[key]['status'] not in excluded and new[key]['status'] not in excluded]
    return {'before': sum(old[k]['status'] == 'passed' for k in eligible),
            'after': sum(new[k]['status'] == 'passed' for k in eligible), 'total': len(eligible)}


def category(summary, kind, path):
    n = summary.get('effective_checks')
    if type(n) is not int or n <= 0:
        raise ValueError('effective_checks must be a positive integer')
    unit = summary.get('count_unit', summary.get('effective_check_unit', 'legacy_unspecified'))
    if unit not in ('numeric_checks', 'target_checks', 'passed_methods', 'passed_tests',
                    'contract_checks', 'mixed_checks', 'legacy_unspecified'):
        raise ValueError('unknown acceptance count unit: ' + str(unit))
    result = {'category': kind, 'effective_checks': n, 'count_unit': unit,
              'verdict': summary.get('verdict', 'unknown'),
              'summary': str(path), 'sha256': digest(path)}
    if 'outcomes' in summary:
        result['outcomes'] = validate_rows(summary['outcomes'])
        result['outcome_scope'] = fingerprint(summary['outcomes'])
        result['check_kinds'] = {kind: sum(c['kind']==kind and c['passed'] for row in summary['outcomes'] if row['status']=='passed' for c in row.get('checks',[])) for kind in CHECKS}
    else:
        result['outcomes'] = None  # Legacy summaries do not establish method-level counts.
    return result


def publish(root, task, categories):
    # Categories can overlap and use different units. Never add their counts.
    facts = {'schema': 2, 'task': task['id'], 'commit': task.get('commit_sha'), 'artifact': task.get('artifact'),
             'categories': categories}
    facts['fingerprint'] = fingerprint(facts)
    path = Path(root) / 'acceptance-facts.json'
    save(path, facts)
    # Stable generated portion; explanations belong in the reviewed PR template.
    lines = ['| 验收类别 | 数量 | 单位 |', '|---|---:|---|']
    lines += ['| ' + c['category'] + ' | ' + str(c['effective_checks']) + ' | ' +
              c.get('count_unit', 'legacy_unspecified') + ' |' for c in categories]
    (Path(root) / 'acceptance-facts.md').write_text('\n'.join(lines) + '\n')
    return path
