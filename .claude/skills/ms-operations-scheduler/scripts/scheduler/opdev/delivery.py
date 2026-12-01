"""Render the repository PR template from semantic decisions and immutable facts."""
import json
import hashlib
from pathlib import Path
import re
import sys

from opdev.lifecycle import fingerprint
from opdev.util import digest, git, save


def _text(value):
    if isinstance(value, list):
        return '\n'.join('- ' + _text(x) for x in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _cell(value):
    return _text(value).replace('|', '\\|').replace('\n', '；')


def select_failure(report, stage):
    errors = report.get('errors') or []
    if not errors:
        return {'status': 'blocked', 'failure_kind': 'acceptance_validator', 'repair_stage': stage,
                'findings': [], 'summary': 'checker failed without a structured finding report'}
    rank = {'unclassified': 0, 'runtime_origin': 1, 'implementation': 2,
            'test_framework': 3, 'acceptance_validator': 3, 'delivery': 4, 'review_material': 5}
    chosen = min(errors, key=lambda e: rank.get(e.get('failure_kind'), 6)) if errors else {}
    return {'status': 'failed', 'failure_kind': chosen.get('failure_kind', 'review_material'),
            'repair_stage': chosen.get('repair_stage', stage), 'findings': errors,
            'summary': chosen.get('code', stage + ' check failed') + ': ' + chosen.get('detail', ''),
            'preserve': chosen.get('preserve', [])}


def host_failure(error, component):
    detail = str(error)
    kind, stage = 'review_material', 'review'
    if any(marker in detail for marker in ('different artifact', 'different source commit',
                                           'report changed', 'facts changed')):
        kind, stage = 'runtime_origin', 'test'
    return {'status': 'failed', 'failure_kind': kind, 'repair_stage': stage,
            'summary': component + ': ' + detail,
            'findings': [{'code': component, 'detail': detail, 'failure_kind': kind,
                          'repair_stage': stage}], 'preserve': ['build', 'test'] if stage == 'review' else ['build']}


def semantic_findings(root):
    root = Path(root)
    task = json.loads((root / 'task.json').read_text())
    if task.get('workflow_contract', {}).get('material_schema') != 2:
        return []
    plan = json.loads((root / 'implementation-plan.json').read_text())
    required = [('delivery', key) for key in ('functional_differences', 'remaining_differences')]
    required.append(('root_cause', 'conclusion'))
    if task.get('api_changed') or task['mode'] == 'new':
        required += [('api', key) for key in ('after', 'pytorch', 'official_documentation', 'differences')]
        if task['mode'] == 'repair':
            required.append(('api', 'before'))
    return [{'code': 'MISSING_SEMANTIC_FIELD', 'field': section + '.' + key,
             'failure_kind': 'review_material', 'repair_stage': 'review'} for section, key in required
            if not isinstance(plan.get(section, {}).get(key), str) or not plan[section][key].strip()]


def prepare_logs(root, skill):
    """Generate occurrences and hashes; the session assesses each distinct cause once."""
    root, skill = Path(root), Path(skill)
    sys.path.insert(0, str(skill / 'scripts'))
    import delivery_protocol
    import evidence_reuse
    import operator_task
    task = json.loads((root / 'task.json').read_text())
    files = set()
    for kind, required in task['tests'].items():
        if required.get('required') is not False:
            receipt = operator_task.latest_receipt(root / 'task.json', kind)
            files.update(evidence_reuse.command_logs(root, receipt))
    files.update((root / ref['path']).resolve() for ref in task['quality']['logs'].get('files', []))
    refs = [{'path': str(Path(path).resolve()), 'sha256': digest(path)} for path in sorted(map(Path, files))]
    spec = task['quality']['logs']
    if spec.get('status') == 'reviewed' and spec.get('files') != refs:
        raise ValueError('reviewed log inputs changed; review the new execution evidence')
    spec.update(schema=2, files=refs)
    groups = delivery_protocol.log_groups([r['path'] for r in refs], task['operator'])
    if not groups:
        spec.update(status='reviewed', groups=[])
    save(root / 'log-index.json', {'files': refs, 'groups': list(groups.values())})
    save(root / 'task.json', task)
    return groups


def render(root, skill, context=None, *, output=None, plan_override=None):
    """Use the configured operator skill's renderer as the only template implementation."""
    import importlib.util
    scripts = Path(skill).resolve() / 'scripts'
    module_path = scripts / 'pr_render.py'
    if not module_path.is_file():
        raise ValueError('operator skill lacks scripts/pr_render.py; upgrade skill before rendering')
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location('opdev_shared_pr_render', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.render(root, skill, context, output=output, plan_override=plan_override)
