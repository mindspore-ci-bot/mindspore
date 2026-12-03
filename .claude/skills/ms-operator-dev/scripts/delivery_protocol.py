"""Single-source semantic material and stable mechanical finding codes."""
import hashlib
import json
from pathlib import Path
import re


def enabled(task):
    return task.get('workflow_contract', {}).get('material_schema') == 2


def implementation(root, task):
    plan = json.loads((Path(root) / 'implementation-plan.json').read_text(encoding="utf-8"))
    if plan.get('operator', task['operator']) != task['operator']:
        raise ValueError('implementation plan belongs to another operator')
    return plan


def analysis(root, task):
    if not enabled(task):
        return task['analysis']
    plan = implementation(root, task)
    cause = plan['root_cause']
    return {'pta_chain': plan['pta_chain'], 'ms_chain': plan['ms_chain'],
            'root_cause_or_plan': cause['conclusion'], 'api_mapping': plan['api'],
            'backward': plan['backward'], 'shared_mechanisms': plan['mechanisms']}


def quality_view(root, task):
    """Select the quality fields used by delivery checks."""
    quality = dict(task['quality'])
    if not enabled(task):
        return quality
    plan = implementation(root, task)
    for key, value in quality.items():
        if isinstance(value, dict) and 'from_plan' in value:
            if set(value) != {'from_plan'} or value['from_plan'] != key or key not in (
                    'behavior_contract', 'chip_coverage', 'support_matrix', 'output_memory', 'documentation'):
                raise ValueError('invalid implementation material reference: ' + key)
            quality[key] = plan.get(key, {'status': 'pending', 'missing_source': 'implementation-plan.' + key})
    return quality


def finding(check, detail, section=None):
    """Construct a concrete finding with its required next action."""
    kind, stage = 'review_material', 'review'
    text = str(detail)
    if check in ('clean tracked source', 'scope matches diff', 'commit convention'):
        kind, stage = 'implementation', 'develop'
    elif 'PTA branch implementation still planned' in text:
        kind, stage = 'implementation', 'develop'
    elif check == 'remote delivery':
        kind, stage = 'delivery', 'deliver'
    elif any(marker in text for marker in ('built/loaded artifact hashes differ',
                                           'MindSpore module outside', 'runtime library', 'source tree differs',
                                           'loaded another artifact')):
        kind, stage = 'runtime_origin', 'test'
    elif any(marker in text for marker in ('failed comparison', 'hidden failure',
                                           'mode case not passed', 'new/changed unclassified error',
                                           'unclassified log group')):
        kind, stage = 'unclassified', 'triage'
    code = re.sub('[^A-Z0-9]+', '_', (check + ('_' + section if section else '')).upper()).strip('_')
    return {'check': check, 'code': code, 'detail': text, 'section': section,
            'failure_kind': kind, 'repair_stage': stage,
            'preserve': (['build', 'test'] if kind == 'review_material' else
                         ['build'] if stage in ('test', 'triage') else [])}


def log_groups(files, operator, contexts=None):
    """Normalize process noise only; keep dtype, shape and parameter values intact."""
    groups = {}
    contexts = contexts or {}
    error = re.compile(r'\[ERROR\]|^Traceback \(most recent call last\):')
    for path in sorted(map(Path, files)):
        lines = path.read_text(errors='replace', encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not error.search(line):
                continue
            # A traceback header alone cannot identify the cause. Bind the entire block.
            block = line
            if line.startswith('Traceback '):
                end = index + 1
                while end < len(lines) and not error.search(lines[end]):
                    end += 1
                block = '\n'.join(lines[index:end])
            signature = re.sub(r'\b\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d(?:\.\d+)?', '<time>', block)
            signature = re.sub(r'\b(?:PID|pid)[:= ]+\d+', 'PID=<process>', signature)
            signature = re.sub(r'0x[0-9a-fA-F]+', '<address>', signature)
            # Without a host-declared context, group within one file only.
            context = contexts.get(str(path), {'file': str(path), 'operator': operator})
            key = hashlib.sha256(json.dumps([context, signature], sort_keys=True).encode()).hexdigest()
            group = groups.setdefault(key, {'id': key, 'context': context, 'signature': signature, 'occurrences': []})
            group['occurrences'].append({'path': str(path), 'line': index + 1,
                                         'line_sha256': hashlib.sha256(line.encode()).hexdigest()})
    return groups
