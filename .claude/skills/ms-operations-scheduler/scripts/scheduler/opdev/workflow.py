"""Primary review of implementation direction, stage capabilities and managed takeover."""
import json
from pathlib import Path
from opdev import lifecycle
from opdev.util import digest, save

PLAN_FIELDS = ('pta_chain', 'ms_chain', 'changes', 'root_cause', 'verification', 'mechanisms', 'evidence')


def design_material(config, task):
    root = lifecycle.root_for(config, task)
    plan = lifecycle.read_json(root / 'implementation-plan.json', {})
    missing = [key for key in PLAN_FIELDS if not plan.get(key)]
    cause=plan.get('root_cause')
    if not isinstance(cause,dict) or not cause.get('facts') or not cause.get('conclusion') or not all(k in cause for k in ('hypotheses','verification','unresolved')):
        missing.append('root_cause.facts/hypotheses/verification/conclusion/unresolved')
    for ref in plan.get('evidence',[]) if isinstance(plan.get('evidence'),list) else []:
        if not isinstance(ref,dict) or not ref.get('sha256') or lifecycle.file_hash(ref.get('path','')) != ref['sha256']:
            missing.append('unchanged implementation evidence')
    return {'task': task['id'], 'commit': task.get('commit_sha'),
            'contract': lifecycle.fingerprint(lifecycle.contract(config, task)),
            'plan': plan, 'missing': missing}


def needs_design_review(config, task):
    if config.get('primary_review_scope') == 'pr_issue_format':
        return False
    current = design_material(config, task)
    approved = lifecycle.read_json(lifecycle.root_for(config, task) / 'design-approval.json', {})
    return (approved.get('fingerprint') != lifecycle.fingerprint(current) or
            lifecycle.file_hash(approved.get('report', '')) != approved.get('sha256'))


def design_packet(config, task, resume_stage):
    data = design_material(config, task)
    save(lifecycle.root_for(config, task) / 'design-review.json',
         {'material': data, 'fingerprint': lifecycle.fingerprint(data), 'resume_stage': resume_stage})


def approve_design(config, db, task, report, reason):
    from opdev.ownership import event
    root = lifecycle.root_for(config, task)
    packet = lifecycle.read_json(root / 'design-review.json', {})
    current = design_material(config, task)
    if task['status'] != 'awaiting_design' or packet.get('fingerprint') != lifecycle.fingerprint(current):
        raise ValueError('implementation review changed; refresh before approving')
    if current['missing']:
        raise ValueError('implementation plan missing: ' + ', '.join(current['missing']))
    report = Path(report).resolve()
    if not report.is_file() or not report.read_text().strip():
        raise ValueError('primary implementation review report is required')
    note = {'fingerprint': packet['fingerprint'], 'report': str(report), 'sha256': digest(report), 'reason': reason}
    save(root / 'design-approval.json', note)
    with db:
        db.execute("UPDATE tasks SET stage=?,status='queued',updated=strftime('%s','now') WHERE id=?",
                   (packet['resume_stage'], task['id']))
        event(db, task['id'], 'design_approved', note)
    return note


CAPABILITIES = {
    'analyze': 'Read source and prepare scope/implementation-plan.json. No builds, tests or publication.',
    'develop': 'Modify only declared operator source/docs/regressions; prepare test changes and smoke/full plans. No builds or publication.',
    'triage': 'Read existing failure evidence; distinguish facts/hypotheses and prepare a scoped diagnosis. Do not alter runners/source.',
    'review': 'Read immutable source and execution evidence; edit explanations/PR materials only. Do not alter source, test plan, runners or assets.',
}


def stage_guard(config, task, stage, previous):
    if stage not in ('review', 'triage'):
        return
    current = lifecycle.inputs(config, task)
    for key in ('source', 'plan', 'runner', 'test_assets', 'contract'):
        if current[key] != previous[key]:
            raise ValueError('stage capability violation: ' + stage + ' changed ' + key)


def validate_test_inputs(config, task, plan):
    """A PTA registry must be a committed test snapshot input, not a private local YAML."""
    from opdev.util import format_argv
    from opdev.test_assets import task_config
    config=task_config(config,task['id']) if config.get('test_assets') else config
    document = lifecycle.read_json(lifecycle.root_for(config, task) / 'task.json', {})
    if document.get('workflow_contract', {}).get('material_schema') == 2:
        allowed = {'numeric_checks', 'target_checks', 'passed_methods', 'passed_tests', 'contract_checks', 'mixed_checks'}
        for item in plan.get('runs', []) + plan.get('smoke', []):
            if item.get('count_unit') not in allowed:
                raise ValueError('new task test category must declare an explicit count_unit before build')
            if item.get('kind') == 'pta' and item.get('count_unit') not in ('numeric_checks', 'target_checks', 'passed_methods'):
                raise ValueError('PTA count_unit must match the raw acceptance validator')
    snapshots=config.get('source_snapshots',{})
    values={**snapshots,'worktree':json.loads(task['spec'])['worktree'],
            'python':config.get('python','python')}
    for item in plan.get('runs',[]):
        if item['kind']!='pta':continue
        registry=item.get('registry')
        if not registry or not snapshots.get('parity'):
            raise ValueError('PTA plan needs registry from frozen parity snapshot')
        path=Path(format_argv([registry],values)[0]).resolve()
        if not path.is_file() or not path.is_relative_to(Path(snapshots['parity']).resolve()) or path.suffix not in ('.yaml','.yml'):
            raise ValueError('PTA registry is missing or outside committed test snapshot')
        dependencies=[Path(p).resolve() for p in format_argv(item.get('inputs',[]),values)]
        if path not in dependencies:
            raise ValueError('PTA registry must be included in hashed inputs')
