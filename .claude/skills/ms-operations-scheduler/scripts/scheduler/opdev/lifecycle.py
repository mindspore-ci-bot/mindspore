"""Input identities and conservative recovery, independent of the attempt generation."""
import hashlib
import json
import os
from pathlib import Path

from opdev.util import digest, git, save


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def file_hash(path):
    path = Path(path)
    return digest(path) if path.is_file() else None


def root_for(config, task):
    return Path(config['state']) / 'tasks' / task['id']


def contract(config, task):
    spec = json.loads(task['spec']) if isinstance(task['spec'], str) else task['spec']
    third = spec.get('task_kind') == 'thirdparty'
    doc = read_json(root_for(config, task) / ('thirdparty-plan.json' if third else 'task.json'), {})
    if third:
        return {'spec': {k: v for k, v in spec.items() if k not in ('priority', 'commit_policy')},
                'upstream': doc.get('upstream_chain'), 'provider': doc.get('native_provider'),
                'api': doc.get('api'), 'bridge': doc.get('bridge'),
                'deferments': doc.get('public_mechanism')}
    execution_policy = {k: v for k, v in doc.get('workflow_contract', {}).items() if k != 'commit_policy'}
    return {'spec': {k: v for k, v in spec.items() if k not in ('priority', 'commit_policy')},
            'policy': execution_policy,
            'required': {k: v.get('required') for k, v in doc.get('tests', {}).items() if isinstance(v, dict)},
            'deferments': [doc.get('public_mechanism_status'), doc.get('public_mechanism_cases')]}


def inputs(config, task):
    """Do not hash mutable outputs/task status as executable inputs."""
    spec = json.loads(task['spec']) if isinstance(task['spec'], str) else task['spec']
    if spec.get('task_kind') == 'thirdparty':
        root = root_for(config, task)
        plan = read_json(root / 'thirdparty-plan.json', {})
        dependencies = {}
        for section in [plan.get('build', {}), *plan.get('test', {}).get('categories', [])]:
            for ref in section.get('inputs', []):
                dependencies[ref['path']] = file_hash(ref['path'])
        return {'contract': fingerprint(contract(config, task)), 'source': task.get('commit_sha'),
                'artifact': task.get('artifact'), 'test_assets': fingerprint(config.get('sources', {})),
                'plan': file_hash(root / 'thirdparty-plan.json'),
                'runner': fingerprint(dependencies), 'dependencies': fingerprint(dependencies),
                'environment': fingerprint({'agent': config.get('agent'),
                    'inputs': {str(p): file_hash(p) for p in config.get('input_hashes', {})},
                    'runtime': config.get('machine_runtime'), 'chip': spec.get('chip')})}
    if config.get('test_assets'):
        from opdev.test_assets import task_config
        config = task_config(config, task['id'])
    root = root_for(config, task)
    spec = json.loads(task['spec']) if isinstance(task['spec'], str) else task['spec']
    from opdev.task_material import execution_files
    scripts = execution_files(root)
    from opdev.util import format_argv
    plan=read_json(root/'test-plan.json',{})
    values={**config.get('source_snapshots',{}),'worktree':spec['worktree'],
            'artifact':task.get('artifact') or '', 'python':config.get('python','python'),
            'task_json':str(root/'task.json')}
    dependencies={}
    for item in plan.get('runs',[])+plan.get('smoke',[]):
        for name in item.get('inputs',[]):
            try:
                resolved=format_argv([name],values)[0]
            except KeyError:
                resolved=name
            dependencies[resolved]=file_hash(resolved)
    configured = {str(p): file_hash(p) for p in config.get('input_hashes', {})}
    runtime_env = {k: os.environ.get(k, '') for k in
                   ('LD_LIBRARY_PATH', 'ASCEND_HOME_PATH', 'ASCEND_OPP_PATH', 'CONDA_PREFIX')}
    assets = read_json(root / 'test-assets.json', {})
    test_assets = {k: assets.get(k) for k in ('commit', 'snapshot', 'tree', 'snapshot_commit')}
    # Read referenced source manifests as well as their path identities.
    source_refs = config.get('source_snapshots', {})
    execution = {'stages': {k: config.get('stages', {}).get(k) for k in ('build', 'test')},
                 'build_command': config.get('build_command'), 'cache_options':config.get('build_cache_options',{'ENABLE_TESTCASES':'OFF'}), 'environment': config.get('environment'),
                 'host_environment': runtime_env, 'pinned_environment': config.get('host_environment'),
                 'runtime_pythonpath': config.get('runtime_pythonpath'), 'runtime': config.get('runtime'),
                 'chip': spec.get('chip'), 'input_files': configured, 'sources': source_refs}
    return {'contract': fingerprint(contract(config, task)),
            'source': task.get('commit_sha'), 'artifact': task.get('artifact'),
            'test_assets': fingerprint(test_assets), 'plan': file_hash(root / 'test-plan.json'),
            'runner': fingerprint(scripts), 'dependencies':fingerprint(dependencies),
            'environment': fingerprint(execution)}


def attest(config, task, result):
    result['input_identity'] = inputs(config, task)
    result['output_hashes'] = {p: file_hash(p) for p in result.get('evidence', []) if Path(p).is_file()}
    return result


def latest_valid(db, config, task, stage):
    current = inputs(config, task)
    for row in db.execute("SELECT * FROM attempts WHERE task_id=? AND stage=? ORDER BY started DESC",
                          (task['id'], stage)):
        result = json.loads(row['result'] or '{}')
        if result.get('input_identity') == current:
            if row['state'] != 'passed':
                return None  # A newer failure cannot be hidden by an older green run.
            if all(file_hash(p) == h for p, h in result.get('output_hashes', {}).items()):
                return row['id']
            return None
        if not result.get('input_identity') and row['revision']==task['revision'] and row['state'] in ('failed','blocked'):
            return None
    return None


RECOVERY = {
    'implementation': 'develop', 'test_assets': 'test_assets',
    'test_adapter': 'test', 'runtime_origin': 'test',
    'build_config': 'build', 'artifact_freeze': 'build',
    'review_material': 'review', 'delivery': 'deliver',
    'agent_timeout': None, 'agent_transport': None,
    'test_framework': 'test', 'acceptance_validator': 'review',
}


def recovery_stage(task, failure):
    kind = failure.get('failure_kind', 'unclassified')
    spec = task.get('spec', {})
    spec = json.loads(spec) if isinstance(spec, str) else spec
    if spec.get('task_kind') == 'thirdparty':
        failed_stage = failure.get('failed_stage') or task['stage']
        if kind == 'implementation':
            return 'develop'
        if kind == 'test_assets':
            return 'develop' if failed_stage in ('develop', 'check') else failed_stage
        if kind in ('environment', 'agent_timeout', 'agent_transport', 'review_material',
                    'acceptance_validator', 'build_config', 'artifact_freeze'):
            return failed_stage
        if kind in ('test_adapter', 'test_framework', 'runtime_origin'):
            return 'test'
        if kind == 'delivery':
            return 'deliver'
        raise ValueError('Thirdparty failure needs an explicit diagnosis; no native triage fallback')
    if kind == 'acceptance_validator':
        failed_stage = failure.get('failed_stage') or task['stage']
        if failed_stage not in ('analyze', 'admit', 'check', 'test', 'review'):
            raise ValueError('acceptance validator recovery needs the exact failed stage')
        return failed_stage
    if kind == 'delivery' and failure.get('phase') == 'issue':
        return 'review'
    if kind in ('agent_timeout', 'agent_transport'):
        return failure.get('failed_stage') or task['stage']
    if kind == 'review_material':
        failed_stage = failure.get('failed_stage') or task['stage']
        if failed_stage in ('analyze', 'check'):
            return failed_stage
    if kind == 'environment':
        return failure.get('failed_stage') or task['stage']
    if kind not in RECOVERY:
        raise ValueError('Failure needs a scoped diagnosis; no implicit return to development')
    return RECOVERY[kind]


def resume(config, db, task_id, reason, dry_run=False):
    """Called under the task worktree lock; never substitutes a new session."""
    task = dict(db.execute('SELECT * FROM tasks WHERE id=?', (task_id,)).fetchone() or {})
    if task.get('status') not in ('blocked', 'failed'):
        raise ValueError('recover requires an explicitly blocked/failed task')
    failure = read_json(root_for(config, task) / 'recovery-diagnosis.json')
    try:
        error = json.loads(task.get('last_error') or '{}')
    except ValueError:
        error = {'summary':task.get('last_error'),'failure_kind':'unclassified'}
    if failure:
        if failure.get('attempt') != error.get('attempt') or not failure.get('evidence'):
            raise ValueError('diagnosis must identify the current failed attempt and evidence')
        for ref in failure['evidence']:
            if not ref.get('sha256') or file_hash(ref['path']) != ref['sha256']:
                raise ValueError('diagnosis evidence changed')
        error = {**error, **failure}
    stage = recovery_stage(task, error)
    if stage not in config['stages']:
        raise ValueError('recovery stage is not configured: ' + stage)
    spec = json.loads(task['spec']) if isinstance(task['spec'], str) else task['spec']
    if stage == 'deliver' and spec.get('task_kind') != 'thirdparty':
        from opdev.review import verify_approval
        verify_approval(config, task_id)
    if stage == 'test' and not task.get('artifact'):
        raise ValueError('test recovery requires an immutable artifact')
    plan = {'task': task_id, 'from': task['stage'], 'to': stage, 'reason': reason,
            'failure': error, 'identity': inputs(config, task), 'session_preserved': True}
    if not dry_run:
        from opdev.ownership import event
        with db:
            changed = db.execute("UPDATE tasks SET stage=?,status='queued',paused=0,updated=strftime('%s','now') WHERE id=? AND status=? AND revision=?",
                                 (stage, task_id, task['status'], task['revision'])).rowcount
            if changed != 1:
                raise ValueError('task changed while preparing recovery')
            event(db, task_id, 'scoped_recovery', plan)
    return plan


def checkpoint_key(config, task, item, values):
    from opdev.util import format_argv
    identity = inputs(config, task)
    identity.pop('dependencies', None)
    identity.pop('plan', None)  # A different category command does not invalidate this category.
    return fingerprint({'inputs': identity, 'category': item,
                        'argv': item['argv'], 'cwd': item.get('cwd'),
                        'declared_inputs': {str(p): file_hash(p) for p in
                            format_argv(item.get('inputs', []), values)}})


def read_checkpoint(root, kind, key):
    path = Path(root) / 'checkpoints' / (kind + '.json')
    record = read_json(path, {})
    if record.get('key') != key or not record.get('files'):
        return None
    if any(file_hash(p) != h for p, h in record['files'].items()):
        return None
    return record


def write_checkpoint(root, kind, key, summary, files):
    files = {str(Path(p).resolve()): digest(p) for p in files}
    save(Path(root) / 'checkpoints' / (kind + '.json'),
         {'key': key, 'summary': summary, 'files': files})
