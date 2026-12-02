"""Explicit thirdparty route. Native tasks never depend on this module.

A thirdparty task is declared with ``task_kind: thirdparty`` in the tasks YAML
plus ``review_mode: manual_thirdparty``. It keeps its own record
(``thirdparty-plan.json``), its own build/test receipts and its own delivery
aggregate. Missing capability fails closed; native mint/PTA gates are never
entered and never silently replaced.
"""
import json
import re
import time
from pathlib import Path

from opdev.util import digest, git, save

TASK_KIND = 'thirdparty'
REVIEW_MODE = 'manual_thirdparty'
NATIVE_KIND = 'native'
STAGES = ('analyze', 'develop', 'check', 'build', 'test', 'review', 'deliver')
DELIVERY_POLICIES = ('append_existing_pr', 'local_ready')
PROVIDER_KINDS = {'installed_wheel', 'cann_component', 'source_build'}
BUILD_KINDS = {'sdk_bridge'}
TEST_KINDS = {'atk', 'pytest'}
NATIVE_ONLY_STAGES = ('admit', 'test_assets', 'design_review', 'final_review', 'triage')
SUPPORTED_LIBRARIES = ('fla_npu', 'cann_ops_transformer', 'cann_ops_nn')
TEST_ROOT = 'tests/msadapter/st/thirdparty/'


class ThirdpartyError(ValueError):
    """A thirdparty gap. ``kind`` stays inside the existing failure vocabulary."""

    def __init__(self, message, kind='review_material', capability=None):
        super().__init__(message)
        self.kind = kind
        self.capability = capability

    def result(self, status='failed', evidence=None):
        outcome = {'status': status, 'failure_kind': self.kind, 'summary': str(self),
                   'mechanism_scope': 'none', 'evidence': list(evidence or [])}
        if self.capability:
            outcome['blocked_capability'] = self.capability
        return outcome


def task_kind(spec):
    return (spec or {}).get('task_kind', NATIVE_KIND)


def is_thirdparty(spec):
    return task_kind(spec) == TASK_KIND


def flow_for(config, spec):
    """Thirdparty removes the native-only gates; native keeps config.flow()."""
    from opdev.config import flow
    if not is_thirdparty(spec):
        return flow(config)
    return STAGES


def library(spec):
    return str((spec or {}).get('operator', '')).split('.')[0]


def operator_module(spec):
    """Import path of the adapted interface, e.g. fla_npu.ops.ascendc.causal_conv1d_bwd."""
    return str((spec or {}).get('operator', ''))


# ---------------------------------------------------------------- evidence I/O

def _rooted(ref, root):
    path = Path(ref.get('path', ''))
    if path.is_absolute():
        return path.resolve()
    return (Path(root) / path).resolve() if root else path.resolve()


def _ok(ref, root=None, suffixes=None):
    path = _rooted(ref, root)
    if root and not path.is_relative_to(Path(root).resolve()):
        return False, 'reference escapes the pinned root: ' + str(ref.get('path')), path
    if not path.is_file():
        return False, 'missing evidence file: ' + str(path), path
    if suffixes and path.suffix not in suffixes:
        return False, 'unexpected evidence type: ' + str(path), path
    if not ref.get('sha256') or digest(path) != ref['sha256']:
        return False, 'evidence changed or lacks sha256: ' + str(path), path
    return True, str(path), path


def _texts(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _texts(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _texts(child)
    elif value is not None:
        yield str(value)


def load_plan(root):
    root = Path(root)
    path = root / 'thirdparty-plan.json'
    if not path.is_file():
        raise ThirdpartyError('the thirdparty route needs thirdparty-plan.json; the native task.json '
                              'record is not used here', 'review_material', 'thirdparty_plan')
    try:
        plan = json.loads(path.read_text())
    except ValueError as exc:
        raise ThirdpartyError('thirdparty-plan.json is not valid JSON: ' + str(exc),
                              'review_material', 'thirdparty_plan') from exc
    if not isinstance(plan, dict) or plan.get('task_kind') != TASK_KIND:
        raise ThirdpartyError('thirdparty-plan.json must declare task_kind=thirdparty',
                              'review_material', 'thirdparty_plan')
    if plan.get('review_mode') != REVIEW_MODE:
        raise ThirdpartyError('thirdparty-plan.json must declare review_mode=' + REVIEW_MODE,
                              'review_material', 'thirdparty_plan')
    return plan, path


def save_plan(root, plan):
    save(Path(root) / 'thirdparty-plan.json', plan)


def execution_fingerprint(plan, section):
    """Bind executable declarations and external inputs, excluding prose notes."""
    from opdev.lifecycle import fingerprint
    declaration = plan.get(section, {})
    parts = [declaration] if section == 'build' else declaration.get('categories', [])
    files = {ref['path']: digest(ref['path']) if Path(ref['path']).is_file() else None
             for part in parts for ref in part.get('inputs', [])}
    return fingerprint({'declaration': declaration, 'actual_inputs': files})


# ------------------------------------------------------------------- sections

def _upstream(plan, spec, snapshots, errors):
    chain = plan.get('upstream_chain')
    upstream = spec.get('upstream') or {}
    if not isinstance(chain, dict):
        errors.append('upstream_chain is missing')
        return
    for key in ('snapshot', 'commit', 'python_entry', 'bridge', 'aclnn', 'opp'):
        if not chain.get(key):
            errors.append('upstream_chain.' + key + ' is missing')
    if chain.get('snapshot') != upstream.get('snapshot'):
        errors.append('upstream_chain snapshot differs from the pinned task specification')
    if chain.get('commit') != upstream.get('commit'):
        errors.append('upstream_chain commit differs from the pinned task commit')
    frozen = snapshots.get(chain.get('snapshot'))
    if not frozen:
        raise ThirdpartyError('frozen upstream snapshot is not available: ' + str(chain.get('snapshot')),
                              'environment', 'upstream_snapshot')
    sources = chain.get('source')
    if not isinstance(sources, list) or not sources:
        errors.append('upstream_chain.source needs the fixed source files and hashes')
        return
    if not any((Path(frozen) / s.get('path', '')).is_file() for s in sources
               if not Path(s.get('path', '')).is_absolute()):
        raise ThirdpartyError('frozen upstream source files are missing from ' + frozen,
                              'environment', 'upstream_snapshot')
    for ref in sources:
        ok, detail, _ = _ok(ref, frozen, {'.py', '.cpp', '.cc', '.h', '.hpp', '.json', '.yaml', '.yml'})
        if not ok:
            errors.append(detail)
    record = chain.get('record')
    if record:
        ok, detail, _ = _ok(record)
        if not ok:
            errors.append(detail)


def _external(ref, errors, label):
    """Real provider/ABI proof is host-produced and lives outside the source snapshot."""
    if not isinstance(ref, dict) or not ref.get('path'):
        errors.append(label + ' needs an external record path and sha256')
        return None
    path = Path(ref['path'])
    if not path.is_file():
        errors.append(label + ' record is missing: ' + str(path))
        return None
    if not ref.get('sha256') or digest(path) != ref['sha256']:
        errors.append(label + ' record changed or lacks sha256: ' + str(path))
        return None
    return path


def _record_text(path):
    """Flatten a symbol/ABI record to searchable text without assuming one shape."""
    try:
        return '\n'.join(_texts(json.loads(Path(path).read_text())))
    except (OSError, ValueError):
        return Path(path).read_text(errors='replace')


def _provider(plan, frozen, errors):
    provider = plan.get('native_provider')
    if not isinstance(provider, dict):
        errors.append('native_provider is missing')
        return
    if provider.get('kind') not in PROVIDER_KINDS:
        errors.append('native_provider.kind must be one of ' + ','.join(sorted(PROVIDER_KINDS)))
    artifacts = provider.get('artifacts')
    if not isinstance(artifacts, list) or not artifacts:
        errors.append('native_provider.artifacts needs the real installed artifact path and sha256')
    else:
        for ref in artifacts:
            ok, detail, _ = _ok(ref)
            if not ok:
                errors.append(detail)
    symbols = provider.get('symbols')
    if not isinstance(symbols, list) or not symbols or not all(isinstance(x, str) and x for x in symbols):
        errors.append('native_provider.symbols needs the exact ACLNN symbol names')
        return
    path = _external(provider.get('evidence'), errors, 'native_provider.evidence')
    if path is None:
        return
    text = _record_text(path)
    missing = [name for name in symbols if name not in text]
    if missing:
        errors.append('provider record does not show exported symbol: ' + ','.join(missing))


def _abi(plan, frozen, errors):
    abi = plan.get('abi')
    if not isinstance(abi, dict):
        errors.append('abi is missing')
        return
    for key in ('workspace_symbol', 'execute_symbol', 'workspace_type', 'stream'):
        if not abi.get(key):
            errors.append('abi.' + key + ' is missing')
    path = _external(abi.get('evidence'), errors, 'abi.evidence')
    if path is None:
        return
    text = _record_text(path)
    for key in ('workspace_symbol', 'execute_symbol'):
        if abi.get(key) and abi[key] not in text:
            errors.append('abi record does not show ' + str(abi[key]))
    # Installed SDK prototypes rarely appear verbatim in the source snapshot. Require
    # them only when the host record explicitly states it carried full prototypes.
    if abi['evidence'].get('has_prototypes'):
        for key in ('workspace_signature', 'execute_signature'):
            if abi.get(key) and abi[key] not in text:
                errors.append('abi record does not show ' + key)


def _api(plan, errors):
    api = plan.get('api')
    if not isinstance(api, dict):
        errors.append('api is missing')
        return
    forward = api.get('forward')
    if not isinstance(forward, dict) or not forward.get('signature'):
        errors.append('api.forward signature is missing')
    backward = api.get('backward')
    if backward not in (None, 'not_applicable') and not (isinstance(backward, dict) and backward.get('signature')):
        errors.append('api.backward needs a signature or not_applicable')
    for key in ('dtypes', 'shapes', 'modes'):
        value = api.get(key)
        if not isinstance(value, list) or not value:
            errors.append('api.' + key + ' needs the declared verification scope')


def _bridge(plan, spec, errors):
    bridge = plan.get('bridge')
    if not isinstance(bridge, dict):
        errors.append('bridge is missing')
        return
    if bridge.get('target') != 'msa_thirdparty':
        errors.append('bridge.target must reuse the shared msa_thirdparty extension')
    if not bridge.get('python_module') or not bridge.get('registration'):
        errors.append('bridge needs python_module and registration entry')
    if library(spec) not in SUPPORTED_LIBRARIES:
        raise ThirdpartyError('unsupported thirdparty library for the shared bridge: ' + library(spec),
                              'review_material', 'bridge_library')


def _scope(plan, spec, errors):
    scope = plan.get('scope')
    if not isinstance(scope, dict) or not scope:
        errors.append('scope needs every changed file with its reason')
        return
    if any(not isinstance(v, str) or not v for v in scope.values()):
        errors.append('scope entries need a reason')
    adapter = TEST_ROOT + library(spec) + '/'
    if not any(str(name).startswith(adapter) for name in scope):
        errors.append('scope must include the operator test assets under ' + adapter)


def _mechanism(plan, errors):
    mechanism = plan.get('public_mechanism')
    if not isinstance(mechanism, dict):
        errors.append('public_mechanism is missing')
        return
    value = mechanism.get('scope')
    if value not in ('none', 'scoped', 'core'):
        errors.append('public_mechanism.scope must be none, scoped or core')
        return
    if value == 'core':
        raise ThirdpartyError('core public mechanism gap blocks the thirdparty task and cannot be deferred',
                              'shared_mechanism', 'public_mechanism_core')
    if value == 'scoped':
        cases = mechanism.get('cases')
        if not isinstance(cases, list) or not cases:
            errors.append('scoped public mechanism needs exact cases and authorization')
        else:
            for case in cases:
                if not isinstance(case, dict):
                    errors.append('scoped case must be structured')
                    continue
                for key in ('id', 'case', 'condition', 'authorization'):
                    if not case.get(key):
                        errors.append('scoped case needs ' + key)


def _build(plan, errors):
    build = plan.get('build')
    if not isinstance(build, dict):
        errors.append('build is missing; declare the SDK bridge build explicitly')
        return
    if build.get('kind') not in BUILD_KINDS:
        errors.append('build.kind must be sdk_bridge')
    argv = build.get('argv')
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        errors.append('build.argv must be the explicit verifiable command')
    inputs = build.get('inputs')
    if not isinstance(inputs, list) or not inputs:
        errors.append('build.inputs needs path+sha256 for every checked build input')
    else:
        for ref in inputs:
            ok, detail, _ = _ok(ref)
            if not ok:
                errors.append(detail)
    output = build.get('bridge_output')
    if not isinstance(output, dict) or not output.get('path'):
        errors.append('build.bridge_output needs the produced extension path')
    probe = build.get('sdk_probe')
    if not isinstance(probe, dict) or not probe.get('argv') or not probe.get('report'):
        errors.append('build.sdk_probe needs an argv and a report path for the installed MindSpore core')
    if build.get('full_wheel_built') is not False:
        errors.append('build.full_wheel_built must stay false for an SDK bridge build')


def _test(plan, spec, errors):
    test = plan.get('test')
    if not isinstance(test, dict):
        errors.append('test is missing; declare the fixed upstream test categories')
        return
    definition = test.get('definition')
    root = TEST_ROOT + library(spec) + '/'
    if not isinstance(definition, str) or not definition.startswith(root):
        errors.append('test.definition must live under ' + root)
    categories = test.get('categories')
    if not isinstance(categories, list) or not categories:
        errors.append('test.categories needs at least one fixed upstream category')
        return
    ids = set()
    for item in categories:
        if not isinstance(item, dict) or item.get('kind') not in TEST_KINDS:
            errors.append('test category kind must be atk or pytest')
            continue
        ident = item.get('id')
        if not ident or ident in ids:
            errors.append('test category needs a unique id')
            continue
        ids.add(ident)
        if not item.get('argv') or not all(isinstance(x, str) for x in item['argv']):
            errors.append('test category ' + ident + ' needs an explicit argv')
        inputs = item.get('inputs')
        if not isinstance(inputs, list) or not inputs:
            errors.append('test category ' + ident + ' needs path+sha256 inputs')
        else:
            for ref in inputs:
                ok, detail, _ = _ok(ref)
                if not ok:
                    errors.append(detail)
        if item['kind'] == 'atk':
            output = item.get('output')
            if not isinstance(output, str):
                errors.append('atk category ' + ident + ' needs the paired output directory')
            expected = item.get('expected_groups')
            if not isinstance(expected, dict) or not expected or \
                    any(type(n) is not int or n <= 0 for n in expected.values()):
                errors.append('atk category ' + ident + ' needs positive expected_groups')
        else:
            if not isinstance(item.get('junit'), str):
                errors.append('pytest category ' + ident + ' needs the junit report path')
            if not isinstance(item.get('runtime_report'), str):
                errors.append('pytest category ' + ident + ' needs actual DUT runtime provenance')
            if item.get('check_kind') not in ('numerical', 'metadata', 'contract', 'exception'):
                errors.append('pytest category ' + ident + ' needs its actual check_kind')
    if 'pta_chain' in plan or 'pta_registry' in plan or 'pta_sources' in plan:
        errors.append('thirdparty plans cannot carry PTA chain/registry fields')


def validate(plan, spec, snapshots=None, stage='analyze'):
    """Validate the record up to ``stage``. Future stages are not analyze blockers."""
    snapshots = snapshots or {}
    errors = []
    if plan.get('operator') != spec.get('operator'):
        errors.append('plan operator differs from the task specification')
    _upstream(plan, spec, snapshots, errors)
    frozen = snapshots.get((spec.get('upstream') or {}).get('snapshot'))
    _provider(plan, frozen, errors)
    _abi(plan, frozen, errors)
    _api(plan, errors)
    _bridge(plan, spec, errors)
    _scope(plan, spec, errors)
    _mechanism(plan, errors)
    order = STAGES.index(stage) if stage in STAGES else len(STAGES) - 1
    if order >= STAGES.index('build'):
        _build(plan, errors)
    if order >= STAGES.index('test'):
        _test(plan, spec, errors)
    if errors:
        raise ThirdpartyError('; '.join(errors), 'review_material', 'thirdparty_evidence')
    return plan


# --------------------------------------------------------------- git identity

def commit_message(spec):
    """The real thirdparty interface, never the native PTA wording."""
    verb = 'fix' if (spec or {}).get('mode') == 'repair' else 'feat'
    return verb + ': ' + operator_module(spec)


def commits(worktree, base, commit):
    return git(worktree, 'rev-list', '--reverse', base + '..' + commit).splitlines()


def single_commit(spec, worktree, base, commit):
    if git(worktree, 'merge-base', base, commit) != base:
        raise ThirdpartyError('operator commit is not based on the task baseline', 'implementation')
    chain = commits(worktree, base, commit)
    policy = (spec or {}).get('commit_policy')
    if policy:
        if len(chain) != policy.get('expected_count') or chain[:-1] != policy.get('prefix'):
            raise ThirdpartyError('operator commits differ from the primary-approved prefix', 'implementation')
        return chain
    if len(chain) != 1:
        raise ThirdpartyError('thirdparty operator requires exactly one commit relative to base', 'implementation')
    return chain


def touches_native_topics(message):
    return 'with PTA' in message or 'PTA' in message


# --------------------------------------------------------------- delivery gate

def delivery_policy(spec):
    delivery = (spec or {}).get('delivery') or {}
    policy = delivery.get('mode')
    if policy not in DELIVERY_POLICIES:
        raise ThirdpartyError('delivery.mode must be append_existing_pr or local_ready',
                              'review_material', 'delivery_policy')
    if delivery.get('allow_new_pr') is not False:
        raise ThirdpartyError('delivery.allow_new_pr must be false; no new PR is authorized',
                              'review_material', 'delivery_policy')
    if policy == 'append_existing_pr' and not delivery.get('pr_url'):
        raise ThirdpartyError('append_existing_pr needs the existing PR url',
                              'review_material', 'delivery_policy')
    return policy


def local_ready(root, spec, commit, changed, test_receipt, review_receipt):
    """Aggregate integration inputs. Never push, never create a PR, never touch an Issue."""
    root = Path(root)
    policy = delivery_policy(spec)
    delivery = spec.get('delivery') or {}
    note = {'schema': 1, 'task_kind': TASK_KIND, 'operator': spec.get('operator'), 'policy': policy,
            'commit': commit, 'base': spec.get('base'), 'changed_files': changed,
            'existing_pr': delivery.get('pr_url'), 'target_repo': spec.get('target_repo'),
            'approved_prefix': (spec.get('commit_policy') or {}).get('prefix', []),
            'target_branch': spec.get('target_branch'), 'base_head': delivery.get('base_head'),
            'new_pr_allowed': False, 'issue_created': False, 'pushed': False,
            'push_by': 'primary_agent', 'test_receipt': test_receipt, 'review_receipt': review_receipt,
            'status': 'local_ready'}
    save(root / 'local-ready.json', note)
    return note


def confirm_release(config, db, task, report_path, reason):
    """Record the primary's evidence-bound integration acknowledgement, never publish."""
    from opdev import lifecycle
    from opdev.ownership import event
    from opdev.util import git
    spec = json.loads(task['spec'])
    if not is_thirdparty(spec) or task['status'] != 'awaiting_release':
        raise ValueError('confirm-release requires a thirdparty task awaiting_release')
    if db.execute("SELECT 1 FROM attempts WHERE task_id=? AND state='running'", (task['id'],)).fetchone():
        raise ValueError('task still has an active or quarantined worker')
    root = lifecycle.root_for(config, task)
    ready_path = root / 'local-ready.json'
    ready = lifecycle.read_json(ready_path, {})
    if ready.get('status') != 'local_ready' or ready.get('commit') != task['commit_sha']:
        raise ValueError('local-ready receipt does not match the current task commit')
    if git(spec['worktree'], 'rev-parse', 'HEAD') != task['commit_sha']:
        raise ValueError('operator source changed after local readiness')
    attempts = {}
    for stage in ('test', 'review', 'deliver'):
        if config.get('workflow_v2'):
            attempt = lifecycle.latest_valid(db, config, task, stage)
        else:
            row = db.execute("SELECT id,state FROM attempts WHERE task_id=? AND stage=? AND revision=? "
                             "ORDER BY started DESC LIMIT 1", (task['id'], stage, task['revision'])).fetchone()
            attempt = row['id'] if row and row['state'] == 'passed' else None
        if not attempt:
            raise ValueError('integration confirmation needs a current passed ' + stage + ' receipt')
        attempts[stage] = attempt
    report_path = Path(report_path).resolve()
    report = lifecycle.read_json(report_path, {})
    expected = {'task': task['id'], 'revision': task['revision'], 'commit': task['commit_sha'],
                'local_ready_sha256': digest(ready_path)}
    if not isinstance(report, dict) or report.get('schema') != 1 or any(report.get(k) != v for k, v in expected.items()):
        raise ValueError('integration report must bind task, revision, commit and local-ready SHA')
    integration = report.get('integration', {})
    if not isinstance(integration, dict):
        raise ValueError('integration must be an object')
    commit = integration.get('commit', '')
    repo = integration.get('repo', '')
    if not re.fullmatch('[0-9a-f]{40}', commit) or not Path(repo).is_absolute():
        raise ValueError('integration report needs an absolute repository and full commit')
    if git(repo, 'rev-parse', commit + '^{commit}') != commit:
        raise ValueError('integration commit is unavailable')
    if ready.get('existing_pr') and integration.get('pr_url') != ready['existing_pr']:
        raise ValueError('integration report must identify the authorized existing PR')
    evidence = report.get('evidence')
    if not isinstance(evidence, list) or not evidence:
        raise ValueError('integration report needs hashed integration/build/test evidence')
    for ref in evidence:
        if not isinstance(ref, dict) or not isinstance(ref.get('path'), str):
            raise ValueError('integration evidence needs path/sha256 objects')
        path = (report_path.parent / ref.get('path', '')).resolve()
        if not path.is_file() or not path.stat().st_size or digest(path) != ref.get('sha256'):
            raise ValueError('integration evidence missing or changed')
    note = {**expected, 'integration': integration, 'attempts': attempts, 'evidence': evidence,
            'report': str(report_path), 'report_sha256': digest(report_path), 'reason': reason,
            'confirmed_by': 'primary_agent', 'remote_verified_by_scheduler': False}
    save(root / 'release-confirmation.json', note)
    with db:
        changed = db.execute("UPDATE tasks SET status='done',last_error=NULL,updated=? "
                             "WHERE id=? AND status='awaiting_release' AND revision=? AND commit_sha=?",
                             (time.time(), task['id'], task['revision'], task['commit_sha'])).rowcount
        if changed != 1:
            raise ValueError('task changed during integration confirmation')
        event(db, task['id'], 'release_confirmed', note)
    return {'task': task['id'], 'status': 'done', 'integration': integration,
            'remote_verified_by_scheduler': False}
