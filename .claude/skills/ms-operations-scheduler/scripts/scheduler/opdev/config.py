from pathlib import Path
import re
import yaml

FLOW = ('analyze', 'develop', 'check', 'build', 'test', 'review', 'deliver')
STAGES = ('analyze', 'admit', 'develop', 'test_assets', 'check', 'build', 'test', 'review', 'final_review', 'deliver', 'triage', 'design_review', 'probe')


def flow(config):
    stages = list(('analyze', 'admit', *FLOW[1:]) if 'admit' in config.get('stages', {}) else FLOW)
    if config.get('scheduling') == 'owned_sessions':
        if config.get('test_assets'):
            stages.insert(stages.index('develop') + 1, 'test_assets')
        stages.insert(stages.index('deliver'), 'final_review')
    return tuple(stages)


def flow_for(config, spec):
    """Per-task flow. Native tasks keep ``flow(config)``; thirdparty drops native-only gates."""
    from opdev import thirdparty
    return thirdparty.flow_for(config, spec) if thirdparty.is_thirdparty(spec) else flow(config)


def load(path):
    data = yaml.safe_load(Path(path).read_text())
    if isinstance(data,dict) and data.get('version')==2:
        from opdev.machine import compile_profile
        data=compile_profile(path)
    return validate(data)


def validate(data):
    if not isinstance(data, dict) or data.get('version') != 1:
        raise ValueError('configuration version must be 1')
    for key in ('state', 'repo', 'build_repo', 'worktrees', 'locks'):
        if not isinstance(data.get(key), str) or not Path(data[key]).is_absolute():
            raise ValueError('absolute path required: ' + key)
        data[key] = str(Path(data[key]).resolve())
    data.setdefault('build_mode', 'shared')
    data.setdefault('workflow_v2', data.get('scheduling') == 'owned_sessions')
    if data.get('primary_review_scope', 'implementation_and_delivery') not in ('implementation_and_delivery', 'pr_issue_format'):
        raise ValueError('invalid primary_review_scope')
    if data.get('scheduling', 'stages') not in ('stages', 'owned_sessions'):
        raise ValueError('scheduling must be stages or owned_sessions')
    if data.get('scheduling') == 'owned_sessions':
        if data['build_mode'] != 'slots':
            raise ValueError('owned sessions require persistent build slots')
        if type(data.get('agent_slots')) is not int or not 1 <= data['agent_slots'] <= 8:
            raise ValueError('agent_slots must be 1..8')
    if data['build_mode'] not in ('shared', 'worktree', 'slots'):
        raise ValueError('build_mode must be shared, worktree or slots')
    data.setdefault('limits', {'analyze': 2, 'develop': 2, 'check': 2, 'build': 1, 'test': 1, 'review': 1, 'deliver': 1})
    if data['build_mode'] == 'shared' and data['limits'].get('build') != 1:
        raise ValueError('v1 shared build directory requires build limit=1')
    enabled = (*flow(data), 'triage') if 'triage' in data.get('stages', {}) else flow(data)
    if 'triage' in enabled:
        data['limits'].setdefault('triage', 1)
    if 'admit' in enabled:
        data['limits'].setdefault('admit', 2)
    for key in enabled:
        if key == 'final_review':
            continue
        if type(data['limits'].get(key)) is not int or data['limits'][key] < 1:
            raise ValueError('positive stage limit required: ' + key)
    data.setdefault('poll_seconds', 1.0)
    if not 0.1 <= data['poll_seconds'] <= 30:
        raise ValueError('poll_seconds must be 0.1..30')
    data.setdefault('max_active_tasks', 8)
    data.setdefault('build_backlog', 4)
    data.setdefault('max_repairs', 2)
    data.setdefault('max_review_retries', 2)
    data.setdefault('max_analysis_retries', 2)
    for name in ('max_active_tasks', 'build_backlog', 'max_repairs'):
        if type(data[name]) is not int or data[name] < (0 if name == 'max_repairs' else 1):
            raise ValueError('invalid limit: ' + name)
    if type(data['max_review_retries']) is not int or data['max_review_retries'] < 0:
        raise ValueError('invalid max_review_retries')
    if type(data['max_analysis_retries']) is not int or data['max_analysis_retries'] < 0:
        raise ValueError('invalid max_analysis_retries')
    data.setdefault('devices', [])
    for path in data.get('runtime_pythonpath', []):
        if not Path(path).is_absolute():
            raise ValueError('runtime_pythonpath must be absolute')
    ids = [str(x['id']) for x in data['devices']]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate device IDs')
    for device in data['devices']:
        if not device.get('chip') or not str(device['id']).isdigit():
            raise ValueError('device needs numeric physical id and chip')
    for name in enabled:
        if name == 'final_review':
            continue
        item = data.get('stages', {}).get(name)
        if not isinstance(item, dict) or not item.get('argv') or not all(isinstance(x, str) for x in item['argv']):
            raise ValueError('stage requires argv: ' + name)
        if item.get('timeout', 1800) <= 0:
            raise ValueError('invalid timeout')
    artifact = data.get('artifact', {})
    if artifact.get('kind') not in ('wheel', 'directory') or not Path(artifact.get('source', '')).is_absolute():
        raise ValueError('artifact needs kind wheel/directory and absolute source')
    if artifact['kind'] == 'wheel' and any(c in artifact['source'] for c in '*?['):
        raise ValueError('select one wheel path, not a glob')
    if data['build_mode'] in ('worktree', 'slots') and not Path(artifact['source']).is_relative_to(data['build_repo']):
        raise ValueError('isolated artifact source must be relative to build_repo template')
    if data['build_mode'] == 'slots':
        slots = data.get('build_slots')
        if not isinstance(slots, list) or not slots or len(set(slots)) != len(slots):
            raise ValueError('slots mode needs distinct build_slots')
        roots = [Path(path) for path in slots]
        if any(not path.is_absolute() or path.is_relative_to(data['repo']) or
               path.is_relative_to(data['build_repo']) or path.is_relative_to(data['worktrees'])
               for path in roots):
            raise ValueError('build slots must be absolute and separate from development worktrees')
        if any(a != b and a.is_relative_to(b) for a in roots for b in roots):
            raise ValueError('build slots must not overlap each other')
        if data['limits']['build'] > len(slots):
            raise ValueError('build concurrency exceeds configured slots')
    return data


def tasks(path, config):
    from opdev.util import git
    data = yaml.safe_load(Path(path).read_text())
    result = data.get('tasks') if isinstance(data, dict) else None
    if not isinstance(result, list):
        raise ValueError('task file must contain tasks list')
    for item in result:
        if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}', item.get('id', '')):
            raise ValueError('invalid task id')
        if item.get('mode') not in ('repair', 'new') or not item.get('operator'):
            raise ValueError('operator and mode repair/new required')
        item['base'] = git(config['repo'], 'rev-parse', item.get('base', config.get('default_base','upstream/next_gen')) + '^{commit}')
        if config.get('machine_target'):
            item.setdefault('target_repo',config['machine_target'].get('repository','mindspore/mindspore'))
            item.setdefault('target_branch',config['machine_target'].get('branch','next_gen'))
        item.setdefault('depends_on', [])
        item.setdefault('chip', config.get('default_chip','A2'))
        item.setdefault('priority', 0)
        item.setdefault('brief', '')
        item['worktree'] = str(Path(config['worktrees']) / item['id'])
        if item['id'] in item['depends_on']:
            raise ValueError('self dependency')
        from opdev import thirdparty
        if item.get('task_kind', thirdparty.NATIVE_KIND) not in (thirdparty.NATIVE_KIND, thirdparty.TASK_KIND):
            raise ValueError('unknown task_kind: ' + str(item['task_kind']))
        # Never inject task_kind: the stored spec must stay byte-identical for
        # legacy native tasks, so re-submitting the same YAML remains idempotent.
        if thirdparty.is_thirdparty(item):
            validate_thirdparty_task(item)
            source = config.get('sources', {}).get(item['upstream']['snapshot'], {})
            if source.get('commit') != item['upstream']['commit']:
                raise ValueError('thirdparty upstream commit differs from configured frozen source')
            from opdev.thirdparty_worker import verify_engine
            verify_engine(config)
        elif 'thirdparty' in str(item.get('review_mode', '')):
            raise ValueError('review_mode manual_thirdparty requires task_kind: thirdparty: ' + item['id'])
    return result


def validate_thirdparty_task(item):
    """Reject a thirdparty entry that would silently fall back to the mint route."""
    from opdev import thirdparty
    identifier = item.get('id', '')
    if item.get('review_mode') != thirdparty.REVIEW_MODE:
        raise ValueError('thirdparty task ' + identifier + ' requires review_mode ' + thirdparty.REVIEW_MODE)
    upstream = item.get('upstream')
    if not isinstance(upstream, dict) or not upstream.get('snapshot') or \
            not re.fullmatch('[0-9a-f]{40}', str(upstream.get('commit', ''))):
        raise ValueError('thirdparty task ' + identifier + ' needs upstream snapshot and full commit')
    if thirdparty.library(item) not in thirdparty.SUPPORTED_LIBRARIES:
        raise ValueError('thirdparty task ' + identifier + ' has an unsupported library')
    delivery = item.get('delivery') or {}
    if delivery.get('mode') not in thirdparty.DELIVERY_POLICIES:
        raise ValueError('thirdparty task ' + identifier + ' needs delivery.mode append_existing_pr or local_ready')
    if delivery.get('allow_new_pr') is not False:
        raise ValueError('thirdparty task ' + identifier + ' must set delivery.allow_new_pr: false')
    if delivery.get('mode') == 'append_existing_pr' and not delivery.get('pr_url'):
        raise ValueError('thirdparty task ' + identifier + ' needs the existing PR url')
    return item
