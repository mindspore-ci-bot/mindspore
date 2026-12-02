"""One durable stage execution; resource FDs survive a scheduler restart."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from opdev import artifact, lifecycle, build_checkpoint
from opdev.failure import boundary, FAILURE_KINDS
from opdev.util import boot_id, clean, digest, format_argv, git, lock, proc_identity, resource_path, save


GENERATED_TEST_FILES = {'mem_peak.txt', 'tests_mark_info.txt', 'fusion_result.json'}


def untracked(worktree):
    raw = subprocess.check_output(['git', '-C', str(worktree), 'ls-files', '--others', '--exclude-standard', '-z'])
    return {os.fsdecode(name) for name in raw.split(b'\0') if name}


def archive_generated_test_files(worktree, task_file, attempt):
    scope = set(json.loads(Path(task_file).read_text()).get('scope', {})) if Path(task_file).is_file() else set()
    archived = []
    candidates = untracked(worktree)
    candidates = {name for name in candidates if name in GENERATED_TEST_FILES or
                  (name.startswith('extra-info/data-dump/') and
                   (Path(name).suffix in ('.json', '.o') or Path(name).name.startswith('exception_info.')))}
    for name in sorted(candidates - scope):
        source = Path(worktree) / name
        if (not source.is_file() or source.is_symlink() or
                not source.resolve().is_relative_to(Path(worktree).resolve())):
            continue
        target = Path(attempt) / 'generated-test-files' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) != digest(source):
            target = target.with_name(target.name + '.' + digest(source))
        shutil.copy2(source, target)
        if digest(source) != digest(target):
            raise ValueError('generated file changed during archival: ' + name)
        archived.append({'name': name, 'path': str(target), 'sha256': digest(target)})
        source.unlink()
    if archived:
        receipt = Path(attempt) / 'generated-test-files.json'
        save(receipt, lifecycle.read_json(receipt, []) + archived)
    return archived


def prepare_submodules(config, worktree):
    if config.get('build_mode') not in ('worktree', 'slots'):
        return
    if not (Path(worktree) / '.gitmodules').is_file():
        return
    status = git(worktree, 'submodule', 'status', 'metadef', 'dvm').splitlines()
    if not any(line.startswith(('-', '+')) for line in status):
        return
    admin_fd = None
    while admin_fd is None:
        admin_fd = lock(resource_path(config['locks'], 'git-admin:' + config['repo']))
        if admin_fd is None:
            time.sleep(.1)
    try:
        subprocess.run(['git', '-C', str(worktree), 'submodule', 'update', '--init',
                        'metadef', 'dvm'], check=True)
    finally:
        os.close(admin_fd)


def prepare_build_slot(config, slot, commit):
    """Keep one stable Git checkout and CMake path across operator commits."""
    slot = Path(slot)
    admin_fd = None
    while admin_fd is None:
        admin_fd = lock(resource_path(config['locks'], 'git-admin:' + config['repo']))
        if admin_fd is None:
            time.sleep(.1)
    try:
        if not slot.exists():
            slot.parent.mkdir(parents=True, exist_ok=True)
            git(config['repo'], 'worktree', 'add', '--detach', str(slot), commit)
        elif not slot.is_dir():
            raise ValueError('build slot is not a directory: ' + str(slot))
        common = lambda repo: (Path(repo) / git(repo, 'rev-parse', '--git-common-dir')).resolve()
        if common(slot) != common(config['repo']):
            raise ValueError('build slot is not linked to configured repository: ' + str(slot))
        clean(slot)
        if git(slot, 'rev-parse', 'HEAD') != commit:
            git(slot, 'switch', '--detach', commit)
        clean(slot)
    finally:
        os.close(admin_fd)
    prepare_submodules(config, slot)


def commit_development(worktree, task, spec, task_file):
    """The host worker owns Git metadata; the sandboxed agent owns source edits."""
    from opdev import thirdparty
    third = thirdparty.is_thirdparty(spec)
    head = git(worktree, 'rev-parse', 'HEAD')
    changed = set()
    for command in (('diff', '--name-only', '-z', 'HEAD'),
                    ('ls-files', '--others', '--exclude-standard', '-z')):
        raw = subprocess.check_output(['git', '-C', str(worktree), *command])
        changed.update(os.fsdecode(x) for x in raw.split(b'\0') if x)
    if changed:
        record = json.loads(Path(task_file).read_text())
        scope = set(record.get('scope', {}))
        if not changed <= scope:
            raise ValueError('agent changes outside declared operator scope: ' + str(sorted(changed - scope)))
        subprocess.run(['git', '-C', str(worktree), 'add', '-A', '--', *sorted(changed)], check=True)
        if head == spec['base'] or (spec.get('commit_policy', {}).get('prefix') and head == spec['commit_policy']['prefix'][-1]):
            if third:
                message = thirdparty.commit_message(spec)
            else:
                prefix = 'feat: add ' if spec['mode'] == 'new' else 'fix: align '
                message = prefix + spec['operator'] + ' with PTA'
            subprocess.run(['git', '-C', str(worktree), 'commit', '-m', message], check=True)
        else:
            subprocess.run(['git', '-C', str(worktree), 'commit', '--amend', '--no-edit'], check=True)
    clean(worktree)
    commit = git(worktree, 'rev-parse', 'HEAD')
    if third:
        thirdparty.single_commit(spec, worktree, spec['base'], commit)
        return commit
    if git(worktree, 'merge-base', spec['base'], commit) != spec['base']:
        raise ValueError('development commit not based on task baseline')
    commits = git(worktree, 'rev-list', '--reverse', spec['base'] + '..' + commit).splitlines()
    policy = spec.get('commit_policy')
    if policy:
        if len(commits) != policy.get('expected_count') or commits[:-1] != policy.get('prefix'):
            raise ValueError('operator commits differ from primary-approved prefix')
    elif len(commits) != 1:
        raise ValueError('operator revision must contain one commit relative to base')
    return commit


def run(argv, cwd, env, timeout, fds, log):
    with Path(log).open('ab') as output:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT,
                                   pass_fds=fds)
        # Worker and command share a process group. On a timeout only this known group is terminated.
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if time.monotonic() > deadline:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                os.killpg(os.getpgrp(), signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    # A surviving command keeps inherited resource FDs. Scheduler will quarantine it.
                    return 124
                return 124
            time.sleep(0.2)
        return process.returncode


def test_pythonpath(config, runtime):
    """PTA is a test source, not an importable torch_npu runtime."""
    snapshots = config.get('source_snapshots', {})
    importable = [path for name, path in snapshots.items() if name != 'pta']
    return os.pathsep.join([path for path in (runtime, *importable,
                            *config.get('runtime_pythonpath', []),
                            str(Path(__file__).resolve().parents[1])) if path])


def execute(request):
    config, task, spec = request['config'], request['task'], request['spec']
    if spec.get('task_kind') == 'thirdparty':
        from opdev.thirdparty_worker import execute as execute_thirdparty
        return execute_thirdparty(request)
    stage = task['stage']
    if request.get('session_file'):
        from opdev.test_assets import task_config
        config = task_config(config, task['id'])
    directory = Path(request['directory'])
    fds = tuple(request['lock_fds'])
    worktree = Path(spec['worktree'])
    isolated_build = config.get('build_mode') in ('worktree', 'slots')
    build_repo = (Path(request['build_slot']) if request.get('build_slot')
                  else worktree if isolated_build else Path(config['build_repo']))
    result_path = directory / 'stage-result.json'
    values = {'worktree': worktree, 'build_repo': build_repo, 'result': result_path,
              'attempt': directory, 'operator': spec['operator'], 'mode': spec['mode'],
              'revision': task['revision'], 'task_id': task['id'], 'state': config['state'],
              'base': spec['base'], 'commit': task.get('commit_sha') or '',
              'artifact': task.get('artifact') or '', 'device': request.get('device', ''),
              'python': config.get('python', sys.executable),
              'skill': config.get('skill', ''), 'task_json': Path(config['state']) / 'tasks' / task['id'] / 'task.json'}
    values.update({name: value for name, value in config.get('source_snapshots', {}).items()})
    if stage == 'analyze':
        if not worktree.exists():
            admin_fd = None
            while admin_fd is None:
                admin_fd = lock(resource_path(config['locks'], 'git-admin:' + config['repo']))
                if admin_fd is None:
                    time.sleep(.1)
            try:
                git(config['repo'], 'worktree', 'add', '-b', 'codex/opdev-' + task['id'], str(worktree), spec['base'])
            finally:
                os.close(admin_fd)
        clean(worktree)
        prepare_submodules(config, worktree)
    if not worktree.is_dir():
        raise ValueError('task worktree missing')
    env = dict(os.environ)
    env.update({k: str(v) for k, v in config.get('environment', {}).items()})
    env.update(OPDEV_STAGE=stage, OPDEV_RESULT=str(result_path), OPDEV_ATTEMPT=str(directory),
               OPDEV_TASK=task['id'], OPDEV_REVISION=str(task['revision']),
               OPDEV_COMMIT=task.get('commit_sha') or '', PYTHONDONTWRITEBYTECODE='1')
    env['OPDEV_REQUEST'] = str(directory / 'request.json')
    if request.get('session_file'):
        save(directory / 'effective-request.json', dict(request, config=config))
        env['OPDEV_REQUEST'] = str(directory / 'effective-request.json')
    if config.get('machine_profile') and digest(config['machine_profile']['path'])!=config['machine_profile']['sha256']:
        raise ValueError('Machine configuration changed; apply it before continuing the queue')
    for filename, expected in config.get('input_hashes', {}).items():
        if digest(filename) != expected:
            raise ValueError('configured runner/environment input changed: ' + filename)
    if stage == 'build':
        prepare_submodules(config, worktree)
        clean(worktree)
        if git(worktree, 'rev-parse', 'HEAD') != task['commit_sha']:
            raise ValueError('development branch changed after check')
        if request.get('build_slot'):
            prepare_build_slot(config, build_repo, task['commit_sha'])
        else:
            clean(build_repo)
        if not isolated_build:
            git(build_repo, 'switch', '--detach', task['commit_sha'])
        env['OPDEV_BUILD_COMMIT'] = task['commit_sha']
        if request.get('build_slot'):
            env['OPDEV_PERSISTENT_BUILD_SLOT'] = '1'
    if stage == 'test':
        artifact.verify(task['artifact'], task)
        if config.get('workflow_v2') and not build_checkpoint.compatible_artifact(config,task):
            return {'status':'blocked','failure_kind':'build_config','summary':'compiled artifact build environment changed; rebuild before testing'}
        # No mutable development/build directory in test import paths.
        runtime = str(Path(task['artifact']) / 'runtime')
        env['PYTHONPATH'] = test_pythonpath(config, runtime)
        env['OPDEV_ARTIFACT'] = task['artifact']
        if request.get('session_file') and config.get('test_assets'):
            env['OPDEV_PARITY_SNAPSHOT'] = config['source_snapshots']['parity']
    if stage == 'admit':
        env['PYTHONPATH'] = test_pythonpath(config, '')
    if request.get('device') is not None:
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(request['device']), DEVICE_ID='0',
                   MS_TEST_DEVICE_ID='0', SET_NPU_DEVICE='0', OPDEV_PHYSICAL_DEVICE=str(request['device']))
    if stage in ('test_assets', 'check', 'build', 'review', 'deliver', 'triage'):
        clean(worktree)
    if stage in ('check', 'review', 'deliver', 'triage'):
        archive_generated_test_files(worktree, values['task_json'], directory)
    if spec.get('commit_policy') and Path(values['task_json']).is_file():
        document = json.loads(Path(values['task_json']).read_text())
        document.setdefault('workflow_contract', {})['commit_policy'] = spec['commit_policy']
        save(values['task_json'], document)
    profile = config['stages'][stage]
    cwd = format_argv([profile.get('cwd', '{build_repo}' if stage == 'build' else '{attempt}' if stage == 'test' else '{worktree}')], values)[0]
    argv = format_argv(profile['argv'], values)
    prompt = {'task': spec, 'stage': stage, 'revision': task['revision'], 'commit': task.get('commit_sha'),
              'previous_error': task.get('last_error'), 'artifact': task.get('artifact'),
              'result_file': str(result_path), 'operator_task_json': str(values['task_json']),
              'skill': config.get('skill'), 'ownership': 'scheduler-managed',
              'instructions': 'Only perform this stage. Use operator skill. Do not switch the assigned build checkout, '
                 'launch builds or publish from analyze/develop. During develop, NPU probes may run only '
                 'when OPDEV_PHYSICAL_DEVICE is assigned; record exact inputs and observed PTA/MS results. '
                 'Host worker commits declared source changes. '
                 'Write stage result JSON with status passed/blocked/failed, summary, evidence files; '
                 'failure_kind ' + '/'.join(FAILURE_KINDS) + '. Do not claim unexecuted tests.'}
    prompt['primary_review_scope'] = config.get('primary_review_scope', 'implementation_and_delivery')
    if prompt['primary_review_scope'] == 'pr_issue_format':
        prompt['instructions'] += (' Primary Agent reviews PR/Issue format only, without rerunning tests or implementation review. '
            'Operator-session code review, required tests and host evidence gates remain mandatory. '
            'Review stage uses existing acceptance facts; never rerun tests for wording-only changes.')
    prompt['build_repo'] = str(build_repo)
    prompt['test_attempt'] = request.get('test_attempt')
    if request.get('session_file'):
        prompt['session_file'] = request['session_file']
        prompt['owner_lane'] = request['owner_lane']
        prompt['test_assets'] = config.get('test_assets')
        prompt['instructions'] += (' Resume the exact task session; do not create/fork another conversation. '
            'Prepare test-assets-plan.json for any parity YAML/adapter changes; host commits them separately. '
            'Review prepares materials; only the primary Agent can approve final_review. '
            'Report skill improvement proposals; never edit the skill automatically.')
    if stage == 'deliver' and request.get('session_file'):
        from opdev.review import verify_approval
        verify_approval(config, task['id'])
    prompt['configured_stages'] = list(config['stages'])
    prompt['source_snapshots'] = config.get('source_snapshots', {})
    prompt['plan_contract'] = ('During develop write test-plan.json and build-evidence.json beside task.json. '
        'Build evidence: {files:[absolute generated/merged source paths needed by this operator]}. '
        'Tests: {runs:[{kind:pta/atk/native/api,argv:[...],cwd:...,summary:...}]}; one complete runner '
        'per required category, returning {verdict:passed,effective_checks:N,runtime_reports:[paths]}. '
        'Use opdev.test_process inside each actual test process to capture import/library origins. '
        'Review builds quality.build_provenance from immutable artifact manifest, captured build-evidence '
        'and runtime reports, never from a different task build. All reports remain required.')
    env['OPDEV_HANDOFF'] = str(directory / 'handoff.json')
    from opdev.workflow import CAPABILITIES
    prompt['workflow_v2'] = config.get('workflow_v2', False)
    prompt['stage_capability'] = CAPABILITIES.get(stage, 'Host-only deterministic stage')
    prompt['recovery_scope'] = task.get('last_error')
    if config.get('workflow_v2'):
        prompt['plan_contract'] += (' Add smoke:[same run schema] for high-risk branches without replacing runs. '
            'Each run declares inputs:[absolute or snapshot-templated nested scripts/configs]. '
            'PTA run must declare registry:{parity}/...yaml and include it in inputs; only committed snapshot registries are accepted. '
            'Write implementation-plan.json with pta_chain/ms_chain/changes/root_cause/verification/mechanisms/evidence; '
            'root_cause has facts/hypotheses/verification/conclusion/unresolved, evidence has actual path/sha256.')
        from opdev.task_material import handoff_contract, review_precheck
        # A review/diagnosis is not another full operator development request.
        if stage != 'develop':
            prompt['plan_contract'] = handoff_contract(stage)
        else:
            prompt['plan_contract'] = (handoff_contract(stage) +
                ' Keep implementation-plan.json fields pta_chain/ms_chain/changes/root_cause/'
                'verification/mechanisms/evidence. root_cause separates facts/hypotheses/'
                'verification/conclusion/unresolved. New evidence references may use '
                '{path: actual_file, capture: true}; the host computes hashes once. '
                'Declare generated/merged business sources in build-evidence.json.files. '
                'Legacy test-plan.json remains supported; do not rewrite a valid runner for formatting.')
        if stage == 'review':
            prompt['mechanical_findings'] = review_precheck(values['task_json'].parent)['errors']
            if lifecycle.read_json(values['task_json'], {}).get('workflow_contract', {}).get('material_schema') == 2:
                prompt['plan_contract'] += (' Material schema 2: edit implementation-plan.delivery semantic '
                    'decisions and logs.groups only; the host renders pr.md and all numeric tables. '
                    'Do not hand-edit generated PRs or duplicate analysis/manual_review fields. '
                    'Any technical implementation-plan change still requires primary review.')
    prompt['fact_source'] = str(values['task_json'].parent / 'acceptance-facts.json')
    save(directory / 'handoff.json', prompt)
    previous_inputs = lifecycle.inputs(config, task) if config.get('workflow_v2') else None
    started = time.monotonic()
    command_started_ns = time.time_ns()
    package_source = Path(config['artifact']['source'])
    if isolated_build:
        package_source = build_repo / package_source.relative_to(config['build_repo'])
    if stage == 'build' and config.get('workflow_v2'):
        build_checkpoint.normalize_cache(config,build_repo,directory)
    freeze_only = (stage == 'build' and config.get('workflow_v2') and
                   build_checkpoint.reusable(config, task, build_repo, package_source))
    if freeze_only:
        save(result_path, {'status': 'passed', 'summary': 'Verified compiled package checkpoint; resume artifact freeze'})
        code = 0
    else:
        code = run(argv, cwd, env, profile.get('timeout', 1800), fds, directory / 'command.log')
    if previous_inputs is not None:
        from opdev.workflow import stage_guard
        stage_guard(config, task, stage, previous_inputs)
    if stage in ('test', 'check', 'review', 'deliver', 'triage'):
        archive_generated_test_files(worktree, values['task_json'], directory)
    if code != 0:
        raw = json.loads(result_path.read_text()) if result_path.exists() else {}
        return {'status': 'failed', 'failure_kind': boundary(stage, raw.get('summary', ''), code) if code == 124 else raw.get('failure_kind', boundary(stage, raw.get('summary', ''), code)),
                'summary': raw.get('summary', 'command exited ' + str(code)), 'exit_code': code,
                'seconds': time.monotonic() - started}
    if not result_path.exists():
        raise ValueError('command exit 0 without stage-result.json is not acceptance')
    result = json.loads(result_path.read_text())
    if result.get('status') not in ('passed', 'blocked', 'failed') or not result.get('summary'):
        raise ValueError('invalid stage-result.json')
    result.update(exit_code=code, seconds=time.monotonic() - started)
    if result['status'] != 'passed':
        return result
    if stage == 'develop':
        from opdev.task_material import capture_evidence
        capture_evidence(values['task_json'].parent)
        definition = values['task_json'].parent / 'test-definition.yaml'
        if definition.exists():
            from opdev.task_runner import compile_plan
            compile_plan(definition, values['task_json'].parent / 'test-plan.json')
        result['archived_generated_test_files'] = archive_generated_test_files(
            worktree, values['task_json'], directory)
        result['commit'] = commit_development(worktree, task, spec, values['task_json'])
        compatible = bool(task.get('artifact')) and (not config.get('workflow_v2') or build_checkpoint.compatible_artifact(config,task))
        if result['commit'] == task.get('commit_sha') and compatible:
            artifact.verify(task['artifact'], task)
            result['artifact'] = task['artifact']
            result['build_reused'] = True
        elif compatible and config.get('skill'):
            # The skill's AST/input reuse check is authoritative; a failed reuse only triggers a normal build.
            reuse = subprocess.run([config.get('python', sys.executable),
                                    str(Path(config['skill']) / 'scripts/operator_task.py'),
                                    'reuse', '--task', str(values['task_json']), '--kind', 'build',
                                    '--reason', 'Only non-build inputs changed; retain frozen compiled runtime.'],
                                   capture_output=True, text=True, check=False)
            if reuse.returncode == 0:
                new_task = dict(task, revision=task['revision'] + int(result['commit'] != task.get('commit_sha')), commit_sha=result['commit'])
                result['artifact'] = artifact.reuse_verified(config, task['artifact'], task,
                                                             new_task, request['id'] + '-reuse', worktree)
                result['build_reused'] = True
    elif stage in ('test_assets', 'check', 'review', 'deliver', 'triage'):
        clean(worktree)
        if git(worktree, 'rev-parse', 'HEAD') != task['commit_sha']:
            raise ValueError('source changed during verification/delivery')
    if stage == 'build':
        clean(build_repo)
        if git(build_repo, 'rev-parse', 'HEAD') != task['commit_sha']:
            raise ValueError('task build source changed during build')
        artifact_source = Path(config['artifact']['source'])
        if isolated_build:
            artifact_source = build_repo / artifact_source.relative_to(config['build_repo'])
        if not freeze_only and config['artifact']['kind'] == 'wheel' and artifact_source.stat().st_mtime_ns < command_started_ns:
            raise ValueError('build did not produce a fresh wheel; cannot relabel an old package')
        if config.get('workflow_v2'):
            build_checkpoint.save_package(config, task, build_repo, artifact_source)
        try:
            result['artifact'] = artifact.freeze(config, task, request['id'], build_repo,
                                                 artifact_source, source_worktree=worktree,
                                                 build_slot=request.get('build_slot'),
                                                 build_identity=build_checkpoint.identity(config,task,build_repo) if config.get('workflow_v2') else None)
        except (OSError, ValueError) as exc:
            return {'status': 'blocked', 'failure_kind': 'artifact_freeze', 'phase': 'freeze',
                    'summary': str(exc), 'evidence': [str(build_checkpoint.path(config, task))]}
        result['freeze_only'] = bool(freeze_only)
    if stage == 'test':
        categories = result.get('category_results')
        if categories is not None:
            if not isinstance(categories, dict) or not categories or any(
                    type(row.get('count')) is not int or row['count'] <= 0 or not row.get('unit')
                    for row in categories.values()):
                raise ValueError('test requires typed positive category results')
        elif type(result.get('effective_checks')) is not int or result['effective_checks'] < 1:
            raise ValueError('test requires positive legacy effective_checks')
        if result.get('artifact') != task['artifact']:
            raise ValueError('test result must name the actual artifact')
        if config.get('runtime') == 'mindspore':
            reports = result.get('runtime_reports', [])
            if not reports:
                raise ValueError('MindSpore tests require actual process origin reports')
            manifest = json.loads((Path(task['artifact']) / 'manifest.json').read_text())
            runtime = (Path(task['artifact']) / 'runtime').resolve()
            parity_seen = False
            for path in reports:
                data = json.loads(Path(path).read_text())
                if data.get('parity_modules'):
                    expected = Path(config['source_snapshots']['parity']).resolve()
                    if Path(data.get('parity_snapshot', '')).resolve() != expected:
                        raise ValueError('test used a different parity snapshot')
                    for source, expected_hash in data['parity_modules'].items():
                        if not Path(source).resolve().is_relative_to(expected) or digest(source) != expected_hash:
                            raise ValueError('test framework source changed or escaped task snapshot')
                    parity_seen = True
                # Origin hooks that only prove the loaded libraries may omit
                # exit_code; an explicit nonzero code still fails the report.
                if (data.get('origin_error') or data.get('exit_code', 0) != 0
                        or not data.get('loaded_artifacts')):
                    raise ValueError('failed runtime origin verification: ' + path)
                for lib in data['loaded_artifacts']:
                    relative = str(Path(lib['path']).resolve().relative_to(runtime))
                    if manifest['files'].get(relative, {}).get('sha256') != lib['sha256']:
                        raise ValueError('runtime library does not match frozen artifact')
            if request.get('session_file') and config.get('test_assets'):
                receipt = Path(config['state']) / 'tasks' / task['id'] / 'test-assets.json'
                if receipt.exists() and json.loads(receipt.read_text()).get('changed') and not parity_seen:
                    raise ValueError('changed parity assets have no actual test-framework import evidence')
    if stage == 'check' and task.get('artifact') and config.get('workflow_v2'):
        result['invalidate_artifact'] = not build_checkpoint.compatible_artifact(config,task)
    if stage == 'deliver':
        if result.get('head') != task['commit_sha'] or not result.get('pr_url') or not result.get('remote_verified'):
            raise ValueError('delivery requires verified PR URL and exact head')
    if config.get('workflow_v2'):
        attested_task = dict(task)
        if stage == 'build':
            attested_task['artifact'] = result['artifact']
        lifecycle.attest(config, attested_task, result)
    return result


def main():
    request_path = Path(sys.argv[1])
    request = json.loads(request_path.read_text())
    directory = request_path.parent
    save(directory / 'worker.json', {'pid': os.getpid(), 'proc_start': proc_identity(os.getpid()),
                                     'boot_id': boot_id()})
    class StageDeadline(BaseException):
        # Operation-level error handlers must not swallow the total deadline.
        pass
    def deadline_expired(*unused):
        # Only a dispatcher-created session may signal its entire group.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpgrp(), signal.SIGTERM)
        raise StageDeadline('stage exceeded total deadline, including preparation and finalization')
    stage = request['task']['stage']
    timeout = request['config']['stages'][stage].get('timeout', 1800)
    remaining = max(.001, request.get('deadline', time.time() + timeout) - time.time())
    old_alarm = signal.signal(signal.SIGALRM, deadline_expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        result = execute(request)
    except StageDeadline as exc:
        result = {'status': 'failed', 'failure_kind': 'agent_timeout' if stage in
                  ('analyze', 'develop', 'review', 'triage') else 'environment',
                  'phase': 'deadline', 'exit_code': 124, 'summary': str(exc)}
    except Exception as exc:
        from opdev.thirdparty import ThirdpartyError
        if isinstance(exc, ThirdpartyError):
            result = exc.result('blocked')
        else:
            result = {'status': 'failed', 'failure_kind': boundary(request['task']['stage'], str(exc)), 'summary': str(exc),
                      'traceback': traceback.format_exc()}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
    if result.get('phase') == 'deadline' and stage in ('analyze', 'develop', 'review', 'triage'):
        from opdev.thirdparty_worker import stop_timed_out_session
        result['session_cleanup'] = stop_timed_out_session(request)
        if not result['session_cleanup']['verified_idle']:
            result['summary'] += '; remote session stop is UNVERIFIED: confirm it is idle before recovery'
    if request['config'].get('workflow_v2') and 'input_identity' not in result:
        try:
            lifecycle.attest(request['config'],request['task'],result)
        except (OSError,ValueError,KeyError):
            pass  # Missing identity never qualifies as reusable evidence.
    result.update(attempt=request['id'], revision=request['task']['revision'],
                  stage=request['task']['stage'], finished=time.time())
    save(directory / 'completion.json', result)

if __name__ == '__main__':
    main()
