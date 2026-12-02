"""Third-party worker boundary, sharing the scheduler's resource reservations.

Native workers keep their original execution protocol. This route never calls
the native task initializer, PTA admission, or full-wheel artifact freezer.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from opdev.thirdparty import ThirdpartyError, STAGES
from opdev.util import clean, digest, git, save


def verify_engine(config):
    root = Path(__file__).parent
    required = {str(p.resolve()) for p in root.glob('thirdparty*.py')}
    hashes = config.get('input_hashes', {})
    missing = required - set(hashes)
    if missing:
        raise ThirdpartyError('thirdparty engine is not pinned; initialize a new queue or use '
                              'upgrade-engine before running: ' + ', '.join(sorted(missing)),
                              'build_config', 'engine_pin')
    for name, expected in hashes.items():
        if not Path(name).is_file() or digest(name) != expected:
            raise ThirdpartyError('configured runner/environment input changed: ' + name,
                                  'build_config', 'engine_pin')
    profile = config.get('machine_profile')
    if profile and digest(profile['path']) != profile['sha256']:
        raise ThirdpartyError('machine configuration changed; apply before running',
                              'build_config', 'machine_profile')


def context_text(handoff, schema):
    stage = handoff['stage']
    protocol = Path(__file__).resolve().parents[3] / 'references/thirdparty.md'
    instructions = {
        'analyze': '只读分析，填充 thirdparty-plan.json 的固定上游链、实际提供方、ABI、API、'
                   f'测试来源和拟改scope。scaffold是字段规范。先读 skill 三方流程及 {protocol}。'
                   '原始ABI可引用已安装SDK头文件、固定源码或有对应源码引用的ABI分析记录。'
                   '提供方证据通过nm -D实际生成，不要自己编造符号列表。未执行的未来阶段保持待验证。',
        'develop': '只修改自己的worktree中本算子的实现和测试资产，按scope声明全部文件。'
                   '沿用父PR一个msa_thirdparty/_ms_ops目标，不新增每算子so。复制固定上游用例，'
                   'ATK复用tests/msadapter/st/thirdparty/common，普通用例按其实际标准。'
                   '填充build与test配置，构建辅助脚本和probe可放task记录目录并登记输入哈希。'
                   'SDK构建从{build_repo}编译，CMake使用OPDEV_BUILD_CACHE/{build_cache}固定目录，'
                   '禁止rm -rf构建缓存；接入宿主CMAKE_CXX_COMPILER_LAUNCHER与BUILD_JOBS。'
                   '构建即使无需重编，也要将扩展复制到本attempt的{bridge}供冻结。'
                   '本阶段不构建、不跑验收、不发布、不git add/commit。'
                   '若需设备行为探针，准备带输入哈希的probe计划，由主agent queue-probe分配设备。'
                   '先格式化C++，返回passed后宿主按scope生成唯一算子commit。',
        'review': '独立复核已经冻结的源码、上游契约、实测证据及skill遵循情况，不能修改源码、'
                  '重跑测试或自报未执行通过。指出全部实质问题，不能用措辞或未来能力阻塞已验证部分。',
    }
    return ('用户已明确授权新增并使用调度器三方算子入口。当前采用显式thirdparty协议，'
            '不套用原生mint的task.json/pta_chain/registry门禁。skill中旧的“尚未接入”说明'
            '已由本轮宿主入口实现与兼容测试取代；保留三方实质审查要求。'
            '每个算子一个commit，基于已有PR基础；禁止新建Issue/PR或推送，由主agent集成既有PR。'
            '只执行当前阶段，不能修改调度器、skill或公共测试框架。'
            '不要把SDK桥接构建说成完整MindSpore wheel。原始测试部分失败要按真实证据归因，'
            '未执行不计通过；三方ATK采用同输入真实torch_npu对MSAdapter，CPU仅诊断。'
            '区分A2实测、A5已接入未实测及未实现。'
            + instructions.get(stage, '') + '\n'
            '在任务目录更新work-progress.json记录done/evidence/next_actions。'
            '最终写OPDEV_RESULT，使用以下严格schema，不能增加source_changed之类的自造字段：\n'
            + json.dumps(schema, ensure_ascii=False) + '\n'
            + json.dumps(handoff, ensure_ascii=False))


def source_state(worktree):
    """Bind pre-existing diagnostic edits, including untracked Python helpers."""
    from opdev.worker import untracked
    names = set(git(worktree, 'diff', '--name-only', '-z', 'HEAD').split('\0')) | untracked(worktree)
    # Drop framework dumps from the status text too: ATK rewrites them during the stage,
    # so including them would flag every test stage as a source change.
    status = '\n'.join(line for line in git(worktree, 'status', '--porcelain', '--untracked-files=all').splitlines()
                       if not framework_artifact(line[3:].split(' -> ')[-1]))
    return {'status': status,
            'files': {name: digest(Path(worktree) / name) for name in sorted(names)
                      if name and (Path(worktree) / name).is_file()
                      and not framework_artifact(name)}}


def framework_artifact(name):
    """Device/test-framework dumps that any test stage may create or rewrite.

    These are written by ATK and the Ascend runtime during the stage itself (data-dump
    kernels, exception_info traces). They are not operator source, so they must not be
    reported as source changes in a read-only stage.
    """
    return (name.startswith('extra-info/data-dump/') or '/extra-info/data-dump/' in name or
            Path(name).name.startswith('exception_info.') or
            Path(name).suffix in ('.o',))


def legal_develop_head(spec, worktree, head):
    """True when head is a single operator commit descended from the task base.

    Reuses the same rule the host uses when it commits develop work, so an agent that
    committed its own work cannot diverge from the host's notion of a valid operator commit.
    """
    try:
        from opdev import thirdparty
        if thirdparty.is_thirdparty(spec):
            thirdparty.single_commit(spec, worktree, spec['base'], head)
            return True
        commits = git(worktree, 'rev-list', '--reverse', spec['base'] + '..' + head).splitlines()
        policy = spec.get('commit_policy')
        if policy:
            return len(commits) == policy.get('expected_count') and commits[:-1] == policy.get('prefix')
        return len(commits) == 1
    except (ThirdpartyError, ValueError, OSError, subprocess.CalledProcessError):
        return False


def stop_timed_out_session(request):
    """A killed CLI need not stop execution in OpenCode's shared server."""
    from opdev.machine import agent_environment
    from opdev.sessions import event_session, read_session
    directory = Path(request['directory'])
    settings = request['config'].get('agent', {})
    record = {'verified_idle': False, 'stage': request['task']['stage']}
    try:
        session = None
        if record['stage'] != 'review' and request.get('session_file'):
            session = read_session(request['session_file'], request['spec'])
        if session:
            settings = session.get('settings', settings)
        kind = session.get('kind') if session else settings.get('kind', 'codex')
        record['kind'] = kind
        if kind != 'opencode':
            record.update(verified_idle=True, state='local_process_group_stopped')
        else:
            session_id = session.get('session_id') if session else None
            if not session_id:
                # Review uses a fresh session rather than the developer binding.
                ids = set()
                log = directory / 'opencode.log'
                if log.is_file():
                    for line in log.read_text(errors='replace').splitlines():
                        try:
                            value = event_session(json.loads(line), kind)
                        except ValueError:
                            continue
                        if value:
                            ids.add(value)
                if len(ids) != 1:
                    raise ValueError('cannot identify exactly one timed-out OpenCode session')
                session_id = next(iter(ids))
            record['session_id'] = session_id
            binary = settings.get('executable') or 'opencode'
            env = agent_environment(settings)
            command = [binary, 'api', 'session.interrupt', '--param', 'sessionID=' + session_id]
            result = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
            if result.returncode:
                raise ValueError('session interrupt failed, exit=' + str(result.returncode))
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                result = subprocess.run([binary, 'api', 'session.get', '--param', 'sessionID=' + session_id],
                                        capture_output=True, text=True, timeout=5, env=env)
                if result.returncode:
                    raise ValueError('session state query failed, exit=' + str(result.returncode))
                data = json.loads(result.stdout)
                data = data.get('data', data)
                if data.get('id') != session_id:
                    raise ValueError('session state query returned a different session')
                timing = data.get('time')
                if not isinstance(timing, dict):
                    raise ValueError('session state query returned no execution timing')
                busy, idle = timing.get('busy'), timing.get('idle')
                if isinstance(idle, (int, float)) and (busy is None or
                        isinstance(busy, (int, float)) and idle >= busy):
                    record.update(verified_idle=True, state='idle')
                    break
                time.sleep(.2)
            if not record['verified_idle']:
                raise ValueError('OpenCode session still busy after interrupt; do not resume yet')
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        record['error'] = type(exc).__name__ + ': ' + str(exc)
    save(directory / 'timeout-session.json', record)
    return record


def execute(request):
    # Import existing host helpers lazily: no change to native worker behavior.
    from opdev.worker import (prepare_submodules, prepare_build_slot, commit_development,
                              archive_generated_test_files, untracked, run)
    from opdev.util import lock, resource_path
    config, task, spec = request['config'], request['task'], request['spec']
    stage = task['stage']
    if stage not in (*STAGES, 'probe'):
        raise ThirdpartyError('native-only stage rejected for thirdparty task: ' + stage,
                              'review_material', 'stage_route')
    verify_engine(config)
    directory = Path(request['directory'])
    worktree = Path(spec['worktree'])
    root = Path(config['state']) / 'tasks' / task['id']
    root.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'stage-result.json'
    if stage == 'analyze' and not worktree.exists():
        fd = None
        while fd is None:
            fd = lock(resource_path(config['locks'], 'git-admin:' + config['repo']))
            if fd is None:
                time.sleep(.1)
        try:
            git(config['repo'], 'worktree', 'add', '-b', 'codex/opdev-' + task['id'],
                str(worktree), spec['base'])
        finally:
            os.close(fd)
    if stage == 'analyze':
        prepare_submodules(config, worktree)
    if stage not in ('develop', 'probe'):
        clean(worktree)
        archive_generated_test_files(worktree, root / 'thirdparty-plan.json', directory)
        unknown = untracked(worktree)
        if unknown:
            raise ThirdpartyError('uncommitted files before verification: ' + ', '.join(sorted(unknown)),
                                  'implementation', 'source')
    before = git(worktree, 'rev-parse', 'HEAD')
    source_status = source_state(worktree)
    plan_file = root / 'thirdparty-plan.json'
    plan_before = digest(plan_file) if plan_file.is_file() else None
    if task.get('commit_sha') and before != task['commit_sha']:
        # A develop retry may legitimately start from a worktree whose agent already committed
        # its single operator commit ahead of the recorded one. Accept that only for develop,
        # only when the new HEAD is a legal single commit on the task base; the scheduler records
        # the new commit and bumps the revision when this attempt passes, which invalidates any
        # artifact bound to the old commit. Every other stage must stay pinned.
        if not (stage == 'develop' and legal_develop_head(spec, worktree, before)):
            raise ThirdpartyError('worktree differs from the task commit', 'implementation', 'source')
    build_repo = str(worktree)
    if stage == 'build' and request.get('build_slot'):
        build_repo = request['build_slot']
        prepare_build_slot(config, build_repo, task['commit_sha'])
    handoff = {
        'task': spec, 'stage': stage, 'revision': task['revision'], 'commit': task.get('commit_sha'),
        'previous_error': task.get('last_error'), 'artifact': task.get('artifact'),
        'result_file': str(result_path), 'operator_task_json': str(root / 'thirdparty-plan.json'),
        'skill': config['skill'], 'ownership': 'scheduler-managed', 'workflow_v2': False,
        'source_snapshots': config.get('source_snapshots', {}), 'build_repo': build_repo,
        'configured_stages': list(STAGES), 'physical_device': request.get('device'),
        'protocol': str(Path(__file__).resolve().parents[1] / 'docs' / 'thirdparty.md'),
        'instructions': 'Explicit thirdparty route. No native initializer or PTA gates. '
                        'Do not build, publish, commit, or run device tests from analyze/develop.',
    }
    if request.get('session_file'):
        handoff['session_file'] = request['session_file']
    handoff_path = directory / 'handoff.json'
    save(handoff_path, handoff)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in config.get('environment', {}).items()})
    env.update(OPDEV_STAGE=stage, OPDEV_RESULT=str(result_path), OPDEV_ATTEMPT=str(directory),
               OPDEV_REQUEST=str(directory / 'request.json'), OPDEV_HANDOFF=str(handoff_path),
               OPDEV_TASK=task['id'], OPDEV_REVISION=str(task['revision']),
               OPDEV_COMMIT=task.get('commit_sha') or '', PYTHONDONTWRITEBYTECODE='1')
    # Engine module imports are explicit; neither upstream nor mutable source
    # snapshots become importable torch/torch_npu packages in a test process.
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    if request.get('device') is not None:
        env.update(ASCEND_RT_VISIBLE_DEVICES=str(request['device']), DEVICE_ID='0',
                   MS_TEST_DEVICE_ID='0', SET_NPU_DEVICE='0', OPDEV_PHYSICAL_DEVICE=str(request['device']))
    module = {'build': 'thirdparty_build', 'test': 'thirdparty_test', 'probe': 'probe'}.get(stage, 'thirdparty_stage')
    command = [config.get('python', sys.executable), '-m', 'opdev.' + module]
    started = time.monotonic()
    code = run(command, str(worktree), env, config['stages'][stage].get('timeout', 1800),
               tuple(request['lock_fds']), directory / 'command.log')
    if code == 124:
        from opdev.failure import boundary
        cleanup = (stop_timed_out_session(request) if stage in ('analyze', 'develop', 'review') else None)
        return {'status': 'failed', 'failure_kind': boundary(stage, '', code),
                'summary': 'thirdparty ' + stage + ' exceeded its host deadline; '
                           'the agent receipt is not an accepted stage result' +
                           ('; remote session stop is UNVERIFIED: confirm it is idle before recovery'
                            if cleanup is not None and not cleanup['verified_idle'] else ''),
                'exit_code': code, 'seconds': time.monotonic() - started,
                'evidence': [str(directory / 'command.log')] +
                            ([str(directory / 'timeout-session.json')] if cleanup is not None else []),
                'session_cleanup': cleanup}
    raw = json.loads(result_path.read_text()) if result_path.is_file() else {}
    if code:
        return dict(raw, status='failed', failure_kind=raw.get('failure_kind', 'environment'),
                    summary=raw.get('summary', 'thirdparty command exited ' + str(code)), exit_code=code)
    if raw.get('status') not in ('passed', 'failed', 'blocked') or not raw.get('summary'):
        raise ThirdpartyError('thirdparty command returned no valid stage receipt',
                              'review_material', 'stage_receipt')
    if stage == 'develop':
        if raw['status'] == 'passed':
            raw['commit'] = commit_development(worktree, task, spec, root / 'thirdparty-plan.json')
    else:
        archive_generated_test_files(worktree, root / 'thirdparty-plan.json', directory)
        if stage != 'probe':
            clean(worktree)
        if git(worktree, 'rev-parse', 'HEAD') != before:
            raise ThirdpartyError('source changed during read-only stage: ' + stage,
                                  'implementation', 'stage_capability')
        if source_state(worktree) != source_status:
            raise ThirdpartyError('untracked source changed during read-only stage: ' + stage,
                                  'implementation', 'stage_capability')
        if stage != 'analyze' and (digest(plan_file) if plan_file.is_file() else None) != plan_before:
            raise ThirdpartyError('read-only stage changed the thirdparty plan',
                                  'review_material', 'stage_capability')
    verify_engine(config)
    if config.get('workflow_v2'):
        from opdev import lifecycle
        actual = dict(task)
        if stage == 'build' and raw.get('artifact'):
            actual['artifact'] = raw['artifact']
        lifecycle.attest(config, actual, raw)
    raw.update(exit_code=code, seconds=time.monotonic() - started)
    return raw
