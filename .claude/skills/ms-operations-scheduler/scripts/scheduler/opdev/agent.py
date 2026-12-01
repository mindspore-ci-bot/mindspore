"""Configurable agent runner (Codex CLI or OpenCode); agent stages only."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from opdev.failure import FAILURE_KINDS
from opdev.util import save
from opdev.machine import agent_environment
from opdev.sessions import SessionError, read_session, stream_run

SCHEMA = {'type': 'object', 'properties': {
    'status': {'type': 'string', 'enum': ['passed', 'failed', 'blocked']},
    'summary': {'type': 'string'},
    'failure_kind': {'type': 'string', 'enum': list(FAILURE_KINDS)},
    'mechanism_scope': {'type': 'string', 'enum': ['none', 'core', 'scoped']},
    'evidence': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['status', 'summary', 'failure_kind', 'mechanism_scope', 'evidence'], 'additionalProperties': False}


def agent_settings():
    """Read the optional agent section from the frozen scheduler request."""
    request = os.environ.get('OPDEV_REQUEST')
    if request and Path(request).is_file():
        try:
            return (json.loads(Path(request).read_text()).get('config') or {}).get('agent') or {}
        except (OSError, ValueError):
            return {}
    return {}


def context_text(handoff):
    if handoff.get('task', {}).get('task_kind') == 'thirdparty':
        from opdev.thirdparty_worker import context_text as thirdparty_context
        return thirdparty_context(handoff, SCHEMA)
    if handoff.get('workflow_v2'):
        stage = handoff['stage']
        guides = {
            'analyze': '建立 task.json、源码映射和 implementation-plan.json；PTA 准入由宿主执行。读取 skill 的建档和源码映射资料。',
            'develop': '定位根因并按 PTA 业务路径修改算子；更新 implementation-plan.json 的事实、假设、验证和结论。准备 test-plan.json 的 smoke 和 runs、build-evidence.json、独立测试资产修改计划。格式化源文件后由宿主提交。尚无硬件证据如实记为 source_only，安排宿主验证，不猜结果。',
            'review': '只整理本轮已经存在的证据与 PR、Issue 草稿。计数从 acceptance-facts.json 和 skill 的 paired_results 读取，不手算；未知不得补成通过。若统计或测试错误，返回精确失败类型和修复建议，不修改 runner 或重跑测试。远端发布由宿主执行。',
            'triage': '只分析当前失败证据；区分 implementation/test_adapter/test_assets/environment/runtime_origin/review_material。将事实、假设、验证、结论分开记录；不得修改代码、测试计划或运行器。需要试验时准备给宿主的明确计划，不擅自使用设备。',
        }
        return ('使用指定算子 skill，仅处理当前阶段。原算子必须续接原 session，不新建会话；'
                '先读取 skill 入口和本阶段引用，未变化的已验证结论沿用。'
                '遵守 scope、公共机制核心阻塞/局部延期、API/文档/前反向及 KBK 规则。'
                '开发完成不代表验收通过；只可报告实际执行结果。不得编译、发布、改调度器或 skill。'
                '只有宿主分配设备的子任务可以执行设备命令。每项实质进展写 work-progress.json：'
                'done、evidence、hypotheses、next_actions；恢复先处理缺项，不重走完整流程。'
                + ('可修复的算子代码问题返回 failed/implementation，材料缺项返回 failed/review_material；'
                   '不能因下一阶段尚未执行、source_only、缺远端 Issue 编号或仅局部授权延期就停单。'
                   '核心必需验收失败仍拦交付；导入/适配/环境故障按实际边界分类，不冒充算子能力缺口。'
                   '修复测试仓或验收器由主 agent 集中处理，不能在本算子内绕过。')
                + guides.get(stage, '') + '\n' + json.dumps(handoff, ensure_ascii=False)
                + '\n将结果写到 OPDEV_RESULT，严格使用该 schema：' + json.dumps(SCHEMA, ensure_ascii=False))
    context = ('使用指定算子 skill，处理下面这个阶段。遵守 scheduler-managed 边界。'
        '只处理任务指定的算子。当前阶段为 analyze 时建立 task.json 并完成 before-code 所需材料；'
        '配置 admit 阶段时必须写 admission-plan.json，列出冻结源文件与方法、原始 PTA 基线命令与 methods.jsonl 报告、适配器可表达性；'
        '计划结构固定为 {sources:[{snapshot:"op_plugin/pta",path:"快照内相对路径",sha256:"实际摘要",target_api:"公开接口",'
        'methods:["类.方法"],method_kinds:{"类.方法":"numerical/metadata/exception/negative/contract/layout/random"}}],'
        'adapter:{status:"supported/partial",evidence:["实际文件绝对路径"]},'
        'baseline:{argv:["{python}","实际 runner",...],cwd:"{attempt}",reports:["{attempt}/.../methods.jsonl"]}}。'
        'method_kinds 每个值必须是单一枚举，不能写组合标签；sources 和 baseline 不能为空。'
        '原始 PTA 基线由下一 admit 阶段执行，尚未执行不是 analyze 阻塞理由。原始测试部分失败也不是阻塞理由，记录范围即可；'
        '公共机制先按影响面分类：逐项核对公开接口的主要参数分支；仅一个样本可运行而多数核心分支缺失时仍属核心路径阻塞。'
        '只有目标公开接口的核心调用路径不可实现才返回 blocked/shared_mechanism；'
        '若只有个别 dtype、参数组合、模式或对拍方法受影响，填 task.json 的 public_mechanism_status=scoped_deferred 和'
        ' public_mechanism_cases，写明精确条件、失败影响、可执行核心路径和证据，继续开发和完整测试。'
        '若所选方法在禁用清单，先找该公开接口其他可运行方法，仍无方法才报告阻塞。不得猜测基线结果。'
        'develop 时先将本次改变的参数和类型边界填入 quality.behavior_contract，核对已有同输入 PTA 实测；'
        '仅当 OPDEV_PHYSICAL_DEVICE 已由调度器分配时，才可在该设备上运行同输入 PTA/MS 探针；'
        '对尚无实测但有源码依据的边界，按 skill 格式写 validation=source_only、pta_result=unverified、reason 和源码证据，'
        '不得写成已验证，并在 test-plan.json 安排后续同输入 NPU 验证。source_only 本身不是 develop 阻塞理由；'
        '再实现和准备验收计划；需要在 test 阶段运行的 NPU 对拍，先写入 test-plan.json，不因尚未执行验收而阻塞 develop。'
        '无法满足 skill 要求的同输入行为证据时仍如实阻塞。完成前把全部改动文件及原因列入 task.json.scope。'
        '返回 passed 前用目标仓库的 clang-format 配置格式化本算子改动的 C/C++ 文件，并审阅格式 diff；'
        '后续 check 阶段只做只读比对，不能依赖 check 自动改写已提交文件。'
        '禁止运行 git add/commit；返回 passed 后由宿主 worker '
        '按 scope 提交或 amend 相对基线的唯一 commit。不执行编译、NPU验收或发布。'
        'review 时读取已完成的原始证据，补齐 skill 记录、Feature Issue 草稿、PR 草稿和复盘，不能猜测结果；'
        'PR 正文必须是发布态：删除模板提示注释（含 <!-- -->）、未选分支、空表和所有占位符；'
        '只保留一个真实的 Fixes #<编号>，不得出现重复或空的 Fixes；'
        '自检清单项必须与目标模板原文逐字一致，接口/文档“不涉及”的说明写在清单之外，不能改写清单项文本；'
        'attempt 路径、宿主/接受统计、复盘、runner/环境日志等内部验收痕迹只留在内部记录，不得写入 PR 正文。'
        '局部公共机制延期项必须逐项写入 PR 的公共机制延期场景表、验证统计和最终用户反馈，不能计入通过；'
        '不要在沙箱内访问 GitCode，也不要因 Issue 编号尚未填写而阻塞本地草稿。'
        '本阶段返回 passed 后，宿主 worker 查重并创建或复用 Issue，再运行 pre-push 检查。此阶段不推送或创建 PR。'
        'triage 时仅分析 previous_error 指向的本轮日志、报告和源码，不能改代码或启动构建/设备测试。'
        '已确认属于该算子实现错误时返回 passed + failure_kind=implementation 并解释根因；'
        '公共机制缺口若仅影响精确场景，返回 passed + failure_kind=shared_mechanism + mechanism_scope=scoped，'
        '并在 summary/evidence 写清失败方法、输入条件、未受影响的核心路径。只补充 task.json 和测试计划的验收材料，'
        '不得修改产品源码或原始报告；后续复用产物直接重做 test，不重新开发或编译。'
        'native 延期必须保留同范围未修改 base 的 JUnit、产物 manifest、runtime 来源及哈希；基线通过的失败不得延期。'
        '缺少基线或具体根因证据时返回 blocked，不用前几个开发版本失败代替原始基线。'
        '公共机制影响核心调用路径时返回 blocked + failure_kind=shared_mechanism + mechanism_scope=core。'
        '环境或证据不足返回 blocked。非公共机制场景 mechanism_scope=none。passed 在 triage 仅表示归因完成。'
        'deliver 由宿主进程负责推送和创建/更新 PR，沙箱 agent 不执行远端发布。'
        '不得因局部公共机制缺口停止整项任务，也不得把环境、适配或未归因失败列为延期。不要直接操作调度数据库。\n'
        + json.dumps(handoff, ensure_ascii=False))
    return (context + '\n\n最终结果必须写入环境变量 OPDEV_RESULT 指向的文件，且必须是严格符合以下 JSON Schema 的对象：\n'
            + json.dumps(SCHEMA, ensure_ascii=False)
            + '\n使用文件写入工具保存该 JSON；不要只在回复中给出自然语言结论。无法完成时也要写 status=blocked。')


def transport_failure(log, offset=0):
    """Read terminal provider events, never classify tool output as model failure.

    A recovered retry is not a failure. Return only sanitized type/code fields;
    arbitrary provider messages can contain request URLs or credentials.
    """
    terminal = None
    with Path(log).open('rb') as stream:
        stream.seek(offset)
        for line in stream:
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(event, dict):
                continue
            if event.get('type') == 'turn.completed':
                terminal = None
            if event.get('type') not in ('error', 'turn.failed'):
                continue
            error = event.get('error') or {}
            if not isinstance(error, dict):
                error = {}
            message = str(error.get('message') or event.get('message') or '')
            code = re.search(r'\b(ECONNRESET|ETIMEDOUT|ECONNREFUSED|EAI_AGAIN|ENOTFOUND|EPIPE)\b', message)
            connection_message = any(signature in message.lower() for signature in (
                'stream disconnected before completion', 'error sending request',
                'socket connection was closed', 'connection reset by peer',
                'connection timed out', 'tls handshake timeout',
            ))
            terminal = None
            if error.get('type') == 'provider.transport' or code or connection_message:
                terminal = {'agent_error_type': 'provider.transport',
                            'agent_error_code': code.group(1) if code else 'connection_failure'}
    return terminal


def save_transport_failure(result, log, exit_code, offset=0):
    failure = transport_failure(log, offset)
    if failure is None:
        return False
    save(result, {'status': 'blocked', 'failure_kind': 'agent_transport',
                  'summary': 'Model transport failed (' + failure['agent_error_code'] +
                             '); resume this stage after service recovery or an explicit agent switch.',
                  'mechanism_scope': 'none', 'evidence': [str(log)],
                  'agent_exit_code': exit_code, **failure})
    return True


def run_codex(handoff_path, handoff, context, schema, settings=None):
    settings=settings or {}
    command = [settings.get('executable') or os.environ.get('OPDEV_CODEX', 'codex'), 'exec', '--json', '--color', 'never',
               '--sandbox', 'workspace-write', '--add-dir', str(handoff_path.parent),
               '--add-dir', str(Path(handoff['operator_task_json']).parent)]
    command.extend(['--output-schema', str(schema), '-o', os.environ['OPDEV_RESULT'], '-'])
    # Model/profile are optional user configuration, not selected by the scheduler.
    model=settings.get('model') or os.environ.get('OPDEV_MODEL')
    if model:
        command[2:2] = ['--model',model]
    profile=settings.get('profile') or os.environ.get('OPDEV_CODEX_PROFILE')
    if profile:
        command[2:2] = ['--profile',profile]
    log = handoff_path.parent / 'codex.log'
    with log.open('wb') as stream:
        completed = subprocess.run(command, input=context, text=True, stdout=stream,
                                   stderr=subprocess.STDOUT,env=agent_environment(settings))
    if save_transport_failure(os.environ['OPDEV_RESULT'], log, completed.returncode):
        return 0
    return completed.returncode


def run_opencode(handoff, context, settings):
    """Run one agent stage in an OpenCode child session.

    OpenCode runs as the host user, so /dev/davinci* and npu-smi are visible
    (the Codex workspace-write sandbox hides them). The host still owns git
    commits and verifies the changed-file scope afterwards.
    """
    result = Path(os.environ['OPDEV_RESULT'])
    attempt = Path(os.environ['OPDEV_ATTEMPT'])
    log = attempt / 'opencode.log'
    context += ('\n\n当前 agent 运行在 OpenCode（不是 Codex workspace-write 沙箱），'
                '可直接访问 /dev/davinci*、npu-smi 和调度器分配的 NPU。'
                '设备探针必须使用 OPDEV_PHYSICAL_DEVICE / ASCEND_RT_VISIBLE_DEVICES，'
                '不要因设备枚举失败而放弃。')
    binary = settings.get('executable') or os.environ.get('OPDEV_OPENCODE', 'opencode')
    command = [binary, 'run', '--format', 'json', '--archived', '--auto']
    model = os.environ.get('OPDEV_OPENCODE_MODEL') or settings.get('model')
    if model:
        command += ['--model', model]
    agent = os.environ.get('OPDEV_OPENCODE_AGENT') or settings.get('agent') or 'build'
    command += ['--agent', agent]
    extra = settings.get('extra_args') or []
    if isinstance(extra, str):
        extra = shlex.split(extra)
    env_extra = os.environ.get('OPDEV_OPENCODE_ARGS')
    if env_extra:
        extra = list(extra) + shlex.split(env_extra)
    command += list(extra)
    task = handoff.get('task') or {}
    command += ['--title', 'opdev-%s-%s-r%s' % (task.get('id', 'task'),
                                                handoff.get('stage', 'stage'),
                                                handoff.get('revision', ''))]
    cwd = task.get('worktree') or os.getcwd()
    try:
        with log.open('ab') as stream:
            stream.write(('\n=== %s opencode start ===\n' % __import__('datetime').datetime.now().isoformat()).encode())
            stream.flush()
            offset = stream.tell()
            completed = subprocess.run(command + [context], cwd=cwd, text=True, stdout=stream,
                                       stderr=subprocess.STDOUT, env=agent_environment(settings), check=False)
    except FileNotFoundError as exc:
        save(result, {'status': 'failed', 'failure_kind': 'environment',
                      'summary': 'opencode binary is unavailable: ' + str(exc),
                      'mechanism_scope': 'none', 'evidence': [str(log)]})
        return 0
    if save_transport_failure(result, log, completed.returncode, offset):
        return 0
    if not result.is_file():
        reminder = context + ('\n\n上一轮没有写出 OPDEV_RESULT 文件。现在只需用文件写入工具把最终 JSON 写入 '
                              + str(result) + '，不要修改其他文件，也不要只回复文字。')
        with log.open('ab') as stream:
            offset = stream.tell()
            completed = subprocess.run(command + [reminder], cwd=cwd, text=True, stdout=stream,
                                       stderr=subprocess.STDOUT, env=agent_environment(settings), check=False)
        if save_transport_failure(result, log, completed.returncode, offset):
            return 0
    if not result.is_file():
        save(result, {'status': 'failed', 'failure_kind': 'unclassified',
                      'summary': 'opencode agent finished without writing stage-result.json',
                      'mechanism_scope': 'none', 'evidence': [str(log)],
                      'agent_exit_code': completed.returncode})
    return 0


def main():
    handoff_path = Path(os.environ['OPDEV_HANDOFF'])
    handoff = json.loads(handoff_path.read_text())
    schema = handoff_path.parent / 'agent-schema.json'
    save(schema, SCHEMA)
    context = context_text(handoff)
    settings = agent_settings()
    if handoff.get('session_file'):
        try:
            return run_owned(handoff_path, handoff, context, schema, settings)
        except (SessionError, OSError, subprocess.TimeoutExpired) as exc:
            save(os.environ['OPDEV_RESULT'], {'status': 'blocked', 'failure_kind': 'environment',
                 'summary': 'Agent session cannot continue: ' + str(exc), 'mechanism_scope': 'none',
                 'evidence': [handoff['session_file']]})
            return 0
    kind = os.environ.get('OPDEV_AGENT_KIND') or settings.get('kind') or 'codex'
    if kind == 'opencode':
        return run_opencode(handoff, context, settings)
    if kind != 'codex':
        raise ValueError('unknown agent kind: ' + kind)
    return run_codex(handoff_path, handoff, context, schema, settings)


def run_owned(handoff_path, handoff, context, schema, settings):
    binding = read_session(handoff['session_file'], handoff['task'])
    if binding:
        settings = binding.get('settings', settings)
    kind = binding['kind'] if binding else settings.get('kind') or os.environ.get('OPDEV_AGENT_KIND','codex')
    if binding and os.environ.get('OPDEV_AGENT_KIND', kind) != kind:
        raise SessionError('Agent kind override differs from the task session')
    session_id = binding.get('session_id') if binding else None
    log = handoff_path.parent / (kind + '.log')
    result = os.environ['OPDEV_RESULT']
    if kind == 'codex':
        command = [settings.get('executable') or os.environ.get('OPDEV_CODEX', 'codex'), 'exec', '--sandbox', 'workspace-write',
                   '--add-dir', str(handoff_path.parent), '--add-dir', str(Path(handoff['operator_task_json']).parent)]
        if session_id:
            command += ['resume']
        command += ['--json', '--output-schema', str(schema), '-o', result]
        model = settings.get('model') or os.environ.get('OPDEV_MODEL')
        if model: command += ['--model', model]
        profile = settings.get('profile') or os.environ.get('OPDEV_CODEX_PROFILE')
        if profile:
            command[2:2] = ['--profile', profile]
        settings = {**settings, 'kind': kind, 'model': model, 'profile': profile}
        command += [session_id, '-'] if session_id else ['-']
    elif kind == 'opencode':
        binary = settings.get('executable') or os.environ.get('OPDEV_OPENCODE', 'opencode')
        if session_id:
            # This CLI creates missing --session IDs! Check existence first.
            exported = subprocess.run([binary, 'session', 'export', '--sanitize', session_id],
                                      cwd=handoff['task']['worktree'], capture_output=True, text=True, timeout=30,env=agent_environment(settings))
            try: data = json.loads(exported.stdout)
            except ValueError: data = {}
            actual = data.get('id') or data.get('info', {}).get('id') or data.get('session', {}).get('id')
            if exported.returncode or actual != session_id:
                raise SessionError('OpenCode session export could not verify the original ID; refusing implicit creation')
        command = [binary, 'run', '--format', 'json', '--auto']
        command += ['--session', session_id] if session_id else ['--archived']
        model = settings.get('model') or os.environ.get('OPDEV_OPENCODE_MODEL')
        if model: command += ['--model', model]
        command += ['--agent', settings.get('agent') or 'build']
        extra = settings.get('extra_args') or []
        if isinstance(extra, str): extra = shlex.split(extra)
        if any(arg.split('=')[0] in ('--session', '-s', '--continue', '-c', '--fork', '--worktree', '-w') for arg in extra):
            raise SessionError('extra_args cannot change the task session')
        command += [*extra, context]
        settings = {**settings, 'kind': kind, 'model': model}
    else:
        raise SessionError('unknown Agent kind: ' + kind)
    code, identified = stream_run(command, handoff, kind, settings, context, log)
    if save_transport_failure(result, log, code):
        return 0
    if not identified or not Path(result).is_file():
        save(result, {'status': 'blocked', 'failure_kind': 'environment',
                      'summary': 'Agent did not confirm its original session and write a stage result; inspect logs before retry.',
                      'mechanism_scope': 'none', 'evidence': [str(log)]})
        return 0
    return code


if __name__ == '__main__':
    raise SystemExit(main())
