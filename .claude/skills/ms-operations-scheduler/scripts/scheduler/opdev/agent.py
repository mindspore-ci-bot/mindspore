"""One operator conversation, resumed until verified delivery."""
import json
import os
from pathlib import Path
import re
import selectors
import shlex
import subprocess
import time

from .core import environment, save, update

SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'status': {'type': 'string', 'enum': ['continue', 'wait', 'blocked', 'done']},
        'summary': {'type': 'string'},
        'task_record': {'type': 'string'},
        'reason': {'type': 'string', 'enum': ['none', 'credentials', 'user_decision', 'core_mechanism']},
        'evidence': {'type': 'array', 'items': {'type': 'string'}},
        'retry_after': {'type': 'integer', 'minimum': 0},
    },
    'required': ['status', 'summary', 'task_record', 'reason', 'evidence', 'retry_after'],
}


def prompt(cfg, row, directory, device):
    spec = json.loads(row['spec'])
    device_command = shlex.join([cfg['python'], str(Path(__file__).resolve().with_name('device_entry.py')),
                                 '--state', cfg['state'], '--'])
    return f'''你是这个算子的完整负责人，从当前状态持续工作到已核验的正式 PR 交付。
读取 {cfg['operator_skill']}/SKILL.md，采用该 skill 的独立执行协议。
这是任务级 worker，不是旧版 opdev 阶段 handoff；不采用旧版 scheduler-stages 的阶段权限或主 agent 审批。
任务范围和已有授权持续有效，开发、构建、测试、修复、独立代码复核及发布均在同一任务内自行推进。
按 skill 调用独立 reviewer；这不是让主 agent 介入。独立复核与必要验收不能省略。
原生使用 operator_task.py 的 init/run/check/record-review/render/publish，复用已有记录及有效证据。
业务记录的 operator 使用算子 skill 要求的真实目标公开接口。若与下方任务 JSON 指定的 operator 不同，在记录 source_operator 中逐字保留完整任务接口；来源与目标的参数和语义映射仍须完整验收及独立复核，不改假 actual_entry、不用末尾同名代替来源身份。
测试框架 gen.py/run.py 等自身问题可在本任务独立测试 worktree 中直接修复，随该算子的测试 PR 一起交付，不强制拆分框架 PR 或独立 commit；用户另有明确交付指令时按已有授权执行。不要修改其他 worker 的目录或共享 checkout。
MindsporeOpTest 按算子 skill 的 references/mindspore-optest.md 执行：configs/mint 放对拍 YAML，assets/atk_addon/<完整 API>.yaml 放手写 ATK 设计，asset_map 使用仓库相对路径。复用现有 gen.py 生成并核对实际覆盖，用对应 MS 算子 PR 的真实构建产物完成双端前反向；不能用单条设计 JSON、CPU 检查或历史单 case 结果替代。
缺外部 ATK_CIDA 不自动阻塞；按核实的 CANN/PTA 契约补真实输入设计，检查跨输入约束和完整必验范围，手写范围依据写测试 PR 正文。测试 PR 不改 README，不新增 provenance JSON、资产清单或检查器；异常行为与数值结果分开统计，产品失败按 PTA 修复。确缺必需运行依赖时带证据处理，不伪造覆盖或结果。
模型回合结束、编译或测试失败、报告缺项、临时网络失败，都不代表任务阻塞；自行修复并继续。
无需等待主 agent 做阶段诊断、手工交接或格式批准；格式检查由你完成。
同一槽位只处理这个算子，构建缓存与产物放本槽位内，不并发启动多个构建。
本任务工作目录：{row['worktree']}
槽位目录：{Path(row['worktree']).parent}
证据目录：{directory.parent.parent / 'records'} （代码 worktree 外；唯一业务记录保存在这里）
源码 checkout 和 build/ 是固定编译槽，跨算子复用；ccache 使用槽位 cache/ccache。
临时运行包、解包副本、测试仓 worktree、测试虚拟环境放在 TMPDIR 中。不要在槽位其他位置遗留任务目录。
机器配置提供的稳定编译器、Python 和构建环境沿用原配置。自行准备且会被 build/ 持续引用的编译器启动器、工具和构建环境放在槽位 cache/tools 中，路径保持稳定，工具内容不能绑定某个算子的 TMPDIR、records 或状态。
正式配置构建前核对复用缓存中的编译器启动器、解释器及工具路径。发现旧任务临时目录引用时，按仓库现有配置流程更新为稳定路径，保留有效编译对象和 ccache，不以清空整个槽位替代修复。
原始测试报告、构建日志、独立复核报告和发布证据全部保存在上述 records 中，不能仅留在源码/临时目录。
完成后的执行器会清理 TMPDIR 和 checkout 中除 build/ 外的未跟踪/忽略文件，并删除 build 中的 core dump。
有需要继续使用的原始证据或产物先归档至 records；不要让清理删除仍需补验的材料。
模型约束：{json.dumps(cfg.get('context', {}).get('agent_model_policy', {}), ensure_ascii=False)}。如规定模型/推理档位，所有独立 reviewer、恢复的子 agent 和嵌套子 agent 都必须显式遵守，不能提升档位。
机器输入（路径、芯片、构建参数、测试资产、已授权例外）：{json.dumps(cfg.get('context', {}), ensure_ascii=False)}
设备池：{cfg['devices']}。所有 NPU 命令，包括基线/探针，都用以下前缀启动：
{device_command} <完整命令 argv>
该入口会等待空闲卡并设置 ASCEND_RT_VISIBLE_DEVICES，进程内使用逻辑索引 0；不要覆盖物理卡分配。
卡数不足时由命令自动等待，不需要主 agent 调度；设备池为空时继续独立工作，必需设备缺失属于外部资源问题。
任务（base/start 已固定为真实 SHA；existing_pr 如存在只能更新该 PR）：
{json.dumps(spec, ensure_ascii=False, indent=2)}
上一次执行器反馈：{row['message']}
恢复时先读 {directory.parent.parent / 'checkpoint.json'}、现有业务记录、日志及真实 git/远端状态。
每次实质进展更新 checkpoint.json：已完成事项、原始证据路径、当前问题、下一步。不要重做有效构建和验收。
发布响应不确定时先查询已有 PR，防止重复创建。默认正式 PR，不自动 merge。
完成后返回 done 并给 task_record 的绝对路径；执行器会重新调用只读交付检查器核对源码、验收和远端 PR。
仅缺少凭据、需要用户决策/资源、已证明无法在授权范围解决的核心机制缺口可以返回 blocked，必须附已有诊断证据文件。
普通错误请返回 continue；临时资源/服务等待返回 wait 和合理 retry_after，执行器会自动续接同一会话。
除非确已交付或存在上述外部阻塞，尽量在本回合内持续推进到 PR，不为流程分段主动结束。
最终将 JSON 写入 {directory / 'result.json'}，并以相同 JSON 结束回复：
{json.dumps(SCHEMA, ensure_ascii=False)}
'''


def session_from_event(event, kind):
    if not isinstance(event, dict):
        return None
    value = ((event.get('thread_id') if event.get('type') == 'thread.started' else None)
             if kind == 'codex' else event.get('sessionID'))
    if value is not None and (not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,160}', value)):
        raise ValueError('invalid session id emitted by CLI')
    return value


def remember(state, row, directory, session):
    if row.get('session') and row['session'] != session:
        raise ValueError('CLI returned a different session; refusing to switch task history')
    row['session'] = session
    # The log is flushed before the DB write, so recovery can replay the ID.
    update(state, row['id'], session=session)
    save(directory.parent.parent / 'session.json', {'session': session, 'kind': row['kind']})


def recover_session(state, row, directory):
    """Recover the original session identity from persisted CLI events."""
    log = directory / 'agent.jsonl'
    if log.exists():
        with log.open(errors='replace', encoding='utf-8') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                session = session_from_event(event, row['kind'])
                if session:
                    remember(state, row, directory, session)


def command(cfg, row, directory, context):
    """Build the configured CLI argv for a new or resumed session."""
    settings = cfg['agent']
    binary, kind = settings['executable'], settings['kind']
    if kind == 'codex':
        # Global config works for both initial exec and exec resume. Never use
        # --last or inherit an interactive approval policy in an unattended job.
        cmd = [binary, '-c', 'approval_policy="never"', '-c',
               'sandbox_mode=' + json.dumps(settings['sandbox'])]
        if settings.get('profile'):
            cmd += ['--profile', settings['profile']]
        if settings.get('reasoning_effort'):
            cmd += ['-c', 'model_reasoning_effort=' + json.dumps(settings['reasoning_effort'])]
        cmd += ['exec']
        if row.get('session'):
            cmd += ['resume']
        cmd += ['--json', '--output-schema', str(directory / 'schema.json'),
                '-o', str(directory / 'result.json')]
        if settings.get('model'):
            cmd += ['--model', settings['model']]
        cmd += [row['session'], '-'] if row.get('session') else ['-']
        return cmd
    cmd = [binary, 'run', '--format', 'json', '--auto']
    if row.get('session'):
        cmd += ['--session', row['session']]
    if settings.get('model'):
        cmd += ['--model', settings['model']]
    if settings.get('agent'):
        cmd += ['--agent', settings['agent']]
    return cmd + [context]


def run(state, cfg, row, directory, device, lock_fds):
    """Run one CLI turn and persist its events and exit status."""
    row['kind'] = cfg['agent']['kind']
    context = prompt(cfg, row, directory, device)
    (directory / 'prompt.txt').write_text(context, encoding='utf-8')
    save(directory / 'schema.json', SCHEMA)
    env = environment(cfg)
    slot = Path(row['worktree']).parent
    scratch = slot / 'tmp' / row['id']
    scratch.mkdir(parents=True, exist_ok=True)
    (slot / 'cache/ccache').mkdir(parents=True, exist_ok=True)
    env.update(TMPDIR=str(scratch), CCACHE_DIR=str(slot / 'cache/ccache'))
    env.update(OPDEV_POOL_TASK=row['id'], OPDEV_POOL_RECORDS=str(directory.parent.parent / 'records'))
    if device is not None:
        env['ASCEND_RT_VISIBLE_DEVICES'] = device
        env['OPDEV_POOL_DEVICE'] = device
    else:
        env['ASCEND_RT_VISIBLE_DEVICES'] = ''
    if row['kind'] == 'opencode' and row.get('session'):
        # Some CLI releases create unknown IDs. Verify before resuming.
        checked = subprocess.run([cfg['agent']['executable'], 'export', row['session'], '--sanitize'],
                                 cwd=row['worktree'], env=env, capture_output=True, text=True, timeout=30, check=False)
        try:
            record = json.loads(checked.stdout)
            actual = record.get('id') or record.get('info', {}).get('id')
        except (ValueError, AttributeError):
            actual = None
        if checked.returncode or actual != row['session']:
            raise ValueError('cannot verify original OpenCode session; no replacement session was created')
    cmd = command(cfg, row, directory, context)
    # This process and all tools stay in the worker's process group. A dead
    # supervisor cannot free this slot while the CLI/build remains alive.
    with (directory / 'prompt.txt').open('rb') as source, (directory / 'agent.jsonl').open('ab') as log:
        # The explicit wait/terminate/kill paths below own this child and its bounded shutdown.
        # pylint: disable-next=consider-using-with
        child = subprocess.Popen(cmd, cwd=row['worktree'],
                                 stdin=source if row['kind'] == 'codex' else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, pass_fds=tuple(lock_fds))
        save(directory / 'process.json', {'pid': child.pid, 'started': time.time(), 'kind': row['kind']})
        buffer = b''
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                while True:
                    ready = selector.select(timeout=1)
                    if ready:
                        chunk = os.read(child.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        log.write(chunk)
                        log.flush()
                        buffer += chunk
                        while b'\n' in buffer:
                            line, buffer = buffer.split(b'\n', 1)
                            try:
                                event = json.loads(line)
                            except (ValueError, UnicodeDecodeError):
                                continue
                            session = session_from_event(event, row['kind'])
                            if session:
                                remember(state, row, directory, session)
                        # Non-JSON tool output must not consume unbounded memory.
                        if len(buffer) > 2**20:
                            buffer = b''
                    elif child.poll() is not None:
                        break
            code = child.wait()
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
        finally:
            child.stdout.close()
    save(directory / 'exit.json', {'code': code, 'finished': time.time()})
    return code
