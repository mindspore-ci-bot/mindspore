---
name: ms-opdev
description: 管理 MindSpore 算子任务池。N 个编译槽位对应 N 个 worker，每个 worker 从接单持续开发到正式 PR，再领取下一个算子。用于提交指定算子、查询进展、暂停恢复及配置槽位。
---

# 算子任务池

一个槽位、一个工作目录、一个算子会话，持续到验收和正式 PR 交付。编译等待时不插入其他算子。调度器只管理队列、会话续接、进程存活与交付核验；开发流程使用完整的 `ms-operator-dev` **独立执行协议**，不使用旧版阶段 handoff。

## 启动

随包入口为 `scripts/scheduler/bin/opdev`，Linux、Python 3.10+、PyYAML、Git、Codex/OpenCode CLI 为外部依赖。先读 [配置与运行](references/running.md)，按 `scripts/scheduler/examples/machine.yaml` 填本机输入，指定完整算子 skill 和 Python 路径；凭据由环境或现有客户端配置提供。

```bash
export OPDEV_PYTHON=/absolute/path/to/python3
OPDEV=/absolute/path/to/ms-operations-scheduler/scripts/scheduler/bin/opdev
"$OPDEV" init --state /absolute/path/to/new-state machine.local.yaml
"$OPDEV" submit --state /absolute/path/to/new-state tasks.yaml
"$OPDEV" run --state /absolute/path/to/new-state
```

只提交用户指定并授权交付 PR 的算子，任务格式见 `scripts/scheduler/examples/tasks.yaml`。未指定任务不自行选样本；分析、本地验证任务直接使用算子 skill，不提交此交付任务池。

## worker 职责

- 原生算子从分析、实现、编译、测试、修复、独立代码复核到 `operator_task.py publish` 自主完成。沿用算子 skill 的验收、范围、测试 PR 和正式 PR 规则。独立 reviewer 由 worker 自行调用，主 agent 不逐阶段审批。
- 普通编译/测试/适配错误、缺失材料由原会话修复；回合结束自动续接。暂时服务或设备等待自动重试，不交给主 agent 做常规诊断。按当前源码和已有证据继续，避免重跑有效构建与测试。
- 源码、测试仓改动、构建目录和环境使用本任务独立目录。设备命令通过 `opdev device` 获取排他锁；不自行挑卡，不共享修改测试 checkout。N 个槽位允许 N 个任务同时开发/编译，设备测试按实际设备数等待。
- 返回 `done` 只是请求核验。执行器重新调用算子 skill 的 `check --stage delivered`，核对任务身份、最终源码、独立复核、有效验收和真实远端正式 PR；失败反馈原会话修复。队列的 `done` 必须带真实 PR 链接。
- 仅有证据的凭据缺失、需要用户决策/资源、无法在授权范围解决的核心机制缺口，或连续无实质进展时保留槽位并阻塞。主 agent 处理这些例外；不把一般环境/测试错误直接升级成主 agent 的工作。

## 查看与恢复

```bash
"$OPDEV" status --state /absolute/path/to/new-state
"$OPDEV" pause --state /absolute/path/to/new-state
"$OPDEV" unpause --state /absolute/path/to/new-state
"$OPDEV" resume --state /absolute/path/to/new-state task-id
```

`pause` 在当前模型回合和其工具退出后暂停接单与续接，正在编译/测试的命令不会被杀掉。`resume task-id` 只在外部问题解决后解除该任务阻塞；同一槽位、工作目录和会话继续。无需人为恢复普通失败。

`run` 是进程监管器，退出或重启不终止已运行的 worker；由系统服务托管。主 agent 按用户需要查看进展和报告例外，不承担各算子的阶段推进。静默日志只提示检查，不据此杀编译进程或腾空槽位。

任务证据在 `state/tasks/<id>/records`，每回合日志在 `turns/<n>`，恢复摘要为 `checkpoint.json`。每个算子交付后立即清理其临时目录、冗余包/解包副本和 core dump，记录 `cleanup.json` 与释放空间；完成清理才领取下一个。固定的 `slots/<n>/worktree`、`build/` 和槽位 ccache 复用，原始验收证据与仍需复验的产物保存在 records。不能等整批结束再清理，不自动 merge PR。最终报告实际 PR、有效验收、延期范围与阻塞原因。

## 旧版边界

这是重新实现的任务池，**不读取或迁移旧版阶段队列**。旧服务继续使用原程序与 state；切换先让旧任务收尾或确认原进程已停止，再用独立 workspace/state 提交尚未完成的任务，逐项防止重复 PR。迁移时复制整个 skill 目录，不能只复制本文件。
