# 配置与运行

复制 `scripts/scheduler/examples/machine.yaml`，修改本机路径、槽位数、模型及已分配设备。配置在 `init` 时保存到新 state；运行时不重读输入 YAML。`state/config.json` 的模型与用户授权会在回合之间重读；源码/工具版本、槽位、路径和设备分配应保持稳定，变更前先确认相关工具已退出。不要把凭据字面量放入 YAML，使用 `environment: {KEY: {from_env: SOURCE_KEY}}`。初始化不会调用模型、设备或远端发布接口。

## 一个任务的生命周期

队列只有 `queued → running → done`，真实外部阻塞为 `blocked`。一个 worker 只领取一个任务，绑定槽位、独立于其他 worker 的固定 worktree 和本算子的会话 ID。回合退出、编译失败、测试失败均不释放绑定。交付回读和临时文件清理均完成后才记 `done` 并空出槽位。无进展阈值只统计连续没有源码/证据变化的回合，默认 12 次；有实质进展就清零，没有累计“修复两次”上限。

worker 的原始 JSONL、最终 JSON 和会话 ID 都落盘。Codex 使用精确 `exec resume <id>`；OpenCode 先 `export <id> --sanitize` 核实再 `run --session <id>`。不使用 `--last`，不把一个算子的会话给另一个算子。CLI 尚未建立任何会话就退出时允许重试启动；已捕获的 ID 不自动替换。

每个槽位持有文件锁，worker 有独立进程组。监管器崩溃时 worker 继续；worker 崩溃但模型/构建仍活着时，保留槽位等原进程组退出，再恢复原任务。一个任务的坏回执不停止其他槽位。`status` 对长时间没有日志的任务提示 attention；由于长编译可以正常静默，不自动超时杀整个开发流程。

## 设备

`devices` 只填本机已分配的物理卡号。卡数可以少于槽位数。所有 NPU 命令（包括行为探针和基线）通过同一个入口：

```bash
/path/to/opdev device --state /path/to/state -- /path/to/python operator_task.py run \
  --task /path/to/records/task.json --kind pta -- /path/to/python actual_test.py
```

设备等待进程在每次申请前重新读取 state 中的设备池，宿主新增已分配的空闲卡后无需取消测试请求；已运行命令继续持有原卡锁。

有卡时运行并设置 `ASCEND_RT_VISIBLE_DEVICES`，程序内使用逻辑索引 0；没空闲卡就等待，退出后释放。默认还用 `npu-smi info` 核实所选卡没有其他进程，探测失败也继续等待，不能把失败当成空闲。已由外部系统独占分配的卡可配置 `devices_idle_only: false`；离线假设备测试使用此项。该锁不协调未使用这个入口的其他程序，配置中只登记已经分配给该任务池的设备。多队列使用相同 `device_lock_dir`；默认同一用户的 `~/.cache/opdev-device-locks`。设备锁由实际设备命令继承，故监管器重启不会释放正在使用的设备。部分工具会另起进程组，交付与清理前还会按本任务的环境标识检查后台进程。设备子命令保留当前任务 ID 和 records 标识，即使父入口退出也不能提前清理其槽位。

## 完成一个算子后的清理与复用

每个槽位固定使用 `workspace/slots/<n>/worktree`，完成的算子分支仍保留在 Git 中；下一个算子在同一 checkout 切到自己的分支。`build/` 保留增量编译缓存，`cache/ccache` 保留编译器缓存，不能把旧产物当作新源码的有效验收；每个算子仍按 skill 记录实际构建与加载来源。

机器配置提供的稳定编译器、Python 和构建环境沿用原配置。自行准备且被构建缓存持续引用的编译器启动器、工具及构建环境放在本槽位的 `cache/tools/`，不得绑定单个算子的 TMPDIR、records 或状态。每次正式配置构建前，worker 核对缓存中的编译器启动器、解释器和工具路径；旧任务的临时路径失效时，按目标仓已有配置流程更新为稳定路径，保留有效对象及 ccache。运行包、测试依赖和测试虚拟环境仍放任务 TMPDIR，交付后删除；持久构建工具属于可复用槽位缓存。

接受 `done` 并保存交付回执前，执行器读取 `build/` 内现存 `CMakeCache.txt` 的编译器、编译器启动器、Python 与 make 工具字段。工具指向当前或旧任务的槽位 `tmp/`、checkout 内 build/ 外会被清理的未跟踪/忽略工具（均包括符号链接最终目标），或明确的绝对工具路径已丢失时，具体缓存、字段和路径会反馈给原会话修复，再次返回 `done` 后重新核验。tracked 源码工具和 build/ 中保留的工具可以沿用。该检查不修改缓存或搬移工具，也不清空 build/ccache；无 CMake 缓存的协议沿用原行为。裸程序名可依赖 worker 自行加载的 PATH，不因宿主未加载该环境而认定缺失；带 `/` 的相对工具值按缓存目录候选检查 tmp/清理风险，但不据此断言实际构建工作目录下的存在性。

CMake launcher 列表检查首程序及已知 `env` / `cmake -E env` 的赋值、unset 等选项后的程序；普通参数不作为工具。显式 `-C` / `--chdir` 的目录也须能在清理后保留，后继相对程序及 PATH 相对项按该目录定位，显式 PATH 赋值用于查找裸程序名；不猜测未知变量。其他未知选项不推断后继路径，该检查不能替代 launcher 脚本及其运行依赖的完整核对。

worker 的 `TMPDIR` 为槽位 `tmp/<task-id>`。临时测试 worktree、虚拟环境、解包副本放在其中；测试原始报告、构建日志和 reviewer 报告放在 `state/tasks/<id>/records`。正式 PR 核验通过后，宿主注销临时 Git worktree、删除 TMPDIR，清理源码 checkout 内除 `build/` 之外的未跟踪/忽略文件，并删除 build 内的 core dump。清理不会触碰记录目录和编译器缓存。

`cleanup.json` 记录删除范围、保留目录及估算释放字节。清理失败保留槽位并重试，已经成功的发布不重复执行。历史 task.json 指向复用的 checkout，复查历史源码时用交付回执中的 commit 或已保留的算子分支，不能把槽位当前 HEAD 误当历史产物。

## 模型与环境

默认 Codex `sandbox_mode=danger-full-access`、`approval_policy=never`，匹配用户授权的无人值守开发环境；可以在配置中收窄 sandbox。OpenCode 使用 `--auto`，客户端显式 deny 的权限仍然生效。两者仍受 CLI、账号和主机实际权限限制，配置不能凭空授予操作系统权限。模型和 profile 只由用户配置选择。

模型 CLI 从启动服务继承认证配置和环境。`environment` 可补充 CANN、编译器 PATH 等环境；`context` 只给模型提供机器输入，包括算子统一配置、构建参数、测试仓和上游版本。运行 `run` 前准备必要的 CANN 环境，必要时用系统服务的启动脚本加载 `set_env.sh`。源码基线在 `submit` 时解析为本地实际 SHA；不会自动 fetch 或追踪变化中的远端 ref。

`run` 前台运行并监管 N 个独立 worker。用于服务运行时，先将完整包固定在稳定路径，再由 systemd 等进程服务启动，推荐 `KillMode=process` 使监管器重启不误杀构建。停止接活用 `pause`；若要停整个池，先暂停并确认全部当前回合及工具已退出，再通过服务停止进程。不可在存活队列上直接覆盖运行中的程序或更换配置。

## 结果协议

执行器把结果文件路径和 schema 告知 worker。结果只有 `status`、`summary`、`task_record`、`reason`、`evidence`、`retry_after`。`task_record` 指向任务 `records` 中唯一的业务记录；调度器不要求另一套阶段事实表。

`continue` 自动续接；`wait` 按延迟自动续接，最多每小时检查一次；`blocked` 仅接受带真实文件证据的 `credentials/user_decision/core_mechanism`；`done` 触发交付核验。CLI 明确返回 usage limit、rate limit 或 insufficient_quota 时，保留槽位和原会话，延迟 10 分钟重试，不计作实现无进展。临时网络或 PR 核验失败交回原会话，并提示实际日志。远端发布结果不确定时先查询，不能重复创建 PR。

MindsporeOpTest 统一按算子 skill 的 `references/mindspore-optest.md` 执行：`configs/mint` 对拍 YAML、`assets/atk_addon/<完整 API>.yaml` 手写输入设计和仓库相对映射，经现有生成器生成，核对实际范围并用对应 MS 算子 PR 的真实产物执行双端前反向。缺外部 ATK_CIDA 不自动阻塞，可按核实的 CANN 文档和 PTA 契约补设计；不能用单条手写设计 JSON、CPU 验证或历史少量样本冒充新范围验收。范围依据写测试 PR 正文，不改 README，不新增来源 JSON、资产清单或检查器。异常行为与数值通过分开报告，产品失败按 PTA 修复；gen.py/run.py 等测试框架缺陷可直接修复并随该算子的测试 PR 交付，不强制拆分框架 PR 或独立 commit，用户另有明确交付指令时按已有授权执行。已授权的工作无需主 agent 阶段批准，真正缺必需输入/运行依赖时仍保留证据。

默认原生交付核验复用完整 `ms-operator-dev/scripts/operator_task.py check --stage delivered`。输入身份必须对应本任务、worktree、固定基线及目标仓/分支；必须开启独立复核/正文生成门禁，且真实 PR 为正式 open 状态。已有 PR 任务填写 `existing_pr` 与已拉取的 `start`，只能交付该 PR。

队列的 `operator` 是用户指定的任务接口，业务记录的 `operator` 保持真实目标公开接口。存在不同公开路径的映射时，记录 `source_operator`，与队列中的完整接口逐字一致；目标仍由原生门禁验证其真实入口、实现、参数和测试，来源到目标的完整语义映射须独立复核。显式来源不符、来源无效或目标为空均不能交付，也不能把来源声明当作数值验证。未声明 `source_operator` 的旧记录继续允许原名或省略 `torch.` 前缀；普通 ATen 另可直接对应 `mint.`，沿用这些兼容规则，不通过末尾同名猜测其他层级接口。

三方等其他协议在当前算子 skill 中没有原生自动门禁，必须由机器配置明确给出可信 `verify_command` argv，不能冒称默认检查器支持。占位参数仅支持整参数 `{python}`、`{operator_skill}`、`{task_record}`、`{worktree}`。该命令应只读核验对应路线的验收、独立复核、最终源码和远端正式 PR，失败返回非零；禁止用 `true`、文件存在或模型声明替代核验。业务记录仍需提供 operator/repo/base_commit/target_repo/target_branch/delivery.pr 的身份字段。此扩展不会自动扩大原任务的发布授权。

## 离线验证

```bash
cd /path/to/ms-operations-scheduler/scripts/scheduler
python3 -m unittest discover -s tests -v
```

测试使用临时 Git 仓、假 CLI 和假交付检查器，覆盖并发、续接、暂停、崩溃恢复、残留进程、设备锁及拒绝假完成。不调用真实模型、不占 NPU、不发布 PR，不能视为 Ascend 实测。

Codex 可通过 `agent.model` 与 `agent.reasoning_effort` 固定启动和续接的模型及推理档位。`context.agent_model_policy` 传达用户对独立 reviewer 与嵌套子 agent 的相同约束，worker 必须遵守。

## 换机器部署

运行条件为 Linux（`/proc`、`flock`、进程组）、Python 3.10+、Git、PyYAML，以及目标机已配置认证的 Codex 或 OpenCode CLI。需要设备时另外提供匹配的 Ascend 驱动/CANN 与 `npu-smi`。这些是外部依赖，不随 skill 打包，也不假定它们安装在某个用户目录、Conda 环境或 CANN 版本中。

把完整 skill 目录和配套 `ms-operator-dev` 复制到目标机，按示例重新填写目标机路径。两种入口均可使用：

```bash
# 原目录入口：解释器须已安装 PyYAML。
OPDEV_PYTHON=/path/to/python3 /path/to/ms-operations-scheduler/scripts/scheduler/bin/opdev --help

# 安装为独立命令，随后可从任何工作目录调用。
python3 -m venv /path/to/opdev-venv
/path/to/opdev-venv/bin/python -m pip install /path/to/ms-operations-scheduler/scripts/scheduler
/path/to/opdev-venv/bin/opdev --help
```

配置只引用目标机的源码仓、算子 skill、测试仓和运行环境。凭据保留在目标机的客户端配置或环境变量中；不要复制开发机的 `config.json`、认证、state、日志、worktree 或编译缓存作为安装包。新机器使用空 state 初始化，检查 `--help`、提交输入与配置后再启动 worker。`init` 与 `submit` 不调用模型或设备；仅迁移安装包不意味着旧机器运行中的会话或二进制可以直接在新机器恢复。
