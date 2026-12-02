# 精确恢复与证据复用

当前模式保留固定算子会话、独占构建槽和主 Agent 最终审核。revision 是并发代号，源码不变的开发阶段不再增加它；验收有效性还要核对任务范围、源码、产物、测试资产、运行器和环境指纹，不能仅凭 revision 相同复用。

## 启用与兼容

停止调度器，确认没有运行中的 worker 后执行：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" configure-workflow-v2 --reason '启用精确恢复'
```

命令备份配置和 SQLite，安装宿主 probe 阶段，关闭模型整轮的设备占用；不恢复历史 blocked 任务。引擎或 skill 文件更新仍需运行现有 upgrade-engine，逐个 --allow-new 指定新文件，不能直接改 input_hashes。

旧 attempt 保留。缺少新输入指纹的旧记录不自动升级成可信证据；首次恢复需按实际缺项补齐。不是全量重置队列，也不重写旧验收结论。

## 正常流程

```mermaid
flowchart LR
    A[原会话：分析与开发] --> B[独立测试资产提交与静态检查]
    B --> C[算子会话：代码复核和静态检查]
    C --> D[独占槽：编译与冻结]
    D --> E[高风险检查]
    E --> F[完整分类验收与检查点]
    F --> G[原会话：根据已有结果准备 PR/Issue]
    G --> H[主 Agent：PR/Issue 格式审核]
    H --> I[宿主发布与精确回读]
```

每轮根据 handoff 的 stage_capability、recovery_scope 续接原 session。旧的统一长提示仅服务旧模式，新模式只加载当前阶段职责；模型仍要遵守算子 skill 的实现、文档、反向和公共机制边界。

## 主 Agent 审核范围

机器配置采用以下模式：

```yaml
review:
  primary_scope: pr_issue_format
```

主 Agent 仅按算子开发 skill 核对 PR/Issue 的模板、栏目顺序、签名展示、中文正文、自检清单与关联关系；使用已有测试结果核对正文表述，不重跑测试、不重复实现与根因审核。格式问题退回 review，不退回 develop，不占编译槽重新编译。编译前主 Agent 的 design_review 等待在此模式下关闭；算子会话仍完成适用的独立代码复核。

测试计划、编译、精度/回归和来源校验仍由原流水线执行，缺少必需证据不能进入交付。宿主在主审批准和发布前只校验已有回执/指纹，不重新执行测试。若源码、测试输入或集成后的测试树实际变化，需要回到受影响阶段验证；这与为了主审重复运行相同输入不同。

旧版 version=1 配置未指定 primary_review_scope 时保留 implementation_and_delivery；新机器 version=2 默认 pr_issue_format，可显式配置。切换配置不会自动批准旧的 awaiting_design/awaiting_review 任务，也不恢复历史失败。

## 旧模式的编译前审核

以下仅适用于 primary_review_scope=implementation_and_delivery。

develop 准备 implementation-plan.json：pta_chain、ms_chain、changes、root_cause、verification、mechanisms、evidence。root_cause 区分 facts、hypotheses、verification、conclusion、unresolved，evidence 必须是实际文件 path/sha256。程序校验字段和指纹，主 Agent 对照实际源码判断实现方向。

check 通过后进入 design_review / awaiting_design。旧模式下主 Agent 阅读后执行：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" design-review TASK --decision approve --report /absolute/review.md --reason '实现方向已核对'
```

退回使用 --decision request-changes；补充材料后用 refresh 重新生成包。源码、计划或证据变化会使旧批准失效。此关不要求用户逐项批准，也不替代最后的 PR 审核。

## 定向恢复

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" recover TASK --dry-run --reason '检查恢复范围'
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" recover TASK --reason '已处理对应阻塞'
```

| 原因 | 恢复阶段 |
|---|---|
| implementation | develop |
| build_config、artifact_freeze | build |
| test_assets | test_assets |
| test_adapter、runtime_origin | test |
| review_material | review；分析材料则 analyze |
| agent_timeout、agent_transport | 原失败阶段 |
| delivery | PR 发布走 deliver；Issue 处理走 review 并复用有效审核准备 |

未归因或公共机制核心缺口不能隐式恢复到开发。主 Agent 定位后可准备 recovery-diagnosis.json，明确当前失败 attempt、failure_kind、failed_stage 及 evidence（path/sha256），recover 校验后采用。原有场景延期规则保持不变。

如确需重新执行已经通过的测试类别，使用 recover --fresh-category pta；命令保留旧检查点副本。它只能用于 test 恢复，不用于掩盖输入或证据变化。

## 检查点

官方重配置前按队列 build_cache_options 核对缓存 BOOL 开关，默认将 ENABLE_TESTCASES 恢复为 OFF；记录原值及变化，不清理对象或依赖缓存。成功编译、打包后记录源码、环境、CMakeCache 与包摘要。冻结失败时，全部匹配才跳过官方编译命令，仅重试冻结；缓存不匹配仍正常编译。开发、验收及仍需发布/恢复/复验期间保存对应的完整 wheel/runtime，不混用不同算子的 so；每个算子完成开发验证后按 [临时产物清理](owned-sessions.md#完成后的临时产物清理) 删除已无依赖的冗余副本，保留必要产物、原始证据和有效缓存。

PTA/ATK/native/API 各有成功检查点。输入及报告未变时复用已通过类别；失败类别没有通过检查点。完整 plan 中另一类别的命令改变，不使本类别失效；共享运行器、测试快照和环境变化保守地使相关记录失效。子进程实际加载来源仍检查，不能以 cwd 代替。

测试计划可含 smoke 数组，在 runs 之前执行同格式的少量高风险检查。smoke 不替代完整范围，不重复计入正式检查数。类别级恢复已实现；类别内部用例分片仍由已验证的 runner 决定，调度器不自动拆分有随机数/状态依赖的原始方法。

PTA run 还须声明 registry 及 inputs。registry 必须位于冻结、已提交的 parity 测试快照中。test_process 记录实际读取的注册表及摘要，类别验收至少有一份对应进程证明读取了它；仅提交 YAML 或文字声明已覆盖不够。

## 事实与报告

acceptance-facts.json 保存各类别有效检查数和原报告摘要。不可变副本位于 test attempt，任务目录只放当前展示副本；最终审核核对两者一致。acceptance-facts.md 由相同数据生成。

新 runner 可提供 outcomes 明细：source_repo、upstream、upstream_sha256、完整参数化 method、mode、chip、可选 call_id、status 和 checks。status 区分 passed、failed、upstream_failed、deferred、skipped、not_run；checks 区分 numeric、dtype、shape、gradient、exception、metadata。重复身份、无有效检查的 passed、延期计通过均拒绝。旧摘要没有明细时只报告它能证明的总检查数，不推导方法通过率。存量 PR 的修复前后方法统计继续使用 skill 的 paired_results 严格校验。

## 设备诊断和接管

模型阶段不占 NPU。确需试验时准备计划：argv、cwd、inputs（path/sha256）、summary、timeout（1..600）、requires_artifact。主 Agent 在停止的任务边界入队：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" queue-probe TASK --plan /absolute/probe-plan.json --reason '验证当前假设'
```

宿主分配设备运行，保存实际退出码和观察日志，再回到原阶段、原会话。probe 完成不计精度通过。要求冻结产物时必须有对应 artifact；源码及输入变化后不可继续旧计划。

主 Agent 临时协助使用 takeover / return-takeover，均需 --report 和 --reason。接管时原任务不会被派发，原归属与已持有编译槽保留；返回时源码变化使旧产物失效，并回到受管检查流程。编译和测试仍通过受管阶段，不允许接管后自行创建未登记的后台流水。公共机制和集成验证须作为独立任务建档，不能把集成结果写成单算子源码的验收结果。

## 发布与已授权例外

PR 更新不把 draft 字段混入正文更新。组合更新未生效时最多按单字段再试一次，然后精确回读；远端有人修改正文则停止覆盖。Issue 只在上次已核验正文未被远端改动时更新，不重复创建。没有旧回执的历史差异保留给主 Agent 核对。

默认单算子单 commit。用户已明确批准的前置 commit，用 approve-commit-policy TASK --prefix SHA --report /absolute/approval.md --reason '用户已明确授权的范围' 登记；多个前置提交重复传 --prefix。宿主和 skill 同时检查实际前缀、数量、基线和授权文件；不能只写一条自由文本跳过检查。

## 进展与主 Agent 职责

progress 返回状态、会话/槽位、等待原因、最近日志时间、依赖及事件游标；调度器每十秒刷新 progress.json。日志静默超过十分钟产生一次 attention_required 事件，只要求检查，不推断死锁或杀进程。needs_design_review、needs_primary_review、done、blocked 等事件要求主 Agent 及时处理并反馈；事件本身不代表有人已审核。

持续服务使用 start。start --until-idle 在没有可推进任务时退出，包括等待审核；审核放行后需重新启动，不能因此误认为任务自然结束。每次交付/阻塞的 skill 复盘依旧告知用户，不自动修改 skill。

## 调度故障隔离与阶段截止时间

单任务材料解析失败只阻塞该任务，保留错误和原始材料，其他任务继续调度。
修复材料后从原阶段恢复。损坏的 task.json 也会记录到反馈的 material_error，
不会回滚已经登记的失败或中断整个调度服务。

阶段 timeout 覆盖 worker 的准备、命令和收尾，包括 Git 管理锁、worktree、
子模块和冻结操作。超时记录 phase=deadline；需要时核实模型服务端会话已停止。
尚未创建 command.log 的任务按 attempt 启动时间计算静默时长，同样产生关注事件。
设备探测在同一轮按芯片复用快照，失败也受 cache_seconds 限流。

worker 退出后若其进程组仍存活，任务显示 blocked，last_error.resources_quarantined=true，
原始阶段回执保留在 completion.json 和 stage_result。对应 attempt 继续保持 running，
仅表示资源仍被隔离；设备、执行位和构建槽保留，不能 resume、revise、recover 或升级引擎。
先检查并处理精确进程组；调度器确认进程组消失后结束该资源占用，主 Agent 再从原阶段恢复。
不要直接改 SQLite、删除锁文件或仅凭超时释放设备。
新 attempt 的截止时间还由调度器监督；超过截止时间及 45 秒清理宽限后仍存活的
worker 同样显示隔离阻塞，避免不可中断的调用让超时长期不可见。

启动阶段优先检查 dispatcher 保存的 PID/启动时间及实际子进程，身份文件尚未写出
不等于 worker 已死。该身份记录同时用于调度器重启后的恢复。

## 本轮任务效率修正

固定会话、设备租约、独占编译槽与最终主审保持原规则。新增 test_framework/test_adapter 与 acceptance_validator 分类，用于集中修复共享测试问题；不自动修改公共框架、不自动重试未处理的错误。scoped triage 若执行输入与上一次失败一致，不自动再次跑原测试。

新任务使用 `test-definition.yaml`，运行 `python -m opdev.task_runner --definition FILE --compile TASK/test-plan.json`，或让宿主在 develop 返回后生成计划。支持 pytest（native/API）、script/module（冻结比较运行器）；每类一个运行定义，smoke 与完整范围独立。PTA registry 和所有嵌套依赖必须登记。实际子进程经 test_process 保存来源；pytest 仅统计无 failure/error/skipped 的实际 testcase，不把它叫数值检查。脚本必须输出自己的显式 verdict/effective_checks，原报告保留；非零退出默认失败，只有配置明确接受的退出码加真实有效摘要才可继续。device_target 可显式配置，宿主在实际子进程里初始化设备，不预热另一个进程。

执行依赖可用 execution-inputs.json（schema=1、files 为非空相对路径清单）。宿主拒绝清单外可执行文件、越界引用和审计目录引用；旧任务保留保守扫描，排除专用审计目录。外部/嵌套依赖继续通过 runs.inputs 绑定。不要借排除审计附件漏登记实际执行代码。

新准入计划 schema=2 的 ms_baseline 必须有 artifact、reports 与 runtime_report；核对基线 commit、实际库 SHA 和 required_assets，收集全部缺项后阻塞准入。旧准入不追溯升级，不重写历史状态。

宿主 capture 仅补带 capture:true 的新引用，不替换旧 SHA。review-precheck 在调用模型前列出格式问题，供同一次审核整体处理。测试 facts 仍是唯一数字来源。更换执行引擎后，历史回执保留原版本；输入不匹配时不能沿用为新引擎验收。

仅调度其它进程的冻结 runner 必须显式声明 orchestrates_children:true；它不在外层伪造 MindSpore 导入，而是返回实际测试子进程的 runtime_reports，由 project_stage 按原规则验证真实库、快照与注册表。缺少子进程证据仍拒绝验收。

## 单一交付协议

新建任务自动启用 material_schema=2。implementation-plan.json 记录调用链、根因、api、backward 和 delivery（functional_differences、remaining_differences）；任务不再重复填写 analysis/manual_review。quality 的行为/支持矩阵/内存/文档字段可以通过 from_plan 直接引用计划中的同名对象，原证据校验保持。

宿主生成日志原文索引、固定 PR 模板及结果表；每组日志只写一次人工判断，全部出现位置保留。PR 生成使用当前源码对应的 acceptance-facts，逐类别验证原摘要 SHA，修复方法数重新运行 paired_results.compute 并核对回执。模板来自目标基线，保留正式栏目；Issue 核验后只更新真实编号。拒绝覆盖未登记的人工 PR 编辑，不自动勾选设计评审。

facts schema=2 和阶段结果只提供 category_results，不聚合不同单位或重叠范围。旧类别未标单位时使用 legacy_unspecified，旧回执不重写。worker 同时兼容旧阶段结果，以便旧任务逐步恢复。

pre-push 一次收集所有质量部分的发现，包含具体修订位置。runtime_origin/未归因错误优先处理，不能被模板问题掩盖。旧任务不会自动切换材料协议；迁移先做只读生成预览，不影响已冻结测试或远端 PR。实现计划也绑定最终批准指纹，批准后修改判断会要求重审，不重新执行无关计算。

新任务在 test-definition/test-plan 每个类别声明 count_unit，编译前检查；PTA 使用 numeric_checks、target_checks 或 passed_methods。报告自带单位时必须与声明一致；旧 runner 未标单位时引用已冻结的类别声明，并保留原摘要不重写。宿主把 PTA 单位关联到验收记录，不要求 agent 再填一遍。

## skill 同步：停止、修复与等待

失败回执保留原文，`blocked` 不等于不可修复。宿主按 `failure_kind` 和实际阶段分流：

### 宿主自愈重试（窄范围）

`max_auto_retries`（默认 2）允许调度器直接重排**仅一种**失败：宿主自己造成、且已由 pin 修复的
输入哈希/引擎不匹配（`configured runner/environment input changed`、`thirdparty engine is not
pinned`、`machine configuration changed`）。放行须同时满足：

- `verify_engine()` 当场通过；否则记 `auto_retry_blocked: engine still does not verify` 并保持
  blocked——引擎仍不匹配时重排只会空转。
- 同一 `input_identity` 已重排次数未达上限；输入变了视为新工作，预算重置。
- 原失败原文与 `resolution.requires_explicit_recovery` 原样保留，另记 `auto_retry.count`。

不进入自愈重试的：worker 意外消失（`tests/test_recovery.py::test_worker_loss_blocks_instead_of_silently_repeating`
明确要求阻塞，原因未知不能静默重来）、算子实现错误、适配器/测试框架缺陷、真实编译失败、
材料缺失、验收器缺陷、设备或依赖故障。这些仍需人工或主 Agent 恢复，自动重试不得替代修复或判断。

| 失败边界 | 之前容易停下的位置 | 当前处理 |
|---|---|---|
| 算子实现错误 | agent 返回 blocked 时直接停单；develop 自身失败没有修复循环 | develop/check/build/test/review 的 failed、blocked 统一进入原会话 develop，受 max_repairs 限制 |
| 分析或交付材料缺项 | 只有 failed 才重试；发布检查缺项也可能停单 | analyze 回 analyze，review/deliver 回 review；两种失败状态统一计数，发布材料计入审核材料预算，避免无限循环 |
| 未归因错误 | blocked 会跳过 triage | check/build/test/review 进入 triage；归因完成不表示验收通过，不能自动放行 |
| 编译配置、产物冻结 | 直接 blocked | 主 Agent 修复环境后从 build 恢复；冻结仍核对可复用的编译检查点 |
| 测试资产缺失、适配器、测试框架缺陷 | 直接 blocked | 集中修复后恢复 test_assets/test；不让各算子重复改公共测试代码 |
| 验收器缺陷 | 直接 blocked | 维护检查器，回到原失败 gate；无结构化检查结果不能算通过 |
| 运行产物或测试来源不符 | 直接 blocked | 核对实际加载路径和摘要后恢复 test；不复用不匹配证据 |
| 环境、设备、模型服务、阶段超时 | 直接 blocked | 主 Agent 恢复前置条件，在原失败阶段续接同一会话；不消耗代码修复预算 |
| Issue/PR 发布失败 | 直接 blocked | Issue 从 review、PR 从 deliver 恢复；保留有效编译和验收，不退回 develop |
| 修复或材料重试次数耗尽 | 直接 blocked | 明确标记 retry_exhausted，主 Agent 复核根因；不无限重试 |

`progress` 的 `primary_actions` 现在包含所有 blocked 任务，逐项给出 owner、recover_to、action。test_framework/test_adapter/acceptance_validator 仍在 shared_test_blockers 聚合。显示恢复入口不代表自动恢复，也不授权跳过验收；旧队列不会因升级自动重试。原始失败阶段随 triage 归因保留，避免环境恢复时错误返回归因阶段。

设备、会话或编译槽暂忙属于资源等待；awaiting_design、awaiting_review 属于主审等待，均不是算子失败。正常资源分配和最终主审门禁不变。真实数值差异、新增回归、必需测试缺失、有效检查数为零，以及来源不可核验仍拦住交付。

PTA 原测失败及授权局部延期继续按已有逐调用/逐方法证据协议处理，不能仅凭进程退出码或双方失败宣称数值通过。最新 skill 的三方 ATK 规则只适用于真实 torch_npu 与 MSAdapter 在相同输入成功执行且输出一致的二次确认；保留 CPU 诊断失败和原始分母。当前宿主尚无三方任务专用协议，本次不新增三方自动交付通道，也不把这条例外泛化成普通算子 ATK 放行规则。

skill 改名或重装后，用显式升级替换路径，避免保留已不存在的旧 skill 输入。先停止服务并确认 worker 已结束：

```bash
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" upgrade-engine --skill "$OPERATOR_SKILL" --dry-run --reason '核对 skill 升级'
"$OPDEV_PYTHON" -m opdev --state "$OPDEV_STATE" upgrade-engine --skill "$OPERATOR_SKILL" --reason '同步已核对的 skill'
```

应用前备份配置和 SQLite；只移除原 skill 目录的旧 pin，其余运行输入仍保留。新引擎文件仍须逐项 --allow-new。更新不启动服务、不恢复任务、不改 revision/源码/历史测试记录。升级后的规则是否使历史验收仍有效，由原有输入指纹校验决定。
