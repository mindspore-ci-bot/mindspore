---
name: ms-opdev
description: "管理 MindSpore Ascend 算子开发调度流水线，提交指定任务、查询进展、暂停恢复并解释构建和设备等待。Use when managing an opdev queue or migrating its machine configuration. Triggers on phrases like 调度器、算子批次、opdev、暂停恢复、构建槽。算子实现复用 ms-operator-dev，不自行选样本。"
---

# 算子开发调度

管理用户指定的算子任务，复用配套 `ms-operator-dev` 的业务实现与验收规则。调度器代码、机器模板和离线测试随本目录提供；不能只复制本文件。Linux、Python 3.10+、PyYAML、Git、模型 CLI 是外部依赖；编译和设备验收另需配置 CANN、驱动、固定版本源码与测试资产。

迁移前按 [依赖边界](references/portability.md) 区分随包内容、目的机器输入和不能复用的历史状态。

```text
.claude/skills/ms-operations-scheduler/
├── SKILL.md
├── references/                         # 机器配置、恢复和三方协议
└── scripts/scheduler/
    ├── bin/opdev                       # 从任意 cwd 调用，不依赖原安装路径
    ├── opdev/                          # 调度器 Python 包
    ├── examples/machines/a5.yaml        # 目的机器模板，默认不分配设备
    ├── pyproject.toml                  # Python 和 PyYAML 依赖
    └── tests/                          # 离线回归
```

## 准备与入口

1. 确定本次读取的 skill 完整目录，设置 `OPDEV_SKILL_DIR`。已有队列先确认原服务、配置和引擎位置；不要重复启动或将旧 state 指向新安装路径。
2. 按 [机器配置与迁移](references/machine-config.md) 填写独立的机器 YAML，指定 `OPDEV_PYTHON` 和完整配套算子 skill 路径 `OPDEV_OPERATOR_SKILL`。可用仓库相邻的 `../ms-operator-dev`，也可显式指向独立安装；不要假定它已安装在用户主目录。目标仓尚无配套 skill 时，先安装经过核对的版本。
3. 使用配置的解释器安装依赖和包，或用随包入口执行。核对实际模块来源后再预检查；模板中的固定源码版本、分支和构建参数也需要与目标环境核对。

   ```bash
   export OPDEV_SKILL_DIR=/absolute/path/to/ms-operations-scheduler
   export OPDEV_PYTHON=/absolute/path/to/python
   export OPDEV_OPERATOR_SKILL=/absolute/path/to/ms-operator-dev
   "$OPDEV_PYTHON" -m pip install -e "$OPDEV_SKILL_DIR/scripts/scheduler"
   "$OPDEV_SKILL_DIR/scripts/scheduler/bin/opdev" --help
   cp "$OPDEV_SKILL_DIR/scripts/scheduler/examples/machines/a5.yaml" machine.local.yaml
   # 填写目的机器的路径、固定版本、模型、已分配设备和基线，再执行：
   "$OPDEV_SKILL_DIR/scripts/scheduler/bin/opdev" machine-check machine.local.yaml
   ```

4. 只对用户指定的任务执行 submit/start/status/inspect；固定会话和构建槽见 [调度协议](references/owned-sessions.md)，恢复、主审、探针和接管见 [精确恢复](references/recovery-v2.md)，显式三方任务另读 [三方协议](references/thirdparty.md)。机器输入保留在不提交的 `machine.local.yaml`；不发布凭据、队列数据库、会话、构建目录或历史产物。

使用现有服务，不重复启动调度器，不直接编辑 SQLite。不要在脚本中添加个人目录、conda 环境名或固定 wheel 文件名。打包、阅读和离线测试不启动生产调度器，不占用 NPU，也不升级现有队列。

## 执行约束

- 用户给算子表时，将准确的公开接口、repair/new、固定基线、芯片、依赖及范围转换为 tasks YAML；先检查是否已提交。未指定任务不自行选样本。
- 使用 submit/start/status/inspect 管理流程。任务 blocked 时读取失败 attempt 和对应 skill 约束，区分实现错误、公共机制缺口、环境及资源等待。
- 主 agent 对已提交批次持续监控：启动或重试后定期核对每个任务的阶段、attempt 回执、日志进展与调度器进程；同一失败归因后定向恢复，无法恢复时报告精确阻塞。调度器负责自动推进阶段，不能替代主 agent 对构建、验收和 PR 结果的检查。存在 queued/running 任务时继续监控并向用户报告进展，不以“调度器已启动”作为完成结论；用户要求暂停或只要当前状态时按其要求处理。
- 批量任务在开发前做准入核查：固定 PTA/op-plugin 与测试资产版本；检查所选源文件、方法、哈希和禁用清单；在目标芯片运行原始 PTA 基线；确认适配器能表达目标参数，以及用例是数值、元数据还是异常契约。PTA 原始用例不要求全绿：PTA 算子调用失败时，MS 对相同输入也失败可计该调用行为对齐；源测试在成功的算子调用后断言失败时，以实际 PTA/MS 调用比较为准，并记录后续未执行的输入。明确暂不跟进的 layout、sparse 等机制缺口按精确用例和原因登记为延期，不计精度通过，也不阻断其他已验证调用。导入、收集、适配或设备故障不得按双方失败计通过。
- 准入报告可能把原始 PTA 文件镜像到 `shared/.../<hash>.py`。任务脚本从 `run_manifest.json` 查找源记录时按 `source_repo`、`upstream`、`upstream_sha256` 对应，再用记录里的 `file` 查 collection 和运行 baseline；不能假定 `file` 等于原仓路径。收集到方法却报告 0 时先核对这层映射。
- 开始批量开发前检查远端 Issue/PR 凭据和连接；缺失时提前标记交付风险，其他本地工作可继续。测试资产修复后用冻结源码版本和产物回执定向重试受影响任务，不能无依据重新开发或编译。
- pause 只暂停后续阶段，明确当前阶段仍可能结束；resume 不等于解决了根因。没有确认原进程停止，不释放资源锁或重启同设备任务。
- 存量 repair 只修改 PyNative，KBK 仍运行既有回归。修改前通过、修改后失败时先尽可能修复或隔离；确认由图模式公共机制限制且本轮难以修复，按算子 skill 记录根因、修复尝试、精确场景及修改前后证据后继续 review/PR，不因该项阻断。PyNative 必需验收必须通过，KBK 失败不计通过并在 PR/最终报告披露；普通缺陷、未归因及未运行不能借此放行，不擅自改造图模式公共机制。
- 开发 agent 只修改自己的 worktree，构建和 NPU 使用由调度器分配。需要手工使用主目录或设备时，先停止相关接单并确认资源空闲。
- 数据源和产物必须有匹配的输入指纹及可核验的回执；revision 用于防止旧 attempt 覆盖新任务状态，不能仅因材料变化使全部验收失效。保留方法/调用级覆盖、原始失败和未验证项，不用调度状态 done 代替精度证明。
- 发现公共机制缺口时先确认影响面。只有目标算子的核心调用路径无法实现或验收，才以 `shared_mechanism` 阻塞该任务。若仅特定 dtype、参数、layout、模式或原始对拍方法受影响，须记录精确条件和原始失败，保留其余用例的开发、编译、测试、review 与 PR 流程；延期用例不得计入通过。执行记录、PR 正文及最终用户报告逐项写明受影响用例、已验证核心路径和待补机制。环境与适配错误不能冒充公共机制延期。不自行合并多个 PR 进行编译。
- 验收和审核完成后默认发布正式 PR（`state=open`、`draft=false`）；已有本任务草稿转为正式并移除标题开头的 WIP/Draft 标记，回读状态未确认不得报告交付完成。仅用户明确要求预览时保留草稿，不计正式交付。
- PTA 对拍仓和 MindsporeOpTest 有修改时，分别基于各自测试仓创建或更新本算子测试 PR；两个仓都改则提交两个 PR。将真实链接及已验测试 SHA 写入实现材料 `delivery.test_prs`，由配套算子 skill 的共享生成器放在 MS 算子 PR 正文末尾；Issue 索引或共享测试分支提交不能代替测试 PR 和正文链接。未修改的仓记录沿用版本，不创建空 PR；主审核与发布后回读均核对关联。
- 每个算子完成开发和本轮必需验证后，主 Agent 按 [完成后的临时产物清理](references/owned-sessions.md#完成后的临时产物清理) 及时删除已无使用依赖的任务临时目录、冗余包/解包副本及 core dump，不等整批结束。保留原始验收证据、仍需发布/恢复/复验的完整产物和共享有效构建缓存；核对无运行进程或其他任务引用后再清理，在现有任务收尾报告记录释放空间及暂缓项。
- 最终报告任务、版本、PR、验收范围、等待原因与本轮 skill 复盘。只在已有任务授权范围内推进交付，不自动合并 PR。

- workflow-v2 下，优先使用 recover --dry-run 查看恢复位置；只重做受影响阶段。Issue/PR 发布错误不退回开发，审核超时续接原审核。实现问题才进入代码修复；未归因错误须有证据诊断，不能猜测。
- 仅 implementation_and_delivery 旧模式下，编译前在 needs_design_review 事件处审查 implementation-plan.json 和实际代码，使用 design-review 放行或退回；这由主 agent 完成，不要求用户逐算子批准。
- 数字从 acceptance-facts.json 和 skill 的 paired_results 获取；无细分结果时写未知，不从总检查数推导方法通过率。
- 纯分析和材料工作不占 NPU。诊断需求用 queue-probe 的宿主任务申请设备，观察结果送回原会话；不把探针退出 0 记为算子精度通过。
- 主 agent 临时接手先登记 takeover，结束后 return-takeover；源码变化回到受管检查/构建/测试，不将手动构建和测试冒充已登记的流水线结果。公共机制和集成验证建立明确任务及依赖，不在后台私自串行收尾。
- progress 与 events 区分实现审核、最终审核、依赖和资源等待。日志静默只提示检查进展，不能据此杀进程或释放槽。skill 复盘仍只提出建议；本轮用户明确授权的 skill 更新另行实施。

- 调度器版本升级先备份配置和数据库，在真实状态的副本上验证迁移与任务状态不变，再安装启用；不能仅用新建空库测试代替历史状态兼容验证。

- 使用 `test-definition.yaml` 和 `opdev.task_runner` 为新任务生成标准执行计划；已有有效 runner 不批量迁移。新准入 schema=2 先核对正确 MS 基线、真实加载来源及必需测试资产，再进入 develop。
- 只有业务实现/正常回归修改才退回 develop。test_framework/test_adapter、acceptance_validator 由主 agent 集中维护，再定向恢复原任务；不要让各算子会话重复修共享运行器。审核一次列全问题，事实与 SHA 由宿主生成，语义结论仍人工/agent 审查。
- execution-inputs.json 用于新任务的显式执行依赖；审计附件放 audit/review-materials，不能从审计目录执行测试。已知运行时产物保留原文和 SHA 后归档，不扩大源码 scope 或吞掉未知文件。历史报告不重标为升级后的执行证据。

- 新任务 material_schema=2：实现计划是业务判断唯一来源，宿主回执/acceptance-facts 是执行事实来源，主审批准是最终决定。停止要求重复填写 analysis/manual_review；日志按宿主原文索引逐根因判断；固定 PR 正文由宿主生成，不能手工转录数字。旧任务不批量重写。
- 验收 facts schema=2 只提供按类别的数量和单位，不相加为总精度数；没有单位的旧报告保持未知。检查结果按 code/section/failure_kind/repair_stage/preserve 集中修订，检查器无结构化输出时单独阻塞验收器。

- 以当前机器 review.primary_scope 为准；pr_issue_format 下主 Agent 只按算子 skill 检查 PR/Feature Issue 的模板、栏目、签名展示、中文正文、自检清单与关联。基于已有测试报告核对正文，不重复跑用例，不重复实现或根因审核；格式问题只退回 review。算子会话的代码复核、宿主编译/测试和证据来源门禁继续执行。源码或执行输入确实变化时由对应阶段补验，不为纯文案变更重编译、重跑测试。

## 完成检查

- [ ] 核对实际调度器和算子 skill 来源，目的机器输入已预检查。
- [ ] 只处理用户指定的任务、队列和授权范围。
- [ ] 检查阶段回执、真实产物与验收范围；明确等待、延期和未验证项。
- [ ] 每个已完成开发验证的算子均已清理无依赖临时产物；记录清理路径、释放空间及暂缓原因，验收证据和有效缓存保留。
- [ ] 迁移使用独立 state；升级先备份并验证真实历史状态副本，不将离线回归称为 A5 实测。
