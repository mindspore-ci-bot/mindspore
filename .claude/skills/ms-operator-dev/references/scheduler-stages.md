# 调度模式的阶段与恢复

仅在 [执行协议](execution-protocols.md) 已确定为原生 opdev 任务时阅读。本文维护宿主/agent 分工和恢复行为。

首次提交开发批次前，主 agent 按 [测试仓配置](test-repositories.md) 询问并确认 PTA 对拍仓、ATK 测试仓的路径，保存后由宿主显式传入；已有用户确认且有效的配置直接复用。handoff 包含配置来源、解析路径及冻结资产映射，子会话不自行搜索替换或重复询问用户。旧任务保留已有来源，切换路径时显式更新并复验受影响范围，不追改既有结果。

同一算子使用原会话。每轮根据 handoff 的当前阶段、有效结果和未完成项继续，不因失败重新分析整套算子，也不自行建立新会话。宿主负责提交、编译、测试和发布；执行位只在已有任务实际编译时接受另一算子。

| 阶段 | 修改范围 | 结束条件 |
|---|---|---|
| analyze | 建档、源码映射、准入和实现计划 | 来源与范围可追溯，未知实测明确保留 |
| develop | 声明范围内的算子业务、API 文档、正常回归；准备独立对拍配置 | 原失败对应的修复及原理明确，完成格式化，给出构建和测试计划 |
| triage | 当前失败的诊断和补充说明 | 事实、假设、验证、结论分开；给出应恢复的位置 |
| review | 基于已有证据整理 PR、Issue 和复盘 | 不修改源码、运行器、测试计划或冻结报告；数字引用宿主事实或 paired_results |

审核发现测试框架错误时报告 `test_adapter`；配置缺失报告 `test_assets`；来源错误报告 `runtime_origin`；纯材料问题报告 `review_material`。不要为了完成当前阶段偷偷修运行器再沿用旧结果。未知错误继续定位，不能猜成公共机制延期。

开发前建立 `implementation-plan.json`，字段为 pta_chain、ms_chain、changes、root_cause、verification、mechanisms、evidence。root_cause 使用 facts、hypotheses、verification、conclusion、unresolved；evidence 使用真实 path 和 sha256。新增算子的 facts 可为接口缺口和源码依据，不虚构原失败。analyze 建立 chip_coverage 的目标芯片和 PTA 分支清单，develop 完成 MS 对应实现；可将该项放在实现计划，通过 quality.chip_coverage.from_plan 引用。handoff 的 chip 是实测设备，不得代替实现目标。首次编译前由算子会话的独立 reviewer 按 [芯片分支覆盖](chip-coverage.md) 核查 A5 分支、MS 源码和公共依赖；不把缺少 A5 实机当作省略实现的理由。代码 reviewer 核查实现方向，变更后复核受影响部分。配置 primary_review_scope=pr_issue_format 时不等待主 agent 的设计审查；仅 implementation_and_delivery 旧模式保留该关卡。存量 repair 任务的 changes 仅覆盖 PyNative，verification 同时列出 PyNative 本次对齐与两种模式的存量回归。代码 reviewer 检查 KBK 分支未改，以及共享入口/推导/反向对 KBK 的间接影响；不得派发 KBK 语义对齐或为其新增实现。KBK 原有失败保留修改前后证据，不退回开发修图分支；新增回归先返回 PyNative/共享改动修复或隔离；确认为图模式公共机制限制且本轮难以修复时，按验收规则记录新增回归延期并继续 review/PR，PyNative 必需用例必须通过，其他无法隔离的情况询问开发者。

根因判断不能只引用崩溃附近的符号或修改后现象变化。保留原始触发输入，写出能够支持或否定假设的验证；候选修复没有消除同一失败时，将该假设标为未成立。不能用额外 cast、同步、换输入或避开分支作为证明。

`test-plan.json` 可增加 smoke 数组，使用与 runs 相同的 runner 格式，优先验证原失败、本轮分支、dtype/空输入/维度和关键反向。smoke 结果不替代完整验收、不重复加入最终通过数。runs 保留完整输入范围。使用 inputs 列出包装脚本之外的嵌套 runner 和配置文件，摘要、日志、产物都由宿主绑定版本。

无设备租约时不运行 NPU。需要诊断试验时准备包含 argv、cwd、inputs（path/sha256）、summary、timeout、requires_artifact 的探针计划，报告给主 agent 通过 queue-probe 入队；宿主申请设备执行，结果返回原会话。探针完成只表示观察已完成，不计验收通过。

implementation-plan.json、test-plan.json、build-evidence.json、work-progress.json 和探针计划均放在 handoff 指向的 task.json 同目录，不写入算子源码 worktree。每项实质进展更新 work-progress.json，保存已证实内容、证据、未成立/待验证假设和下一动作；不复制完整日志。超时后从该记录继续。材料与远端发布变化不要求重新开发；是否复用由宿主指纹与 skill 的保守检查决定，不能手改回执。

默认一个算子一个 commit。用户明确批准前置公共 commit 等例外时，由主 agent 通过 approve-commit-policy 记录精确前缀及授权说明；算子 agent 不得批准例外。默认约束不因此放宽。

## 任务材料与恢复成本

新任务优先使用宿主 `opdev.task_runner`：`test-definition.yaml` 只登记各类别的 pytest 节点或冻结测试仓已有 runner、参数、嵌套依赖和输出报告；宿主生成 `test-plan.json`、实际子进程来源及类别汇总。PTA 必须使用冻结比较运行器，不将原始 PTA pytest 通过冒充 MS/PTA 对拍。已有有效任务运行器保持原样，不因升级批量重写。专用探针只写必要的诊断业务，仍由宿主租约执行。

新建准入计划使用 schema=2，并登记 ms_baseline.artifact、同输入 reports（path/sha256）、runtime_report（path/sha256）及 required_assets。准入核对基线 commit、实际加载库与资产后才进入 develop；缺失资产不得变成通过。只读分析可以先进行，修复代码不得在缺少正确基线证据时反复进出 develop。

agent 负责实现判断、根因、支持范围、接口/文档及业务测试；宿主负责路径展开、摘要、运行来源、测试数字和发布回执。新证据可写 `{path: 实际文件, capture: true}`，由宿主 `python -m opdev.task_material capture --directory TASK_DIR` 一次性补 SHA；已有摘要不自动刷新，源文件变化必须重新审查证据。

只有实现或正常 MS 回归错误返回 develop。公共测试运行器用 test_framework/test_adapter，验收器用 acceptance_validator，资产用 test_assets，环境与来源用 environment/runtime_origin，文案用 review_material；共同缺陷由主 agent 协调共享修改，算子会话可直接在对应测试仓修复框架自身问题并按会话已确认的方式交付，无需另请授权；不在各算子复制规避方案。宿主更新实际执行输入和冻结资产后定向恢复原任务。triage 不修改运行器；review 只整理解释和发布材料。审核一次汇总所有问题，不逐项多次退回。

审计附件放 task/audit 或宿主 review-materials；不能从该目录运行测试代码。新任务可使用 execution-inputs.json（schema=1，files 为任务目录内相对文件清单），宿主会拒绝清单外的执行脚本。所有嵌套执行依赖仍需登记在测试 inputs。材料变化不重跑无关计算；输入/执行环境/计算代码变化按检查点保守失效。无新证据、无输入变化时不重复执行已失败的同一测试。

## 单一交付来源（material_schema=2）

新建 opdev 任务由宿主启用 workflow_contract.material_schema=2；旧任务不自动迁移。analysis 和 manual_review 不再是手工必填副本。实现判断保留在 implementation-plan.json 的 pta_chain、ms_chain、root_cause、api、backward、mechanisms、changes、verification、evidence。新增 api 字段记录 before（修复且签名变化时）、after、pytorch、official_documentation 和 differences；无签名变化时仍给出核对依据。

implementation-plan.delivery 只填写 functional_differences、remaining_differences 两段解释；实现说明直接读取 root_cause.conclusion，不再复写；接口判断已经在 api 中，不重复写。这里合计为接口、功能、实现和剩余差异四类业务判断。review 可以修订 delivery 解释、补充日志分组判断和 Issue，技术方案变化交代码 reviewer 复核。宿主调用 skill 的共享生成器生成 pr.md；禁止直接改生成的数字/模板。首次生成不会覆盖未经登记的旧草稿；原有草稿和远端人工修改必须先核对保留。

behavior_contract、chip_coverage、support_matrix、output_memory、documentation 如已在实现计划记录，quality 对应项可以仅写 {from_plan: 同名字段}。检查器直接读取唯一来源并执行原校验，不复制内容或用引用免除证据。执行来源、验收回执和公共机制延期继续使用宿主真实记录；代码复核由算子会话的独立 reviewer 完成；主 agent 在 pr_issue_format 模式只核对 PR/Issue 格式与内容组织，引用已有结果，不调设备、不重复运行用例。宿主仍校验必需验收和来源，缺证据不能发布；删除 manual_review 副本不表示自动通过。

日志采用 quality.logs.schema=2：宿主生成 log-index.json（原文件 SHA、分组与全部行号），agent 只对实际出现的每个 group.id 填一次 status、reason、impact、evidence；存在未归因影响必须如实披露。无错误组时宿主自动完成扫描记录。不同 dtype、shape、参数和 traceback 根因保持不同组，新增/变更日志重新核对，不能用旧分组掩盖新错误。

新任务在 test-definition/test-plan 每个类别声明 count_unit，编译前检查；PTA 使用 numeric_checks、target_checks 或 passed_methods。报告自带单位时必须与声明一致；旧 runner 未标单位时引用已冻结的类别声明，并保留原摘要不重写。宿主把 PTA 单位关联到验收记录，不要求 agent 再填一遍。
