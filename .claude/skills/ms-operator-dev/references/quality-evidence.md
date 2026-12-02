# 质量证据与收尾反馈

适用：原生协议的 quality 字段及校验。记录选择与职责见 [执行协议](execution-protocols.md#参考文档的单一职责)；本文只定义质量证据语义。

使用 `task.json` 的 `quality` 关联可核验证据。material_schema=2 允许业务字段直接引用 implementation-plan.json，不重复填写。执行来源、文件摘要和测试统计由宿主生成，人工只补实现判断与未归因问题。
字段的完整结构见 `scripts/quality_contracts.py` 的 `blank` 和校验函数。
证据引用统一为 `{"path": "相对任务目录的文件或绝对路径", "sha256": "实际摘要"}`；
引用内容变化后重新检查，不用“已核对”代替证据。
`check-*.json` 会在每次检查时重写，不得把它本身作为质量证据；引用原始命令日志、PTA 探针输出和测试报告。

| 字段 | 必填内容 |
|---|---|
| `behavior_contract` | `status: reviewed`；`cases` 只列本次实现/修复会改变的行为边界。每行包含 `feature`、`chip`、`input`、`validation`、`pta_result`、`pta_observation`、`ms_target`、`change`、`source` 和 `evidence`。同芯片实测填 `validation: runtime`、`pta_result: accepted/rejected` 并引用原始 PTA 运行输出；只有源码依据填 `validation: source_only`、`pta_result: unverified` 和 `reason`，不能写成运行通过。新增拒绝条件及负例测试必须有目标芯片同输入 PTA 实测；无法取得时列为待实测，不声称契约已验证。没有行为变化时说明原因并记录实际检查过的入口。 |
| `execution_modes` / `build_provenance` | 按 [执行证据](execution-evidence.md) 填写；检查模式回归/修改行为、原 build tree、生成源、变更探针及实际加载库的一致性。 |
| `chip_coverage` | 按 [芯片分支覆盖](chip-coverage.md) 分开记录实现/验证芯片，固定 PTA 共用/A5 路由及 MS 对应状态；首次编译前不能遗留 planned。 |
| `support_matrix` | `status: reviewed`；`rows` 每行含 chip、dtype、forward/backward（supported/unsupported/not_in_scope）、validation（runtime/source_only/not_run）、sources 和 branches（对应 chip_coverage 的分支 id）；目标芯片和相关分支不能缺行。实测行另有 tests，非实测行说明 reason。对照 PTA/CANN/MS 的能力后标测试覆盖，不根据已有用例推断所有能力。 |
| `output_memory` | reviewed 时记录 inference、allocation、write_type、size_update、copy_size 及 evidence；不适用须说明原因。类型/索引位宽/动态 shape 的改动必须检查整个描述链。 |
| `acceptance` | reviewed；kind 为 numerical、contract 或显式启用的 mixed_contract；raw_reports 引用原始 methods JSONL；whole_suite_passed 按原始状态填写。例外按方法逐项绑定条件、范围依据和错误签名，不能把适配阻塞纳入“通过”。 |
| `documentation` | 新增/接口变更必须 reviewed；skill 引用实际 ms-document 文件；english/chinese 覆盖任务列出的真实源文件。checks 中 source_format、dtype_support、bilingual、examples 分别 passed 并引用证据；build 独立记录 passed 或带原因的 not_run。无接口/文档变化才可有依据地 not_applicable。 |
| `logs` | reviewed；files 列出需要审阅的嵌套执行日志，工具还检查各验收命令的日志。旧格式按行核验；新 schema=2 由宿主生成所有 ERROR/Traceback 的原始位置及摘要，agent 按根因组填一次状态、reason、impact 和 evidence。 |
| `retrospective` | complete；events 包含 observed、category、action、verification、evidence。user_summary 写给用户看，涵盖失败、规则缺口/执行违反、已修正和未闭环项；最终回复必须给出。 |

## 验收例外

每项含 case（去掉 `__main__.` 前缀）、category、raw_status 和 evidence。

- `declared_unsupported` / `retained_difference`：basis_field 指向任务中明确的用户范围依据；condition 支持 dtype、phase、devices；error_signature 逐条匹配该方法中的失败事件。不能把新错误混进既有例外。
- `upstream_failure` / `upstream_skip`：baseline 引用原始 PTA methods JSONL 并核对同名方法；原始失败中的 MS 额外差异仍须独立分析。
- 未分类方法、适配阻塞和无法验证的新增差异不得作为范围验收通过。

个别场景受公共机制缺口影响时，记录精确输入、原始失败、独立复现、可执行的核心路径及后续依赖；继续验证不受影响的调用。延期项不能改为 skip、从原始报告删除或计入有效比较，也不能用一份部分通过报告声称完整验收。PTA 类别使用 `passed_with_deferred`，在 `quality.acceptance.exceptions` 中按方法填 `shared_mechanism_deferred`、`deferred_id`、输入条件和失败签名；检查器核对原始报告与 PR。存量 KBK 的已确认公共机制新增回归可按执行证据的限定例外登记：修改前成功、修改后失败，保留根因和修复尝试，PyNative 必需验收通过后继续 PR，不将 KBK 失败计为通过。导入、设备、测试适配或未归因失败仍阻断，不能借此分类放行。

数值验收从原始事件核对 passed、numerical_validation、dtype_check 和 shape_check，
并与 `tests.pta.effective_checks` 对照。完整套件通过、授权范围通过和数值比较数分别报告。
方法状态为 passed 时，内部 `excluded_out` 仅在事件真实包含 `kwargs.out` 且原因明确为 out 范围排除时接受；它不计有效比较。out 排除数量和调用覆盖从原事件派生；显式填写时须与派生值一致，并保留 scope_note，分别报告原方法结果与调用覆盖。其他内部失败仍拒绝，不能借出参豁免掩盖。未初始化输出使用 `kind: contract` 和元数据/写入后检查，不声明数值精度通过。

## 异常、日志与反馈

异步负例使用 [验收规则](acceptance.md#异步异常验收) 中的显式 synchronize，
放在 raises 内调用之后；不要以 asnumpy/numpy/item/cpu 的数据读取替代。

日志 finding 状态为 explained、expected_exception 或 unresolved_reported。
不得把退出码零或数值断言成功写成所有运行异常已解决。
unresolved_reported 必须给出不确定性/影响说明，其 report_token 必须出现在 PR 中，
并在最终反馈披露；状态记录不代表根因已定位，也不自动证明不影响算子。
若已确认影响本轮 PyNative 正确性，回到修复流程，不能靠声明未解决而交付。KBK 已诊断的图模式公共机制新增回归仅按验收规则的限定例外延期，原始错误仍保留在日志和 PR 中；其他模式/场景不因该例外自动放行。

检查失败必须阻断依赖动作。只读诊断可以继续，但不能把失败检查与提交/发布
无条件串在同一批次；使用检查返回码或 `subprocess.run(..., check=True)` 传播失败。

这些检查不能自动证明矩阵完整或人工判断正确；agent 仍须核实真实绑定、执行分支、
证据含义和输入依赖是否充分。对 skill 的建议需用户授权后才实施。

## 验收计数单位

新记录显式填写 quality.acceptance.count_unit：numeric_checks 仅统计有效范围的非空数值；target_checks 额外计合法空输出的 dtype/shape 元数据；passed_methods 按实际通过方法统计。单位必须与宿主类别报告一致，不由总数猜测。未标单位的历史记录按原数值口径兼容，不静默改写历史报告。

空输出须两侧实际 shape 相等且含零、dtype 相等、比较 passed，numerical_validation=false 且 validation_limit=empty_output；不计数值精度。原 PTA 失败方法内已执行的对拍为 supplemental 单列，不混入新口径的有效方法/检查数。只接受冻结观察器可核验的 excluded_out，不隐藏 mismatch/blocked，不改变 paired_results 的方法分母。旧冻结异常记录未携带 exception_source 时，仅识别已核对的 source-assertion 格式，并验证异常类型、阶段、目标公开入口和消息约束。

## 聚合检查结果

pre-push 一次收集各质量部分的问题，报告包含稳定 code、section、failure_kind、repair_stage、preserve。格式或解释缺项仅修审核材料；实际库/来源错误进入对应测试恢复；未知数值或日志错误继续归因，不能按文案缺项放行。检查器异常且没有结构化报告按 acceptance_validator 阻塞，不让算子 agent 猜测修源码。成功部分的结果仅供定位；有任一失败仍禁止发布。

新 acceptance-facts schema=2 不提供跨类别总检查数。类别必须保留数量与 count_unit；数值、元数据、异常、梯度和有效方法分开。旧报告未标单位保持 legacy_unspecified，不因类别名推断单位，也不重写历史报告。

新任务在 test-definition/test-plan 每个类别声明 count_unit，编译前检查；PTA 使用 numeric_checks、target_checks 或 passed_methods。报告自带单位时必须与声明一致；旧 runner 未标单位时引用已冻结的类别声明，并保留原摘要不重写。宿主把 PTA 单位关联到验收记录，不要求 agent 再填一遍。


## 固定 PR 正文的 case 来源

完整逐阶段数值与异常契约继续按本文保存，正文按 [固定模板](pr-template.md) 只显示 case 通过率及失败原因。原生 PTA 的完整原始 JSONL 和 manifest 引用冻结在 `quality.acceptance.original_reports`，完整映射报告沿用 raw_reports；正文不得另选上游状态或只选通过文件。ATK 使用逐例 canonical rows 时，上游来源冻结在 original_atk_reports；无逐例报告的完整全通过原日志可作为双端执行证据。API 原始 rows 和外层 JUnit 通过 verification 关联、去重，不能把外层核心复跑当新场景。字段见 [材料协议](pr-materials.md)。这些字段只引用原始文件，不手抄计数，也不改写旧报告。


## 优化器混合契约

优化器原测同时包含构造器元数据、源 assertRaises 异常契约和真实 step 时，使用
`kind: mixed_contract`、`count_unit: passed_methods`、`target_public_only: true`。
原始状态保留 passed/metadata_only，不把构造器包装成数值通过。
构造器事件须记录 optimizer 公开入口、constructor 阶段、真实递归 contract_checks；
负例须保留源断言标识、预期类型、实际异常继承链、消息和同入口 constructor 拒绝记录。
step 的 comparisons 明确标记 `optimizer_stage: before_step/after_step`，只有 after_step
参数和状态输出进入数值统计。Tensor 学习率等构造超参数只计契约；CPU reference 与
NPU reference 仍按原始 reference_device 分开披露。缺调用、缺比较、错误阶段、未分类失败
继续阻断，混合契约不提供延期或跳过必验范围的豁免。
