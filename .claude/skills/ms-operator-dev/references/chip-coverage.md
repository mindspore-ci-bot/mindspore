# 芯片分支覆盖

适用：原生 ATen / torch_npu 的芯片实现与验证范围。三方芯片范围在其流程中按上游接口与产物确定。

建档、首次编译前和交付时使用。任务 `chip` 是调度设备选择；`quality.chip_coverage` 才记录实现范围。原生新增和修复默认同时包含 A2、A5，实现目标为 `implementation_chips: ["A2", "A5"]`，并保留任务另已承诺的目标。用户明确限定单芯片时，在 exclusions 登记被排除芯片、原因和授权证据；当前机器型号不能替代用户范围授权。

**A2、A5 的相关算子业务实现必须在当前开发分支、本次开发任务中一次性完成。** 固定 PTA 源码存在对应的 A5 分支时，立即随本轮接入其路由、推导、输出处理及所需前反向，不能只写当前芯片能执行的代码，也不能以没有 A5 设备为由把实现留到换机补验。共用路径已等价时复用并证明等价，不为满足双芯片要求复制两套实现；PTA 本身不支持的芯片或参数按源码记录不支持，不补造能力。公共机制阻塞和精确延期仍按既有公共边界处理，缺少机器不构成代码实现延期的理由。

运行验证可分机器进行。当前机器完成可执行的测试，另一芯片由开发者后续切换机器补验；无运行证据的项标记 `source_only` 或 `not_run`，保留待测范围和精确源码版本，不能声称已实测通过。后续换机补的是测试，不是补写原本应在当前分支完成的芯片业务代码。

[已有 PR 跨芯片验证](existing-pr-validation.md) 保留原 PR 的实现目标，当前运行验收仅覆盖 A2、A5，本轮验证范围按任务指定的目标芯片单独记录；不把只在 A2 补验视作排除 A5 实现，也不强制重新开发 A5 分支。原机成功证据只适用于其源码和环境；新芯片结果及修复后的新提交证据分别核对。

## 源码核对

从固定 PTA 公开入口追到真实执行和反向，检查 SocVersion/Ascend950、IsAclnnOnly、接口存在性、dtype、空输入、随机状态推进等条件。记录共用路径和本算子相关芯片分支，不只看当前设备执行到的分支；不能由用例是否覆盖判断实现范围。PTA 委托的 helper、ATen Meta、随机/格式等公共依赖也要追到实际实现。

每个分支写清条件、PTA 源码、MS 对应方案和实现状态。共用路径已等价时填 existing 并引用 MS 源码；缺失的算子专用路由、输出描述和反向按 PTA 接入。芯片宏/型号判断不是目标，实际行为等价才是目标。修复仍只改 PyNative，KBK 只回归，不借 A5 扩展 KBK。

发现公共依赖时核实缺口与影响面，按 [公共边界](common-boundaries.md#公共机制缺口) 处理。没有硬件不等于公共机制缺口；公共机制未实现也不等于算子已经支持该场景。不能仅引用 PTA 的源码证明 MS 已实现。

## 唯一记录

普通任务填写 `quality.chip_coverage`；material_schema=2 可以写 `{from_plan: "chip_coverage"}`，由 implementation-plan.json 保存同名内容，不重复填。

```json
{
  "status": "reviewed",
  "implementation_chips": ["A2", "A5"],
  "validation_chips": ["A2"],
  "scope_basis": [{"path": "任务范围依据", "sha256": "实际摘要"}],
  "pta_entries": [{"path": "固定PTA入口源码", "sha256": "实际摘要"}],
  "exclusions": [],
  "branches": [{
    "id": "a5_forward",
    "chips": ["A5"],
    "condition": "填写源码中的真实路由条件及接口可用性条件",
    "pta_sources": [{"path": "固定PTA分支源码", "sha256": "实际摘要"}],
    "ms_plan": "填写MS对应的执行入口、ACLNN和必要前反向处理",
    "implementation": "implemented",
    "ms_sources": [{"path": "当前MS实现源码", "sha256": "实际摘要"}]
  }]
}
```

示例只展示单行结构；实际还须登记 A2、公共路径及相关反向分支，不能照抄路径、摘要或状态。字段如下：

- implementation_chips：本任务要交付的实现目标；validation_chips：本轮可实际验证的目标芯片子集，可以为空。A2 设备不能登记为 A5。
- scope_basis：任务或用户范围证据；pta_entries：已走读的固定 PTA 入口/分派源码，相关 helper 由各行 pta_sources 引用。
- branches：id 唯一；chips 表示适用目标；condition、pta_sources、ms_plan 必填。没有专门 A5 分支时，登记覆盖 A5 的 common 行，并证明 MS 共用路径等价。
- implementation：planned（尚未实现）、implemented（本轮接入）、existing（已有等价实现）、blocked（具体公共机制依赖）、excluded（用户明确排除）。implemented/existing 必须有 ms_sources。blocked 必须有 public_case 指向 task.public_mechanism_cases，填写 reason 并遵守主 skill 的停止/延期规则；excluded 必须有 reason 和 approval 证据。
- exclusions：整芯片排除，每项含 chip、reason、approval 证据。缺少机器不能自行当作用户批准排除。

支持矩阵仍是唯一的芯片 × dtype × 前反向能力表；每行新增 branches，列出其对应的分支 id。所有实现目标及已登记相关分支都须在矩阵中出现。supported 只能关联 implemented/existing；缺口和延期不报支持。任一芯片尚无运行证据时填 validation=source_only 或 not_run，说明原因；实现状态单独保留。运行结果仍由既有测试回执证明。

## 检查与人工审核

before-code 要求 A2、A5 实现目标、固定 PTA 分支及 MS 方案齐全，单芯片排除须有用户授权证据，允许 planned；behavior（首次编译前）不允许留下 planned 分支，包括当前机器无法运行的另一芯片分支。pre-push/delivered 继续核对源码摘要、目标/分支矩阵覆盖以及实际验证芯片；核心公共机制阻塞不能交付，个别场景延期照旧保留原失败和披露。源码实现已齐而另一芯片尚未实测时，按上述换机补验规则记录，不以缺少该芯片的测试结果要求延期代码接入。

检查只读文件和摘要，不编译、不初始化设备。它能发现缺行和无证据的状态，不能自动证明 PTA 分支枚举完备、源码等价或审批内容正确；主 agent 编译前仍要审查真实条件、前反向和公共 helper，最终核对 PR 的实现范围与实测范围。不得用补材料掩盖漏实现。

已有历史记录不批量重写，不重标历史通过；旧任务再次进入这些检查时显式补齐本任务记录，不从运行芯片推断实现范围，也不因规则更新重跑无关编译/测试。源码变化只重做受影响的执行证据。
