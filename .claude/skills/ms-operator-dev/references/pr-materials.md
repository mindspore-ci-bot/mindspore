# 固定 PR 材料字段

两份 [实际模板](pr-template.md) 共用 `scripts/pr_description.py`。复用现有业务材料 JSON，在 `delivery.description` 填本节字段；原始验收报告不变，不另维护手写计数表。`description.schema` 为 1，`route` 为 `native` 或 `thirdparty`。`checklist` 按目标仓真实项目名称填写布尔值；未填写项目保持未勾选，不新增或改写清单。

## 业务字段

所有表格字段必须完整且不加自定义键；值是一段数据，不含换行、章节、占位符或重复的总结段。签名字段是字符串列表，每项为完整 Python 公开签名，禁止 scalar|scalars|other 一类伪签名。

| 字段 | 原生 | 三方 |
|---|---|---|
| purpose | 一句话说明新增功能或修复触发条件 | 同左 |
| api | MindSpore 接口、上游接口、上游依据、返回值、原地行为 | 三方库、上游依据、上游接口、MSAdapter 接口、导入方式、返回值、原地行为 |
| implementation | 主要计算路径、A2、A5、PyNative、KBK（图模式）、一阶反向、高阶反向、代码依赖 | 主要计算路径、必需依赖、A2、A5、代码依赖 |
| differences | 剩余产品行为差异数组；无则空数组 | 同左 |
| documentation | 英文文档、中文文档、文档检查、接口评审、Doc 仓同步 | 同左 |
| environment | MindSpore、PyTorch、torch_npu、CANN、Driver、A2 实际芯片、A5 实际芯片 | MindSpore / MSAdapter、上游三方库、PyTorch、torch_npu、三方原生算子包、CANN、Driver、ATK 运行时、A2 实际芯片、A5 实际芯片 |
| test_sources | 不填写，测试来源从末尾测试 PR 查找 | 测试形式、上游用例及必要参考实现、MSAdapter 测试入口、MSAdapter 自有回归、执行命令、比较标准 |
| cpu_diagnostic | 不填写 | 未执行、不涉及，或已执行的原始诊断通过率/失败原因；不影响 ATK 双端分母 |

修复任务的 api 额外填写“修改前接口”；签名未变可填“无”。上游依据填写实际包名和发布版本，可附对应文档链接；源码 commit、工作树和完整测试 SHA 保留在内部执行记录。

`differences` 每项为 `id / condition / upstream / current / reason`，编号为 D1、D2 等。它只说明本 PR 后仍存在的产品行为差异；不在此填写测试框架、环境或已修复问题。

## 原始 case 来源与结果行

`results` 是固定行数组，每个 A2/A5 × 测试集恰好一行。原生测试集为“PTA 对拍、MindsporeOpTest、MS 原生回归、公开 API”；三方为“上游用例对拍、MSAdapter 原生回归、公开接口与依赖检查”。

每行包含 `chip / suite / state`，state 只能为“已执行、未验证、不适用”。未验证/不适用必须填写 `reason`，不能同时放已执行 reports 来隐藏结果。

已执行行填写 `reports` 原始被测端报告引用数组；对拍行另填 `upstream_reports` 原始真实上游报告数组。每个引用包含 `path / sha256 / format`：

| format | 原始内容与统计方式 |
|---|---|
| json | 原始逐例数组，或对象中的 rows 数组；其他数组字段用 key 显式指定。每项至少包含 case、status |
| jsonl | 原始逐方法 JSONL；用 source + case 联合标识，去除 __main__. 前缀 |
| api | 原始 API rows 场景清单，另用 verification 引用原始 JUnit；外层核心复跑不重复计数，JUnit 中缺失于清单的失败/未完成 case 仍补入，已存在的失败只计一次 |
| junit | 原始 JUnit，按 classname + name 识别参数化实例；收集错误不能解释为空通过 |
| atk_log | 仅支持原运行器逐例打印的全通过日志。每个 ✓ id 对应一个场景；存在失败时必须提供独立的上游和被测端逐例记录，不能猜哪一端失败 |

在验收阶段将完整原始 PTA 报告引用冻结到 `quality.acceptance.original_reports`，正文材料只能原样引用，不能临时换上游状态文件。完整映射范围由 `quality.acceptance.raw_reports` 冻结，不能只挑通过文件。其他类别必须使用已绑定 canonical result_report 的原始逐例叶子报告；API 的 api_junit 作为 verification 绑定，不作为第二份通过场景计数。

原生 PTA 的上游逐方法 JSONL/JSON 引用必须带 `manifest: {path, sha256}`，指向该轮原始 run_manifest.json。源文件哈希须与映射报告 upstream_sha256 一致，不能混合旧用例基线和新测试版本。报告角色、参数化 collection 和 direct-case 处理见 [PTA 报告材料](pta-report-evidence.md)。

ATK 有已绑定逐例 canonical rows 时，以该完整清单计数，上游逐例报告冻结在 `quality.acceptance.original_atk_reports`；没有逐例清单时才读取原执行日志，且仅完整、零失败、零 skip 的日志可同时证明两端成功。失败日志须补独立逐例报告，不能裁剪日志或凭数字推测哪端失败。

原生生成还校验 suite 对应的 reports 来自当前任务已绑定的结果报告、原始验收报告或真实执行日志，已执行行芯片须属于已验芯片，展示版本/芯片型号与执行 context 一致。不允许用任意新写的 passed JSON 替代失败报告，或把必验结果标成未验证/不适用。

同一测试集引用不同独立入口时可用 `namespace` 区分来源，两端须一致；同一原始文件不允许靠 namespace、key 或 format 重复引用。相同 case 的复跑不再加入 reports。原生 PTA JSONL 带 events 时填写 `target` 为完整 MS 公开入口，复用已有调用级验证，检查实际入口和有效比较。

生成器按两端相同的 case/source 身份集合建立分母，只使用上游成功集合；被测端 no_target_call 不能自行缩分母。只有上游原始覆盖记录显式 `target_called: false` 才能排除未命中项。结果状态不认识、范围不一致或来源摘要变化时停止生成，不能手改数字绕过。

原始报告状态 passed、metadata_only、declared_unsupported、matched_contract 计契约通过；failed、failure、error、parity_failure、deferred_mismatch 计失败；跳过、阻塞、进程失败、未执行等计未完成。异常契约通过仍不是数值精度通过，完整证据继续按原验收规则保存。

## 失败原因

每个已执行行用 `issues` 填同根因分组，每组为：

```json
{
  "cases": ["原始 source::case 身份"],
  "category": "产品",
  "condition": "精确输入条件",
  "reason": "见 D1",
  "resolution": "待修复"
}
```

分类只用产品、测试框架、上游、环境。分组不得混合失败和未完成，也不能重复、遗漏或引用通过 case。数量由 cases 计算，禁止手填通过率或数量。

## 测试仓关联

原生继续在 `delivery.test_prs.pta/atk` 中保存真实 `url` 和完整已验 `commit`；正文只输出 URL，两仓无修改的行固定写“无修改”。三方测试随本 PR 提交，不填该字段，不生成外部测试仓 PR 表。

## 生成入口

原生独立任务保持已有 `operator_task.py render --task ... --materials ...` 和 publish 门禁；旧长段落材料须先迁移到上述字段。仅材料或模板变化时复用有效构建和测试，不重复跑精度。

三方只生成正文，不调用原生 init/check/publish：

```bash
python "$MS_SKILL_ROOT/scripts/pr_description.py" \
  --materials "$pr_materials" \
  --repository-template "$actual_repository_pr_template" \
  --issue "$actual_issue_number" --mode new \
  --output "$pr_body"
```

保存输出正文和 `.sources.json`。真实仓库外层模板和自检清单仍是输入；源码/报告/模板变化后重新生成，不能把旧正文当作已验新版本。三方验收和发布继续按原有人工协议，不把能生成正文声称为支持完整原生任务工具。
