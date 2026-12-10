# PTA 报告绑定与格式兼容

验收或正文生成提示报告格式、`jobs`、`report`、scope 错误时先读本文。按报告的实际来源绑定，不按文件名或汇总通过数猜测。

## 区分三种材料

| 材料 | 当前运行器产物 | 绑定位置 |
|---|---|---|
| 独立 PTA 基线 | `baseline` 的 `run_manifest.json.jobs`、实际 `runtime_methods`、各执行目录 `methods.jsonl` | `quality.acceptance.original_reports`；正文 `upstream_reports` 原样引用 |
| MS/PTA 映射对拍 | `run` 的 `run_manifest.json.files`、各文件 `*.jsonl`、参数化实例 `*.collection.json` | `quality.acceptance.raw_reports`；正文 `reports` 原样引用 |
| 汇总与本仓回归 | `*.result.json`、`summary.json`、`aggregate.json`、JUnit XML | 汇总用于诊断；本仓 JUnit 按用途绑定 `api_junit` / `native_junit`，不能代替 PTA 方法证据 |

当前 `files + upstream_sha256` 描述映射计划，不表示独立基线的 `jobs` 或逐方法 JSONL 被取消。`selected_tests` 是静态方法，不能替代收集后的参数化运行实例。将映射 manifest 绑到 original_reports 时，重新执行同范围 `baseline --scope-report <映射收集目录>`，引用其实际基线材料；不把 files 改名 jobs，不用 MS 观察结果伪造 PTA 原测。

## 引用方式

以下是结构示例。所有路径按任务根目录解析，可用相对路径；SHA256 必须取对应真实文件。raw_reports 的每个方法须有实际 `source / case / status / events`，目标调用、输入、dtype/shape、精度及异常契约仍按现有验收规则检查。

```json
{
  "raw_reports": [{
    "path": "records/paired/parity__test_example.py.jsonl",
    "sha256": "真实文件摘要",
    "format": "jsonl",
    "manifest": {"path": "records/paired/run_manifest.json", "sha256": "真实文件摘要"},
    "collection": {"path": "records/paired/parity__test_example.py.collection.json", "sha256": "真实文件摘要"}
  }],
  "original_reports": [{
    "path": "records/baseline/实际执行子目录/methods.jsonl",
    "sha256": "真实文件摘要",
    "format": "jsonl",
    "manifest": {"path": "records/baseline/run_manifest.json", "sha256": "真实文件摘要"}
  }]
}
```

原始基线引用必须带 manifest。映射引用需要校验 manifest 时可同时绑定实际 collection；参数化实例必须按 collection 的 `id / source_method / selected` 核对，不能由静态方法名推测。原测方法与对拍方法按 `(source, case)` 核对，源文件摘要必须一致。

兼容旧 JSONL；也接受保留真实逐方法明细的 JSON 数组、单条方法对象或 `{ "rows": [...] }`（其他数组字段用 `key` 指定，引用格式填 `json`）。这只是读取实际执行记录，不是把计数展开成用例。paired_results 的 JSON 导出文件名为映射端 `<逻辑文件名>.methods.json`、基线端 `methods.json`，同一位置只保留一种原始格式，避免两份来源歧义。

若框架显式提供版本化导出，当前读取器支持 `schema_version: 1`；`report_kind` 区分 `pta_baseline` 与 `pta_mapped`。基线改用 files 时必须同时声明这两个字段、保留真实 runtime_methods、独立执行记录和源文件摘要，且不能含映射观察器的 adapter_sha256。未知版本拒绝并提示，不静默猜测；现有无版本 jobs/JSONL 继续兼容，无须修改测试仓来生成新格式。

## 自有用例与 direct-case

`source_repo: parity` 表示测试仓自有场景。通过既有 registry/run 入口运行时，仍须保存实际收集、独立 PTA 基线和 MS/PTA 逐方法调用证据；正文会注明“测试仓自有对拍用例，不代表上游原始方法覆盖”。这不取消原测与映射的身份、来源及完整范围校验。

单独执行的 direct-case 若只有 summary/result，不足以完成本 skill 的 PTA 验收。将场景登记到现有运行器并复测，或让该执行入口记录真实的逐例双端调用、输入、比较和独立基线，再绑定原始文件。禁止按 summary 数字生成 passed 行、空 events、假方法名，或用 parity_direct 标签跳过证据要求。

## 失败提示与版本更新

- `acceptance scope not reviewed`：尚未完成范围及差异审查。先核对实际材料、归因和完整范围，再设置 reviewed；设置状态不能修复格式错误。
- `files is a mapped plan`：original_reports 误绑映射 manifest，改用独立 baseline 的材料。
- `aggregate/result summary is not method evidence`：提供真实 JSONL/方法 JSON，不将汇总数当方法数。
- `XML/JUnit is not PTA method evidence`：JUnit 放入对应 API/native 字段，补 PTA 原始方法记录。
- `different comparison scope: adapter_sha256` 或源文件摘要变化：修复前后框架或源码版本不同；冻结同一测试提交后复验受影响的 before/after，不能删除版本检查。

测试仓升级前核对实际入口和产物，不对所有任务硬编码某次提交。新任务记录实际测试仓 revision；已完成任务保留原材料。仅框架变化且 MS 产物仍对应待验代码时复用有效 wheel，重跑受影响测试，不作无关重编。

`run_complete` 仅证明汇总收齐，`status=completed` 也可能没有有效数值比较。方法通过率、数值比较数、异常契约、梯度比较分别统计，失败、skip、未命中和零比较保留；不得据此自动宣称 whole_suite_passed。

设备参数按运行器实际设备模型核对：已有 `ASCEND_RT_VISIBLE_DEVICES` 分配时传可见逻辑号（单卡通常为 `--devices 0`），不要再次传物理号。没有 mask 时才按实际物理设备选择；多卡按可见映射选择逻辑号，不固定写成 0。
