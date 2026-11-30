# 执行证据与检查成本

适用：原生协议的模式与构建产物字段。记录选择见 [执行协议](execution-protocols.md)；本文维护机器可核验结构及检查成本。

此处补充 quality 的两个强制字段；不再建第二份任务表。`pre-push/delivered` 都检查，旧任务缺字段会阻断，不能从旧版本“通过”自动推导。

## 执行模式

`before-code` 先检查模式计划，允许 status=planned、报告尚未生成；发布前要求 `quality.execution_modes.status=reviewed` 并校验真实报告。rows 必须恰有 PyNative、KBK 两行。每行填写：

- `previously_supported`：明确布尔值；`basis` 引用真实的基线测试或注册/源码核查证据。
- `requirements`：每项含唯一 id、covers、report 和 selector。covers 可包含 regression（既有回归）和 changed_behavior（本次变更）；同一测试确实兼顾两者可同时标记。
- 不要求执行的模式用 reason 说明；新增接口不自动要求 KBK。确有要求时填 required=true。

存量原支持的 PyNative 必须同时有 regression、changed_behavior 的有效证据。存量 KBK 只要求 regression，不要求 changed_behavior；不得为满足材料字段而新增 KBK 对齐实现或把普通回归伪标为本次变更。KBK 仍须实际执行既有单算子用例；已核实的原有失败按验收规则保留基线和修改后证据，不能填为 passed。存量 KBK 新增回归若确由图模式公共机制限制、已尝试修复且本轮难修复，可按下述字段登记延期并继续创建 PR，PyNative 必需验收仍必须通过。新算子的模式要求仍按任务范围确定。PyNative 是本 skill 的默认要求。selector 只读取已有报告，不运行测试：

```json
{
  "id": "half-forward",
  "covers": ["changed_behavior"],
  "report": {"path": "direct.json", "sha256": "实际文件摘要"},
  "selector": {"kind": "rows", "input": {"dtype": "float16"}}
}
```

rows 报告沿用定向对拍结构 `{"rows":[{"mode":"KBK","input":{...},"status":"passed","comparisons":[...]}]}`；按 mode + 完整 input 精确选中一项。JUnit 使用 `{"kind":"junit","classname":"完整类名","name":"含参数化ID的完整方法名"}`，只认可唯一、无 failure/error/skipped 的 testcase。记录真实 ms_backend/O0 配置的命令与输入依赖；JUnit 的参数名本身不能证明实际执行后端。

完整性仍需人工核对：检查器无法仅从任意测试名称判断所有修改分支是否穷尽。不得挑一个未触及修改的普通 FP32 用例填成 changed_behavior。

### KBK 公共机制新增回归延期

复用现有 `public_mechanism_status=scoped_deferred` 和 `public_mechanism_cases`，不另建任务表。该项增加 `classification: kbk_public_mechanism_regression`，`condition.mode` 必须为 `KBK`，填写 `root_cause`、`repair_attempts`，并沿用 mechanism/reason/impact/unaffected_core_path/evidence 记录公共机制位置、修复/隔离尝试、难修原因、影响和 PyNative 核心路径证据。

复用 `quality.acceptance.native_baseline`、`native_junit`、`native_unaffected_junit`、`native_deferred` 保留同范围修改前后报告及基线真实产物来源。基线必须是未修改 base，延期项修改前通过、修改后仍为 failure/error，不能使用 skipped 或把失败改为 passed。对应 KBK requirements 引用原始失败 JUnit 和精确 selector，并增加同一 `deferred_id`；PyNative requirement 不接受该例外。正常通过项继续计数，延期失败单列，`whole_suite_passed=false`。

共享正文生成器在 KBK 行及公共机制延期项展示剩余失败、根因、尝试和原因。既有失败的原有规则保持不变；未运行、未归因或普通算子实现错误不能借此放行。

## 构建产物

`quality.build_provenance` 记录：

- status=reviewed，source_tree 为真正执行成功的原始 build receipt 的 tree。复用 build 时引用原 tree，不篡改为新提交的 tree。
- inputs：本次修改涉及的实际构建输入引用。
- generation=required/not_applicable；涉及生成/合并单元时 generated 引用真实生成文件，否则用 reason 说明。
- artifacts：受影响且实际加载的 so 引用；不默认哈希整个安装包。
- runtime_reports：实际测试进程记录的 loaded_artifacts JSON；路径和摘要必须覆盖 artifacts，混合版本会阻断。
- probes：每项含 file 引用、contains/absent 字符串和 reason，说明变更进入合并源或目标行为的证据。不能仅哈希一个错误旧文件后声称有效。

在已有测试进程加载目标库后调用，不另外启动一遍框架：

```python
from runtime_artifacts import capture
capture(runtime_report_path, affected_library_paths)
```

将 skill scripts 加到该测试进程的 sys.path。capture 只用标准库读取 `/proc/self/maps`，拒绝未映射路径，按块哈希指定库；它不导入 MS/PTA、不初始化设备。将报告添加到该验收命令的 inputs/输入指纹，source 与运行 receipt 一并核对。

probes 限16MiB以内的源文件、摘录或定向运行报告，不反复扫描大二进制字符串。摘录必须同时保存真实生成文件的摘要，reason 写明目标语义。检查器核对引用和声明，并不自动证明字符串具有语义充分性。

## 性能边界

- 静态检查只读现有文件，禁止自动编译、初始化设备、重跑算子或执行 task 中的探针命令。
- 同一进程按路径、inode、size、mtime_ns、ctime_ns 复用摘要，流式读取文件；不持久缓存“上次成功”结论。文件变化立即失效，读取期间变化报错。
- 本地缺项先失败，跳过远端查询；本地全部通过后才按原规则实时核验 Issue/PR。最终远端检查不使用旧快照冒充实时状态。
- 测试/配置变化仅允许复用 build；纯文档或可证明的非执行变化按现有 reuse 规则处理。算子可执行变化仍需受影响范围的构建和验收，不能为省时复用旧结论。
- 在任务构建 checkout 内复用配置和目标文件；独立 worktree 可以共享 ccache，但不能共享可变 build/output。仅在配置或生成输入变化、切换源码使合并源失效时刷新相应阶段，不默认 clean。`build.sh -i` 不能代替必要的配置/合并源刷新。
- 测试框架同时输出 raw 方法状态和 call_coverage，排除调用不计覆盖。raw passed 不能覆盖 cumsum_ 等未映射子调用；调用归属需审查，不据此自动宣称该公开接口缺失。
