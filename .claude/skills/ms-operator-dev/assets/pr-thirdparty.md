$type_header

$kind

----

$change_header

### 1. $interface_title

$purpose

$api

### 2. 实现与支持范围

$implementation

### 3. 本 PR 后仍存在的行为差异

$differences

### 4. 文档

$documentation

----

$issue_header

Fixes #$issue

----

$test_header

### 1. 验证环境

$environment

### 2. 仓内测试来源

上游用例、必要参考实现及适配入口随本 PR 提交，补验使用本 PR 中的相同测试范围。

$test_sources

### 3. 测试结果

ATK 用例采用真实上游 PyTorch + torch_npu 与 MSAdapter 的同输入输出比较；非 ATK 用例沿用上游原测试的参考实现和判定标准。

对拍分母只包含真实上游成功且实际命中目标接口、具备可比较结果的用例。上游成功而 MSAdapter 失败或未完成的用例保留在分母中。

$results

各测试集按参数化 case 独立统计，N = 通过 + 失败 + 未完成。有效范围内跳过或阻塞的用例记入未完成；未实测填写“未验证”，语义不适用填写“不适用”。ATK 的上游成功指真实上游设备执行成功，独立 CPU reference 诊断不影响该分母。

$exclusions

### 4. 失败与未完成原因

$failures

CPU reference 诊断：$cpu_diagnostic

----

$checklist_header

$checklist
