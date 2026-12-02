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

### 2. 测试结果

对拍分母只包含相同芯片、测试版本和输入范围下，真实上游成功且实际命中目标接口的用例。上游成功而 MindSpore 失败或未完成的用例保留在分母中。

$results

各测试集独立统计，N = 通过 + 失败 + 未完成。PTA 按方法、MindsporeOpTest 按场景、MS 原生回归按参数化实例、公开 API 按场景统计。有效范围内跳过或阻塞的用例记入未完成；未实测填写“未验证”，语义不适用填写“不适用”。

$exclusions

### 3. 失败与未完成原因

$failures

----

$checklist_header

$checklist

### 对拍测试仓 PR

$test_prs
