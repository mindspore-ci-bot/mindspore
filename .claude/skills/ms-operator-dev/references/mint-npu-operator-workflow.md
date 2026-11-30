# mint.npu 接入差异

用于 `torch_npu.npu_xxx` → `mindspore.mint.npu.npu_xxx`。先按 [原生公共流程](native-operator-workflow.md) 确定新增/修复、芯片/模式、测试和执行协议；本文只补充自定义接口的导出与实现差异。独立三方库从主入口进入三方流程。

## 分支与公开契约

检查目标 checkout 的 `mint/npu/__init__.py`、`mint/__init__.py`、目标 op_def 和导出。已有模块就增量接入；缺少基础模块时记录分支依赖，按会话授权处理，不复制整个历史 PR 或更换公开命名空间绕过依赖。

沿固定版本 `torch_npu` 公开入口 → 实际 Python 绑定/schema → op-plugin 前反向与 derivatives 核对契约，见 [源码映射](source-mapping.md#pta-自定义算子)。保留 `npu_` 名称，记录真实关键字、默认值、转换、输出结构/可微性和所需梯度。schema 的名字可能与 Python 绑定不同，必须核验实际调用。

## 原生接入链路

```text
mint.__init__ 引入 npu 模块
  → mint.npu.npu_xxx 与 __all__
  → 本算子 op_def 生成的 Primitive / PyBoost 绑定
  → infer、输出分配、Ascend 执行 → ACLNN
  → 本算子 bprop → 所需反向 Primitive / infer / ACLNN
```

| 接入项 | 位置或依据 |
|---|---|
| 模块与公开导出 | `mindspore/python/mindspore/mint/__init__.py`、`mint/npu/__init__.py` |
| 定义、推导、执行与梯度 | 复用 [原生源码映射](source-mapping.md#ms-pynative)，建立本算子业务链路 |
| 单一签名 | 可用薄包装调用本次定义生成的 Primitive；不转调已有同功能 ops 业务实现 |
| 重载 | 先做 [重载前置检查](new-api-contract.md#重载接入前置检查)，复用现有生成解析 |
| 文档与测试 | 使用完整 `mint.npu.npu_xxx` 公开名；具体文件布局见 [文档规则](api-documentation.md) |

核对 `function.disable` 等字段在目标生成器中的真实作用；自动函数导出和内部 Primitive 生成不是同一件事。选择结构化生成、普通 ACLNN 生成或 customize 依据现有能力，不要求所有接口都手写 customize，也不直接改生成产物。

推导/分配/stream/workspace 与执行复用 MS 机制；标量真实取值、前反向参数重排、梯度 dtype、不可导输出和保存值释放分别对齐上游。薄包装中的 detach/cast 等必须有该算子的语义依据，不能用后处理补偿错误。不为原生链路增加三方 `_ms_ops.so` 或运行时 JIT。

反向范围以固定 PTA 的 derivatives YAML 和实际实现为准，不因缺少反向用例自行省略。这里的 `torch_npu` 自定义接口落地为 MS 原生 Primitive/bprop，不等同于 MS 自定义反向节点；梯度 dtype 在本算子 bprop 中通过已有 Cast helper 保证，相同类型由 helper 直接返回，不能假定 AutoCastAndReduce 会强制处理。具体职责和保存规则见 [反向映射](source-mapping.md#反向映射及已核对例子)。

需要具体代码对照时读取 [!93451 RMSNorm 案例](cases/mint-npu-rms-norm.md)。案例版本、参数转换和验收范围只描述当时实现，不视为当前分支已合入或后续任务已验收。

## 公开接口验收

复用原生 [验收流程](acceptance.md)，额外确认：

- `from mindspore import mint; mint.npu.npu_xxx` 与 `from mindspore.mint.npu import npu_xxx` 指向同一公开函数，`__all__` 正确；内部 Primitive 调用不能代替公开验收。
- 真实的位置/关键字调用、默认值、转换及拒绝行为符合目标版本，`inspect.signature` 只作辅助。
- 所有返回值与所需梯度的结构、dtype、数值和可微性正确；辅助输出及高阶能力单独验证，异常一致不计数值通过。

其余构建、芯片/模式、文档、lint 和交付按原生流程对应阶段执行。MSAdapter 的 `torch_npu` 转发属于另一个接口层，未实施时不能因 mint.npu 已支持就宣称转发已经接入。
