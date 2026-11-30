# API 对齐与 device 审查

适用：原生 mint / mint.npu 的 API 契约与生成解析。三方参数契约在其 [范围与上游依据](thirdparty-operator-workflow.md#范围与上游依据) 中维护。

新增 API 开发和存量 mint 接口对齐前必读。以任务指定版本的 PyTorch 公开接口为目标；NPU 自定义接口以 torch_npu 的公开入口为目标，不把 ATen 内部 schema 当作 Python 签名。核对公开包装、类型声明、参数解析与实际调用，不能只复制文档或 `inspect.signature`。

`torch_npu.npu_xxx` 的 MS 公开入口为 `mindspore.mint.npu.npu_xxx`，具体导出与原生链路见 [mint.npu 接入流程](mint-npu-operator-workflow.md)。核对 `from mindspore import mint` 和 `from mindspore.mint.npu import npu_xxx` 两种调用入口；不能只检查内部 Primitive。上游 schema 的 `self` 可能在 Python 绑定中变为 `input`，以固定版本的真实关键字调用验证。

## 参数对齐规则

- `out=`、`requires_grad=`、`layout=` 可以暂不新增。不要求在签名中保留无效占位，也不能接受任意值后忽略。
- 其余参数按目标公开接口的名称、相对顺序、默认值、可省略/显式 None、位置/仅关键字传参及重载语义接入。去掉三个豁免参数后，不改变剩余参数的顺序；Python 可变参数与 ATen 的列表参数要区分。
- MS 已有对应能力的参数必须支持；`device`、`dtype`、`pin_memory`、`memory_format`、`generator` 等不能因为不进入 ACLNN 实参就漏掉。需要类型映射时使用 MS 对应对象，不引入 PyTorch 运行时依赖；核实类型转换不会丢失语义。
- 在任务事实表逐项列出目标参数、MS 表达、支持状态与理由。未支持项不能静默删除、吞参数或用固定默认行为冒充支持。确认需要扩展公共解析、设备、布局、随机数等机制时，执行 SKILL.md 的停止规则。
- 本规则同时用于存量和新增 API。存量 mint 不要求向后兼容：以对应 PyTorch 公开契约为目标，允许调整原名称、顺序、默认值、位置/关键字约束和重载；不为旧差异增加兼容分支。暂不新增三个豁免参数不等于要求删除目标接口和 MS 已支持的参数。接口变更在 PR 中逐项说明，并同步中英文文档。

## 参数状态与类型转换

对本次新增或改变的非豁免参数，分别核查省略、普通合法值、显式 `None`、非法类型及位置/关键字调用；按参数本身语义选取样本，不机械给所有参数传相同值。必填、可省略、允许 `None` 和有默认值是独立事实，不能由一个默认调用成功推断全部支持。

- bool 分配选项须区分 `False`、`True`、`None` 与整数等非法类型；先实测 PTA 对应设备分支，不能统一归一化为 bool，或假定所有工厂的 pinned 行为相同。
- `dtype` / `device` 等参数核对真实输出属性和分配分支；`generator` 使用真实非默认对象并检查连续调用及状态，不只验证默认实例。非法对象应在解引用内部属性前按目标契约拒绝。
- 涉及标量与 Tensor 转换时，按 PTA 真实入口区分零维、单元素和非标量输入；不能随意增加宽泛 `type_cast: tensor`，让本应在重载匹配时拒绝的输入落入后端并产生另一类异常。

生成与 C++ 转换能力的核对见 [编译前检查](build.md#编译前生成与类型链检查)。某个值在测试适配层被删除/转换后的通过，不能证明公开参数已接入；缺少公共类型能力也不因此授权算子任务修改公共机制。

## 重载接入前置检查

新增或修改重载时，**提出方案前**先完成以下核查，不能先定 Primitive 数量或先写 Python 分派，再倒推配置：

1. 沿目标版本公开 API → 参数解析 → ATen/NPU schema → PTA C++ 实现列清实际重载，区分省略参数、显式 None、参数个数、类型、关键字与匹配优先级。公开入口和内部 schema 分别记录。
2. 沿目标 MS checkout 的 Tensor/mint 入口 → `ops/api_def` → `ops/op_def` → 生成的 `PythonArgParser`、PyBoost 分派及图前端映射，核对现有能力与真实接入状态。参考 `api_def/max.yaml` 或 `add.yaml` 的多候选配置；源码定位见 [源码映射](source-mapping.md#ms-pynative)。不能因当前接口还是手写包装，就判定框架不支持重载。
3. 在已有任务事实表或方案中写清每种公开调用对应的 PTA schema、MS API/OpDef、最终执行分支与依据，不另建重复材料。尚未证明配置能正确区分这些调用时，不进入重载实现，也不把“已有重载机制”当作该接口已接入的证据。

已有 `api_def + op_def + 生成参数解析` 能表达目标重载时，必须使用该机制；不得另写 `*args/**kwargs` 解析、用手工判断参数个数/类型或哨兵开关替代已有生成解析。生成的薄转发包装不属于手写解析，也不直接修改生成产物。确有表达缺口时，给出具体调用反例、现有配置和失败位置，按已授权范围及 [公共边界](common-boundaries.md#公共机制缺口) 处理，不先扩展公共解析器或生成器。

重载数、Primitive 数和计算实现数不是同一概念。MS 现有重载通常通过一个 API 的多个 `op_yaml` 候选选择对应 Primitive；这与 PTA 一个公开入口对应多个 ATen schema 的结构可以映射。先证明语义与匹配关系，再决定是否新增 OpDef/Primitive；不能为了凑数量复制算子，也不能为了强行合成一个 Primitive 而抹掉重载语义。不同重载的 C++ 业务相同时共享实现。

例如 `random_()`、`random_(to)`、`random_(from, to)` 必须分别识别，最后一种允许 `to=None`；不能先统一补成 `from=0, to=None` 后再判断调用了哪种重载。核对默认参数与可空参数是否会造成候选误匹配，并从公开 API 验证合法、非法及歧义调用，不只直接调用 Primitive。核查图前端不代表扩大 KBK 开发范围，仍遵守本任务的执行模式边界。

## mint.empty 的 device 接入参考

以下为当前源码的关键路径；换分支后重新核对。`empty` 是设备选择模板，不是全部 PyTorch 参数已经对齐的证明，例如不能由此豁免其他新 API 的 `memory_format`。

```text
mint.empty
  → ops.functional_overload.empty → _c_expression._empty_instance
  → EmptyFunctional::Call：PythonArgParser，device 字符串转枚举
  → PyboostEmptyOp → PyboostEmptyOpExec
  → kernel::pyboost::empty（composite）
  → GetDeviceName(nullptr, device)
      meta       → CreateMetaOutputTensor → 返回
      CPU/Ascend → GetDeviceContext → PrepareOpOutputs
                   → DispatchRun → MallocOpOutputs
```

### 1. API 配置与参数转换

`mindspore/ops/api_def/empty.yaml` 配置 `varargs: size`、`kwonlyargs: dtype, device, pin_memory`，CPU/Ascend 走 PyBoost。`mindspore/ops/op_def/yaml/empty_op.yaml` 中实际的设备定义为：

```yaml
device:
    dtype: int
    arg_handler: str_to_enum
    default: None
```

该 op 配置 `composite: True`。生成的 `EmptyFunctional` 签名为 `Empty(tuple[int]|list[int] *size, *, type dtype=None, str device=None, bool pin_memory=False)`。非 None 的 device 经过 `pynative::StrToEnum`，随后转换为 `std::optional<Int64ImmPtr>`；None 保留为空 optional。

当前枚举表只接受精确字符串 `Ascend`、`npu`、`CPU`、`cpu`、`meta`，设备字段没有通用大小写归一化。`StrToEnum` 要求字符串，不能据此宣称支持 `torch.device`、整数卡号或 `npu:0`。源码依据：

- `mindspore/ccsrc/pynative/forward/pyboost/arg_handler_py.cc`：`StrToEnum`。
- `mindspore/ops/op_def/op_enum.cc`：`StrToDeviceMap`、`StringToEnumImpl`。
- 生成结果 `mindspore/ccsrc/pynative/forward/pyboost/auto_generate/pyboost_overload_functions.cc`、`pyboost_core.cc`：核对签名和真实调用，不直接修改。

### 2. 选择默认与显式设备

`mindspore/ccsrc/pynative/utils/pyboost/functions/composite/composite_utils.cc` 的 `GetDeviceName` 优先处理显式枚举；未指定时，核心逻辑是：

```cpp
device::DeviceType device_type =
  (input_tensor != nullptr) ? input_tensor->device_type() : OpRunStatus::Get().device_target();
```

`empty` 调用 `GetDeviceName(nullptr, device)`，所以默认取当前运行设备。`empty_like` 调用 `GetDeviceName(input_tensor, device)`，所以默认跟随输入。不能把 factory 的默认规则机械复制给 like/new 类接口，也不能把所有新算子默认设备写死为 Ascend。

这里选的是设备类型。`OpRunner::GetDeviceContext` 从当前 `MS_CTX_DEVICE_ID` 取卡号，并复用/创建对应设备上下文；没有通过这个字符串参数解析独立卡号的流程。若目标 API 需要带卡号设备描述，须先审查现有公共能力，不自行截掉 `:index` 或修改全局设备来模拟单次调用。

### 3. 在目标设备分配

`mindspore/ccsrc/pynative/utils/pyboost/functions/composite/empty.cc` 中，Meta 分支创建仅含元信息的 Tensor 后返回，不进入真实内存分配。CPU/Ascend 路径的关键调用为：

```cpp
auto device_ctx = runtime::OpRunner::GetDeviceContext(device_type);
PyBoostUtils::CreateOutputTensor(data_type, output_shape, &outputs);
PyBoostUtils::PrepareOpOutputs(device_ctx, CurrentStream::id(), outputs);
```

之后通过 `DispatchRun` 提交 `PyBoostDeviceTask`，在任务中调用 `MallocOpOutputs(device_ctx, outputs)`。`empty` 的这条路径只分配未初始化存储，不需要 ACLNN 计算。不能用“固定在 NPU 创建，再拷贝到用户指定设备”替代这条设备选择逻辑。

真实分配路径中 `pin_memory=True` 交给已有 `HandlePinMemory`：要求 CPU 输出，取 Ascend 资源管理器的 pinned allocator 设置到输出地址，再由任务分配。不能把 `pin_memory` 当无效关键字，也不能因为目标是 CPU 就断言不依赖 Ascend pinned 资源。

### 4. 防止追错路径

本分支 `mint.empty` 的 PyNative 路径是上述 composite；`tensor_method.tensor_empty` 是占位入口，不能在其中补实现代替真实路径。仓库还存在 Ascend/CPU customize 和 KernelMod 路径，不能看到同名文件就认为它一定是本次调用入口。若任务扩到图模式/KBK，另行核对，不从 PyNative 支持推导自动支持。

## device 的交付检查

对目标 API 记录并验证：省略和显式 None 的默认来源、支持的设备别名、显式设备是否控制真实输出地址、目标范围内的 Meta/pinned 分支，以及设备对象/带卡号写法的支持边界。API YAML、op YAML、手写业务层和生成调用链必须一致。已有 `GetDeviceName`、上下文、分配和异步机制能复用时直接复用；无需为新增算子复制一套设备基础设施。

直接从公开 mint API 验证，避免映射测试适配器删除或替换 device 后造成假覆盖。可参考 `tests/st/mint/test_empty.py` 和 `tests/st/pynative/test_tensor_meta_device.py`；测试文件存在不代表当前构建已经执行通过。检查实际设备属性/地址，不能只检查 shape/dtype。普通分支按现有映射用例验收，未初始化输出不比较数值。公共能力不足时停止并报告所需能力，不能擅自扩大开发范围。
