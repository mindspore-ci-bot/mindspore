# 源码链路与映射

适用：原生 ATen / torch_npu 的源码定位和映射。三方实现链路由 [三方流程](thirdparty-operator-workflow.md#范围与上游依据) 维护。

这些路径来自本地 2.13 PTA 和 next_gen 系列 MS 源码的走读，使用时重新核对目标 checkout。路径相对于各自仓库；优先用 rg 找到实际定义和调用点。不要把本次环境的版本、路径或缺口固化成所有版本结论。

## 三层接口证据

| 层次 | 用途 | 不能据此推断 |
|---|---|---|
| 目标版本官方文档的公开 Python 签名 | 对外接口表及开发目标；文档列出的不同调用形式分别保留 | 文档默认值省略就代表必填，或历史兼容形式已被移除 |
| Python 包装、生成绑定、参数解析及直接调用 | 核实参数顺序、关键字、默认值、重载优先级和兼容行为 | `*args, **kwargs` 代表接受任意参数；`.pyi` 每个 overload 都对应一个独立 API |
| native_functions / NPU schema / MS op_def | 跟踪实际内部算子、别名、返回值、分发和梯度 | 内部注册即公开入口，或内部 schema 可直接当 Python 签名 |

接口对照表以第一层展示，后二层作为实现证据。PyTorch 可将多个 ATen schema 合成一个公开入口，也可能将普通/out 分支合到同一解析签名。MS 的 api_def、生成 PythonArgParser 和图前端映射同样可以承载多重载；但 mint 中也有手写包装，必须跟到目标入口，不假定全部已走统一机制。

涉及重载的接入或改造方案，先完成 [重载接入前置检查](new-api-contract.md#重载接入前置检查)，再确定 API/Primitive 划分与实现复用。

MS YAML 独立维护，按语义映射，不显式导入 PyTorch schema。文档、绑定和实际行为冲突时分别记录并核实，不凭其中一种证据覆盖其余差异。

## PTA 普通 ATen 算子

链路：PyTorch native_functions.yaml → PTA 后端配置 / op-plugin 版本配置 → aten + PrivateUse1 注册 → op_plugin 分发 → op_api / 其他实现 → ACLNN。

- PyTorch schema：源码 aten/src/ATen/native/native_functions.yaml；安装包也可能提供 torchgen/packaged/ATen/native/native_functions.yaml。
- PyTorch 反向：tools/autograd/derivatives.yaml，或 torchgen/packaged/autograd/derivatives.yaml。
- PTA 基础后端配置：torch_npu/csrc/aten/npu_native_functions.yaml。
- op-plugin 根配置：op_plugin/config/op_plugin_functions.yaml。
- op-plugin/gencode.sh 按版本筛选，生成 config/v2r13 等目录；版本文件不要当成唯一手写源。
- PTA generate_code.sh 调用 torchnpugen.gen_backend_stubs 和 torchnpugen.autograd.gen_autograd。
- 生成注册可查看 torch_npu/csrc/aten/RegisterNPU.cpp；op-plugin 分发可查看 OpInterface_*.cpp；实际实现通常在 op_plugin/ops/opapi、aclops 等目录。

已有 ATen 算子通常复用 PyTorch 的 autograd 规则，需要检查其调用的反向算子是否有 NPU 实现；PTA 也可能覆盖 autograd。不要要求每个普通算子新增一份自定义 derivatives。

例如 AddKernelNpuOpApi.cpp 包含 result_type、广播、alpha 检查、CPU 零维 Tensor 和 Scalar 分支，再调用 aclnnAdd / aclnnAdds / aclnnAddV3。迁移范围包含这些语义，不只是最后一行 EXEC_NPU_CMD。YAML 中 op_api 可用也不等于当前设备、格式和开关必定选中该路径。

## PTA 自定义算子

链路：根配置 custom schema → TORCH_LIBRARY(npu) 定义 → npu + PrivateUse1 实现 → op_plugin 分发 → op_api；自定义 derivatives → 生成 autograd 节点 / AutogradPrivateUse1 注册。

查看 torchnpugen/custom_functions.py、templates/CustomRegisterSchema.cpp、autograd/gen_autograd.py，以及 op-plugin/config/derivatives.yaml。公开入口通常是 torch_npu.npu_xxx，dispatcher 是 torch.ops.npu.npu_xxx，不能统一假定为 torch.npu.xxx。

生成器可能把 self 改名为公开 schema 的 input。核对根 YAML、生成 schema 和 Python 包装三者。exposed 控制导出相关信息，不是 kernel 注册开关。

MS 公开入口对应 `mindspore.mint.npu.npu_xxx`，接入步骤见 [mint.npu 自定义算子接入](mint-npu-operator-workflow.md)。保留目标 `npu_` 名称；以本算子的 op_def、生成 Primitive、infer、PyBoost 和反向实现计算，不用已有同功能 `ops` 算子作替身。`mint.npu` 的薄包装可以调用本次定义生成的 Primitive，这与转调已有 `ops.RmsNorm` 等业务实现不同。

## MS PyNative

链路：op_def YAML + api_def YAML + Python 包装 → ops_generate/gen_ops.py → 公开接口/重载解析/Primitive/PyBoost → 推导、执行、梯度记录 → MS 原生 ACLNN 或组合实现。

| 内容 | MS 仓库路径或搜索入口 | 何时核查或修改 |
|---|---|---|
| 算子定义 | mindspore/ops/op_def/yaml | 参数、返回、别名或内核分发变化；结构化定义也可能在子目录 |
| 公开 API 重载配置 | mindspore/ops/api_def | 目标公开入口使用 API 生成解析时，核对候选、关键字和设备分发 |
| 参数包装及回退 | mindspore/python/mindspore/ops/tensor_method.py | API YAML 引用 py_method 时核对定义、签名及实际回调路径 |
| mint 导出 | mindspore/python/mindspore/mint/__init__.py、nn/functional.py | 新增或改变公开入口，确认实际可导入 |
| torch_npu 自定义接口的 MS 导出 | mindspore/python/mindspore/mint/npu/__init__.py；mint/__init__.py 引入 npu 模块 | mint.npu 路线，按其薄包装或重载需求接入 |
| 生成入口、合法字段 | mindspore/python/mindspore/ops_generate/gen_ops.py、common/gen_constants.py、common/op_proto.py | 核实目标版本支持的配置；不直接修改生成产物 |
| API 解析与签名生成 | ops_generate/api/op_api_proto.py、functional_map_cpp_generator.py、functional_overload_py_generator.py | 追踪公开解析与生成结果，不把生成器列作默认修改项 |
| ACLNN 名称 | ops_generate/pyboost/aclnn_config.yaml | 默认生成路径需要核对名称映射时 |
| 推导 | mindspore/ops/infer/ops_func_impl | shape、dtype 或输入校验变化，先确认实际推导入口 |
| 手写 Ascend 包装 | mindspore/ops/kernel/ascend/aclnn/pyboost_impl/customize | 选定 customize 路线才按需新增，不要求每个 PyBoost 算子都有 |
| 结构化生成 | op YAML 的 gen_opapi、ops_generate/pyboost/pyboost_op_cpp_code_generator.py | 用输出描述和 exec 表达实现时，核对生成 C++ |
| 反向规则 | mindspore/ccsrc/frontend/expander/grad 中搜索 REG_BPROP_BUILDER | 反向接入或保存值、参数、返回变化 |
| PyNative 反向语义 | mindspore/ccsrc/pynative/backward/op_grad/func_grad.cc、func_builder.cc | 追踪记录与释放机制，不默认修改公共实现 |
| 构建生成接入 | cmake/gencode.cmake，结合仓库实际构建说明 | 确认生成输入被纳入、实际产物刷新；不默认新增构建规则 |

表中路径用于定位，不是每个算子都要新增的文件清单。CPU/GPU 包装及 `ccsrc/{include/,}pynative/utils/pyboost/customize` 共享业务实现仅在选定路径需要时核查；Ascend 任务不据此扩展后端。生成 C++ 声明和手写消费方的逐项检查见 [编译前检查](build.md#编译前生成与类型链检查)。

API YAML 中 py_method 当前要对应 tensor_method.py 中的定义，即使目标设备走 pyboost 也不能随意省略。内部 function.disable 不代表公开 mint API 不存在。生成函数可能是 *args, **kwargs，公开参数约束实际在 C++ 解析器；必须验证调用行为，不能只用 inspect.signature 判断兼容性。

### API 分发与内核分发

- **API 层。** `api/op_api_proto.py` 读取 API YAML 的后端选择并检查 `py_method`；`api/tensor_func_reg_cpp_generator.py` 的 `_get_single_device_dispatcher_str` 按设备选择 PyBoost 或 Python 回调。`interface: tensor` 与 `interface: function` 选择生成入口，不代表内核支持或最终导出已经完成。不要照旧模板为不支持的后端任意填写 `None`，先检查当前解析器允许值。
- **内核层。** OpDef 的 `dispatch` 由 `pyboost/pyboost_op_cpp_code_generator.py` 消费，按配置选择默认生成、结构化生成、customize 或 view 等路径。API 层写 `pyboost` 不要求手写 customize；迁移 `py_method` 时必须同时检查公开解析、原包装行为和实际内核，不能只改设备开关。
- **生成开关。** `op_def_py/op_def_py_generator.py` 用 `op_function.disable` 控制该路 Python 函数生成；`op_def_py/op_prim_py_generator.py` 用 `op_class.disable` 控制 Primitive 类生成。`function.disable: True` 不能解释为“不生成 Primitive”，也不能据此删除独立的 API 导出。

真实例子：`api_def/rsqrt.yaml` 的 Tensor 入口选择 PyBoost，而 `op_def/yaml/rsqrt_op.yaml` 只启用 dispatch，未指定 Ascend customize；它可走默认生成。此例用于解释两层分发，不将其后端支持或 dtype 规则推广到其他算子。

### 推导入口与注册

先追实际输出创建调用，再选推导实现。当前 `ccsrc/include/pynative/utils/pyboost/op_runner.h` 的 `InferOutput` 依次尝试以下路径；未命中前一路注册时才进入后一路，不能把推导抛异常理解成会自动回退：

| 路径 | 输入和入口 | 核查重点 |
|---|---|---|
| General Infer | `DoGeneralInfer`，FuncImpl 的 `InferInfoPtrList` 重载 | 对应 FuncImpl 查找、`GeneralInferRegistered` 及基类实现；不能只看本类有没有旧签名 |
| Simple Infer | `InferBySimple`，FuncImpl 的 `ValuePtrList` 重载 | `REGISTER_SIMPLE_INFER` 是否匹配实际 Primitive 名称；shape/type 返回列表数量及顺序 |
| Abstract Infer | 输入转 Abstract 后调用 `PyBoostUtils::InferByOpDef` | 实际注册、抽象推导和校验；不能由 PyNative 成功推断图模式完整支持 |

定义与注册依据在 `core/include/ops/ops_func_impl/op_func_impl.h`、`simple_infer.h`、`core/ops/ops_func_impl/simple_infer.cc` 和 `ops/infer_info/infer_info_utils.*`。若目标 checkout 使用无 OpRunner 的 `pyboost/infer_output.h`，继续核对其实际调用链；不要强行套用旧函数签名。

`ops/infer/ops_func_impl/rsqrt.cc` 同时提供 Abstract 与 Value 两类重载并注册 Simple Infer，可作为两者的对照，但不是所有算子的必备模板。结构化输出表达式见下节；已有 General Infer、结构化或专用输出创建路径时，不为凑模板补齐所有重载。元素级算子也不能统一复制“输入输出同 dtype”：此例对整数和 bool 输入推导为 float32。最终应确认实际选中路径的校验、shape、dtype 与输出创建一致。

## 结构化生成的评估与接入

新增算子先检查目标版本 op-plugin 根配置中的 `gen_opapi` 及实际生成代码；版本过滤后的配置可能移除这些字段，不能只看版本文件判断是否存在结构化实现。MS YAML 独立维护，不直接导入 PyTorch schema。

- **显式输出描述。** PTA 用 `size`、`dtype`、`new_params`、`exec` 描述的单 ACLNN 分支，优先映射到 MS 现有 `gen_opapi`。逐项核对输出数量及顺序、shape 公式、dtype 提升、派生参数、ACLNN 参数顺序和原地别名。`conv_tbc` 是已有对照：两边复用相同输出公式和 `aclnnConvTbc`，将 Tensor 元信息访问及 `cube_math_type` 获取替换为 MS 对应方法。示例只帮助理解，不由 skill 自行选择开发样本。
- **ATen Meta 依赖。** PTA 的 `structured: true`、`structured_delegate` 或 `gen_opapi.structured_inherit` 可能将推导、校验或重载复用放在其他实现中。追到真实 Meta/委托目标，不能只复制 `exec`，也不能假定 MS 支持同名字段。按目标范围用现有 MS 机制完整表达；表达不了时按主入口规则判断是核心路径阻塞还是个别场景延期，并保留证据。
- **公共辅助方法。** 复用前核对语义、接口和层级。例如 MS `struct_infer/structure_dtype.*` 的 `op_infer::ResultType` 接收真实 Tensor，不能直接当作接收 InferInfo 的通用 Infer 方法，也不能仅凭同名就认定覆盖 PTA 的 wrapped scalar、默认 dtype 或所有类型提升规则。缺少公共能力时不在本算子目录复制一套通用实现。
- **生成与芯片路径。** 检查实际生成的 C++：输出描述必须在创建、分配前正确，校验、空输入、标量、格式及芯片分支要与 PTA 对应。PTA 因 A5/A6、dtype 或格式选择不同 ACLNN 时，确认 MS 生成路径能够表达；不能用固定 `exec` 丢掉条件分支。已有 customize 能表达时可使用，不为统一形式强改生成器。
- **推导和反向边界。** 当前结构化 PyBoost 直接执行 YAML 输出表达式，不自动提供标准 FuncImpl 抽象 Infer 或普通 ACLNN KernelMod 注册。仅 PyNative 范围可按此接入；若任务要求图模式、KBK 或其他后端，须另行分析对应入口，不宣称自动支持。反向公式、保存值、广播归约、梯度 dtype 和高阶能力仍按反向流程单独接入验收。

记录选择路径、复用的 PTA 配置/辅助实现及未覆盖能力，再按现有验收流程验证目标 API；YAML 生成成功或前向可执行不等于行为验收通过。

## YAML 映射规则

| PTA / Torch | MS 表达 | 必须核查 |
|---|---|---|
| func 名称及 overload | Primitive 名称 + api_def 多个 op_yaml | 一个 API 可以有多个内部算子；匹配优先级 |
| 参数名/顺序/default | args 有序定义/default | self 与 input、目标默认值、旧调用的变化 |
| 星号之后的参数 | api_def.kwonlyargs | 同时匹配 tensor_method.py；按目标接口区分位置与仅关键字参数 |
| Python 可变参数 | api_def.varargs | 需要看 Python 包装，不能只看 ATen schema |
| variants function/method | interface function/tensor | 最终命名空间的导出 |
| 返回值 | returns | 多输出与 Tensor 列表、顺序和可微性 |
| Tensor(a!) | rw_write、returns.inplace、必要副作用标记 | 实际别名及原地反向 |
| Tensor(a) 视图别名 | view/graph_view + 具体实现 | 不是完整 alias-set 的机械翻译 |
| dispatch / structured | MS 分发、推导、gen_opapi 或 customize | 不复制 Torch dispatch key |
| op_api / acl_op / impl_ns | 目标 Ascend 执行路径 | PTA 版本条件、硬件条件、真实 ACLNN 符号 |
| type_cast、dtype_group | MS 自身参数转换及分组 | 不等同于元素 dtype 支持矩阵或完整类型提升 |
| arg_handler、prim_init | 参数预处理、Primitive 初始化 | prim_init 不等于仅关键字参数 |

仅在当前合法字段集合中配置；表达能力不足时按 [公共边界](common-boundaries.md#公共机制缺口) 判断影响范围，不能自行扩展生成器。

## 参数类型与 Tensor dtype

| schema 类型 | MS 常见表达 | 边界 |
|---|---|---|
| Tensor / Scalar | tensor / number | Scalar 的复数、bool、提升规则须单独核查 |
| int / SymInt | int | SymInt 只映射具体 PyNative 值，不宣称符号能力 |
| float | float | Torch C++ 常为 double；MS 常用 FP32ImmPtr，可另存原始 double；核对转换链及 [double 取值 helper 的边界](implementation-alignment.md#浮点标量与-double-取值)，不只看主值类型 |
| bool / str | bool / str 或 int + str_to_enum | optional 及枚举转换取决于具体生成路径 |
| int[] / SymInt[] | tuple[int] / list[int] | 是否接受单整数、零维 Tensor、列表转换 |
| int[2] | 序列 + 长度校验 | tuple[int] 本身不提供固定长度语义 |
| Tensor[] | tuple[tensor] / list[tensor] | 空列表、长度、嵌套结构、反向展开 |
| Tensor? 等 | 常见为原类型 + default: None | 可传 None 不等于可省略；必传 nullable 不能直接扩大成可选 |
| ScalarType | TypeId + dtype_to_type_id 等 | 不能复制 Torch 枚举数值 |
| Device | 当前 empty 用 int + str_to_enum，再在 composite 中选设备 | 必读 [device 审查](new-api-contract.md)；字符串设备类型不等于带卡号 Device 对象 |
| Layout/MemoryFormat/Generator | 包装或专用路径 | layout 可暂不新增；memory_format / generator 不在豁免项，逐项核查现有能力 |

具体类型表查看 ops_generate/pyboost/pyboost_utils.py；元素类型查看 common/dtype.py 和 ops/kernel/ascend/acl_ir/acl_convert.cc。PTA 对照 torch_npu/csrc/framework/utils/CalcuOpUtil.cpp。

常规整数、浮点、BF16、complex64/128 有对应表达，仍须逐算子检查支持矩阵。当前 MS 已有 FP8 E4M3FN、E5M2、E8M0 和 HiFloat8 表达；类型存在不代表算子支持。PTA Byte 承载的自定义低精格式必须连同逻辑 dtype 和打包规则分析。FP4 不能映射成整数 qint4x2。量化表示还要检查 scale、zero point、打包 shape、输出与累加 dtype；缺少公共表示时停止。

## 反向映射及已核对例子

- **支持范围依据固定 PTA 的 YAML 和实际实现确定。** 普通 ATen 追踪 PyTorch derivatives 及 PTA 的实际覆盖/反向执行分支；`torch_npu` 接口追踪 op-plugin derivatives 和实际 backward。按输入、输出、dtype、参数和芯片核对可微性、一阶及高阶条件，再映射到 MS；不能因现有测试未覆盖就省略上游已有的反向，也不能由 agent 自行标成 not_in_scope。上游明确不可微或未实现的分支按原契约处理；本轮例外须有用户范围依据。
- derivatives 的 name 对应完整 schema；MS 按 Primitive 注册 REG_BPROP_BUILDER。
- grad / grads[i] 对应 dout / 多输出梯度成员；前向 result1 对应 out 的第 1 个成员。返回梯度按输入顺序排列，包括非 Tensor 参数所需占位。
- 保存前向输入/输出、SetUnusedInputs、FreeUselessValues_IO 要与真实反向依赖一致；注册释放规则前按下文 [反向保存值](#反向保存值与-freeuselessvalues) 核对索引和数据依赖，不照抄相邻算子的释放列表。
- derivatives 中 result 作为规则键可能是前向模式 AD 公式，不能当成输入的 VJP；表达式中的 result 则可能引用前向结果。
- 广播反向要归约回原输入形状，复数要检查共轭，梯度类型要对应输入；need_compute_grad_out 不是一律返回数学零。
- 当前 PyNative FuncBuilder::OutZeros 可生成 kNone，不保证零 Tensor。区分未请求梯度、不可微输入、未使用输入、数学零梯度。
- output_differentiability 列表不能转成整个算子的 non-differentiable 布尔值。MS 有逐输出标记能力，但必须确认该接入路径能表达，否则停止。
- 一阶通过不等于高阶通过；反向算子也需要自己的反向规则。

**普通原生算子的梯度 dtype 由本算子 bprop 保证。** 根据目标输入的梯度类型，可以直接调用已有的 Cast helper：

```cpp
auto dx = ib->Cast(dx_raw, ib->GetDtype(input));
```

当前 PyNative `FuncBuilder::Cast(NodePtr, TypePtr)` 先比较源/目标 dtype，相同直接返回原节点，不同才调用 Cast。无需在每个 bprop 外面重复判断，也不能把调用 helper 等同于每次额外执行转换。核对目标分支和实际重载，不把手写 `Emit("Cast", ...)` 或其他重载默认当成同样的消除行为。此处是在正确反向公式后按输入梯度契约处理类型，不允许靠 Cast 掩盖公式、参数顺序或归约错误。

`AutoCastAndReduce` 对自定义算子返回梯度的强制处理属于 MS 自定义反向节点路径，不能当作普通原生算子 bprop 的自动兜底。`torch_npu` 的“自定义接口”接入 `mint.npu` 后仍是原生 Primitive/bprop，不因此变成 MS Custom 节点。GraphRoot 对初始 sens 的处理也不代表每个普通算子的返回梯度都会自动完成 cast/归约。按实际接入路径核对职责，不新增公共自动转换机制。

Gelu：PTA gelu_backward(grad, self, approximate) 对应 MS GeluExt bprop 调用 GeluGradExt(dout, input, approximate)；MS 字符串到枚举和 backward 枚举到 ACLNN 字符串要成对核查。

RmsNorm：PTA npu_rms_norm_backward(grad, self, gamma, result1)，MS RmsNormGrad(dy, x, rstd, gamma)，gamma/rstd 顺序不同。MS 当前 bprop 还将 dgamma 转回 gamma dtype；PTA derivatives 声明第二输出不可微。不能只按同名 backward 直接转调。

Add：对照广播归约、alpha、复数共轭和输入 dtype。MS AddExt 与 AddScalar 的业务分支不应被当成完全相同的一个 schema。

### 反向保存值与 FreeUselessValues

`FreeUselessValues_IO({输入索引}, {输出索引})` 的两个集合分别对前向输入和前向输出编号，各自从 `i0` 开始。第二个集合的 `i0` 是第 0 个前向输出，不是第 0 个输入。它也不是 `ib->GetInput(iN)` 的反向构建参数位置，不能把两套索引混用。

- `FreeUselessValues_I({...})` 只声明输入侧不必保存的数据；`FreeUselessValues_O({...})` 只声明输出侧。
- **空集合表示释放该侧全部保存值，不是该侧不释放。** 例如 `FreeUselessValues_IO({i2}, {})` 会释放输入 `i2` 和全部前向输出。只需释放输入 `i2`、保留全部输出时，使用 `FreeUselessValues_I({i2})`；不要用 IO 的空集合表达保留。
- 这里释放的是反向保存值的设备数据依赖。当前回调用保留 shape/dtype 的无设备地址值替换保存值，不是主动销毁用户持有的 Tensor。只访问 shape/dtype 与读取 Tensor 数据是不同的依赖；仍要按目标分支实际 helper 行为确认。
- `out[i]` 是前向结果，`dout[i]` 是该结果的上游梯度。反向使用 `dout[0]` 不代表必须保存 `out[0]`；反向没有使用某个 `dout` 也不等于对应前向输出无需保存。

以 `npu_rms_norm(input, gamma, epsilon) -> (y, rstd)` 为例，其一阶反向需要 `dy、input、gamma、rstd`：

| 前向位置 | 对应值 | 本例反向的数据依赖 |
|---|---|---|
| 输入 `i0` | `input` | 需要，保留 |
| 输入 `i1` | `gamma` | 需要，保留 |
| 输入 `i2` | `epsilon` | 不读取其数值；`rstd` 已包含该前向计算结果 |
| 输出 `i0` | `y` | 不读取，无需为该反向保存设备数据 |
| 输出 `i1` | `rstd` | 需要，保留 |

因此本例可以注册：

```cpp
.FreeUselessValues_IO({i2}, {i0})
```

对应 bprop 中 `GetInput(i0/i1/i2)` 是三个前向输入，`GetInput(i3)` 是整个 `out`，`GetInput(i4)` 是整个 `dout`。本算子的独立反向包装参数是：

```cpp
// 此处 out = GetInput(i3)，dout = GetInput(i4)。
auto dy = ib->TupleGetItem(dout, i0);
auto rstd = ib->TupleGetItem(out, i1);
auto grad = ib->Emit("NpuRmsNormBackward", {dy, input, gamma, rstd});
```

注册或修改释放规则时，在已有反向映射记录中逐项核对“输入/输出位置 → 反向如何使用 → 是否需要设备数据”。静态列表须对本轮支持的求导分支成立；需要条件释放时检查已有 `FreeUselessValues` 回调机制，不能仅按一个成功样本删值。核对目标源码的 `bprop_irbuilder.h`、`bprop_interface.h` 和 `BpropCallback::FreeDeviceAddress`，不直接套用旧 `SetUnusedInputs` 的编号。高阶支持仍须另外核查，不能由本例的一阶保存规则推断。
