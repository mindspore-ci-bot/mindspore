# MSAdapter 三方库算子接入

用于 `cann_ops_transformer`、`fla_npu`、`cann_ops_nn` 等独立三方库的指定接口开发或修复。目标是保留业务的顶层导入和公开调用，在 MSAdapter 中使用 MindSpore Tensor 与执行机制，复用匹配版本的原生算子产物。`torch_npu.npu_xxx` 仍走 [mint.npu 流程](mint-npu-operator-workflow.md)。任务只要求搭建包或分析方案时，不自动开始实现算子、安装依赖或发布 PR。

本分支以固定版本的上游三方库为参照，按 [公共边界](common-boundaries.md) 控制修改范围，按 [执行协议](execution-protocols.md) 记录和审查。新增先确认接口缺口，修复先保留同输入的上游/MS 基线并归因，修复后回归原失败及受影响能力。芯片/参数和测试来源依据本库契约确定，不套用原生分支默认值。

## 范围与上游依据

先确认业务指定的接口、实际 import 路径、别名、前反向及执行模式。若输入为依赖审计表，区分成功运行命中的接口、条件路径、可选接口和失败调用；清单不是自动开发授权，不自行换成容易运行的样本。

从业务依赖文件和固定源码中追清楚：

```text
业务公开调用
  → 上游 Python 包装、注册和 autograd
  → PyTorch C++ 桥接 / ACLNN，或 Triton kernel
  → 原生算子产物的提供者与加载路径
```

固定源码仓库、commit、分发包名/版本、芯片与 CANN；同一 Python 版本号可能对应不同源码接口，不能只记 `1.0.0`。核对源文件中真正调用的 ACLNN 名称及两阶段签名、输出分配、布局、元数据和反向依赖。普通 PyTorch Tensor 转换不能证明包含 `at::Tensor` / TorchNPU C++ ABI 的上游桥接 `.so` 可供 MindSpore 直接调用。

按上游 API 逐项记录参数、返回、dtype/shape、别名、可微性、前反向和目标芯片，不自动套用 mint 的 out/requires_grad/layout 暂不接入约定。原始前向阶段接口与完整 autograd 函数分开处理；裸 forward 不代表已有 backward，高阶和图模式均需独立依据。芯片支持取决于上游分支和实际产物，不能由芯片发行包名字推断已经实测。

## 确认原生产物来源

区分四种对象：Python 包装、框架桥接 `.so`、包含 ACLNN/op-host 的原生库、设备侧 OPP/kernel。实际检查候选 wheel 的 ZIP 清单及安装后的 distribution RECORD，结合构建配置、动态库导出符号和运行时加载信息确定提供方；安装成功或源码存在都不能代替产物检查。

| 原生产物提供方式 | 接入决定 |
|---|---|
| 上游 wheel 携带 OPP | 使用已安装且匹配芯片/CANN 的产物，检查发行包依赖；不复制或重编 kernel 替代待验 wheel |
| CANN 组件或独立原生安装包 | 核对组件库、环境和符号；不无条件依赖纯 Python 包装 wheel |
| 尚只有源码依据 | 先核实真实发行物和目标符号，不能宣称 wheel 已验证 |

需要具体库的已知来源和检查边界时读取 [三方产物案例](cases/thirdparty-integration.md#三个库的产物来源)。
实际官方远端、源码 commit 和下载来源在任务中核实。查不到发行 wheel 时，可在已授权安装/构建范围内按官方方式构建固定源码的 wheel；如实标注“本地源码构建”，保留源码和 wheel 摘要。上游标准包与指定 ops/vendor 的定制包可能更名，按业务要求选包，不凭构建命令相似替换发行物。

对于 CANN 库，沿该版本 loader 核对实际搜索顺序和路径，例如 `libcust_opapi.so`、`libopapi_transformer.so` / `libopapi_nn.so` 及基础 `libopapi.so`。不同库或版本的回退方式可能不同，不能统一编造顺序。目标 API 是否可用以安装的库是否导出对应符号为依据，不仅凭 CANN 版本号判断。

### 元数据检查和 OPP 环境

- `importlib.metadata` 按发行包名查询，不需要导入被适配层遮蔽的上游 Python 包；模块名不一定等于发行包名。元数据用于依赖/版本检查，不把个人机器的 `site-packages` 布局写死为产物路径。
- 当上游 wheel 是实际 OPP 提供方时，在对应适配包导入阶段检查发行包及最低版本。使用 `packaging.version.Version` 等有效版本解析，缺包、非法版本、版本过低及共享同一模块的冲突芯片发行包给出明确错误。最低版本从业务固定依赖和源码版本推导，并记录推导局限，不随意选本机版本。
- 数值版本满足不证明源码祖先关系、完整接口或 ABI 一致；是否允许多个芯片发行包共存按该库真实文件/产物结构判断。固定版本推导实例见 [FLA NPU 依赖案例](cases/thirdparty-integration.md#fla-npu-依赖和版本线)。
- 上游 wheel 的 `.pth` 通常在 Python 正常处理 site-packages 时执行；安装到别的解释器、禁用启动 hook 或在已经启动的进程中安装，不保证当前 OPP 环境立即生效。核对测试进程的 `ASCEND_CUSTOM_OPP_PATH`，按官方方式在框架初始化前配置环境。产物位置不需要由适配层另行发现、复制或重写。
- 对已经确认由 CANN/独立原生包提供算子的接口，不因上游存在 Python wheel 就无条件要求安装该 wheel。特别是 CANN 包装 wheel 的版本不能代替 ACLNN 可用性；按真实运行依赖决定检查项。

## 公共桥接的接入

先核对目标 checkout 是否已有以下布局，避免复制旧的每包一个 `.so` 或运行时 JIT 方案：

```text
mindspore/python/mindspore/msa_thirdparty/
├── _extension.py
├── csrc/
│   ├── CMakeLists.txt            # msa_thirdparty，一个编译目标
│   ├── bindings.cpp             # 唯一 PYBIND11_MODULE(_ms_ops, ...)
│   ├── fla_npu/
│   ├── cann_ops_transformer/     # 有实现时添加
│   └── cann_ops_nn/              # 有实现时添加
├── fla_npu/
├── cann_ops_transformer/
└── cann_ops_nn/
```

1. **Python 包。** 保留上游顶层导入、子模块和已实现接口的导出/别名，例如 `fla_npu.ops.ascendc.chunk_kda_fwd_finalize`。只建命名空间时不导出假的算子或虚构上游版本。按目标仓已有路径激活机制使 `msa_thirdparty` 可用于顶层导入，并检查模块 `__file__` 确认加载了适配层；不要把整个 `mindspore` 目录粗暴提前到标准库之前造成同名模块遮蔽。
2. **公共加载。** Python 算子函数内按需导入 `mindspore.msa_thirdparty._extension.load_extension`，通过 `load_extension().<库名>.<算子>` 调用。`import <库名>` 可执行必要的元数据检查，但不因此初始化 MindSpore、导入上游 PyTorch/TorchNPU 或编译原生库。共享加载器缓存同一扩展，使用规范模块路径，避免各顶层包重复加载同一 `.so`。
3. **C++ 注册。** 算子实现放在 `csrc/<库名>/`，头文件按库归属组织；加入现有 `msa_thirdparty` target，在公共 `bindings.cpp` 的相应 pybind 子模块注册。库之间函数重名由子模块隔离。不为每个算子或每个三方包建立新的桥接 `.so`。
4. **运行与 ABI。** 使用 MindSpore Tensor、`PyboostRunner` 或该分支已有的等价执行机制管理设备、输出、workspace 和当前 stream。复用 MS `GetOpApiFunc` 等动态加载设施，核对上游声明后再定义准确的函数指针类型；动态解析不要求链接上游 PyTorch 桥接或直接引用其头文件，但绝不意味着可以猜测 ABI。检查 `GetWorkspaceSize` 和执行接口两阶段、整数宽度、布尔/字符串/可选参数及资源生命周期。
5. **描述与输出。** 核对逻辑 shape、stride、storage offset、storage shape、ACL format、输出布局和实际设备。根据目标 OPP 契约选择描述格式；需要算子专用转换时保持修改范围，不凭某个案例将所有算子改为同一格式。具体问题见 [Finalize 案例](cases/thirdparty-integration.md#chunk_kda_fwd_finalize)。
6. **生命周期与错误。** 描述符、host metadata、executor 和 workspace 生命周期覆盖实际执行需求，遵循现有异步机制，不为绕开错误增加全局同步。注册阶段不解析各库上游 ACLNN，避免一个提供方缺失导致所有库无法导入；在对应调用时检查缺失符号、状态码并保留原始错误。

依赖错误分层处理：包缺失/版本不符由该包依赖检查说明；公共扩展缺失提示安装 Ascend MindSpore 构建或构建 `msa_thirdparty` target；ACLNN 缺失指出确切符号及原生包/OPP 环境；执行失败保留 API 名称和状态码。加载器仅转换“目标扩展本身不存在”的异常，内部依赖缺失及 ABI/动态链接错误不能统一伪装成扩展缺失。不得失败后静默转 CPU、换算法或触发 JIT。

向已有 target 添加算子源码和库子模块注册属于业务接入。若目标分支只有旧的每包扩展、缺少公共桥接基础或需修改通用执行设施，先核对会话是否已授权该基础变更，再按 [公共边界](common-boundaries.md#公共机制缺口) 处理；已有授权不重复询问。父 PR 未合入与算子自身错误分别记录，不把祖先的大范围改动带进单算子 PR。

## 公共桥接的构建与加载

使用独立 worktree/构建目录并保留适用缓存，固定待测源码及工作树差异。在已有 Ascend CMake 配置中构建 `msa_thirdparty`；主构建只在适用的 Ascend、非 device-plugin-only 条件下加入该目标，安装到 `mindspore/msa_thirdparty/_ms_ops.<Python ABI>.so`，由 MindSpore wheel 打包。Python-only checkout、CPU-only wheel 或仅设备插件产物不能当作已有桥接扩展。

区分并分别报告：

| 证据 | 能证明的范围 |
|---|---|
| 完整源码 CMake configure | 新 target、源码和构建图可以配置；未证明编译/链接成功 |
| 使用源码头文件编译相关 translation units | 当前源码接口和编译选项可用；未证明完整核心库链接 |
| 使用已安装 MindSpore SDK 定向构建并运行公共扩展 | 指定 SDK/框架与该桥接产物组合可执行；未证明完整 MS wheel 已重建 |
| staging/install 与 package-data 检查 | 公共扩展和 Python 加载器进入正确目录、资源列表；未证明最终 wheel 已安装验证 |
| 完整 wheel 构建、安装和调用 | 对应最终安装包的集成验证 |

SDK 验证用临时独立目录和明确记录的框架基线；可通过受控 staging overlay 验证规范模块路径，但不得把它写成正式安装或完整源码构建。不盲目混用其他工作树头文件和动态库。任务明确要求最终 wheel 时仍完成真实打包安装。

核对实际加载的扩展路径、哈希、Python ABI、架构、MindSpore 与 CANN，确认各包共用一个扩展。公共 `.so` 上移后其 RPATH 应相对自身解析到 `$ORIGIN/../lib`、`../lib/plugin`、`../lib/plugin/ascend` 等实际 MS 库目录；按当前布局检查 ELF，不能保留旧包深度的 `../../lib`。检查最终 ELF 是否含工具链额外注入的本机绝对路径，不能只依赖 CMake 属性判断可分发性。

使用预编译产物测试首次调用，无可用 C++ 编译器/Ninja 时仍应工作；确认没有隐式 JIT。桥接 ABI 依赖 MindSpore/Python/架构，不能因文件命名含 ABI 后缀就宣称任意版本兼容。上游包装包可能在 import 时编译自己的桥接，这不等于其 wheel 已携带原生 kernel，也不是我们的加载方式。

## 测试资产与验收

先读固定上游仓的测试目录及执行说明，逐算子确认是普通 pytest、ATK JSON/执行器还是其他形式，不能假设 `fla_npu` 所有算子都使用同一测试方式。**开发时将对应的上游用例及其参考实现复制到 MSAdapter 测试目录，随算子 PR 纳入版本管理。** 不把外部源码仓的可变工作树作为后续验收的唯一测试来源；若本轮另使用 PTA 对拍仓或 MindsporeOpTest，按 [路径配置](test-repositories.md) 检查对应路径，不额外要求不相关的另一仓。

按库分别组织 `tests/msadapter/st/thirdparty/<库名>/` 和相关 `ut/thirdparty/<库名>/`，如 `fla_npu`、`cann_ops_transformer`、`cann_ops_nn`；沿目标 checkout 的实际布局落地，不把不同库的用例混放。对应算子的原始配置、executor/reference 及被测路径所需辅助文件放在库内的 `upstream/<算子>/` 等明确目录，原样保留正文、版权和许可证，并记录上游仓、commit、源路径。适配入口单独维护，只处理被测端调用绑定、必要的数据传递与结果汇总，不改原参考公式、用例含义或判定标准。运行时框架（如 ATK）作为固定版本依赖，不复制整套框架或无关算子。

PR 内的测试代码、参数化和复制的配置就是测试范围来源，不在 PR 正文另维护逐条用例清单。更新上游用例须连同来源信息和受影响验证一起审查；上游没有对应测试时明确记录缺口，新增的 MS 自有测试须标明独立依据，不能伪称上游用例。跨 A2/A5 的范围核对按 [已有 PR 验证](existing-pr-validation.md#直接进入构建和验收) 执行。

ATK 分清：**运行时框架、原始用例配置、算子执行器/参考实现**。使用上游已有配置与执行器，不凭名字另造 YAML；具体资产示例见 [Finalize 案例](cases/thirdparty-integration.md#chunk_kda_fwd_finalize)。官方仓是否有可构建源码、运行时 wheel 的来源/版本都要实际核验；下载、解包、安装与从源码构建分别记录，不能混称“官方源码构建”。

**ATK 默认双端主验收。** 所有三方库 ATK 用例以“真实上游 PyTorch + torch_npu 输出”作为 MSAdapter 的主要精度基准，不再先用 CPU reference 作为交付门禁。固定上游用例配置、输入生成和预处理，生成并保存一份实际输入，在两个独立进程中依次执行上游三方库原始公开入口和 MSAdapter 适配入口，再对输出比较。真实端不能使用 MindSpore 内置的 torch_npu 适配入口，也不能用裸 ACLNN 调用代替上游框架桥接。两端须核对实际导入路径、输出所在设备/设备号及一致的 CANN/OPP 原生产物。

用例和脚本放在 `tests/msadapter/st/thirdparty/<库名>/`；进程调度、Tensor 无损保存/读取、返回结构、完整分母、比较和结果记录放在该测试树的公共工具中，各算子只保留参数/布局处理和被测调用绑定。复用目标仓已有工具，不复制多套框架，也不修改全局导入或共享运行时。上游允许的 JIT 桥接属于真实端原始行为，不据此允许适配端 JIT。

运行产物写到仓库外每轮独立的临时目录：输入只生成一次，记录 dtype、shape、参数、视图/metadata 和摘要；BF16 等无 NumPy 原生类型可按 uint16 位模式保存。真实端可复用 ATK `.pt` 保存，适配端保存原 dtype NPZ，独立真实 CPU PyTorch 比较进程负责解码；不假设适配端 `torch.save` 与 PyTorch 兼容。多输出保留 tuple/list/dict 结构和非 Tensor 返回值，先核对结构/数量、shape、dtype，再进行精度比较。能逐位比较时记录逐位结果；否则使用预先固定、有依据的比较标准。复用适用的 ATK 比较器及参数时须核对其输入 dtype/参考端要求，必要的无损表示转换写明依据，不能因换基准随意改阈值。

临时目录保留同输入、两端输出、执行/加载日志及逐例结果，供排查与跨 A2/A5 复核，不提交运行产物。记录测试及执行 helper 的源码摘要、三方发行包/源码版本、实际桥接与原生库来源；同一次运行中代码或输入变更不能继续沿用旧摘要。缺环境、任一端执行失败、缺输出或两端不一致仍须明确报出并处理，不能把共同异常当成精度通过。

CPU reference 保持原始正文、计算精度及独立执行路径，作为可选诊断资产保留，默认 ATK 主验收不执行 CPU golden 计算。需要诊断时对相同输入运行并单独报告，不把 CPU 失败混入双端精度分母。非 ATK 的上游 pytest/普通脚本可继续保留其独立 CPU reference 和原标准；不强制改成 ATK。原生 mint 的 PTA 对拍流程不受本条影响。

### ATK 问题的真实 torch_npu 二次确认

对于已有 CPU 主比较报告或额外 CPU 诊断出现精度超限等问题，仍需保留真实 torch_npu 与 MSAdapter 的同输入结果作二次确认；新 ATK 主验收按上节默认双端执行，已有有效双端证据可直接复用，不重复执行。直接 ACLNN 调用可辅助归因，但不能代替真实上游 torch_npu 入口。

- **同输入与环境。** 回放 MSAdapter 本轮保存的实际输入及参数，保持 dtype 舍入、布局、metadata、芯片、CANN/OPP 与原比较标准一致，覆盖所有出问题的用例；固定并记录 PyTorch、torch_npu、三方源码和原生产物版本及实际加载路径。分进程隔离真实端与适配端，不能仅靠相同随机种子认定输入相同。
- **一致性判定。** 保留两端实际输出和比较结果；已执行的 CPU 诊断结果另列。能逐位比较时记录逐位结果；否则使用预先有依据的一致性标准，不因失败临时放宽。仅通过数相同、同样不满足 CPU 阈值、同一错误码或双方没有产生输出，都不足以证明一致；执行问题须核实同一调用契约、失败阶段及根因。
- **非阻塞归类。** 若两端成功执行且输出一致，CPU 诊断差异归为已复现的上游/原生产物问题，**不作为 MSAdapter 算子交付阻塞项**。这不把原 CPU 精度失败改记通过，也不把异常一致计为数值通过；其他 MS 自有回归、接口和构建检查仍须完成。真实端通过而适配端失败、两端不一致或复核证据不足时，继续归因处理，不能套用此例外。
- **PR 如实披露。** 在算子 PR 的测试结果与已知问题中写明双端主验收的总数/通过/失败/异常数、比较标准、环境/版本与证据；已执行的 MSAdapter 对 CPU、真实 torch_npu 对 CPU 诊断数据另列，并说明非阻塞归类依据；不写“全部精度通过”，不复制逐条用例清单。原始配置、阈值、失败报告和用例分母保留，不以删例、skip、xfail 或修改 expected 消除问题。

正式验收需要：

- **上游参考与同输入比较。** 记录测试源码、配置、执行器、输入生成、参考计算及比较标准的版本/摘要。复用固定版本原始测试，ATK 按上述双端主验收，非 ATK 按实际参考端绑定；需要跨进程回放时复用相同的实际输入、布局和 metadata，保持原始 CPU reference、容差、样本范围与 ATK 精度算法。原始失败/skip 单列，不修改正文或降低门槛来制造通过；适配通常只改必要的调用绑定与数据传递，不重写测试含义；另使用独立测试仓且发现其框架自身问题时，可按 [测试框架修复规则](test-repositories.md#测试框架自身问题的修复) 修复并按会话已确认的方式交付，不在产品或用例中规避。
- **MS 自有用例。** 用独立依据检查输出和所需梯度；覆盖本次支持的 dtype/布局、尾块、变长序列、state orientation、host/tensor metadata、非连续输入、实际设备和非默认 stream 等相关分支，不把 Finalize 的特定矩阵套给其他算子。非法输入和异步错误按既有机制显式同步核验。
- **公开接口与依赖。** 检查顶层/子模块导入、签名、别名和真实返回。对本次变更涉及的依赖检查验证缺包、低版本、非法版本及冲突提供方；对公共扩展验证缺失提示、惰性导入、无 JIT、单一共享产物和未安装其他库时仍可完成注册。不能用常量返回或 mock 数值替代设备计算。
- **范围与结果。** 上游测试、ATK、MS 回归和 API 检查分别记录有效数量；同一输入的多次重跑不能算新增覆盖。裸前向、完整一阶和高阶分别报告；源码推断的芯片支持与实机结果分开。历史算子报告不能当作新源码已经重验，也不能把其数量设为其他算子的固定要求。

中英文 API 文档写清实际签名、返回、前反向/模式限制、依赖提供方与示例，按 [文档规则](api-documentation.md) 检查英文并同步中文。缺少资产或环境时记录具体阻塞，不以 smoke test、包导入成功或元数据版本满足代替数值验收。

## 原生 Triton 路径的分流

上游接口若实际走 Triton，先检查所选 Triton-Ascend 发行版本是否支持 MindSpore tensor/stream，并做独立最小 kernel 验证，再调用固定版本的原始上游算子验证输出和所需反向。核对后端选择、真实 device 和驱动策略，不假定任意环境都默认使用 MindSpore 后端；具体版本/临时补丁经验见 [Triton 穿刺案例](cases/thirdparty-integration.md#原生-fla-triton-穿刺)。

直接可用时不为它新增 ACLNN 桥接或复制整套上游实现。探索阶段的版本与 API 临时补丁须隔离并记录，穿刺成功仅证明带补丁的该范围可行；不能交付永久伪造版本或据此宣称整个 FLA 已兼容。若根因是 MSAdapter 通用 API 缺口，按已授权范围和公共机制规则处理，不在算子目录复制一套通用兼容层。

## 记录与交付

PR 正文使用 [三方固定模板](pr-template.md) 和 `pr_description.py` 生成，填写仓内用例/参考实现/测试入口。默认 PyNative，不增加 PyNative、KBK、一阶反向或高阶反向支持行；实际覆盖及梯度证据仍须核实。只展示 case 通过率和失败/未完成原因，不单列数值比较次数，不追加外部测试仓 PR 表或性能验证段。仅正文生成共用该工具，验收和发布仍遵守本页人工协议。

三方代码开发/修复完成后按 [独立代码复核](independent-review.md) 启动 reviewer，围绕本路线的接口、产物、桥接及有效测试检查，修正实质问题后增量复核；不套用原生专属材料或新增调度审批。

记录字段、当前工具能力和人工阶段要求统一见 [执行协议](execution-protocols.md#三方记录与阶段核对)。按 [文档规则](api-documentation.md) 和 [交付规则](pr-delivery.md) 完成已授权的交付范围；测试来源、构建类别和剩余差异均按本页实际结果填写。
