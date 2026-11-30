# 案例：三方产物核验与 KDA Finalize 桥接

需要核对 wheel 产物、版本检查、descriptor、ATK 或 Triton 穿刺经验时阅读；一般步骤见 [三方流程](../thirdparty-operator-workflow.md)。以下为历史固定版本的观察，源码判断、实际包检查和设备结果分别标注；不作为所有版本的保证或后续任务的验收。

## 三个库的产物来源

| 库 | 已有案例依据 | 后续接入要求 |
|---|---|---|
| `fla_npu` | 实测 `flash-linear-attention-npu-a2==26.10.0` wheel 携带 OPP，其启动 `.pth` 配置 vendor 路径 | 使用目标环境安装的、匹配芯片/CANN 的上游产物；不复制一套 OPP 到适配包，不从源码重编 kernel 来替代要求验证的 wheel |
| `cann_ops_transformer` | 按业务固定源码 `0b08075141913daeaf1e856faf7480ed393c8949` 构建并安装的标准 `1.0.0` wheel，只有 Python/C++ 源码和头文件，没有 `.so` 或 OPP 二进制 | ACLNN 来自外部 CANN 组件或另装的自定义算子包；版本/构建选项变化后重查，不能把此结论推广到所有发行包 |
| `cann_ops_nn` | 源码 `a6fa882c76b59ac86a1906278a9a13d00234468a` 的 `torch_extension` 包含桥接和动态加载代码，查找自定义库及 `libopapi_nn.so`；本案例尚未检查其实际 wheel | 接入前单独确认业务依赖的包来源、构建选项、文件清单和目标符号，不能把 transformer 的安装结果当作 nn 的 wheel 实测 |

参考源为官方 `cann/ops-transformer`、`cann/ops-nn` 和 `flashserve/flash-linear-attention-npu` 仓库。CANN 包装源码的 loader 包含自定义库和组件库查找；实际优先级及目标 ACLNN 符号仍须对新版本、新环境重新核对。不能因 Python 包同为 `1.0.0` 就认为接口和原生产物一致。

## FLA NPU 依赖和版本线

既有适配层最低版本 `26.10.0` 来自 HyperParallel 固定源码 `131fd3e937bd7607e372cf80c1022a80ed5fb853` 的版本线。此数值不证明 commit 祖先关系、算子完整性或 ABI 一致。A2/A3/A5 发行包共享 `fla_npu` 文件，要求恰有一种提供方是该包的发行结构，不是所有库的规则。

实测 A2 wheel 的 `.pth` 在正常 Python site 初始化时设置 vendor OPP 路径。安装包元数据可用于版本检查，不必由适配层定位并复制 OPP。禁用启动 hook、使用其他解释器或进程启动后安装时，需要重新核实实际环境。

## chunk_kda_fwd_finalize

- 此接口是 KDA 的原始前向 finalize 阶段；BF16、K=V=128、chunk size=64 属于当时接入范围，不能代表完整 KDA autograd 能力。
- 目标 OPP 要求 ND descriptor，通用按 rank 转换成 NCHW/NCL 曾不匹配。算子专用转换核对逻辑 shape、stride、storage offset 和 storage shape；不能因此全局改转换器或把 ND 作为所有自定义算子默认。
- `PyboostRunner` 保持输出、workspace、stream 及描述符所需生命周期；workspace 查询动态解析 `aclnnChunkKdaFwdFinalizeGetWorkspaceSize`，执行使用对应 ACLNN。缺符号错误指明实际 API 和 OPP 环境，不等同于 Python 包未安装。
- 支持范围测试涉及 BSND/BNSD/TND/NTD、尾块、变长、state orientation、host/tensor 元数据、非连续与非默认 stream。该矩阵服务该算子，其他算子按自身契约选取。
- 上游已有 `tests/atk/chunk_kda_fwd_finalize/atk_chunk_kda_fwd_finalize.json` 及执行器。保留原始输入生成、预处理、用例范围和比较参数，不能另造 YAML 代替原始配置。ATK 默认用真实上游 fla_npu + torch_npu 与 MSAdapter 的同输入输出对拍，复用 MSAdapter 测试公共工具；原 CPU reference 保留为可选诊断，不作为默认验收门禁。
- 当时回放过 200 个 ATK 样本；后续公共桥接迁移只重跑过相关 MS 回归时，不能宣称这 200 个样本也重新验过，更不能把历史数量套给其他算子。

## 公共桥接迁移和构建

曾从包内扩展迁移为 `mindspore.msa_thirdparty._ms_ops`，各库使用子模块注册。最终布局下公共 RPATH 相对 MS 库使用 `../lib` 等路径，旧包深度 `../../lib` 不再适用。Conda 工具链曾额外注入个人目录的绝对 RPATH，须检查最终 ELF；只查看 CMake 属性不足以证明产物可分发。

源码 configure、两个 translation units 编译、已安装 SDK 定向链接、staging/package-data 检查和设备调用是不同证据。当时未重建完整 MS wheel，不能将桥接验证描述为整包构建通过。首次运行在禁用编译器/JIT 的条件下验证预编译加载，并检查没有上游提供方时仍能完成公共注册。

## 原生 FLA Triton 穿刺

曾以固定上游 FLA 源码验证 causal_conv1d 前向和一阶反向，使用支持 MindSpore 的 Triton-Ascend 版本与 `TRITON_BACKEND=mindspore`。过程中隔离了版本字符串、`new_empty`、`diff`、device 工厂等临时兼容补丁。该结果证明带这些补丁的选定范围可行，不代表整个 FLA、任意 Triton-Ascend 版本或无补丁环境已兼容；不能永久伪造版本作为交付方案。
