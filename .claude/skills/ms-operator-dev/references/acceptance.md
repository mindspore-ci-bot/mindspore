# 算子验收

适用：原生 ATen / torch_npu 的验收。三方验收见其 [测试资产与验收](thirdparty-operator-workflow.md#测试资产与验收)；记录和检查方式由 [执行协议](execution-protocols.md) 决定。

已有 PR 的换机器/芯片补验按 [验证入口](existing-pr-validation.md) 固定版本、范围和本轮记录后直接使用本文。实现核查可引用仍适用的原开发证据，补核目标芯片相关分支；不虚构本轮代码改动或重做无关设计。用例失败先归因，算子缺陷转入修复，环境/上游/测试资产问题按对应规则处理。

`torch_npu` 自定义算子的直接 API 验收从 `mindspore.mint.npu.npu_xxx` 执行，按 [mint.npu 接入检查](mint-npu-operator-workflow.md#公开接口验收) 核对公开导出、参数与前反向契约；仅直接调用内部 Primitive 不能替代公开入口验收。其余 PTA/ATK 范围、原始资产和有效比较数规则仍按本文执行。

## 使用当前测试资产

本项目运行时复用 PTA 原始测试，不复制测试正文。先按 [测试仓配置](test-repositories.md) 读取用户确认的 PTA 对拍仓和 ATK 路径；首次缺配置时先询问用户，不从当前 checkout 或旧机器目录推断。随后在配置的 PTA 对拍仓中读取实际测试模块的 README、`coverage/operators/README.md` 及工具 `--help`，记录测试框架和原始 PTA/op-plugin 仓库版本。环境、CANN 脚本、芯片和设备由本机核实，不沿用旧机器绝对路径。使用用户允许且空闲的设备，不抢占已有任务。

当前按公开接口登记：`coverage/operator_registry.json` 指向 `coverage/operators/*.yaml`。逐项核对 `operator`、`tests.sources` 中的源仓库/文件/哈希/`selected_tests`、完整 callable 映射及 `acceptance.forward/backward`。nn 类还核对 `module_bindings`、构造参数、状态和参数梯度。OpInfo 要核对名称、变体和模板。旧 manifest 是历史资产，不作为当前唯一范围来源。

执行链为 source_runtime 读取原文件，bootstrap 注入观察，case 对实际输入运行 PTA 与 MS，adapter 映射到 MS 原生调用及 backward。以当前实现核实这条链，特别记录适配器是否绕过公开 API、删除参数或转换 dtype；这些行为不能证明原公开接口已经对齐。

新增接口使用现有 `operators discover/register/validate` 工具扫描候选、生成/核对声明及绑定；候选不等于完整覆盖。通常只增加算子专属配置和必要用例；公共观察机制本身有缺陷时，可按 [测试框架修复规则](test-repositories.md#测试框架自身问题的修复) 在测试仓修复并随测试 PR 交付。原输入、数据循环和断言继续来自测试正文。缺少测试资产应明确记录，不能登记空范围后算通过。

缺少算子 YAML 不等于上游没有测试。先查固定 PTA/op-plugin 的原始用例，有用例但未登记时补齐接口 YAML、registry 和必要的算子专属绑定，经校验、实际收集及对拍后，按 [测试仓 PR 交付](test-repositories.md#两个测试仓的变更以-pr-交付) 在对应测试仓创建 PR，将链接放到 MS 算子 PR 正文末尾，已验版本保留在测试 PR 和内部记录。只有核查原始测试后确无对应资产，才按下文说明缺例。

上游版本、文件或方法变化时先运行 `tools/check_test_sources.py` 核对源文件、方法、哈希和 OpInfo，再实际收集。静态预检不初始化设备，也不替代收集和执行；按当前脚本说明处理非零状态，不直接刷新哈希绕过复核。登记的方法在新版本消失时报告受影响接口，不静默缩小范围。

普通 `torch`/ATen 和 `torch_npu` 算子以 **PTA 对拍框架、MindsporeOpTest 测试仓** 为两个测试基准；后者对应配置中的 `atk_root`，不是 ATK 运行时包。建档时分别确认该算子的测试资产、执行入口和本轮要求；本参考给出的是已经存在的 PTA 映射流程。MindsporeOpTest 的入口按固定仓库实际说明执行，不能推测它已集成进此框架。

普通 torch/torch_npu 算子缺少 MindsporeOpTest 的对应 YAML/JSON 时，先按下节补齐并运行，不能只登记“无用例”就结束。核查其他来源确无原始用例，或补齐后仍因 ATK 源资产/适配缺口无法执行时，在 PR 描述明确写出仓库/版本、算子、补齐情况、阻塞及未覆盖范围，并说明实际执行的其他测试；不得将“无用例”写成通过或双仓验收完成。缺少本机 checkout、依赖未安装、导入/收集失败或尚未执行不能归为“测试仓无用例”，应分别报告和处理。已有用例继续执行，公开 API 检查与 MS 自有回归仍须完成；不为填补报告数字另建公共测试框架。

原生开发记录通过 [阶段检查工具](task-checks.md) 的 `run` 包装现有构建/测试命令；已有 PR 纯验证按 [验证记录协议](execution-protocols.md#已有-pr-验证的记录) 选取可用执行记录方式。均须保留源码 tree、退出码和日志摘要；测试结果的有效比较数和覆盖结论仍须据原始报告填写，不凭退出 0 推断。

## ATK 单算子资产缺失时补齐

适用于普通 `torch`/ATen → mint 和 `torch_npu` → mint.npu。`atk_test_root` 取已确认配置的 `test_repositories.atk_root`；手写规则以该仓 README 的“手写算子 YAML 与生成 JSON”及实际 `tools/gen.py`、`tools/run.py --help` 为准，不在 skill 中复制整份字段规范。

1. **先核对现有资产。** 按完整公开接口、别名和元信息查找 YAML/JSON，不只按文件名判断。已有有效 JSON 就复用；只有 YAML 就生成 JSON；两者都没有时，在 `configs/addon/<算子名>.yaml` 手写本算子配置；算子名沿用已有资产的命名层级，将 `.` 替换为 `_`，例如 `nn.functional.conv3d` 对应 `nn_functional_conv3d.yaml`。已有但过期的配置按目标契约修正，保留原有必验范围。
2. **核对来源并手写配置。** 固定 ATK 版本和源资产，核实 `inputs / tensor_input / method_inputs` 后，填写 `interface`、`params`、双端调用和 `compare`。参数顺序、模板占位及必要的显式改名须与真实输入对应。`fixed_case` 在 `interface` 下；随机元信息比较由 `compare.random: true` 开启。不靠新增占位符凭空扩充属性取值，不通过 shape/dtype 过滤、关反向或放宽容差绕过产品失败。
3. **按 shape 模式生成并复核。** 使用下方真实入口；保留 YAML、ATK 来源 revision、生成器版本/摘要、命令和 JSON 摘要。确认输出非空、case ID 唯一、映射正确，复核抽样/去重/超大输入剔除的实际范围。shape 子集不代表全部 shape、属性、边界或数值分布；未覆盖的本轮必验场景继续按原资产补充，不能缩减已有范围。
4. **用 run.py 双端对拍。** 核实本轮 MS 加载产物、真实 torch/torch_npu 和空闲设备；执行完整生成文件，不用 `--limit` 或临时 `--no-backward` 代替必需验收。分别记录前向数值、有效梯度、异常一致、元信息检查、skip、失败和未验证项；零 case、无可比梯度或退出码零均不能直接称为数值通过。
5. **保留测试资产并创建测试 PR。** 手写 YAML 与复核后的 JSON 留在 MindsporeOpTest，按其 README 纳入范围、锁定摘要与来源记录；在该仓创建或更新本算子测试 PR，将链接放到 MS 算子 PR 正文末尾，已验 SHA 留在测试 PR 和内部记录，按 [两仓交付规则](test-repositories.md#两个测试仓的变更以-pr-交付) 关联本次 MS 实现版本。缺 ATK 设计资产、依赖/插件失败、模板错绑、out 清洗冲突或运行器入口不足时保留具体失败并按公共边界处理，不能伪称该算子无用例；确认是测试仓生成器、执行器或比较器自身问题时，直接按 [测试框架修复规则](test-repositories.md#测试框架自身问题的修复) 修复并随测试 PR 交付，不在算子或配置中规避。缺外部资产/环境则仍如实处理，不能伪造来源或结果。PTA 原始对拍、直接公开 API 和 MS 回归继续独立验收。

示例变量由本次任务赋值：`test_python` 为已核实的解释器，`operator_config_name` 为沿用已有算子名、将 `.` 替换为 `_` 后的配置文件名主体（例如 `nn_functional_conv3d`），`idle_device` 为已分配的空闲设备。先激活对应 Python/CANN 和本任务 MS 产物；ATK Python 包及 PyYAML 按测试仓 README 准备。

```bash
cd "$atk_test_root"
mkdir -p configs/addon cases/generated results
"$test_python" tools/gen.py \
  --config "configs/addon/${operator_config_name}.yaml" \
  --mode shape --seed 1234 \
  --out "cases/generated/${operator_config_name}.shape.json" -v

# 先按 README 核对 JSON 非空、ID、调用和实际覆盖，再执行。
"$test_python" tools/run.py \
  --cases "cases/generated/${operator_config_name}.shape.json" \
  --device npu --device-id "$idle_device" -v \
  --failout "results/${operator_config_name}.shape.failures.json" \
  > "results/${operator_config_name}.shape.log" 2>&1
```

MindsporeOpTest 是测试仓；`third_party/ATK_CIDA` 是生成器当前要求的源资产目录，ATK wheel 是运行时依赖，三者不能混同。`interface.module` 只是元信息，不会自动导入或绑定 `torch_npu`；torch_npu 模板须核实执行器实际可解析且符合目标契约的 PTA 入口，不能把未绑定名称造成的错误当作对拍结果。

## 验收步骤

实现验收与对拍验收必须同时满足。先按 [实现对齐要求](implementation-alignment.md) 检查根因修复位置、推导、输出分配、目标分支及额外执行行为；产品包装中的结果补偿同样不能作为修复。不得仅凭下面的数值结果宣布完成。

1. 从清单定位该算子所有已纳入任务的测试入口，包括前向、反向和相关重载；存量任务同时查找 MS 仓库已有的对应单算子测试，记录两类范围。仅跑一个最小样本不能宣称完成验收。

   反向支持范围先由固定 PTA 的 YAML 和实际实现确定，再核对测试覆盖；缺少用例不等于上游不支持。按输入/输出的可微性、一阶/高阶条件及 dtype 对齐，其中混合类型场景核对每个输入梯度的实际 dtype、shape 和数值；同 dtype 场景也应回归。普通原生算子直接调用已有 Cast helper 属于正常 bprop 实现，不以测试端转换梯度代替它，也不借 MS 自定义节点的 AutoCastAndReduce 推断已自动完成。测试资产不足时补必要的算子专用用例或明确未验证范围，不能无依据把反向标为不在范围。
2. 保存改动前结果或可确认同版本同范围的基线，记录源版本和输入证据。首次源流程失败时用原始 PTA 基线确认；观察器中的 upstream_failure 本身不能证明 PTA 原本失败。
3. 按 [构建与产物](build.md) 在任务指定的构建 checkout 使用精确 commit，按仓库现有流程增量生成、编译、安装或加载，记录命令、退出码及产物。核对 python 路径、mindspore.__file__、实际加载的扩展/产物及目标修改已生效；只看版本字符串不够。
4. 先重跑原失败方法或可用的最小范围，再跑完整的该算子映射范围。适配层可能绕过公开 mint API，因此另外直接调用公开接口，按 PyTorch 目标契约验证位置参数、关键字参数、默认值、None、可变参数和相关重载。对旧写法记录变更后的行为；已说明且符合目标契约的旧写法失效不作为验收失败，不要求为其恢复旧入口。
5. PTA/ATK 对照验收使用原始输入范围、实际 Tensor dtype/shape/stride、dout、原始断言及其阈值。MS 自有存量测试的契约更新按下节单独处理，不混同为篡改上游基准。不能修改种子、删样本、把输出 cast 成相同 dtype、裁剪结果、用 PTA 结果替代 MS、以补零掩盖 None 梯度。禁止将这些补偿从适配层移入产品代码后算作通过；必要转换必须满足实现对齐要求中的 PTA 依据。
6. 新增算子复用现有测试机制，补该算子的声明性绑定/范围及必要调用映射。确认测试仓通用解析、输入重建、反向观察、执行器或比较器自身有问题时，可直接在对应测试仓修复，随测试 PR 交付并复验影响范围；不因涉及共享测试代码而停止或再次询问，不通过规避换取通过。产品公共机制仍按原边界处理。

存量和新增 API 均须按 [API 对齐与 device 审查](new-api-contract.md) 核对每个非豁免参数的实际调用行为。涉及 `device=` 时，验收输出真实设备、默认/显式设备分支和目标范围内的 Meta/pinned 行为，不能由适配层删除 device 后的数值通过代替。`empty` 一类未初始化输出比较 shape/dtype/device 等契约，不比较未初始化数值；缺少硬件或未执行的设备分支明确记为未验证。

新增接口和存量接口变更均须按 [API 文档维护](api-documentation.md) 使用目标仓库的 `ms-document` skill 检查英文文档，并核对中文与已核验英文的内容一致、格式符合现有中文 RST。签名、参数说明、默认值、返回值、异常、支持限制及示例须与最终实现一致；在 `manual_review.docs` 记录 skill 路径、检查范围和结果。PR 的接口变更说明与测试结果对应；文档源检查和文档构建是否执行分别记录。

## 新增用例的平台标记

本项目当前只验证 A2、A5，门禁尚无 A5 机器。新增 MindSpore Ascend Python ST 用例统一用 `arg_mark(plat_marks=['platform_ascend910b'], ...)`，按现有 A2 门禁标签收集；不要使用 `platform_ascend`、`platform_ascend950` 或自行增加 A5 标签。新文件中的新增方法同样遵守，不能因为本轮在 A5 上实测就改平台标签。

`plat_marks` 是测试收集约定，不证明芯片支持，也不会自动检测或切换设备。A5 专属能力在 A2 上沿用目标分支已有芯片检测方式精确 skip，说明原因；不能在 A2 门禁运行未支持分支，也不把 skip 计为 A5 通过。A2/A5 的实际实现和验证范围仍分别记录。CPU/GPU 用例不机械改成 Ascend 标签，多平台用例可保留已支持的非 Ascend 标签。已有用例不因本规则批量重标。

沿用目标 checkout 的 tests/mark_utils.py；onecard + level0/level1 的 Ascend 用例填写本用例合理的 mem_peak，不复制其他算子的数值。验收时核对新增方法实际被门禁标签收集；仅按 node id 本地运行通过不能证明门禁能选到它。

本地测试检查对新增 ST 方法检查显式 Ascend 标签，并检查 ascend 目录新方法是否漏标；保留已有方法的历史标签。通用目录中未标注平台、动态标签或间接导入的用例仍由开发者/reviewer 核查，不能把静态检查通过当作完整平台覆盖证明。

## C++ UT 范围

后续新增和修复算子的任务不再新增 C++ UT，不要求构建、冻结或向 wheel 追加 `ut_CORE_tests`。测试计划和运行器不得将该二进制存在作为验收门禁，也不得仅为获取它开启 `ENABLE_TESTCASES` 或重编整套 C++ 测试。

推导、dtype/shape、非法参数等本次变更通过公开 API 与本仓 Python 单算子 UT/ST 验证；仍须执行任务范围内的 PTA/ATK 对拍和存量 PyNative、KBK 回归。未执行的 C++ UT 记为“未执行（本轮不要求）”，不伪造通过数。该约定不授权删除仓库已有 C++ UT 或禁用 CI 检查；如果本次契约变更影响已有 C++ UT 的预期，仍按下节规则核对并维护，但不把本地构建执行该测试作为交付前置条件。

## 异步异常验收

PyNative 异步负例应在 `pytest.raises` 内先调用接口，再调用目标框架的显式同步，确保延迟的 infer/执行异常仍落在断言范围。MS 使用 `ms.runtime.synchronize()`；PTA 对应使用 `torch.npu.synchronize()`。不要通过 `.asnumpy()`、`.numpy()`、`.item()` 或 `.cpu()` 搬运/读取数据来替代异常同步。数值比较中的数据读取不受此条限制。

```python
with pytest.raises(TypeError, match="float64 is not supported"):
    ms.mint.nn.functional.adaptive_max_pool3d(x, 1)
    ms.runtime.synchronize()
```

同步必须放在 with 内。存在其他前置异步任务时，先在断言外同步完成它们，避免把旧异常误认为当前负例；核对错误签名和栈来源，不以任何异常均算通过。直接 infer 已同步抛错时后面的同步自然不会执行。

完整测试结果与本轮授权范围验收分别记录。`quality.acceptance` 必须指向原始方法报告；保留差异绑定具体方法、输入条件、错误签名和范围依据，未分类新差异不得通过。关键 ERROR 日志的归因状态通过 `quality.logs` 单独维护，数值通过不能代替日志归因，见 [质量证据](quality-evidence.md)。

## 执行模式与 KBK（图模式）回归

模板和报告只列 PyNative、KBK（图模式）两种模式，不把图模式与 KBK 分成两项。此处 KBK 指本项目验收的图模式执行范围；运行时仍须核对实际图执行配置，不以模式名称代替执行证据。

存量算子只修改 PyNative 分支逻辑，KBK 分支保持现状。修改前核实两种模式的既有单算子测试（包括 GRAPH_MODE 参数、jit/Cell、前反向、vmap、动态 shape 等），记录方法、参数化 ID 和必要配置；修改后在最终产物上运行 PyNative、KBK 对应存量范围。PyNative 额外验收本次对齐行为；KBK 验收既有行为保持，不要求同步支持 PyNative 新增或修正后的语义，不以新增 KBK 对齐场景替代既有回归。涉及共享 Python 包装、YAML、infer、枚举、反向或后端绑定时，核查 KBK 的间接影响并做针对性回归。

KBK 新失败先用同环境、同输入和同测试版本的未修改基线复核。确认本次引入时，先尽可能调整或隔离 PyNative/共享改动以恢复旧行为；不得修改其存量预期、删例或增加 skip。若根因确认是图模式公共机制不支持、在本轮算子范围内难以修复，允许登记为 KBK 公共机制新增回归延期，继续其余验收与创建 PR，无需仅因该项再次等待批准；不授权顺手改造图模式公共机制。须保留同环境、同输入、同测试版本的修改前通过及修改后失败证据，说明公共机制根因、已尝试的修复/隔离、难以修复的原因、影响场景和后续依赖。PyNative 本轮必需用例及核心验收必须通过；KBK 失败不计通过，在 PR 与最终报告明确披露。普通实现缺陷、未归因或环境失败不能使用该例外。原有 KBK 失败不纳入本轮修复，保留基线与修改后证据，在 PR 和最终报告单列，不计为通过；缺少基线不能自行认定既有问题。

新增接口按本轮明确范围实现，KBK 未接入/未验证须准确说明；原本不支持 KBK 的存量算子也不因此要求新增公共机制。无法确定原支持情况时先查用例、注册及同环境基线，不凭未运行推断不支持。原支持而未验证的 KBK 属于待补验项，不能作为验收完成交付；引入回归优先修复，只有满足上段条件的 KBK 公共机制新增回归允许带已披露失败继续 PR。确属原有失败或环境阻塞则保留依据并报告，不能新增 skip 或改成 PyNative 绕过。公共机制问题按主入口区分核心路径阻塞和个别场景延期。

PR 的 KBK 行写清“分支逻辑未改、原支持情况、既有用例的修改前后结果、原有失败、已确认的 KBK 公共机制新增回归延期及未验证项”；PyNative 和 KBK 的通过数量、芯片及未验证项分别记录。

## 存量算子的本仓单算子回归

存量开发完成后，除 PTA/ATK 对照外，必须验证 MS 已有的对应单算子用例。先用公开 API、实际导出别名、Primitive 名称查找调用，不只按文件名匹配。常见执行位置包括 `tests/st/mint/`（含 overload）、`tests/st/ops/`、`tests/st/pynative/` 及对应 Python UT；按实际改动选择前向、反向、推导及相关重载测试。已有 `tests/ut/cpp/ops/` 可作为预期核对依据，执行范围遵守上节 C++ UT 约定。记录文件、方法、参数化范围和运行模式，不能只重跑新加的复现用例。

| 失败归因 | 处理 |
|---|---|
| PyNative 旧用例的调用或预期与本次明确的目标契约冲突 | 核实 PTA/目标契约及实现后，允许直接更新对应 MS PyNative 用例；保留原测试意图并验证新契约。KBK 不跟随变更预期，共用参数化测试须分别维护两种模式的契约 |
| 实现引入缺陷，仍不符合目标契约，或破坏了未变更场景 | 回到根因定位并继续修实现；不得修改预期、降低精度要求或增加 skip 掩盖 |
| 一个方法中既有旧契约冲突又有实现缺陷 | 分别处理；更新契约相关部分后仍须定位并修复实现缺陷 |
| 原有失败、环境限制或证据不足 | 核对同环境改动前基线，保留原始失败和未验证范围；不能直接归为用例过时或本次引入 |

以下用例契约更新仅适用于本次授权的 PyNative 变更，不扩展到 KBK。允许更新的典型内容包括：参数更名、顺序或仅关键字约束改变后的调用；经本次对齐确认的 dtype、shape、返回结构、异常预期；旧非法输入变为合法输入时改为验证其实际结果。更新必须有独立的目标契约或 PTA 行为依据，不能拿 MS 当前输出反填 expected。原数值、梯度和边界检查应继续保留；原输入不再适用时说明原因，并用新契约下的等价场景保持测试意图，必要时同时验证旧写法应被拒绝。

本节的契约更新授权只覆盖该算子业务相关的 MS 自有测试，不修改 PTA/ATK 上游正文；测试仓框架自身问题另按已授权的测试框架修复规则处理，不通过删用例、跳过失败、裁剪样本或无依据放宽阈值规避问题。个别公共机制场景延期仍须运行完整来源范围、逐项归因并报告；核心路径缺口按主入口停止。

修改用例或实现后，重跑受影响方法及该算子的相关回归范围，确认产物对应最终源码；涉及实现变化时还须复验受影响的对拍范围。测试修改随本算子提交，PR 列出“原调用/预期 → 新调用/预期”、变更依据、修改前失败及修改后结果。无法运行的设备/模式单列为未验证；定位并修复了引入问题、所需回归通过后才能交付。

## 执行入口

命令以测试仓当前 README 和 `--help` 为准。以下为独立仓入口：`pta_test_root` 取 [路径配置](test-repositories.md) 中 `pta_root` 的实际解析值；`pta_source_root`、`op_plugin_source_root` 取 doctor 实际报告的源码路径，未覆盖时为固定子模块；`test_python` 取本任务核实的解释器；`ms_built_package_parent` 是本任务构建出的完整 MS 包的父目录。先按测试仓 README 安装并核实子模块。skill 的 JSON 配置与测试仓 `parity.local.yaml` 不是同一格式，不把 `MS_OPERATOR_CONFIG` 文件传给 `PTA_PARITY_CONFIG`；通过下列环境变量把已检查的两份源码位置传入运行器。ATK 使用 `atk_root` 对应仓库的真实入口：

```bash
# 先激活本机已验证的 Python 和 CANN 环境。
export PYTHONPATH="$ms_built_package_parent${PYTHONPATH:+:$PYTHONPATH}"
export PTA_PARITY_PTA_ROOT="$pta_source_root"
export PTA_PARITY_OP_PLUGIN_ROOT="$op_plugin_source_root"
cd "$pta_test_root"

"$test_python" -m pta_parity sources check
"$test_python" -m pta_parity operators validate

"$test_python" -m pta_parity preflight --operators "$operator_id" --output "$preflight_report"

"$test_python" -m pta_parity run --devices "$idle_device" \
  --operators "$operator_id" --collect-only --output "$collection_report_dir"

"$test_python" -m pta_parity baseline --devices "$idle_device" \
  --scope-report "$collection_report_dir" --output "$pta_baseline_dir"

"$test_python" -m pta_parity run --devices "$idle_device" \
  --operators "$operator_id" --output "$parity_report_dir"

"$test_python" -m pta_parity summarize "$parity_report_dir"
"$test_python" -m pta_parity summarize-baseline "$pta_baseline_dir"
```

无设备静态预检与真实收集分别报告；动态定义需要实际收集确认，不能通过删除方法消除预检告警。补充的 `direct_cases/`、`operator_checks/` 不自动进入 `run` 的 YAML 范围，应按接口需求单独执行并记录，不能把配置校验或静态列出任务数计为精度通过。

只有任务明确冻结旧 `tests/st/pta_parity/` 资产时，才按该 checkout 的 README 使用 `tests.st.pta_parity` 模块和对应脚本；不将历史报告重新标为新独立仓的结果。

`--operators` 按接口 YAML 选择登记方法；`--files` 仅在核实逻辑入口后用于诊断。多个已纳入任务的重载和接口应覆盖。不要编造当前工具不存在的方法过滤参数；如为诊断缩小运行范围，验收仍须恢复完整的目标范围。

## 结果归类

| 观察结果 | 结论和动作 |
|---|---|
| 对拍通过，但根因仍在，或新增无 PTA 依据的补偿行为 | 实现验收失败；撤销完成结论，回到根因修复，不交付该方案 |
| PTA 基线通过，MS 直接复现同一失败 | 产品问题候选，继续源码定位；确认根因后修复 |
| 只有观察器执行失败 | 先检查映射、输入和断言；不直接归因 MS |
| PTA 算子调用失败，MS 在同一输入下也失败 | 该调用的拒绝行为对齐；记录两侧错误与调用阶段，不计数值精度通过。源方法提前停止后的其他输入仍未覆盖 |
| PTA 源断言失败，但目标算子调用成功 | 对已执行调用直接比较 MS 与 PTA 的结果；一致的调用计对齐，未执行的后续调用单列为未覆盖 |
| 已确认暂不跟进的 layout、sparse 等机制缺口 | 按精确用例及原因登记延期；不要求 PTA 全绿，不把延期项计为对拍通过 |
| 导入、收集、适配或设备故障 | 不按“PTA 失败、MS 失败”计通过；定位测试或环境问题 |
| 随机输出/未初始化内存无法逐元素比较 | 比较依据不足，不是产品数值错误；不更改公共规则绕过 |
| shape/dtype/别名/梯度有无不一致 | 行为差异，和数值容差失败分开定位 |
| 两边都拒绝输入但异常不同 | 异常契约差异；不称为计算精度错误 |
| out 排除、skip、未命中、适配阻塞、收集缺口 | 未验证，单独计数 |
| 只有前向有效比较 | 只能报告前向通过；反向需要实际梯度证据 |

通过报告至少包含：选中/收集/执行的方法数，pass/fail/block/skip/excluded，前向和梯度有效比较，原问题修复前后，对齐后的 API 参数验证及旧调用影响，MS 存量单算子回归及用例修改依据，全部未覆盖项及原因。汇报方法通过率时，有效分母只计算原始 PTA 通过且实际命中目标接口的可比较方法；原始 PTA 失败、跳过、未执行及无目标调用单列，不放入分母。原始 PTA 通过而 MS 对拍失败的目标方法仍计入有效分母并记失败；已通过方法内的非目标算子事件失败也应保留方法整体失败状态，并单列目标算子调用结果。不得以有效通过率覆盖原始范围及整套状态。不同类别不重叠的统计才能相加；方法数不是算子数。保留每轮命令、退出码、报告位置及版本；混合全量和定向回归时明确说明，不伪称最终版本全量重跑。

测试包含输入主机中转，只作精度和语义验证；不拿耗时评价算子性能。上游版本更新后哈希和范围不匹配须重新核对，不静默跳过新增或变化测试。

发布前的模式/产物检查按 [执行证据](execution-evidence.md) 填写。方法 raw passed 不替代调用级覆盖；共享方法中排除的 out、未映射方法、无数值或契约检查的调用必须保留明细，先核对归属与范围，不将它们算作完整覆盖。原方法执行但未触发目标接口时记为 `no_target_call` 并核对原始基线，不计目标覆盖；同一方法里的 Tensor 原地接口等旁支调用也不得计入目标公开 API 的有效检查。数值比较与符合原用例预期的异常契约分别计数。对拍负例使用既有工作进程显式同步，不读取输出/梯度；输入准备阶段先排空，不能把准备阶段异常冒充目标调用的预期异常。原始方法为 passed 且内部调用为 `both_raised` 时，只在原用例明确断言异常、PTA/MS 异常类型、消息和阶段契约均匹配、输入一致且有原始报告时计为异常契约通过；不计入数值比较。原始 PTA 方法失败时，前面已经完成的数值比较仍计入有效比较；失败调用仅在原始基线有同一错误、MS 也在目标调用处失败且阶段和入口核对通过时记录为上游失败，不计数值通过。若原始方法失败且映射目标调用出现数值差异或无法比较，在 `quality.acceptance.exceptions[].upstream_difference` 中按事件 index、call、status、phase、error_signature 逐项登记，保留原始基线错误与映射报告；差异不计通过，前面实际通过的目标调用仍可单独计数。未登记、签名变化或非目标调用不得借此放行。

未初始化输出只验 shape、dtype 等元数据时，`quality.acceptance.kind=contract`：原始 PTA 方法需通过，映射事件须标记 `metadata_only` 和 `uninitialized_output`，数值验证计零。API/ST 的局部公共机制延期单独列入 `api_deferred`，附原始 JUnit 和未受影响用例复跑 JUnit；延期 ID、输入条件、失败签名必须与任务预先登记内容及原始失败逐项一致。该类报告明确 `whole_suite_passed=false`，不能写成全量通过。

## 存量 PR 的逐方法统计

保存三个完整的报告目录到任务证据目录或长期保留的验收目录。original 使用同范围独立 PTA 基线完成汇总后的目录。before、after 使用同版 run_suite 对单一目标接口的报告。确认硬件、框架产物与实际运行记录一致。不同设备编号可以对应同一芯片型号。缺少修复前报告时用父提交或已核对算子实现一致的产物补测。

在最终算子 worktree 提交后执行以下命令。每种实际验证的硬件运行一次，将输出原样填入 PR 的 PTA 对拍栏。

```bash
python <skill目录>/scripts/paired_results.py --task <task.json> --chip A2 \
  --original <PTA基线报告目录> --before <MS修复前报告目录> --after <MS修复后报告目录>
```

命令检查两侧测试计划、源文件哈希、适配代码哈希和比较规则，按源文件及运行时方法 ID 与 PTA 原测逐项核对。任务目录中的 pta-pair-A2.json 或 pta-pair-A5.json 记录原始文件路径、SHA256、排除原因和每个有效方法前后是否通过。pre-push 与 delivered 均从原文件复算。改动原文件或任务源码树须重新审查结果并生成对应记录；不要用手改 JSON 修正计数。硬件表仅填实际确认的芯片，版本和芯片来源继续用执行回执核验。新增 API 的独立验收沿用新增流程。

### 原始方法标识与补充验收

PTA 方法以 `(source, case)` 为唯一标识；同名方法分布在不同文件时分别保留。异常记录使用同一标识，旧记录仅在方法名唯一时可省略 source；禁止删掉一个真实方法消除冲突。调用数只统计当前报告范围，完整范围与筛选子集的计数分开保存。

PTA 原始方法报告仅决定 PTA 修复前后的分母。补充 API/native JUnit 分别记录，不伪装成 PTA 方法，也不改写已实测的配对结果。数值验收可用 `api_junit`、`api_unaffected_junit`、`api_deferred` 保存补充 API 延期证据；native 使用对应的 `native_*` 字段。每项保留失败条件、签名和文件哈希，原始失败集合必须与声明一致，未受影响复测必须对应原通过集合，整体标为部分通过。

存量 native/KBK 失败不得仅凭前几个开发版本同样失败就归为既有问题。native 延期还须提供 `native_baseline`：同一测试范围在未修改 base 上的 JUnit、runtime 来源和产物 manifest，三者均带 path/sha256。manifest.commit 须等于任务 base_commit，加载库须属于该产物；基线通过或跳过的实例不能作为既有失败延期。基线通过、修改后失败时，仅允许上文已诊断并尝试修复的 KBK 公共机制回归按新增回归延期，不能冒充既有问题；其字段及门禁见执行证据。基线跳过仍不是通过证据。基线失败也不自动证明根因相同，仍须核对真正执行路径和公共机制影响面。其他新失败、环境错误及未归因失败继续定位。
