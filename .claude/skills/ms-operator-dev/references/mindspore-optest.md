# MindsporeOpTest 算子开发与验收

适用于普通 torch/ATen 和 torch_npu 算子的独立对拍测试仓。使用已确认的 `test_repositories.atk_root`，在本算子独立分支/worktree 中工作。先核对实际 `tools/gen.py`、`tools/run.py --help` 和已有资产；命令及字段能力以固定版本源码为准。仓库旧 README 的目录示例与本页不一致时，新增资产按下面的目录约定编写，不在算子测试 PR 中修改 README。

## 文件分工

| 文件 | 内容 |
|---|---|
| `configs/mint/<配置名>.yaml` | 双端接口、参数映射、调用模板、比较配置和反向开关 |
| `assets/atk_addon/<完整上游 API>.yaml` | 手写 ATK 格式的输入设计，例如 `torch.add.yaml`、`torch.layer_norm.yaml`；API 中的点号保留 |
| `tools/asset_map.py` | 接口到设计 YAML 的仓库相对路径映射，保留其他算子的已有条目 |
| `cases/<配置名>.json` | 由 `gen.py` 生成、复核并实际执行的产物，不手工编造或修改 case |

配置名沿用目标接口已有约定，点号可转换为下划线；这不适用于 `assets/atk_addon` 中保留完整 API 的文件名。历史有效资产可复用，本次修改只整理该算子的资产，不批量迁移无关文件。

`assets/atk_addon/` 本身表示手写资产。来源依据和范围说明写在测试 PR 正文，不新增算子专属 `*.provenance.json` 或重复的手写标记文件。流程不依赖 `assets.lock.json`、`tools/check_assets.py`，不恢复这些已移除的文件，也不另建替代清单或检查器；继续复用现有任务记录、运行日志中的版本和摘要。

## 编写两份 YAML

1. **先定覆盖范围。** 按完整公开 API、别名、已有 YAML/JSON 和固定 PTA 原测核查。已有 JSON 的一个 case 不等于该算子只能测一个场景；追查它来自真实 ATK 抽样还是单条手写矩阵。新增输入设计使用 ATK YAML，不把一条 PTA 矩阵手写成设计 JSON 再冒充 ATK 的生成覆盖，也不复制 case 凑数量。
2. **对拍 YAML 只负责调用。** 填写 `interface.module/name/atk_name/source`、`params`、`torch_call`、`mint_call`、`compare` 和所需 `backward`。`params` 顺序和模板占位必须对应 ATK 的实际 `inputs / tensor_input / method_inputs`；两端参数不同则显式映射。`interface.module` 不会自动导入 torch_npu，须核对执行器中的真实可调用入口。
3. **设计 YAML 负责输入。** 使用 ATK 的 `api/api_type/version/name/backward/dtype_numbers/standard/inputs` 等实际支持字段；tensor 的 `dtypes.values`、`shapes.dim_numbers/dim_values` 和 `ranges.valid.values` 分别定义类型、形状候选和数值抽样。属性同样在输入设计中定义，不在调用模板里凭空扩展其取值。
4. **先核对约束，再写候选。** 优先查对应 CANN 算子官方文档，记录文档版本、适用芯片与当前公开 API 的映射，再与固定 PTA 契约/原测试核对。形状上限、空 tensor、dtype、格式和属性范围不能凭经验编造；文档未规定数值上下界时，沿用有依据的 PTA 分布或说明测试抽样选择，不把 `[-1,1]` 等采样区间宣称为 CANN 支持边界。`max_length` 是生成规模保护，不代表算子的能力上限。
5. **检查参数之间的关系。** ATK 可以独立组合各输入的 dtype、shape 和属性。逐项核对广播、归一化后缀、输入间 shape/dtype 关系，以及 softmax 的 `-rank <= dim < rank` 等条件；不能只确认每个字段单独在范围内。明确区分正常与异常输入，`ranges.invalid` 也须有真实非法条件，不能把合法的 `dim=0` 标为非法。

例如 LayerNorm 的 `[N,M,1024]` 输入与 `(1024,)` normalized_shape、`[1024]` affine shape 必须对应。输入可覆盖 FP32/FP16/BF16 时，把 weight/bias 统一设为 FP32 是满足其关联 dtype 约束的一种设计；不是所有算子都允许这样写。覆盖同 dtype affine、None 或其他归一化宽度时，应补对应的真实设计，不能把这一示例称为完整接口覆盖。`standard.acc` 也不等于 `run.py` 自动采用了 ATK 的所有精度算法；核对实际 `compare` 实现。

## asset_map 与生成

对拍 YAML 的 `interface.name` 默认作为映射键；需要独立键时填写实际支持的 `interface.asset_map_key`。映射值使用相对于测试仓根目录的路径：

```python
ASSET_MAP = {
    "layer_norm": "assets/atk_addon/torch.layer_norm.yaml",
}
```

不提交 `/home/...` 等机器路径，也不通过伪造 `ATK_CIDA` 目录让错误路径偶然可用。先确认本次测试仓版本已支持仓库相对映射；若旧版仅支持 CIDA 路径，复用已交付的工具修复或按测试框架修复规则补最小改动，不重写生成器。

外部 `third_party/ATK_CIDA` 是一种设计来源，并非所有生成路径的必需目录；有可用的本地设计 YAML 和所需 ATK 运行依赖/插件即可按实际能力生成。缺官方资产时可按上述契约、CANN 文档和 PTA 范围编写设计，明确其实际覆盖，不因没有 CIDA 就停工或省略验收。缺真实必需的依赖/插件时安装、获取或保留具体阻塞，不能伪造来源。

以下变量取本次确认的测试仓、解释器、配置名和已分配设备；已获授权的设备共享按该范围执行，不自行改全局调度策略。激活本机 CANN 后，增加本轮 MS/ATK 路径时保留原有 `PYTHONPATH`，避免覆盖 CANN 的 Python 依赖路径。

```bash
cd "$atk_test_root"
mkdir -p configs/mint assets/atk_addon cases results
"$test_python" tools/gen.py \
  --config "configs/mint/${operator_config_name}.yaml" \
  --mode full --seed 1234 --out "cases/${operator_config_name}.json" -v

"$test_python" tools/run.py \
  --cases "cases/${operator_config_name}.json" \
  --device npu --device-id "$allocated_device" -v \
  --failout "results/${operator_config_name}.failures.json" \
  > "results/${operator_config_name}.log" 2>&1
```

正常交付使用 `full` 模式生成并验证；`shape` 可用于开发期紧凑抽样，不能默认以其替代已要求的 full 范围。full 使用设计中的抽样设置，也不代表穷举全部候选组合。确需其他范围时按用户授权/测试计划说明，不用 `--limit`、临时关闭反向或过滤失败输入缩减必验范围。

生成后核对非空、case ID 唯一、参数绑定、实际 dtype/shape/属性/分布和规模剔除；同时核对重复抽样、去重对不同属性场景的影响。记录候选与实际覆盖、未覆盖项，不只报数量。修改设计或调用配置后重新生成受影响产物；同种子重复生成，并在不同目录/仓外工作目录复验相对映射、生成和实际输入重建。

## 对应算子 PR 的真实双端验收

固定对应 MindSpore 算子 PR 的精确 head 和测试仓提交，加载该源码构建的产物，核实实际 Python 包及库来源。已有正确产物可复用，不做无关重编；不能用本机默认安装包、另一算子槽位的产物或历史单 case 结果替代新资产验收。正式结果必须来自真实 PTA/torch_npu 与 MindSpore Ascend PyNative 对同一重建输入的完整执行；CPU 前向、梯度或生成成功只算各自的诊断/准备结果。

- 正常输入核对前向值、输出 shape/dtype 及所需的各输入梯度；空输出、元信息检查、无可比梯度和未验证芯片分别记录。
- 执行器捕获的双端算子异常按 PTA 的异常类型对齐：类型相同为异常行为测试成功，不要求错误正文相同；异类型或单端异常为失败。输入生成、绑定等执行器内部失败单独定位，不能作为算子异常对齐。
- PTA 成功而 MS 失败，或二者异常类型不同，先保留原始失败，再按 PTA 契约修对应 MS 算子的产品行为；不能删样本、改输入、吞异常、放宽阈值或归一化错误来凑通过。确认是 gen.py/run.py 或比较器自身问题时，可直接修复并随该算子的测试 PR 提交，按 [测试框架修复](test-repositories.md#测试框架自身问题的修复) 保留原失败、补回归并验证受影响范围；不强制拆分框架 PR 或独立 commit。
- 将数值通过、有效梯度、同类型异常成功、元信息、skip、失败和未验证分别统计。`run.py` 总 PASS 可能含异常成功，不能直接称为全部数值通过；复跑、多个输出和多组梯度都不增加 case 数。

## 交付

按 [测试仓交付](test-repositories.md#两个测试仓的变更以-pr-交付) 创建或更新已有算子测试 PR，提交两份 YAML、必要的相对映射和生成 JSON；不修改 README，不提交依赖包、临时生成目录或日志。PR 正文说明背景、原覆盖缺口、输入范围依据、方案、实际覆盖、MS/测试精确版本、前反向结果及未验证项。测试输入或工具变化须复验受影响范围；仅说明文件变化可复用仍有效的运行证据，不重跑无关编译/测试。

实际验收完成后更新 MS 算子 PR 的结果和测试 PR 关联，使用共享正文生成器及原始报告，不手改统计数字。保留旧版本的历史证据；未经复验的新 head 不覆盖旧芯片结果。用户明确要求直接合入现有测试 PR 时按授权合入，不为同一改动另开 PR。清理本算子临时 worktree/依赖和生成中间文件，保留正式资产、原始报告及可复用编译槽/build/ccache。
