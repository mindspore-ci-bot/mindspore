# API 中英文文档维护

三方适配接口的英文源通常在 `mindspore/python/mindspore/msa_thirdparty/<库名>/` 的公开函数 docstring，中文沿目标库已有 RST 布局维护，例如 `fla_npu/docs/chunk_kda_fwd_finalize_zh.rst`。跟踪真实导出和文档索引，不把三方接口挂到 mint.npu 索引；其余英文检查、中文一致性和真实支持范围规则同样适用。

存量接口对齐和新增接口均使用本说明。先找到目标公开 API 的真实文档源，再按其现有格式编辑。同步本次新增/变更的签名、参数、默认值、返回约定和相关示例；纯实现修复仅更新因此失实的内容，不扩写无关说明。

## 定位真实文档源

以下为本仓库已核对的路径类型，换分支后重新跟踪导出及生成来源，不根据同名文件直接判断。

| 文档类型 | 查找位置与已核对例子 |
|---|---|
| 中文 API 页面 | `docs/api/api_python/mint/` 下对应 RST，例如 `mindspore.mint.func_empty.rst`、`mindspore.mint.func_all.rst`；nn 等子入口按实际索引查找 |
| mint.npu 自定义接口 | 中文 `docs/api/api_python/mint/mindspore.mint.npu.npu_xxx.rst`；英文检查 `mindspore/python/mindspore/mint/npu/__init__.py` 中真实导出函数的 docstring，或其实际生成文档源 |
| 英文手写入口 | 公开导出所指向的 Python docstring，例如 `mindspore/python/mindspore/mint/__init__.py` 中的 `all` |
| 英文 API 重载文档 | `mindspore/ops/api_def/function_doc/*_doc.yaml`，例如 `empty_doc.yaml`；Tensor 方法另查 `method_doc`，不能误改成 mint 文档 |
| 英文自动生成算子文档 | `mindspore/ops/op_def/yaml/doc/*_doc.yaml`，例如 mint.cumsum 实际导出 cumsum_ext 对应 `cumsum_ext_doc.yaml` |
| 英文索引 | `docs/api/api_python_en/mindspore.mint.rst` 等，通过 autosummary 引用公开对象；不假定每个 API 都有独立英文 RST 正文 |

API 重载的英文文档加载可追踪 `ops_generate/api/functional_overload_py_generator.py`。修改 YAML 或手写 docstring 等真实输入，不直接修补生成的 `functional_overload.py`、自动生成 docstring 或 HTML。已有索引一般不因参数调整而更改；新增公开入口时核查相应中英文索引。

新增 `mint.npu` 接口时核对中英文 `mindspore.mint.rst` 的 NPU 自定义算子索引，使用完整公开名 `mindspore.mint.npu.npu_xxx`。沿用目标分支已有栏目，不为每个算子重复创建模块或栏目。

## 公开主签名与内部重载

公开文档的主签名以目标版本官网为展示基准，实际调用契约仍须核对固定版本绑定和实现；两者分别记录。不要将 ATen 注册名、Primitive 拆分或生成解析候选逐个搬到主标题，也不因官网写了合并默认值而在实现中提前补参、改变重载选择。

- 官网使用统一主签名时，中英文保持同一展示方式。例如 `random_(from=0, to=None, *, generator=None)`；正文简要说明一个位置参数表示上界，以及显式下界/可空上界的调用限制，不在开头罗列三个内部重载。
- 官网本身公开多个重载时，可按已有 `:noindex:` 等格式说明，例如 `normal` 的 Tensor/Scalar 组合。不要机械合并所有重载；也不要在英文开头堆放重复、无法区分类型的裸签名。
- `*args, **kwargs` 转发包装须检查最终导出对象是否仍能展示真实公开签名；需要时在真实 docstring 或文档 YAML 中补签名，不把包装器形参当成面向用户的接口定义。
- 函数、Tensor 方法和 nn.Cell 构造函数分别核对。例如 functional dropout 的 `(input, p, training, inplace)` 不能写成 `Dropout` Cell 的构造参数。PR 接口表同样遵守，不将多个入口共用一份错误定义。

主签名中的参数应在对应说明中有类型、默认值和限制；不能出现“主签名只有 generator，参数表却有 from/to”这类脱节。MS 未接入的参数或与实际绑定不同的官网表述，仍按 API 契约准确说明，不能照抄成已支持。

## 英文检查与中文同步

新增算子和存量接口变更的英文文档，必须读取并使用目标 MindSpore checkout 中的 `ms-document` skill 检查。按 [配置与预检](environment.md) 的 `skills.document` 显式路径或目标仓 frontmatter 名称定位；现有仓常见位置为 `.claude/skills/ms-common-document/SKILL.md`，其名称为 `ms-document`，目录名与 skill 名不同。切换分支或机器后重新定位该 skill，不用本文摘要代替读取，也不固定个人机器的绝对路径。

按该 skill 检查适用的英文 docstring / API doc YAML：栏目、参数、dtype、shape、返回值、异常、支持平台、数学表达、示例和新增版本信息。dtype、平台、版本号和 YAML 结构须以最终实现、发布信息及当前生成器为准，不照抄 skill 示例中的支持矩阵或版本号。

英文内容核验后，同步中文文档的签名、参数顺序、默认值、shape/dtype、返回值、异常、支持限制和示例含义；中文沿用现有 RST 栏目和书写格式，无需复制英文排版。两种语言对同一接口的功能描述和限制必须一致；纯实现修复仍只更新失实或本次变更涉及的内容。

在任务记录的 `manual_review.docs` 中写明实际使用的 `ms-document` skill 路径、检查的英文源文件、发现问题及处理结果，并记录中文一致性核对。此项检查与 YAML/Sphinx 构建分别记录，不能把使用 skill 检查写成文档构建通过。

## 沿用文档格式

- 中文 RST：保留标题与下划线、`.. py:function::` / `.. py:class::` 等指令、缩进及重载 `:noindex:` 结构；同步签名与“参数：”“关键字参数：”“返回：”“异常：”中受影响的内容。参数名、类型和默认值按原文件的强调、引用及代码字面值格式书写。
- 英文 YAML：保留算子键名、`description: |` 和缩进；按当前来源使用 `Args:`、`Keyword Args:`、`Returns:`、`Raises:`、`Supported Platforms:`、`Examples:`。手写 docstring 沿用相同栏目或该模块原有格式，不在文档源中混入 Markdown PR 模板。
- 位置参数与仅关键字参数的归类应对应最终接口。中文默认值说明与英文 `Default:` 同步，特别核对 `None`、省略参数及不同重载的含义；不能只修改展示签名而遗漏正文。
- 对 PTA 因 dtype 不支持而回退 CPU、MS 按约定在 infer 拒绝的分支，中英文均须明确不支持的 dtype 和设备，并写入对应类型异常说明；不得保留 CPU 回退或完整支持的表述。
- 支持范围、异常、dtype 和示例以 MS 最终实现及验证证据为准，不直接照搬 PyTorch 文档声称未接入的能力。原模板里无关的旧错误不顺手扩大修复。
- 新增参数必须补齐中英文参数说明；移除或更名时清理旧说明，涉及的示例改为最终有效写法。是否需要增加说明取决于本次接口变化，不再以“旧文档没有提及”为禁止补充的理由。

## 核对与交付

1. 对照最终实现及生成签名，核对中英文参数名、顺序、默认值、关键字限制、类型、返回值和涉及示例；多重载分别核对。公开函数是 `*args, **kwargs` 时继续检查真实参数解析。
2. 按仓库现有工具校验 YAML、文档生成或 Sphinx 构建。修改生成文档源时，通过真实生成入口在临时目录核对附着后的 docstring/主签名，并检查生成 Python 语法；不只查看 YAML 原文。只修改手写 RST/docstring 时做相应格式检查。记录实际执行的检查，缺少完整文档构建环境时如实写未执行；生成成功或语法检查通过不能写成 Sphinx HTML 构建通过。纯文档修改先核对执行代码及生成接口是否未变，按 [非执行内容复用](build.md#非执行内容变化的证据复用) 处理，不为刷新版本标识重编或重跑无关数值用例。
3. 在 PR 修改说明中写接口变化，在测试栏目写验证结果；注明中英文源文件和各自修改。官网发布若依赖独立 Doc 仓，按仓库要求说明已完成和待完成事项，不把本仓修改当作官网已更新。

接口变更时不能因文档原来正确而保持旧签名。没有接口变化且原文仍正确时，记录已核对，无需为满足流程制造文档 diff。
