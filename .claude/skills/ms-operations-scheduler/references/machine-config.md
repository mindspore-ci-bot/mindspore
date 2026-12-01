# 机器配置与 A5 迁移

可编辑入口是 `machine.local.yaml`。它保存机器输入；state/config.json 保存展开路径、固定版本、源码快照和运行指纹，由工具生成，不手工搬改。

运行代码随本 skill 打包在 `scripts/scheduler/`，无须保留原机器的 opdev checkout。模板最多支持 8 个执行位和 8 个编译槽，设备列表默认留空；按目标机器填写已分配的设备、模型和实际路径后初始化新 state。

## 要配置什么

| 配置 | 内容 |
|---|---|
| paths | MindSpore、Python、算子 skill、state、worktrees、locks；可增加工具链、CANN 等命名路径 |
| agent | codex/opencode、CLI 可执行文件、model、Codex profile 或 OpenCode agent、CLI 环境变量引用 |
| target | 目标代码仓、PR 分支和开发基线 |
| resources | A2/A5 等芯片类型、分配的物理卡号、执行位、编译槽、测试并发、空闲显存阈值 |
| sources | PTA、op-plugin、对拍框架的仓库位置及完整 commit；启用 ATK 时增加 sources.atk |
| testing.parity | 可写的测试仓、测试分支、允许提交的配置目录 |
| testing.atk | 本批是否要求 ATK；缺仓不自动当作通过 |
| testing.baseline | 本机器实测的修复前 commit 和冻结产物；A5 不填写 A2 产物 |
| runtime | CANN 等环境脚本、PATH/库路径前缀、额外 Python 路径和普通环境变量 |
| build | 官方 build.sh 参数、每槽 jobs、编译工具链、特殊 include/link 参数、ccache 和依赖缓存 |
| delivery | GitCode token 环境变量名、已有凭据文件位置 |
| timeouts | 开发、编译、测试、审核等阶段超时 |

`paths` 支持 `~`、相对当前 YAML 的路径、`${paths.xxx}`，以及非秘密变量 `${env:NAME}`。引用循环、拼错的引用会报错。Python 虚拟环境的调用路径保留，不把软链接展开成基础 Python。

模型为 null 时沿用 CLI 默认模型，预检查会提示未固定；跨机器建议明确填 model。模型是否在服务商可用仍需实际服务确认，machine-check 不调用付费模型。现有算子会话继续使用已绑定的 settings，不因机器默认模型改变而静默更换会话。

OpenCode 示例：

```yaml
agent:
  kind: opencode
  executable: opencode
  model: your-provider/your-model
  agent: build
  extra_args: []
  environment:
    OPENCODE_CONFIG: ${paths.workspace}/agent/opencode.json
    MODEL_API_KEY: {from_env: MY_MODEL_API_KEY}
```

provider/baseURL 等仍由对应 CLI 的配置文件管理，集中在本 YAML 指定该文件的位置；API key 通过环境变量引用或既有 CLI 凭据提供，不展开到 state、session settings 或导出的 YAML。Codex 使用 executable、model、profile，可在 environment 指定 CODEX_HOME；extra_args 用于 OpenCode。

## 新机使用

在配置的 Python 环境安装随 skill 提供的项目，或使用 `scripts/scheduler/bin/opdev`（通过 `OPDEV_PYTHON` 选择已安装 PyYAML 的解释器）。路径以当前 machine YAML 所在目录解析：

```bash
export OPDEV_SKILL_DIR=/absolute/path/to/ms-operations-scheduler
export OPDEV_PYTHON=/absolute/path/to/python
export OPDEV_OPERATOR_SKILL=/absolute/path/to/ms-operator-dev
"$OPDEV_PYTHON" -m pip install -e "$OPDEV_SKILL_DIR/scripts/scheduler"
cp "$OPDEV_SKILL_DIR/scripts/scheduler/examples/machines/a5.yaml" machine.local.yaml
# 编辑机器路径、模型、卡号、源码 commit 和构建工具。
"$OPDEV_PYTHON" -m opdev machine-check machine.local.yaml
"$OPDEV_PYTHON" -m opdev machine-check machine.local.yaml --runtime
"$OPDEV_PYTHON" -m opdev --machine machine.local.yaml init
"$OPDEV_PYTHON" -m opdev --machine machine.local.yaml start --background
"$OPDEV_PYTHON" -m opdev --machine machine.local.yaml progress
```

普通预检查不执行环境脚本；`--runtime` 读取配置的环境脚本，检查 CLI/ccache 可执行文件并导入 torch、torch_npu 返回版本，不运行 NPU 算子、不验证模型额度或精度。

`--machine` 自动加载配置的环境脚本并设置路径，init/start 不依赖原机器保存的长 PATH。生成的阶段命令统一使用 paths.python。新任务默认继承 resources.chip；显式指定其他芯片的任务仍按其声明等待对应设备，不偷偷改写。

build.args 是当前 MindSpore 官方脚本参数，resources.chip 是测试芯片分类，两者不混为一个字段。模板保留当前使用的 `-V 910`，不要把 A5 直接改成未经当前源码支持的 `-V 950`；目标分支和 CANN 的 A5 构建需在实机验证。

## 当前机器改配置

```bash
"$OPDEV_PYTHON" -m opdev --machine machine.local.yaml stop
# 等当前 worker 退出，修改 YAML。
"$OPDEV_PYTHON" -m opdev machine-check machine.local.yaml --runtime
"$OPDEV_PYTHON" -m opdev machine-apply machine.local.yaml --reason '说明本次修改'
"$OPDEV_PYTHON" -m opdev --machine machine.local.yaml start --background
```

配置变化后不能直接用旧固定记录启动。machine-apply 在停止服务、无运行 worker 时备份配置和数据库，更新机器设置和指纹，不恢复 blocked 任务。它不允许搬移现有 state、源码、worktree 或锁目录，也不暗中更新源版本；换位置/换芯片使用新 state，源版本升级使用明确的版本升级流程。

导出现有队列的可编辑输入：

```bash
"$OPDEV_PYTHON" -m opdev --state /path/to/state machine-export --output /path/to/exported-machine.yaml
```

导出不覆盖已有文件，不包含完整 PATH、运行快照或凭据值。旧自定义构建 wrapper 的隐含编译参数不能自动推断，导出后核对 build；自定义 wrapper 中的工具链、libnuma、ccache 等参数也需显式配置。

## 构建缓存和产物

portable_build 仍调用官方 build.sh。jobs 是每槽并发数，8 槽应结合机器 CPU、内存设置总并发。固定槽保留 CMake 和对象；配置里指定 compiler、include、link 和缓存位置，不在通用脚本里写用户名、conda 环境名或历史构建目录。

dependency_reference 可选：仅从依赖配方一致的本机已构建 checkout 准备冷槽源缓存。已有缓存没有匹配记录时要求明确核对，不自动清理对象。需要复用温缓存时用 recipe_reference 核对配方，并沿用同槽目录，不重置依赖。A5 无参考缓存时直接走官方冷构建。

通过 wheel_pattern 选出本轮唯一新增/更新的 wheel，再复制到槽内固定产物入口，避免写死 MS 版本、Python tag 和架构文件名。旧 wheel 未变化、多个候选均拒绝；不是挑目录里最新的旧文件。

## 迁移范围

迁移 opdev 源码、`ms-operator-dev` skill 的完整目录（含 references/scripts）、指定版本的 MS/PTA/op-plugin 和已提交的对拍测试分支，以及 CLI 配置。opdev 自带的 `skills/opdev` 可安装到新机 skill 目录；paths.skill 指向独立的算子 skill，不是调度 skill。测试仓在新机用独立 clone 指向测试分支，避免复制旧 worktree 中指向原机器的 .git 链接。

不把 A2 的编译目录、冻结 wheel 或任务 state 当作 A5 已验证结果。历史报告保留为档案；新机初始化独立 state，重新建立基线和设备验收。复用旧会话/工作树属于单独的状态迁移，不是替换 YAML 路径就能完成。



主 Agent 审核范围在机器 YAML 的 `review.primary_scope` 配置。version=2 默认使用 `pr_issue_format`：仅审核 PR 和 Feature Issue 的格式与内容组织，复用既有测试结论；主 Agent 不重复执行测试、不作编译前实现方向审核。算子会话的代码复核和宿主必需验收不受影响。旧的完整主审模式可显式填 `implementation_and_delivery`。
