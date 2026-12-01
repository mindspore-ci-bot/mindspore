# 迁移与依赖边界

复制整个 `ms-operations-scheduler` 目录。调度器不再要求原机器的
opdev checkout、个人 shell 初始化文件或私有 Python 安装路径。
`bin/opdev` 通过自身位置确定包目录；`OPDEV_PYTHON` 选择目的机器解释器。
可用 `python -m pip install -e scripts/scheduler` 安装命令行入口。

| 依赖 | 来源与要求 |
|---|---|
| 调度器模块、恢复协议、机器模板、离线测试 | 随本 skill 提供 |
| Python / PyYAML / Git | Linux，Python >=3.10、PyYAML >=6，安装到选定环境 |
| 算子实现和验收规则 | 完整配套 `ms-operator-dev`，通过 `paths.skill` 显式指定；相邻安装可复用，不随本 skill 重复打包 |
| 模型执行器 | 目的机器的 Codex 或 OpenCode CLI、可用模型及凭据；`agent` 显式配置 |
| MindSpore / PTA / op-plugin / parity / 可选 ATK | 固定版本源码和已提交测试资产；通过 `paths`、`sources`、`testing` 指定 |
| CANN / 驱动 / NPU / 编译器 / ccache | 目的机器安装，通过 `runtime`、`resources`、`build` 配置；无可用设备时不执行设备验收 |
| GitCode 发布凭据 | 本机已有凭据文件或环境变量引用，不提交令牌，不复制原机器凭据 |

`examples/machines/a5.yaml` 是可编辑模板，不是已通过 A5 验证的机器配置。
模板设备列表默认为空；源码 commit、目标分支、构建参数和配套 skill
都需核对，模板预检查失败应报告缺项，不自动下载或选用替代版本。

跨机使用新 state，按目的芯片重新建立基线和有效验收。
不复制旧 `machine.local.yaml`、数据库、会话、锁、构建目录、轮子或历史验收
来冒充新机结果。确需迁移历史状态或升级正在使用的引擎时，按
[机器配置](machine-config.md) 和 [精确恢复](recovery-v2.md) 处理；不能直接
替换路径或改 SQLite。发布 skill 本身不要求重启、升级或停止现有服务。

离线回归使用临时 Git 仓库和本地 fixture，不调用真实模型、设备或发布接口。
迁移入口测试把完整 skill 复制到含空格的新路径，以空用户主目录和无
预置 `PYTHONPATH` 的环境执行 help、machine-check、init、status，并核对
固定的引擎文件来自复制后的目录。配套 skill 的集成测试显式指定
`OPDEV_OPERATOR_SKILL`，或发现仓库相邻目录；缺失时明确 skip。
这些检查不能替代实际 MindSpore 构建、模型服务连接或 A2/A5 设备验收。

宿主机进程数量不应使每个已结束的阶段都扫描整台机器。退出检测先向
内核查询进程组是否仍存在；不存在则直接结束检测，权限不足则保守保留。
仍存在的进程组继续检查真实成员及僵尸状态，保持存活子进程的资源占用。
