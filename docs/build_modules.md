# MindSpore 与 torch_npu 联合 wheel

两套源码独立使用原生构建入口。MindSpore 使用自身的 CMake、`build.sh`、`setup.py` 和 CPack，
torch_npu 使用原生 `ci/build.sh`。外层脚本仅串联构建和合包。

```text
build.sh                           → output/mindspore-*.whl
third_party/torch_npu/ci/build.sh   → third_party/torch_npu/dist/torch_npu-*.whl
scripts/packaging/merge_whl.py      → output/unified/mindspore-*.whl
```

最终包名与版本以 MindSpore 的 `version.txt` 为准。下文用 `xxx` 表示版本号，
产物名为 `mindspore-xxx-<Python 标签>-<ABI 标签>-<平台标签>.whl`。
完整包含 MindSpore、torch_npu 及 torch_npu 原生 wheel 携带的其他模块；不携带 PyTorch。
MindSpore 保持原生 C++17 / ABI 0，torch_npu 保持原生 C++20 / 当前 PyTorch ABI。
两者不链接彼此的 C++ 库，不跨框架传递 C++ 对象。

## 内置 torch_npu 与独立安装

合包将 torch_npu 原生文件完整放入 `mindspore/_bundled/torch_npu/`，保留 `torch_npu`、
`torchnpugen` 等模块名和内部目录结构。
`import torch` 通过原生 `torch.backends` 入口调用 `_mindspore_torch_npu_loader.autoload`：
优先使用正常导入路径中的用户 torch_npu；找不到时才将私有目录追加到 `sys.path`，
导入内置 `torch_npu` 并调用原生 `_autoload`。普通 Python 启动和标准库导入不执行此辅助模块。
仅安装联合包时，须先 `import torch`，随后可以正常 `import torch_npu`；首次直接
`import torch_npu` 不提供内置回退。独立安装的 torch_npu 保持其原生导入行为。

独立安装、卸载 torch_npu 不会覆盖内置文件。卸载外部 torch_npu 后，新启动的 Python 进程
回退到内置版本；运行中的进程不切换。外部 torch_npu 存在但加载失败时直接报错，不混用内置文件。
PyTorch 的 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 开关仍生效；关闭后若要使用内置 torch_npu，
须显式调用 `_mindspore_torch_npu_loader.autoload()`，再导入 `torch_npu`。
统一包保留原生命令名 `torch_npu_run`，包装函数先导入 `torch` 并加载 torch_npu，
再调用选中版本的原生 torch_npu 启动函数（也支持关闭后端自动加载的环境）。
两种安装顺序下，执行时都优先使用独立安装的 torch_npu；命令脚本本身由后安装的 wheel 写入。
两个发行包均登记同一个命令文件，卸载任意一方可能删除 `torch_npu_run`。
此时需重新安装保留的发行包以恢复命令；Python 模块不共享文件，导入规则不受影响。

## 构建命令

查看参数说明，或使用默认 MindSpore 参数 `-e ascend -V 910b` 构建：

```bash
bash scripts/build_unified.sh --help
bash scripts/build_unified.sh
```

未指定 `-e` 时默认构建 Ascend；此时未指定 `-V` 才补充 `910b`。
因此只传 `-j48` 仍构建默认 Ascend 包；显式指定设备时沿用 MindSpore 原生参数规则。

指定设备和并行度。`-j` 控制 MindSpore，`MAX_JOBS` 控制 torch_npu：

```bash
MAX_JOBS=48 bash scripts/build_unified.sh -e ascend -V 910b -j48
```

选择 Python、校验 PyTorch 版本，或调整 torch_npu 组件：

```bash
bash scripts/build_unified.sh --python=3.10 --torch=2.13.0 -e ascend -V 910b -j48
bash scripts/build_unified.sh --clean --disable_fxrt -e ascend -V 910b -j48
```

`--python` 接受解释器版本或路径，相对路径以调用时的工作目录为准；`--torch` 校验已安装 PyTorch 的版本，不安装 PyTorch，
也不切换 torch_npu 源码。`--torch`、`--disable_torchair`、`--disable_fxrt`、`--disable_rpc`、
`--enable_lto`、`--enable_pgo=1|2` 传入原生 torch_npu 构建脚本，其余参数传给 MindSpore `build.sh`。
`--clean` 调用 torch_npu 原生清理；改变组件、编译器或 ABI 后使用。
MindSpore 的缓存清理遵循其原生构建流程。

原生 MindSpore wheel 位于 `output/`，torch_npu wheel 位于 `third_party/torch_npu/dist/`，
联合 wheel 位于 `output/unified/`。MindSpore 打包会重建 `output/`，再次构建前请保存历史产物。
失败时以脚本退出码为准，不使用残留 wheel。使用 NumPy 1.x 构建时，脚本给最终包补充 `numpy<2` 运行依赖。

## 源码版本

`third_party/torch_npu` 是 Git 子模块，其 gitlink 是唯一版本锁；没有补丁清单或私有提交。
每次联合构建先自动执行指定子模块的递归初始化。单独下载：

```bash
bash scripts/build_unified.sh --prepare-only
# 维护者更新到新的公开提交，再提交父仓库的 gitlink
git -C third_party/torch_npu fetch origin <commit>
git -C third_party/torch_npu checkout --detach <commit>
git -C third_party/torch_npu submodule update --init --recursive
git add third_party/torch_npu
```

## 已有 wheel 合包（含 GPU）

合包工具只需 Python 3.10+ 及 setuptools、wheel、packaging；打包用 Python 无需匹配输入 wheel 的 Python 版本。
不需要 PyTorch、CANN、编译器或源码子模块，也可单独拷贝脚本运行；默认输出到当前目录的 `output/`。
先提供核心 MS wheel，再提供其他后端：

```bash
python scripts/packaging/merge_whl.py ms-ascend/mindspore-*.whl \
    ms-gpu/mindspore-*.whl --module-wheel torch_npu/torch_npu-*.whl --output-dir merged
# 也支持把已含 torch_npu 的统一 wheel 与 GPU wheel 再合并
bash scripts/build/merge_whl_package.sh unified/mindspore-*.whl gpu/mindspore-*.whl --output-dir merged
```

MS 输入必须同版本、同 Python/平台标签，torch_npu 标签也须匹配。保留原有 GPU 插件、MPI、GE
及 dataengine 合并规则；单个 MindSpore wheel 保留原有库布局，多个 MindSpore wheel 才执行后端归并。
torch_npu 完整复制，冲突时报错。依赖、入口、许可来自原生 wheel
标准元数据；重建单一 dist-info、RECORD 和 SHA256。若手工合并 NumPy 1.x 构建产物，
追加 `--require 'numpy<2'`；合包器不推测构建环境。

## 安装与验证

```bash
pip install output/unified/mindspore-*.whl
# MindSpore 不要求安装 torch；使用 torch_npu 时另装匹配 PyTorch，或安装 mindspore[torch_npu]。
python scripts/packaging/check_unified.py --wheel output/unified/mindspore-*.whl
python scripts/packaging/check_unified.py --runtime --device 0
# 验证内置 torch_npu；另装独立 torch_npu 后，改为 --torch-npu-source external
python scripts/packaging/check_unified.py --runtime --torch-npu-source bundled --device 0
# 独立无 torch 环境
python scripts/packaging/check_unified.py --runtime --require-no-torch --device 0
```

检查覆盖独立导入、两种导入顺序、Ascend 前反向。两个框架同时操作同一设备不属于默认检查；
`--shared-ascend` 可单独测试。GPU 合包结构验证不能替代 GPU 设备上的运行测试。
