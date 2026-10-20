# MindSpore 与 PTA 联合 wheel

两套源码独立使用原生构建入口。MindSpore 的 CMake、build.sh、setup.py 和 CPack
与上游一致；PTA 使用未经补丁修改的 `ci/build.sh`。外层脚本仅串联构建和合包。

```text
build.sh                           → output/mindspore-*.whl
third_party/torch_npu/ci/build.sh   → third_party/torch_npu/dist/torch_npu-*.whl
scripts/packaging/merge_whl.py      → output/unified/mindspore-*.whl
```

最终包名来自 `version.txt`，当前 `3.0.0beta` 按 wheel 规范归一为 `3.0.0b0`。
完整包含 MindSpore、torch_npu 及 PTA 原生 wheel 携带的其他模块；不携带 PyTorch。
MindSpore 保持原生 C++17 / ABI 0，PTA 保持原生 C++20 / 当前 PyTorch ABI。
两者不链接彼此的 C++ 库，不跨框架传递 C++ 对象。

## 内置 PTA 与独立安装

合包将 PTA 原生文件完整放入 `mindspore/_bundled/pta/`，保留 `torch_npu`、
`torchnpugen` 等模块名和内部目录结构。`mindspore_pta.pth` 在 Python 正常启动时
注册一个小型导入回退模块；它不导入 MindSpore、PyTorch 或 PTA，也不修改全局搜索路径。
启动辅助模块使用 `os.path`，不提前加载 `pathlib`；合包时根据 PTA 载荷生成顶层模块名集合，
普通模块导入只做集合判断，不探测 PTA 私有目录。
正常导入路径中的用户 PTA 优先，找不到时才从私有目录加载内置 PTA。
`import torch` 继续通过原生 `torch.backends` 入口加载 `torch_npu`；
直接 `import torch_npu` 使用同一查找规则，无需先导入 MindSpore。

独立安装、卸载 PTA 不会覆盖内置文件。卸载外部 PTA 后，新启动的 Python 进程
回退到内置版本；运行中的进程不切换。外部 PTA 存在但加载失败时直接报错，不混用内置文件。
PyTorch 的 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 开关仍生效。Python 使用 `-S` 禁用
`site` 初始化时不会处理 `.pth`，不提供内置 PTA 自动回退。
统一包的命令名为 `mindspore-torch-npu-run`，目标仍是原生 PTA 启动函数；
`torch_npu_run` 留给独立 PTA，避免两个发行包拥有同一个命令文件。

## 环境与构建

使用当前环境的 Python、编译器及已安装 PyTorch。兼容范围由两套上游源码共同决定。
构建前先激活自行准备的环境，并安装匹配的 PyTorch。使用 Conda 时，
下列设置让原生编译找到当前环境的头文件、库和编译器；
ICU 构建需避免在 `LDFLAGS` 中提前指定整个 Conda 库目录。GCC 11 的
`range-loop-construct` 性能告警单独关闭（兼容 CANN 旧 HCC），其他上游 `-Werror` 检查仍保留：

```bash
export CC="$CONDA_PREFIX/bin/gcc" CXX="$CONDA_PREFIX/bin/g++"
export CPPFLAGS="-I$CONDA_PREFIX/include"
export CFLAGS="-idirafter $CONDA_PREFIX/include" CXXFLAGS="-idirafter $CONDA_PREFIX/include -Wno-range-loop-construct"
export LIBRARY_PATH="$CONDA_PREFIX/lib"
export LDFLAGS="-Wl,-rpath,$CONDA_PREFIX/lib -Wl,--no-as-needed"
export CMAKE_PREFIX_PATH="$CONDA_PREFIX" ZLIB_ROOT="$CONDA_PREFIX"
export CMAKE_GENERATOR='Unix Makefiles' CMAKE_POLICY_VERSION_MINIMUM=3.5
```

安装构建依赖并加载匹配的 CANN 环境；自定义 CANN 安装位置还需
设置 MindSpore 原生 `ASCEND_CUSTOM_PATH`（包含 `cann` 目录的父目录）。

```bash
pip install -r scripts/requirements-unified.txt
source /path/to/Ascend/cann/set_env.sh
export ASCEND_CUSTOM_PATH=/path/to/Ascend
# 若使用 Conda，确保运行和构建时能找到其编译器运行库
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash scripts/build_unified.sh -e ascend -V 910b -j48
# 可选：选择当前环境的解释器、PTA 版本及原生组件开关
bash scripts/build_unified.sh --python=3.10 --torch=2.13.0 --clean --disable_fxrt -e ascend -V 910b -j48
```

`--python` 接受版本或解释器路径，所在环境须同时提供 `python` 和对应 `pythonX.Y`。
`--torch`、`--disable_torchair`、`--disable_fxrt`、`--disable_rpc`、`--enable_lto`、
`--enable_pgo=1|2` 直接传入 PTA；其余参数传入 MindSpore `build.sh`。
完全省略 MindSpore 参数时默认 `-e ascend -V 910b`。
PTA 并行度沿用原生 `MAX_JOBS`；MindSpore 沿用 `-j`。
改变 PTA 组件、编译器或 ABI 时加 `--clean`，调用其原生 clean，避免旧缓存/文件混入。
MindSpore 自身的缓存清理遵循上游流程。旧联合 CMake 构建目录不能直接沿用，应先移走。

原生 MindSpore 打包会重建 `output/`，请先保存历史产物。脚本保留本次原生 MS wheel，
另在 `output/unified/` 输出最终包；失败时以脚本退出码为准，不使用残留 wheel。
NumPy 1.x 构建时，脚本给最终包补充 `numpy<2` 运行依赖，避免安装后加载不兼容的 NumPy 2。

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
    ms-gpu/mindspore-*.whl --module-wheel pta/torch_npu-*.whl --output-dir merged
# 也支持把已含 PTA 的统一 wheel 与 GPU wheel 再合并
bash scripts/build/merge_whl_package.sh unified/mindspore-*.whl gpu/mindspore-*.whl --output-dir merged
```

MS 输入必须同版本、同 Python/平台标签，PTA 标签也须匹配。保留原有 GPU 插件、MPI、GE
及 dataengine 合并规则；PTA 完整复制，冲突时报错。依赖、入口、许可来自原生 wheel
标准元数据；重建单一 dist-info、RECORD 和 SHA256。若手工合并 NumPy 1.x 构建产物，
追加 `--require 'numpy<2'`；合包器不推测构建环境。

## 安装与验证

```bash
pip install output/unified/mindspore-*.whl
# MindSpore 不要求安装 torch；使用 PTA 时另装匹配 PyTorch，或安装 mindspore[pta]。
python scripts/packaging/check_unified.py --wheel output/unified/mindspore-*.whl
python scripts/packaging/check_unified.py --runtime --device 0
# 验证内置 PTA；另装独立 PTA 后，改为 --pta-source external
python scripts/packaging/check_unified.py --runtime --pta-source bundled --device 0
# 独立无 torch 环境
python scripts/packaging/check_unified.py --runtime --require-no-torch --device 0
```

检查覆盖独立导入、两种导入顺序、Ascend 前反向。两个框架同时操作同一设备不属于默认检查；
`--shared-ascend` 可单独测试。GPU 合包结构验证不能替代 GPU 设备上的运行测试。
