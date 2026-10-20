#!/usr/bin/env bash
# Build the two native wheels, then merge their standard wheel contents.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_command=${MS_PYTHON_EXECUTABLE:-python}
pta_args=()
ms_args=()
prepare_only=false
clean=false
for argument in "$@"; do
    case "$argument" in
        --python=*)
            python_command=${argument#*=}
            [[ ! "$python_command" =~ ^[0-9]+\.[0-9]+$ ]] || python_command="python$python_command"
            ;;
        --torch=*|--disable_torchair|--disable_fxrt|--disable_rpc|--enable_lto|--enable_pgo=*)
            pta_args+=("$argument") ;;
        --prepare-only) prepare_only=true ;;
        --clean) clean=true ;;
        --help)
            echo "Usage: $0 [--python=PATH|VERSION] [--prepare-only] [--clean] [PTA options] [MindSpore build.sh options]"
            echo 'PTA options: --torch=VERSION --disable_torchair --disable_fxrt --disable_rpc --enable_lto --enable_pgo=1|2'
            echo 'Default MindSpore options: -e ascend -V 910b; all other arguments go to native build.sh.'
            exit 0 ;;
        *) ms_args+=("$argument") ;;
    esac
done
cd "$root"
git submodule update --init --recursive -- third_party/torch_npu
$prepare_only && exit 0
python_command=$(command -v "$python_command")
export PATH="$(dirname "$python_command"):$PATH"
python_version=$("$python_command" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
selected_prefix=$("$python_command" -c 'import sys; print(sys.prefix)')
if [[ -n "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" && "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" != "$selected_prefix" ]]; then
    echo 'Activate the selected Python environment before building (native MindSpore uses the active environment)' >&2
    exit 1
fi
# Both native entry points must discover the selected environment's interpreter.
[[ "$(python -c 'import sys; print(sys.prefix)')" == "$("$python_command" -c 'import sys; print(sys.prefix)')" ]]
[[ "$("python$python_version" -c 'import sys; print(sys.prefix)')" == "$("$python_command" -c 'import sys; print(sys.prefix)')" ]]
# PTA needs the ABI of the separately installed PyTorch; MindSpore keeps its native ABI.
pta_abi=$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$python_command" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
if [[ -n "${_GLIBCXX_USE_CXX11_ABI:-}" && "$_GLIBCXX_USE_CXX11_ABI" != "$pta_abi" ]]; then
    echo 'PTA ABI override does not match installed PyTorch' >&2
    exit 1
fi
if ((${#ms_args[@]} == 0)); then
    ms_args=(-e ascend -V 910b)
fi
bash build.sh "${ms_args[@]}"
shopt -s nullglob
ms_wheels=("$root"/output/*.whl)
[[ ${#ms_wheels[@]} == 1 ]] || { echo 'Expected one native MindSpore wheel' >&2; exit 1; }
(
    cd third_party/torch_npu
    export _GLIBCXX_USE_CXX11_ABI="$pta_abi"
    if $clean; then
        "$python_command" setup.py clean
    fi
    bash ci/build.sh "--python=$python_version" "${pta_args[@]}"
)
pta_wheels=("$root"/third_party/torch_npu/dist/*.whl)
[[ ${#pta_wheels[@]} == 1 ]] || { echo 'Expected one native PTA wheel; clear stale dist/ wheels and retry' >&2; exit 1; }
# NumPy 1.x headers require a NumPy 1.x runtime. This fact belongs to the build.
requirements=()
if [[ $("$python_command" -c 'import numpy; print(numpy.__version__.split(".")[0])') == 1 ]]; then
    requirements+=(--require 'numpy<2')
fi
"$python_command" scripts/packaging/merge_whl.py "${requirements[@]}" \
    --module-wheel "${pta_wheels[0]}" --output-dir "$root/output/unified" "${ms_wheels[0]}"
