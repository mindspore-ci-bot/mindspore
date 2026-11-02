#!/usr/bin/env bash
# Build the two native wheels, then merge their standard wheel contents.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_command=${MS_PYTHON_EXECUTABLE:-python}
torch_npu_args=()
ms_args=()
prepare_only=false
clean=false
device_selected=false
version_selected=false
for argument in "$@"; do
    case "$argument" in
        --python=*)
            python_command=${argument#*=}
            [[ ! "$python_command" =~ ^[0-9]+\.[0-9]+$ ]] || python_command="python$python_command"
            ;;
        --torch=*|--disable_torchair|--disable_fxrt|--disable_rpc|--enable_lto|--enable_pgo=*)
            torch_npu_args+=("$argument") ;;
        --prepare-only) prepare_only=true ;;
        --clean) clean=true ;;
        -h|--help)
            echo "Usage: $0 [--python=PATH|VERSION] [--prepare-only] [--clean] [torch_npu options] [MindSpore build.sh options]"
            echo 'torch_npu options: --torch=VERSION --disable_torchair --disable_fxrt --disable_rpc --enable_lto --enable_pgo=1|2'
            echo 'Default MindSpore options: -e ascend -V 910b; all other arguments go to native build.sh.'
            exit 0 ;;
        -e*) device_selected=true; ms_args+=("$argument") ;;
        -V*) version_selected=true; ms_args+=("$argument") ;;
        *) ms_args+=("$argument") ;;
    esac
done
# Resolve relative paths before changing directory, without following a venv's Python symlink.
if ! $prepare_only; then
    requested_python=$python_command
    if ! python_command=$(command -v -- "$requested_python") || [[ ! -x "$python_command" || -d "$python_command" ]]; then
        echo "Python executable not found or not executable: $requested_python" >&2
        exit 1
    fi
    python_command="$(cd -- "$(dirname -- "$python_command")" && pwd)/$(basename -- "$python_command")"
fi
cd "$root"
git submodule update --init --recursive -- third_party/torch_npu
$prepare_only && exit 0
export PATH="$(dirname "$python_command"):$PATH"
python_version=$("$python_command" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
selected_prefix=$("$python_command" -c 'import sys; print(sys.prefix)')
if [[ -n "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" && "${CONDA_PREFIX:-${VIRTUAL_ENV:-}}" != "$selected_prefix" ]]; then
    echo 'Activate the selected Python environment before building (native MindSpore uses the active environment)' >&2
    exit 1
fi
# Both native entry points must discover the selected environment's interpreter.
for entry in python "python$python_version"; do
    if ! entry_prefix=$("$entry" -c 'import sys; print(sys.prefix)'); then
        echo "Cannot run Python entry point: $entry (selected: $python_command)" >&2
        exit 1
    fi
    if [[ "$entry_prefix" != "$selected_prefix" ]]; then
        echo "Python environment mismatch: $entry uses $entry_prefix; $python_command uses $selected_prefix" >&2
        exit 1
    fi
done
# torch_npu needs the ABI of the separately installed PyTorch; MindSpore keeps its native ABI.
torch_npu_abi=$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$python_command" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
if [[ -n "${_GLIBCXX_USE_CXX11_ABI:-}" && "$_GLIBCXX_USE_CXX11_ABI" != "$torch_npu_abi" ]]; then
    echo 'torch_npu ABI override does not match installed PyTorch' >&2
    exit 1
fi
if ! $device_selected; then
    # Bash < 4.4 treats empty arrays as unset under nounset; guard optional arguments.
    ms_args=(-e ascend ${ms_args[@]+"${ms_args[@]}"})
    if ! $version_selected; then
        ms_args=(-V 910b ${ms_args[@]+"${ms_args[@]}"})
    fi
fi
bash build.sh ${ms_args[@]+"${ms_args[@]}"}
shopt -s nullglob
ms_wheels=("$root"/output/*.whl)
[[ ${#ms_wheels[@]} == 1 ]] || { echo 'Expected one native MindSpore wheel' >&2; exit 1; }
(
    cd third_party/torch_npu
    export _GLIBCXX_USE_CXX11_ABI="$torch_npu_abi"
    if $clean; then
        "$python_command" setup.py clean
    fi
    bash ci/build.sh "--python=$python_version" ${torch_npu_args[@]+"${torch_npu_args[@]}"} || exit "$?"
)
torch_npu_wheels=("$root"/third_party/torch_npu/dist/*.whl)
[[ ${#torch_npu_wheels[@]} == 1 ]] || { echo 'Expected one native torch_npu wheel; clear stale dist/ wheels and retry' >&2; exit 1; }
# NumPy 1.x headers require a NumPy 1.x runtime. This fact belongs to the build.
requirements=()
if [[ $("$python_command" -c 'import numpy; print(numpy.__version__.split(".")[0])') == 1 ]]; then
    requirements+=(--require 'numpy<2')
fi
"$python_command" scripts/packaging/merge_whl.py ${requirements[@]+"${requirements[@]}"} \
    --module-wheel "${torch_npu_wheels[0]}" --output-dir "$root/output/unified" "${ms_wheels[0]}"
