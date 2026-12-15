#!/bin/bash
# Locate MSAdapter and the pre-deployed LLM model code inside the MindSpore repository.
#   <repo>/scripts/msadapter/set_path.sh
#   <repo>/tests/st/networks/scripts/LLM/{MindSpeed-LLM,Megatron-LM,MindSpeed}
script_path=$(realpath "${BASH_SOURCE[0]}")
script_dir=$(dirname "$script_path")
repo_dir=$(dirname $(dirname $script_dir))

# MSAdapter and its torch/torch_npu shim now ship inside the installed mindspore package.
# Only `msadapter` and `msa_thirdparty` are linked, putting site-packages/mindspore itself
# on PYTHONPATH would shadow the stdlib `multiprocessing` with mindspore's own one.
ms_py=$(python -c "import mindspore, os; print(os.path.dirname(os.path.abspath(mindspore.__file__)))") || \
    { echo "set_path.sh: failed to import mindspore"; return 1; }
[ -z "${ms_py}" ] && { echo "set_path.sh: mindspore path is empty"; return 1; }
[ -d "${ms_py}/msadapter" ] || { echo "set_path.sh: ${ms_py}/msadapter not found"; return 1; }
[ -d "${ms_py}/msa_thirdparty" ] || { echo "set_path.sh: ${ms_py}/msa_thirdparty not found"; return 1; }
msadapter_link_dir=${repo_dir}/scripts/msadapter/.msa_path
mkdir -p ${msadapter_link_dir}
ln -sfn ${ms_py}/msadapter ${msadapter_link_dir}/msadapter || { echo "set_path.sh: link msadapter failed"; return 1; }
ln -sfn ${ms_py}/msa_thirdparty ${msadapter_link_dir}/msa_thirdparty || { echo "set_path.sh: link msa_thirdparty failed"; return 1; }

MindSpeed_Core_MS_PATH=${MindSpeed_Core_MS_PATH:-${repo_dir}/tests/st/networks/scripts/LLM}

export PYTHONPATH=${msadapter_link_dir}:${ms_py}/msa_thirdparty/:$PYTHONPATH
export PYTHONPATH=${MindSpeed_Core_MS_PATH}/MindSpeed-LLM/:${MindSpeed_Core_MS_PATH}/Megatron-LM/:${MindSpeed_Core_MS_PATH}/MindSpeed/:$PYTHONPATH
echo "..............................................done set PYTHONPATH"
echo $PYTHONPATH
