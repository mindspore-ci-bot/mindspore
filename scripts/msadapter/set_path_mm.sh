#!/bin/bash
# Locate MSAdapter and MindSpeed-MM (inside MindSpeed-Core-MS) inside the MindSpore repository.
#   <repo>/scripts/msadapter/set_path_mm.sh
#   <repo>/tests/st/networks/MindSpeed-Core-MS/{MindSpeed-MM,Megatron-LM,MindSpeed}
script_path=$(realpath "${BASH_SOURCE[0]}")
script_dir=$(dirname "$script_path")
repo_dir=$(dirname $(dirname $script_dir))

ms_py=$(python -c "import mindspore, os; print(os.path.dirname(os.path.abspath(mindspore.__file__)))") || \
    { echo "set_path_mm.sh: failed to import mindspore"; return 1; }
[ -z "${ms_py}" ] && { echo "set_path_mm.sh: mindspore path is empty"; return 1; }
[ -d "${ms_py}/msadapter" ] || { echo "set_path_mm.sh: ${ms_py}/msadapter not found"; return 1; }
[ -d "${ms_py}/msa_thirdparty" ] || { echo "set_path_mm.sh: ${ms_py}/msa_thirdparty not found"; return 1; }
msadapter_link_dir=${repo_dir}/scripts/msadapter/.msa_path
mkdir -p ${msadapter_link_dir}
ln -sfn ${ms_py}/msadapter ${msadapter_link_dir}/msadapter || { echo "set_path_mm.sh: link msadapter failed"; return 1; }
ln -sfn ${ms_py}/msa_thirdparty ${msadapter_link_dir}/msa_thirdparty || { echo "set_path_mm.sh: link msa_thirdparty failed"; return 1; }

MindSpeed_Core_MS_PATH=${MindSpeed_Core_MS_PATH:-${repo_dir}/tests/st/networks/MindSpeed-Core-MS}

export PYTHONPATH=${msadapter_link_dir}:${ms_py}/msa_thirdparty/:$PYTHONPATH
export PYTHONPATH=${MindSpeed_Core_MS_PATH}/MindSpeed-MM/:${MindSpeed_Core_MS_PATH}/Megatron-LM/:${MindSpeed_Core_MS_PATH}/MindSpeed/:$PYTHONPATH
echo "..............................................done set PYTHONPATH"
echo $PYTHONPATH
