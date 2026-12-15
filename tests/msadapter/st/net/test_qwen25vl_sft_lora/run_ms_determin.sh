#!/bin/bash

# 从预部署目录 tests/st/networks/scripts/MM 复制模型到独立副本，并行跑互不影响
COPY_ROOT=$(mktemp -d /tmp/msadapter_qwen25vl_sft_lora_XXXXXX)
ORIG_CORE=$(realpath ../../../../st/networks/scripts/MM)

cp -r "${ORIG_CORE}/MindSpeed-MM" "${COPY_ROOT}/MindSpeed-MM" || { echo "cp MindSpeed-MM failed"; exit 1; }
cp -r "${ORIG_CORE}/Megatron-LM" "${COPY_ROOT}/Megatron-LM" || { echo "cp Megatron-LM failed"; exit 1; }
cp -r "${ORIG_CORE}/MindSpeed" "${COPY_ROOT}/MindSpeed" || { echo "cp MindSpeed failed"; exit 1; }
rm -rf "${COPY_ROOT}/MindSpeed/.git"

# 修复 MindSpeed pipeline parallel backward 中 check_run 误传 GradOperation 导致 __name__ 崩溃
_patch_ms_grad() {
    local f="$1"
    [ -f "$f" ] || return 0
    sed -i -E 's/_pynative_executor\.check_run\(grad_, config\.forward_step_func, [^,]+, None, input_tensor\[0\], create_graph=False\)/_pynative_executor.check_run(config.forward_step_func, input_tensor[0], create_graph=False)/' "$f"
    sed -i -E 's/_pynative_executor\.grad\(config\.forward_step_func, grad_, ([^,]+), None, input_tensor\[0\], output_tensor_grad\[0\]\)/_pynative_executor.grad(config.forward_step_func, grad_, \1, None, False, input_tensor[0], output_tensor_grad[0])/' "$f"
}
_patch_ms_grad "${COPY_ROOT}/MindSpeed/mindspeed/mindspore/core/pipeline_parallel/schedules.py"
_patch_ms_grad "${COPY_ROOT}/MindSpeed/mindspeed/mindspore/core/pipeline_parallel/dualpipev/dualpipev_schedules.py"

export MindSpeed_Core_MS_PATH="${COPY_ROOT}"
export MindSpeed_MM_PATH="${COPY_ROOT}/MindSpeed-MM"

# 内联 set_path_mm.sh：链接 msadapter/msa_thirdparty 并设置 PYTHONPATH（CI testcases 包内无 scripts/）
ms_py=$(python -c "import mindspore, os; print(os.path.dirname(os.path.abspath(mindspore.__file__)))") || \
    { echo "run_ms_determin.sh: failed to import mindspore"; exit 1; }
mkdir -p "${COPY_ROOT}/.msa_path"
ln -sfn "${ms_py}/msadapter" "${COPY_ROOT}/.msa_path/msadapter" || { echo "link msadapter failed"; exit 1; }
ln -sfn "${ms_py}/msa_thirdparty" "${COPY_ROOT}/.msa_path/msa_thirdparty" || { echo "link msa_thirdparty failed"; exit 1; }
export PYTHONPATH="${COPY_ROOT}/.msa_path:${ms_py}/msa_thirdparty/:$PYTHONPATH"
export PYTHONPATH="${COPY_ROOT}/MindSpeed-MM:${COPY_ROOT}/Megatron-LM:${COPY_ROOT}/MindSpeed:$PYTHONPATH"

dataset_path="${MS_DATASET_ROOT:-/home/workspace/mindspore_dataset/msadapter/test_input/net}/test_qwen25vl_sft_lora"
data_src="${MindSpeed_MM_PATH}/examples/mindspore/qwen2.5vl/data_72b.json"
model_src="${MindSpeed_MM_PATH}/examples/mindspore/qwen2.5vl/model_72b.json"

memRecord() {
    recordFile=$1
    bash mem.sh $recordFile > mem.txt 2>&1&
}

addSeedAll() {
    fname=$1
    lineNumMain=$(grep -n '__main__' ${fname} | cut -d: -f1)
    echo deterministic
    sed -i $((lineNumMain + 1))'i\ \ \ \ seed_all()' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ torch_npu.npu.manual_seed(seed)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ torch_npu.npu.manual_seed_all(seed)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ torch.use_deterministic_algorithms(True)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ torch.manual_seed(seed)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ np.random.seed(seed)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ os.environ["PYTHONHASHSEED"] = str(seed)' $fname
    sed -i $((lineNumMain - 1))'i\ \ \ \ random.seed(seed)' $fname
    sed -i $((lineNumMain - 1))'idef seed_all(seed=42):' $fname
    sed -i $((lineNumMain - 1))'iimport torch_npu' $fname
    sed -i $((lineNumMain - 1))'iimport torch' $fname
    sed -i $((lineNumMain - 1))'iimport numpy as np' $fname
    sed -i $((lineNumMain - 1))'iimport random' $fname
    sed -i $((lineNumMain - 1))'iimport os' $fname
}

# 打印16位日志
modifyTrainingLogs() {
    fname=$1
    echo "Modifying training log precision..."
    # 替换 log_string += ' {}: {:.6E} |'.format(key, avg)
    sed -i 's/log_string += '\'' {}: {:.6E} |'\''.format(key, avg)/log_string += '\'' {}: {:.16f} |'\''.format(key, avg)/g' "$fname"
    # 替换 log_string += ' grad norm: {:.3f} |'.format(grad_norm)
    sed -i 's/log_string += '\'' grad norm: {:.3f} |'\''.format(grad_norm)/log_string += '\'' grad norm: {:.16f} |'\''.format(grad_norm)/g' "$fname"
    # 替换 log_string += ' params norm: {:.3f} |'.format(params_norm)
    sed -i 's/log_string += '\'' params norm: {:.3f} |'\''.format(params_norm)/log_string += '\'' params norm: {:.16f} |'\''.format(params_norm)/g' "$fname"
    echo "Log precision has been updated to 16 decimal places in $fname"
}


# 开确定性计算跑一遍（在独立副本上修改，不碰共享源码）
[ -f "${MindSpeed_MM_PATH}/pretrain_vlm.py" ] || { echo "pretrain_vlm.py not found: ${MindSpeed_MM_PATH}"; exit 1; }
addSeedAll ${MindSpeed_MM_PATH}/pretrain_vlm.py
modifyTrainingLogs ${MindSpeed_MM_PATH}/mindspeed_mm/training.py
export HCCL_DETERMINISTIC=true  # HCCL确定性
export ASCEND_LAUNCH_BLOCKING=1  # 硬件确定性
export NCCL_DETERMINISTIC=1
export CLOSE_MATMUL_K_SHIFT=1 # 设置matmul行为

#修改data_72b.json
sed -i 's|"./ckpt/hf_path/Qwen2.5-VL-72B-Instruct"|"'$dataset_path'/Qwen2.5-VL-72B-Instruct"|g' $data_src
sed -i 's|"./data"|"'$dataset_path'/datasets"|g' $data_src
sed -i 's|"./data/mllm_format_llava_instruct_data.json"|"'$dataset_path'/datasets/mllm_format_llava_instruct_data.json"|g' $data_src
sed -i 's|"./data/cache_dir"|"'$MindSpeed_MM_PATH'/cache_dir_ms_lora_72b_100"|g' $data_src
sed -i 's|"preprocessing_batch_size": 1000|"preprocessing_batch_size": 100|g' $data_src
sed -i 's|"preprocessing_num_workers": 16|"preprocessing_num_workers": 1|g' $data_src
sed -i 's|"max_samples": null|"max_samples": 100|g' $data_src
sed -i 's|"shuffle": true|"shuffle": false|g' $data_src

#修改model_72b.json
sed -i 's|"num_layers": 32|"num_layers": 2|g' $model_src
sed -i 's|"pipeline_num_layers": \[32, 0, 0, 0, 0, 0, 0, 0\],|"pipeline_num_layers": [2, 0],|g' $model_src
sed -i 's|"num_layers": 80|"num_layers": 2|g' $model_src
sed -i 's|"pipeline_num_layers": \[6, 11, 11, 11, 11, 11, 11, 8\]|"pipeline_num_layers": [1, 1]|g' $model_src

#video_processor.py
sed -i 's@video_fps: int | float,@video_fps,@g' ${MindSpeed_MM_PATH}/mindspeed_mm/data/data_utils/video_processor.py


#heterogeneous_config.py
sed -i 's@num_query_groups: int | None = None@num_query_groups = None@g' ${MindSpeed_Core_MS_PATH}/Megatron-LM/megatron/core/transformer/heterogeneous/heterogeneous_config.py
sed -i 's@ffn_hidden_size: float | None = None@ffn_hidden_size = None@g' ${MindSpeed_Core_MS_PATH}/Megatron-LM/megatron/core/transformer/heterogeneous/heterogeneous_config.py

bash test_qwen25vl_sft_lora_ms.sh > ms_det.txt
train_ret=$?

cat ms_det.txt
rm -rf "${COPY_ROOT}"
exit $train_ret