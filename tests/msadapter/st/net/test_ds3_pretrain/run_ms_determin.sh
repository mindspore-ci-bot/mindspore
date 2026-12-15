#!/bin/bash
ORIG_CORE=$(realpath ../../../../st/networks/scripts/LLM)

# 每个用例拷贝独立源码副本，并行跑互不影响；源目录保持干净，无需备份/恢复/互斥锁
COPY_ROOT=$(mktemp -d /tmp/msadapter_ds3_pretrain_XXXXXX)
cp -r "${ORIG_CORE}/MindSpeed-LLM" "${COPY_ROOT}/MindSpeed-LLM"
rm -rf "${COPY_ROOT}/MindSpeed-LLM/.git"
ln -s "${ORIG_CORE}/Megatron-LM" "${COPY_ROOT}/Megatron-LM"
cp -r "${ORIG_CORE}/MindSpeed" "${COPY_ROOT}/MindSpeed"
rm -rf "${COPY_ROOT}/MindSpeed/.git"
export MindSpeed_Core_MS_PATH="${COPY_ROOT}"
export MindSpeed_LLM_PATH="${COPY_ROOT}/MindSpeed-LLM"

# 修复 MindSpeed pipeline parallel backward 中 check_run 误传 GradOperation 导致 __name__ 崩溃
_patch_ms_grad() {
    local f="$1"
    [ -f "$f" ] || return 0
    sed -i -E 's/_pynative_executor\.check_run\(grad_, config\.forward_step_func, [^,]+, None, input_tensor\[0\], create_graph=False\)/_pynative_executor.check_run(config.forward_step_func, input_tensor[0], create_graph=False)/' "$f"
    sed -i -E 's/_pynative_executor\.grad\(config\.forward_step_func, grad_, ([^,]+), None, input_tensor\[0\], output_tensor_grad\[0\]\)/_pynative_executor.grad(config.forward_step_func, grad_, \1, None, False, input_tensor[0], output_tensor_grad[0])/' "$f"
}
_patch_ms_grad "${COPY_ROOT}/MindSpeed/mindspeed/mindspore/core/pipeline_parallel/schedules.py"
_patch_ms_grad "${COPY_ROOT}/MindSpeed/mindspeed/mindspore/core/pipeline_parallel/dualpipev/dualpipev_schedules.py"

# 内联 set_path.sh：链接 msadapter/msa_thirdparty 并设置 PYTHONPATH。
# 不 source 仓库根 scripts/msadapter/set_path.sh（CI 的 testcases 包里没有 scripts/）。
ms_py=$(python -c "import mindspore, os; print(os.path.dirname(os.path.abspath(mindspore.__file__)))") || \
    { echo "run_ms_determin.sh: failed to import mindspore"; exit 1; }
mkdir -p "${COPY_ROOT}/.msa_path"
ln -sfn "${ms_py}/msadapter" "${COPY_ROOT}/.msa_path/msadapter" || { echo "link msadapter failed"; exit 1; }
ln -sfn "${ms_py}/msa_thirdparty" "${COPY_ROOT}/.msa_path/msa_thirdparty" || { echo "link msa_thirdparty failed"; exit 1; }
export PYTHONPATH="${COPY_ROOT}/.msa_path:${ms_py}/msa_thirdparty/:$PYTHONPATH"
export PYTHONPATH="${MindSpeed_Core_MS_PATH}/MindSpeed-LLM:${MindSpeed_Core_MS_PATH}/Megatron-LM:${MindSpeed_Core_MS_PATH}/MindSpeed:$PYTHONPATH"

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
[ -f "${MindSpeed_LLM_PATH}/pretrain_gpt.py" ] || { echo "pretrain_gpt.py not found: ${MindSpeed_LLM_PATH}"; exit 1; }
addSeedAll ${MindSpeed_LLM_PATH}/pretrain_gpt.py
modifyTrainingLogs ${MindSpeed_LLM_PATH}/mindspeed_llm/training/training.py
export HCCL_DETERMINISTIC=true  # HCCL确定性
export ASCEND_LAUNCH_BLOCKING=1  # 硬件确定性
export NCCL_DETERMINISTIC=1
bash test_ds3_pretrain.sh > ms_det.txt
train_ret=$?
cat ms_det.txt
rm -rf "${COPY_ROOT}"
exit $train_ret
