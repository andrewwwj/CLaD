#!/bin/bash
AVAILABLE_GPUS="0"
TASK_NAME=$BENCHMARK # ["libero_goal", "libero_spatial", "libero_10"]
N_EPISODES=-1
CKPT_NUM=1
EVAL_NUM=50

CKPT_PATH="/mnt/nas3/andrew/projects/CLaD/logs/server_25/libero_10/260331_exp/policy"
DATA_PATH="/mnt/ssd1/andrew/datasets/${TASK_NAME,,}"

export PYTHONPATH=$PYTHONPATH:LIBERO:DecisionNCE:RLBench
export LIBERO_CONFIG_PATH=$NAS_PROJECT_ROOT/$PROJECT/LIBERO/${TASK_NAME}
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

echo
echo "Start Evaluation..."
echo
echo "======================================================"
echo " Checkpoint Path: ${CKPT_PATH}"
echo " GPU: ${AVAILABLE_GPUS}"
echo " Task Name: ${TASK_NAME}"
echo "======================================================"
echo

EVAL_ARGS=(
    --compile \
    --benchmark ${TASK_NAME,,} \
    --num_episodes "$N_EPISODES" \
    --gpu "$AVAILABLE_GPUS" \
    --dataset_path "$DATA_PATH" \
    --ckpt_path "$CKPT_PATH" \
    --num_ckpt "$CKPT_NUM" \
    --task_name "$TASK_NAME" \
    --code_override_dir "$CKPT_PATH"
)
for i in $(seq 1 $EVAL_NUM); do
    echo "--- Evaluation run $i of $EVAL_NUM ---"
    python eval.py "${EVAL_ARGS[@]}"
done
echo "======================================================"
echo "Evaluation Finished"
echo "======================================================"
