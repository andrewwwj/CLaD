#!/bin/bash
#export MUJOCO_GL="glx"
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONPATH=$PYTHONPATH:LIBERO:DecisionNCE:RLBench
export LIBERO_CONFIG_PATH=LIBERO/${TASK_NAME}
mkdir -p "$LIBERO_CONFIG_PATH"
: > "$LIBERO_CONFIG_PATH/config.yaml"
export MUJOCO_GL=${MUJOCO_GL:-egl}
export MUJOCO_EGL_DEVICE_ID=0

PROJECT_ROOT=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
echo "Project Root: $PROJECT_ROOT"

RUN_PLANNER=0
RUN_POLICY=0
RUN_JOINT=0
DRY_RUN=0
EVAL=True
USE_AMP=False
USE_COMPILE=True
TASK_NAME="libero_10"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --planner) RUN_PLANNER=1 ;;
        --policy) RUN_POLICY=1 ;;
        --joint) RUN_JOINT=1 ;;
        --benchmark) shift; TASK_NAME="$1" ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            echo "Usage: bash scripts/run_all.sh [OPTIONS]"
            echo "  --planner         Train planner (world model)"
            echo "  --policy          Train policy"
            echo "  --joint           Joint planner+policy training"
            echo "  --benchmark NAME  Benchmark/task name (default: libero_10)"
            echo "  --dry-run         Quick sanity-check run (small iters, no compile/AMP)"
            echo "  -h, --help        Show this help message"
            exit 0 ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [ "$RUN_JOINT" = 1 ]; then
    RUN_POLICY=1
fi

if [ "$RUN_PLANNER" = 0 ] && [ "$RUN_POLICY" = 0 ]; then
    echo "Error: specify at least one of --planner, --policy, or --joint"
    echo "Run with --help for usage information."
    exit 1
fi

LOG_DIR="logs/${TASK_NAME}/$(date +"%y%m%d")_exp"
TEMP_DIR=$LOG_DIR
COUNTER=1
while [ -d "$LOG_DIR" ]; do
    LOG_DIR="${TEMP_DIR}${COUNTER}"
    COUNTER=$((COUNTER + 1))
done

DATASET_DIR="$(realpath "$PROJECT_ROOT/..")/datasets/${TASK_NAME}"

PLANNER_ITER_TOTAL=3200000
POLICY_ITER_TOTAL=25600000

PLANNER_EXP_DIR="/home/andrew/pyprojects/CLaD/logs/libero_10/260402_exp1"

if [ $RUN_PLANNER = 1 ]; then
  PLANNER_EXP_DIR="${LOG_DIR}/planner"
else
  PLANNER_EXP_DIR="${PLANNER_EXP_DIR}/planner"
fi


SEED=3407
NUM_WORKERS=8
NUM_PROCS=1
AVAILABLE_GPUS="0"

SAVE_INTERVAL=10000
LEARNING_RATE=1e-4
WEIGHT_DECAY=0
ETA_MIN_LR=1e-6
LOG_INTERVAL=500
IMG_SIZE=224
PIN_MEMORY=True

# --- Planner-Specific Configuration ---
PLANNER_BS_TOTAL=128
PLANNER_WARM_STEPS=2000 # put 2 for no warmup if unstable
PLANNER_ITER=$((PLANNER_ITER_TOTAL / PLANNER_BS_TOTAL))
PLANNER_BS=$((PLANNER_BS_TOTAL / NUM_PROCS))
PLANNER_CKPT_PATH="${PLANNER_EXP_DIR}/Model_ckpt_100000.pth"

# --- Policy-Specific Configuration ---
POLICY_BS_TOTAL=128
POLICY_WARM_STEPS=2000
POLICY_ITER=$((POLICY_ITER_TOTAL / POLICY_BS_TOTAL))
POLICY_BS=$((POLICY_BS_TOTAL / NUM_PROCS))

CHUNK_LENGTH=6
USE_AC=True

POLICY_EXP_DIR="${LOG_DIR}/policy"

if [ "$DRY_RUN" = 1 ]; then
    LOG_DIR="logs/tmp/dry_run_$(date +%H%M%S)"
    PLANNER_ITER=200
    POLICY_ITER=200
    PLANNER_WARM_STEPS=10
    POLICY_WARM_STEPS=10
    SAVE_INTERVAL=200
    PLANNER_BS=4
    POLICY_BS=4
    USE_COMPILE=False
    USE_AMP=False
    EVAL=True
    NUM_WORKERS=8
    LOG_INTERVAL=50
    if [ "$RUN_PLANNER" = 1 ]; then
        PLANNER_EXP_DIR="${LOG_DIR}/planner"
        mkdir -p "$PLANNER_EXP_DIR"
        PLANNER_CKPT_PATH="${PLANNER_EXP_DIR}/Model_ckpt_${PLANNER_ITER}.pth"
    fi
    POLICY_EXP_DIR="${LOG_DIR}/policy"
    echo ">>> DRY-RUN mode <<<"
fi

# Set up log directory
mkdir -p "$LOG_DIR"

# 1) Train planner
if [ $RUN_PLANNER = 1 ]; then
  CACHE_DIR="planner_cache"
  mkdir -p "${PROJECT_ROOT}/$CACHE_DIR"
  export TORCHINDUCTOR_CACHE_DIR="./$CACHE_DIR"
  mkdir -p "$PLANNER_EXP_DIR"
  touch "$PLANNER_EXP_DIR/train_info.txt"
  cp "$0" "$PLANNER_EXP_DIR/"
  cp "./models/Planner.py" "$PLANNER_EXP_DIR/"
  cp "./models/components/LatentDynamics.py" "$PLANNER_EXP_DIR/"
  cp "./train.py" "$PLANNER_EXP_DIR/"
  echo
  echo "======================================================"
  echo "  Running planner script..."
  echo "  Planner Checkpoint: ${PLANNER_EXP_DIR}"
  echo "======================================================"
  echo
#  PORT=26501
#  torchrun \
#      --nproc_per_node=${NUM_PROCS} \
#      --nnodes=1 \
#      --node_rank=0 \
#      --master_addr="127.0.0.1" \
#      --master_port=${PORT} \
  python train.py \
        --benchmark $TASK_NAME \
        --compile $USE_COMPILE \
        --seed $SEED \
        --output_dir "$PLANNER_EXP_DIR" \
        --gpus $AVAILABLE_GPUS \
        --num_iters $PLANNER_ITER \
        --model_name "planner" \
        --dataset_path $DATASET_DIR \
        --img_size $IMG_SIZE \
        --batch_size $PLANNER_BS \
        --pin_mem $PIN_MEMORY \
        --num_workers $NUM_WORKERS \
        --learning_rate $LEARNING_RATE \
        --weight_decay $WEIGHT_DECAY \
        --eta_min_lr $ETA_MIN_LR \
        --save_interval $SAVE_INTERVAL \
        --warm_steps $PLANNER_WARM_STEPS \
        --log_interval $LOG_INTERVAL

  if [ $? -ne 0 ]; then
      echo "Planner script failed. Aborting."
      exit 1
  fi
  echo "Planner script finished. Results saved to $LOG_DIR"
fi

# 2) Train Policy
if [ $RUN_POLICY = 1 ]; then
  CACHE_DIR="policy_cache"
  mkdir -p "./$CACHE_DIR"
  export TORCHINDUCTOR_CACHE_DIR="./$CACHE_DIR"
  mkdir -p "$POLICY_EXP_DIR"
  touch "$POLICY_EXP_DIR/train_info.txt"
  if [ $RUN_PLANNER = 0 ]; then
    cp -r "${PLANNER_EXP_DIR}" "$(dirname "$POLICY_EXP_DIR")/"
  fi
  cp "$PLANNER_EXP_DIR/Planner.py" "$POLICY_EXP_DIR/"
  cp "$PLANNER_EXP_DIR/LatentDynamics.py" "$POLICY_EXP_DIR/"
  cp "./models/Policy.py" "$POLICY_EXP_DIR/"
  cp "./models/components/ActionHead.py" "$POLICY_EXP_DIR/"
  cp "./train.py" "$POLICY_EXP_DIR/"

  echo
  echo "======================================================"
  echo "  Running policy script..."
  echo "  Planner Checkpoint: ${PLANNER_EXP_DIR}"
  echo "  Policy Checkpoint: ${POLICY_EXP_DIR}"
  echo "======================================================"
  echo
#  PORT=26501
#  torchrun \
#      --nproc_per_node=${NUM_PROCS} \
#      --nnodes=1 \
#      --node_rank=0 \
#      --master_addr="127.0.0.1" \
#      --master_port=${PORT} \
  python train.py \
        --benchmark $TASK_NAME \
        --amp $USE_AMP \
        --compile $USE_COMPILE\
        --code_override \
        --eval $EVAL \
        --seed $SEED \
        --output_dir "$POLICY_EXP_DIR" \
        --gpus $AVAILABLE_GPUS \
        --num_iters $POLICY_ITER \
        --chunk_length $CHUNK_LENGTH \
        --model_name "policy" \
        --dataset_path $DATASET_DIR \
        --img_size $IMG_SIZE \
        --batch_size $POLICY_BS \
        --pin_mem $PIN_MEMORY \
        --num_workers $NUM_WORKERS \
        --use_ac $USE_AC \
        --learning_rate $LEARNING_RATE \
        --weight_decay $WEIGHT_DECAY \
        --eta_min_lr $ETA_MIN_LR \
        --save_interval $SAVE_INTERVAL \
        --warm_steps $POLICY_WARM_STEPS \
        --log_interval $LOG_INTERVAL \
        --imaginator_ckpt_path "$PLANNER_CKPT_PATH"

  if [ $? -ne 0 ]; then
      echo "Policy script failed."
      exit 1
  fi
  echo "Policy script finished. Results saved to $LOG_DIR"
fi

if [ "$DRY_RUN" = 1 ]; then
  rm -rf "logs/tmp"
  echo "Dry run complete. Experiment directory: ${LOG_DIR}"
fi

echo "======================================================"
echo "All scripts finished successfully."
echo "======================================================"