#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SDP_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
WORKSPACE_ROOT=$(cd "${SDP_ROOT}/.." && pwd)

PYTHON=${PYTHON:-/home/sxy/miniconda3/envs/maniskill260128/bin/python}
TASK_NAME=${TASK_NAME:-hug_cup_260513}
DATASET_PATH=${DATASET_PATH:-${SDP_ROOT}/data/datasets/hdf5/hug_cup_260513_hlq_pc_abs_from_raw.hdf5}
N_DEMO=${N_DEMO:-50}
SEED=${SEED:-7}
GPU=${GPU:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
NUM_WORKERS=${NUM_WORKERS:-4}
RUN_NAME=${RUN_NAME:-$(date '+%m%d_%H%M')_dp3_${TASK_NAME}_${N_DEMO}_${SEED}}
OUTPUT_DIR=${OUTPUT_DIR:-${SDP_ROOT}/data/outputs/dp3/${TASK_NAME}/${RUN_NAME}}
LOG_FILE=${LOG_FILE:-${SDP_ROOT}/logs/${RUN_NAME}_train.txt}
MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-null}
NUM_EPOCHS=${NUM_EPOCHS:-1000}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-50}

mkdir -p "$(dirname "${LOG_FILE}")" "${OUTPUT_DIR}"
cd "${WORKSPACE_ROOT}"

"${PYTHON}" sdp_hlq/train_realbot.py --config-name=dp3 \
  task_name="${TASK_NAME}" \
  dataset_path="${DATASET_PATH}" \
  n_demo="${N_DEMO}" \
  training.device="cuda:${GPU}" \
  training.seed="${SEED}" \
  training.num_epochs="${NUM_EPOCHS}" \
  training.max_train_steps="${MAX_TRAIN_STEPS}" \
  training.resume=False \
  training.checkpoint_every="${CHECKPOINT_EVERY}" \
  task.dataset.val_ratio=0.0 \
  dataloader.batch_size="${BATCH_SIZE}" \
  dataloader.num_workers="${NUM_WORKERS}" \
  val_dataloader.batch_size="${BATCH_SIZE}" \
  val_dataloader.num_workers="${NUM_WORKERS}" \
  checkpoint.save_ckpt=True \
  checkpoint.topk.k=0 \
  logging.mode=disabled \
  logging.project=DP3_RealBot \
  logging.name="${RUN_NAME}" \
  hydra.run.dir="${OUTPUT_DIR}" \
  > "${LOG_FILE}" 2>&1

