#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

TASK_NAME=${TASK_NAME:-realbot_two_cup}
DATASET_PATH=${DATASET_PATH:-data_voxel.hdf5}
CONFIG_NAME=${CONFIG_NAME:-train_equi_diffusion_unet_voxel_abs}
N_DEMO=${N_DEMO:-50}
SEED=${SEED:-7}
GPU=${GPU:-2}
WANDB_PROJECT=${WANDB_PROJECT:-EDP_RealBot}
WANDB_MODE=${WANDB_MODE:-online}
SAVE_CKPT=${SAVE_CKPT:-True}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-50}
OUTPUT_ROOT=${OUTPUT_ROOT:-data/outputs}
LOG_ROOT=${LOG_ROOT:-logs}

RUN_NAME=$(date '+%m%d_%H%M')_${CONFIG_NAME}_${TASK_NAME}_${N_DEMO}_${SEED}
LOG_FILE=${LOG_ROOT}/$(date '+%m%d_%H%M')_${CONFIG_NAME}_${TASK_NAME}_${SEED}_train.txt
OUTPUT_DIR=${OUTPUT_ROOT}/${CONFIG_NAME}/${TASK_NAME}/${RUN_NAME}

mkdir -p "${LOG_ROOT}" "${OUTPUT_DIR}"

echo "Starting realbot EDP voxel training for ${TASK_NAME} on GPU ${GPU}."
echo "Dataset: ${DATASET_PATH}"
echo "Output: ${OUTPUT_DIR}"

python train_realbot.py --config-name="${CONFIG_NAME}" \
  task_name="${TASK_NAME}" \
  dataset_path="${DATASET_PATH}" \
  n_demo="${N_DEMO}" \
  training.device="cuda:${GPU}" \
  training.seed="${SEED}" \
  training.checkpoint_every="${CHECKPOINT_EVERY}" \
  task.dataset.val_ratio=0.0 \
  checkpoint.save_ckpt="${SAVE_CKPT}" \
  checkpoint.topk.k=0 \
  logging.project="${WANDB_PROJECT}" \
  logging.mode="${WANDB_MODE}" \
  logging.name="${RUN_NAME}" \
  hydra.run.dir="${OUTPUT_DIR}" \
  > "${LOG_FILE}" 2>&1

echo "Finished realbot EDP voxel training for ${TASK_NAME}. Log: ${LOG_FILE}"
