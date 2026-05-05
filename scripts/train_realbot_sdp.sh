#!/usr/bin/env bash
set -euo pipefail

cd ..

TASK_NAME=${TASK_NAME:-realbot_two_cup}
DATASET_PATH=${DATASET_PATH:-/hard_data/user_dataset/huangliqi_dataset/sdp/two_cup/data.hdf5}
CONFIG_NAME=${CONFIG_NAME:-sdp_ddpm_5layer}
N_DEMO=${N_DEMO:-50}
SEED=${SEED:-7}
GPU=${GPU:-2}
WANDB_PROJECT=${WANDB_PROJECT:-SDP_RealBot}
WANDB_MODE=${WANDB_MODE:-online}
SAVE_CKPT=${SAVE_CKPT:-True}

RUN_NAME=$(date '+%m%d_%H%M')_sdp_realbot_${TASK_NAME}_${N_DEMO}_${SEED}
LOG_FILE=logs/$(date '+%m%d_%H%M')_sdp_realbot_${TASK_NAME}_${SEED}_train.txt

echo "Starting realbot SDP training for ${TASK_NAME} on GPU ${GPU}."
echo "Dataset: ${DATASET_PATH}"

python train_realbot.py --config-name="${CONFIG_NAME}" \
  task_name="${TASK_NAME}" \
  dataset_path="${DATASET_PATH}" \
  n_demo="${N_DEMO}" \
  training.device="cuda:${GPU}" \
  training.seed="${SEED}" \
  task.dataset.val_ratio=0.0 \
  checkpoint.save_ckpt="${SAVE_CKPT}" \
  logging.project="${WANDB_PROJECT}" \
  logging.mode="${WANDB_MODE}" \
  logging.name="${RUN_NAME}" \
  > "${LOG_FILE}" 2>&1

echo "Finished realbot SDP training for ${TASK_NAME}. Log: ${LOG_FILE}"
