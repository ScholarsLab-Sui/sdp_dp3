#!/usr/bin/env bash
set -euo pipefail

ROOT="${DEMOGEN_ROOT:-/hard_data1/user/chenkuifan/DemoGen}"
PROJECT_ROOT="${PROJECT_ROOT:-${ROOT}/dp3_sdp_hlq}"
ENV_ROOT="${CONDA_ENV_ROOT:-/hard_data2/user_dataset/public_ckpt/chenkuifan/conda_envs/policyserver}"
SERVER_PY="${SERVER_PY:-${PROJECT_ROOT}/mics/realbot/v9_ee_rep_serve_policy.py}"
CKPT="${CKPT:-${ROOT}/data/ckpts/260518_hlq_sdp_full1000/latest.ckpt}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-5001}"
DEVICE="${DEVICE:-cuda:7}"
GRIPPER_QPOS_MODE="${GRIPPER_QPOS_MODE:-half_width}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-20}"

export SDP_PROJECT_ROOT="${PROJECT_ROOT}"
export LD_LIBRARY_PATH="${ENV_ROOT}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PROJECT_ROOT}/pytorch3d_compat_site:${PROJECT_ROOT}:${PYTHONPATH:-}"

cd "${PROJECT_ROOT}"
exec "${ENV_ROOT}/bin/python" "${SERVER_PY}" \
  --checkpoint "${CKPT}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --device "${DEVICE}" \
  --gripper-qpos-mode "${GRIPPER_QPOS_MODE}" \
  --use-ddim \
  --num-inference-steps "${NUM_INFERENCE_STEPS}" \
  --timing-log
