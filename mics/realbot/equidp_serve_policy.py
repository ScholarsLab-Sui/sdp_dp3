from __future__ import annotations

import argparse
import logging
import sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.append(str(PROJECT_ROOT))

from websocket import base_policy as _base_policy  # noqa: E402

from sdp_serve_policy import (  # noqa: E402
    as_float_array,
    gripper_qpos_from_observation,
    image_from_observation,
    load_policy_from_checkpoint,
    pos_from_observation,
    quat_from_observation,
    shape_tuple,
    tensor_to_numpy,
)


def fit_voxel(voxels: Any, expected_shape: tuple[int, int, int, int]) -> np.ndarray:
    voxel = np.asarray(voxels)
    if voxel.ndim != 4:
        raise ValueError(f"voxels must be [C, X, Y, Z] or [X, Y, Z, C], got {voxel.shape}")

    expected_c, expected_x, expected_y, expected_z = expected_shape
    if voxel.shape == (expected_x, expected_y, expected_z, expected_c):
        voxel = np.moveaxis(voxel, -1, 0)
    if voxel.shape[1:] != (expected_x, expected_y, expected_z):
        raise ValueError(f"voxels spatial shape must be {(expected_x, expected_y, expected_z)}, got {voxel.shape[1:]}")

    if voxel.shape[0] < expected_c:
        pad = np.zeros((expected_c - voxel.shape[0], expected_x, expected_y, expected_z), dtype=voxel.dtype)
        voxel = np.concatenate([voxel, pad], axis=0)
    elif voxel.shape[0] > expected_c:
        voxel = voxel[:expected_c]

    voxel = voxel.astype(np.float32, copy=False)
    # The voxel policy divides color channels by 255 inside predict_action,
    # matching RobomimicReplayVoxelSymDataset inference-time preprocessing.
    if expected_c >= 4 and voxel[1:4].size and np.nanmax(voxel[1:4]) <= 1.5:
        voxel = voxel.copy()
        voxel[1:4] *= 255.0
    return voxel.astype(np.float32)


class EquiDPWebsocketPolicy(_base_policy.BasePolicy):
    def __init__(
        self,
        checkpoint: Path,
        device: str,
        gripper_qpos_mode: str,
    ) -> None:
        import torch
        from omegaconf import OmegaConf
        from sdp.model.common.rotation_transformer import RotationTransformer

        self.torch = torch
        self.device = torch.device(device)
        self.cfg, self.policy = load_policy_from_checkpoint(checkpoint, self.device)
        self.shape_meta = OmegaConf.to_container(self.cfg.shape_meta, resolve=True)
        self.obs_shape_meta = self.shape_meta["obs"]
        self.action_shape = shape_tuple(self.shape_meta["action"]["shape"])
        self.n_obs_steps = int(getattr(self.policy, "n_obs_steps", self.cfg.n_obs_steps))
        self.obs_history: deque[Dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)
        self.gripper_qpos_mode = gripper_qpos_mode
        self.rotation_6d_to_axis_angle = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle")
        self.voxel_shape = self._find_obs_shape("voxel", key_name="voxels")
        self.in_hand_image_shape = self._find_obs_shape("rgb", key_name="robot0_eye_in_hand_image")
        if self.voxel_shape is None:
            raise ValueError(
                "equidp_serve_policy.py is for EquiDP voxel checkpoints. "
                "This checkpoint has no voxels observation in cfg.shape_meta."
            )

    def _find_obs_shape(self, obs_type: str, key_name: Optional[str] = None) -> Optional[tuple[int, ...]]:
        for key, attr in self.obs_shape_meta.items():
            if key_name is not None and key == key_name:
                return shape_tuple(attr["shape"])
            if attr.get("type", "low_dim") == obs_type:
                return shape_tuple(attr["shape"])
        return None

    def reset(self) -> None:
        self.obs_history.clear()

    def observation_to_entry(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        entry: Dict[str, np.ndarray] = {}
        for key, attr in self.obs_shape_meta.items():
            obs_type = attr.get("type", "low_dim")
            shape = shape_tuple(attr["shape"])
            if key == "voxels" or obs_type == "voxel":
                entry[key] = fit_voxel(obs.get(key, obs.get("voxels")), shape)
            elif obs_type == "rgb":
                entry[key] = image_from_observation(obs, key, shape)
            elif key.endswith("eef_pos"):
                entry[key] = pos_from_observation(obs)
            elif key.endswith("eef_quat"):
                entry[key] = quat_from_observation(obs)
            elif key.endswith("gripper_qpos"):
                entry[key] = gripper_qpos_from_observation(obs, self.gripper_qpos_mode)
            elif key in obs:
                entry[key] = as_float_array(obs[key], key, shape)
            else:
                raise KeyError(f"Unsupported or missing observation field: {key}")
        return entry

    def history_to_torch(self) -> Dict[str, Any]:
        result = {}
        for key in self.obs_history[0].keys():
            arr = np.stack([entry[key] for entry in self.obs_history], axis=0)
            arr = arr[None]
            result[key] = self.torch.from_numpy(arr).to(self.device, dtype=self.torch.float32)
        return result

    def actions_10d_to_7d(self, actions_10d: np.ndarray) -> np.ndarray:
        actions_10d = np.asarray(actions_10d, dtype=np.float32)
        if actions_10d.ndim == 1:
            actions_10d = actions_10d[None]
        if actions_10d.shape[-1] != 10:
            raise ValueError(f"EquiDP action must be 10D, got {actions_10d.shape[-1]}")
        pos = actions_10d[:, :3]
        rotvec = self.rotation_6d_to_axis_angle.forward(actions_10d[:, 3:9]).astype(np.float32)
        gripper = actions_10d[:, 9:10]
        return np.concatenate([pos, rotvec, gripper], axis=-1).astype(np.float32)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        entry = self.observation_to_entry(obs)
        if len(self.obs_history) == 0:
            for _ in range(self.n_obs_steps):
                self.obs_history.append(entry)
        else:
            self.obs_history.append(entry)

        obs_dict = self.history_to_torch()
        with self.torch.inference_mode():
            result = self.policy.predict_action(obs_dict)
            action_10d = tensor_to_numpy(result["action"])[0]
            pred_10d = tensor_to_numpy(result.get("action_pred", result["action"]))[0]

        action_7d = self.actions_10d_to_7d(action_10d)
        pred_7d = self.actions_10d_to_7d(pred_10d)
        return {
            "actions": action_7d.tolist(),
            "predicted_trajs": pred_7d.tolist(),
            "actions_10d": action_10d.tolist(),
            "predicted_trajs_10d": pred_10d.tolist(),
            "n_obs_steps": self.n_obs_steps,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve a trained EquiDP voxel policy over the existing websocket protocol.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to an EquiDP latest.ckpt/best.ckpt file.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gripper-qpos-mode", choices=("half_width", "duplicate_width", "width_zero"), default="half_width")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()
    from websocket import websocket_policy_server

    policy = EquiDPWebsocketPolicy(
        checkpoint=args.checkpoint.expanduser(),
        device=args.device,
        gripper_qpos_mode=args.gripper_qpos_mode,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={
            "policy": "equidp_voxel",
            "checkpoint": str(args.checkpoint),
            "n_obs_steps": policy.n_obs_steps,
            "observation_keys": list(policy.obs_shape_meta.keys()),
            "observation_mode": "voxel",
            "voxel_shape": policy.voxel_shape,
            "in_hand_image_shape": policy.in_hand_image_shape,
            "action_shape": policy.action_shape,
            "action_format": "x y z rotvec_x rotvec_y rotvec_z gripper",
        },
    )
    print(f"Serving EquiDP voxel policy on ws://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
