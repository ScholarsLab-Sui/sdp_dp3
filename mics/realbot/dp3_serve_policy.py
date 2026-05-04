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


def as_float_array(value: Any, name: str, shape: Optional[tuple[int, ...]] = None) -> np.ndarray:
    if value is None:
        raise KeyError(f"Missing observation field: {name}")
    arr = np.asarray(value, dtype=np.float32)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
        raise ValueError("Quaternion norm is zero.")
    return quat / norm


def quat_from_observation(obs: Dict[str, Any]) -> np.ndarray:
    if "robot0_eef_quat" in obs:
        return normalize_quat_xyzw(obs["robot0_eef_quat"])
    if "eef_quat" in obs:
        return normalize_quat_xyzw(obs["eef_quat"])
    if "eef_pose" in obs:
        pose = np.asarray(obs["eef_pose"], dtype=np.float32).reshape(-1)
        if pose.size < 7:
            raise ValueError("eef_pose must contain at least 7 values: x y z qw qx qy qz")
        qw, qx, qy, qz = pose[3:7]
        return normalize_quat_xyzw(np.asarray([qx, qy, qz, qw], dtype=np.float32))
    raise KeyError("Missing robot0_eef_quat/eef_quat/eef_pose")


def pos_from_observation(obs: Dict[str, Any]) -> np.ndarray:
    if "robot0_eef_pos" in obs:
        return as_float_array(obs["robot0_eef_pos"], "robot0_eef_pos", (3,))
    if "eef_pos" in obs:
        return as_float_array(obs["eef_pos"], "eef_pos", (3,))
    if "eef_pose" in obs:
        pose = np.asarray(obs["eef_pose"], dtype=np.float32).reshape(-1)
        if pose.size < 3:
            raise ValueError("eef_pose must contain at least x y z")
        return pose[:3].astype(np.float32)
    if "gripper_state" in obs:
        pose = np.asarray(obs["gripper_state"], dtype=np.float32).reshape(-1)
        if pose.size < 3:
            raise ValueError("gripper_state must contain at least x y z")
        return pose[:3].astype(np.float32)
    raise KeyError("Missing robot0_eef_pos/eef_pos/eef_pose/gripper_state")


def gripper_qpos_from_observation(obs: Dict[str, Any], mode: str) -> np.ndarray:
    if "robot0_gripper_qpos" in obs:
        return as_float_array(obs["robot0_gripper_qpos"], "robot0_gripper_qpos", (2,))
    if "gripper_qpos" in obs:
        return as_float_array(obs["gripper_qpos"], "gripper_qpos", (2,))
    width = obs.get("gripper_width", 0.0)
    width = float(np.asarray(width, dtype=np.float32).reshape(-1)[0])
    if mode == "half_width":
        return np.asarray([0.5 * width, 0.5 * width], dtype=np.float32)
    if mode == "duplicate_width":
        return np.asarray([width, width], dtype=np.float32)
    if mode == "width_zero":
        return np.asarray([width, 0.0], dtype=np.float32)
    raise ValueError(f"Unsupported gripper qpos mode: {mode}")


def fit_point_cloud(point_cloud: Any, expected_shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    cloud = np.asarray(point_cloud, dtype=np.float32)
    if cloud.ndim != 2:
        raise ValueError(f"point_cloud must be [N, C], got {cloud.shape}")
    expected_n, expected_c = expected_shape
    if cloud.shape[1] < 3:
        raise ValueError(f"point_cloud must have at least xyz channels, got {cloud.shape}")
    if cloud.shape[1] < expected_c:
        pad = np.zeros((cloud.shape[0], expected_c - cloud.shape[1]), dtype=np.float32)
        cloud = np.concatenate([cloud, pad], axis=-1)
    elif cloud.shape[1] > expected_c:
        cloud = cloud[:, :expected_c]

    if expected_c >= 6 and cloud[:, 3:6].size and np.nanmax(cloud[:, 3:6]) > 1.5:
        cloud[:, 3:6] = cloud[:, 3:6] / 255.0

    if cloud.shape[0] == 0:
        raise ValueError("point_cloud is empty")
    replace = cloud.shape[0] < expected_n
    indices = rng.choice(cloud.shape[0], size=expected_n, replace=replace)
    return cloud[indices].astype(np.float32)


def load_policy_from_checkpoint(checkpoint: Path, device: Any):
    import dill
    import hydra
    import torch

    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(checkpoint.parent.parent))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(device)
    policy.eval()
    return cfg, policy


class DP3WebsocketPolicy(_base_policy.BasePolicy):
    def __init__(
        self,
        checkpoint: Path,
        device: str,
        gripper_qpos_mode: str,
        seed: int,
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.cfg, self.policy = load_policy_from_checkpoint(checkpoint, self.device)
        self.n_obs_steps = int(getattr(self.policy, "n_obs_steps", self.cfg.n_obs_steps))
        self.obs_history: deque[Dict[str, np.ndarray]] = deque(maxlen=self.n_obs_steps)
        self.gripper_qpos_mode = gripper_qpos_mode
        self.rng = np.random.default_rng(seed)
        from sdp.model.common.rotation_transformer import RotationTransformer

        self.rotation_transformer = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle")
        point_shape = self.cfg.shape_meta.obs.point_cloud.shape
        self.point_cloud_shape = (int(point_shape[0]), int(point_shape[1]))

    def reset(self) -> None:
        self.obs_history.clear()

    def observation_to_entry(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        return {
            "point_cloud": fit_point_cloud(obs["point_cloud"], self.point_cloud_shape, self.rng),
            "robot0_eef_pos": pos_from_observation(obs),
            "robot0_eef_quat": quat_from_observation(obs),
            "robot0_gripper_qpos": gripper_qpos_from_observation(obs, self.gripper_qpos_mode),
        }

    def history_to_torch(self) -> Dict[str, torch.Tensor]:
        result = {}
        for key in self.obs_history[0].keys():
            arr = np.stack([entry[key] for entry in self.obs_history], axis=0)
            arr = arr[None]
            result[key] = self.torch.from_numpy(arr).to(self.device, dtype=self.torch.float32)
        return result

    def actions_10d_to_7d(self, actions_10d: np.ndarray) -> np.ndarray:
        actions_10d = np.asarray(actions_10d, dtype=np.float32)
        pos = actions_10d[:, :3]
        rotvec = self.rotation_transformer.forward(actions_10d[:, 3:9]).astype(np.float32)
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
            action_10d = result["action"].detach().cpu().numpy()[0]
            pred_10d = result["action_pred"].detach().cpu().numpy()[0]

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
    parser = argparse.ArgumentParser(description="Serve a trained DP3 policy over the existing websocket protocol.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to a DP3 latest.ckpt/best.ckpt file.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gripper-qpos-mode", choices=("half_width", "duplicate_width", "width_zero"), default="half_width")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()
    from websocket import websocket_policy_server

    policy = DP3WebsocketPolicy(
        checkpoint=args.checkpoint.expanduser(),
        device=args.device,
        gripper_qpos_mode=args.gripper_qpos_mode,
        seed=args.seed,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={
            "policy": "dp3",
            "checkpoint": str(args.checkpoint),
            "n_obs_steps": policy.n_obs_steps,
            "point_cloud_shape": policy.point_cloud_shape,
            "action_format": "x y z rotvec_x rotvec_y rotvec_z gripper",
        },
    )
    print(f"Serving DP3 policy on ws://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
