# from __future__ import annotations

# import argparse
# import logging
# import sys
# from collections import deque
# from pathlib import Path
# from typing import Any, Dict, Optional

# import numpy as np

# SCRIPT_DIR = Path(__file__).resolve().parent
# PROJECT_ROOT = SCRIPT_DIR.parents[1]
# sys.path.insert(0, str(SCRIPT_DIR))
# sys.path.append(str(PROJECT_ROOT))

# from websocket import base_policy as _base_policy  # noqa: E402


# def shape_tuple(shape: Any) -> tuple[int, ...]:
#     return tuple(int(x) for x in shape)


# def _safe_attr(obj: Any, name: str) -> Any:
#     """Return obj.<name> as a json-serializable scalar/list/str, or None if missing."""
#     value = getattr(obj, name, None)
#     if value is None:
#         return None
#     if hasattr(value, "item"):
#         try:
#             return value.item()
#         except Exception:
#             pass
#     if isinstance(value, (int, float, bool, str)):
#         return value
#     return str(value)


# def require_cv2():
#     import cv2

#     return cv2


# def as_float_array(value: Any, name: str, shape: Optional[tuple[int, ...]] = None) -> np.ndarray:
#     if value is None:
#         raise KeyError(f"Missing observation field: {name}")
#     arr = np.asarray(value, dtype=np.float32)
#     if shape is not None:
#         arr = arr.reshape(shape)
#     return arr


# def normalize_quat_xyzw(quat: Any) -> np.ndarray:
#     quat_arr = np.asarray(quat, dtype=np.float32).reshape(4)
#     norm = np.linalg.norm(quat_arr)
#     if norm < 1e-8:
#         raise ValueError("Quaternion norm is zero.")
#     return quat_arr / norm


# def quat_from_observation(obs: Dict[str, Any]) -> np.ndarray:
#     if "robot0_eef_quat" in obs:
#         return normalize_quat_xyzw(obs["robot0_eef_quat"])
#     if "eef_quat" in obs:
#         return normalize_quat_xyzw(obs["eef_quat"])
#     if "eef_pose" in obs:
#         pose = np.asarray(obs["eef_pose"], dtype=np.float32).reshape(-1)
#         if pose.size < 7:
#             raise ValueError("eef_pose must contain at least 7 values: x y z qw qx qy qz")
#         qw, qx, qy, qz = pose[3:7]
#         return normalize_quat_xyzw([qx, qy, qz, qw])
#     raise KeyError("Missing robot0_eef_quat/eef_quat/eef_pose")


# def pos_from_observation(obs: Dict[str, Any]) -> np.ndarray:
#     if "robot0_eef_pos" in obs:
#         return as_float_array(obs["robot0_eef_pos"], "robot0_eef_pos", (3,))
#     if "eef_pos" in obs:
#         return as_float_array(obs["eef_pos"], "eef_pos", (3,))
#     if "eef_pose" in obs:
#         pose = np.asarray(obs["eef_pose"], dtype=np.float32).reshape(-1)
#         if pose.size < 3:
#             raise ValueError("eef_pose must contain at least x y z")
#         return pose[:3].astype(np.float32)
#     if "gripper_state" in obs:
#         pose = np.asarray(obs["gripper_state"], dtype=np.float32).reshape(-1)
#         if pose.size < 3:
#             raise ValueError("gripper_state must contain at least x y z")
#         return pose[:3].astype(np.float32)
#     raise KeyError("Missing robot0_eef_pos/eef_pos/eef_pose/gripper_state")


# def gripper_qpos_from_observation(obs: Dict[str, Any], mode: str) -> np.ndarray:
#     if "robot0_gripper_qpos" in obs:
#         return as_float_array(obs["robot0_gripper_qpos"], "robot0_gripper_qpos", (2,))
#     if "gripper_qpos" in obs:
#         return as_float_array(obs["gripper_qpos"], "gripper_qpos", (2,))
#     width = obs.get("gripper_width", 0.0)
#     width = float(np.asarray(width, dtype=np.float32).reshape(-1)[0])
#     if mode == "half_width":
#         return np.asarray([0.5 * width, 0.5 * width], dtype=np.float32)
#     if mode == "duplicate_width":
#         return np.asarray([width, width], dtype=np.float32)
#     if mode == "width_zero":
#         return np.asarray([width, 0.0], dtype=np.float32)
#     raise ValueError(f"Unsupported gripper qpos mode: {mode}")


# def fit_point_cloud(point_cloud: Any, expected_shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
#     cloud = np.asarray(point_cloud, dtype=np.float32)
#     if cloud.ndim != 2:
#         raise ValueError(f"point_cloud must be [N, C], got {cloud.shape}")
#     expected_n, expected_c = expected_shape
#     if cloud.shape[1] < 3:
#         raise ValueError(f"point_cloud must have at least xyz channels, got {cloud.shape}")
#     if cloud.shape[1] < expected_c:
#         pad = np.zeros((cloud.shape[0], expected_c - cloud.shape[1]), dtype=np.float32)
#         cloud = np.concatenate([cloud, pad], axis=-1)
#     elif cloud.shape[1] > expected_c:
#         cloud = cloud[:, :expected_c]

#     if expected_c >= 6 and cloud[:, 3:6].size and np.nanmax(cloud[:, 3:6]) > 1.5:
#         cloud[:, 3:6] = cloud[:, 3:6] / 255.0

#     if cloud.shape[0] == 0:
#         raise ValueError("point_cloud is empty")
#     replace = cloud.shape[0] < expected_n
#     indices = rng.choice(cloud.shape[0], size=expected_n, replace=replace)
#     return cloud[indices].astype(np.float32)


# def image_from_observation(obs: Dict[str, Any], key: str, expected_shape: tuple[int, int, int]) -> np.ndarray:
#     value = obs.get(key)
#     if value is None and key == "robot0_eye_in_hand_image":
#         value = obs.get("wrist_image", obs.get("eye_image"))
#     if value is None and key == "agentview_image":
#         value = obs.get("scene_image", obs.get("agentview_image"))
#     if value is None:
#         return np.zeros(expected_shape, dtype=np.float32)

#     image = np.asarray(value)
#     expected_c, expected_h, expected_w = expected_shape
#     if image.ndim == 2:
#         cv2 = require_cv2()
#         image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
#     if image.ndim != 3:
#         raise ValueError(f"{key} must be an image with 3 dims, got {image.shape}")
#     if image.shape[0] in (1, 3, 4) and image.shape[0] != image.shape[-1]:
#         image = np.moveaxis(image, 0, -1)
#     if image.shape[-1] == 4:
#         image = image[..., :3]
#     if image.shape[0] != expected_h or image.shape[1] != expected_w:
#         cv2 = require_cv2()
#         image = cv2.resize(image, (expected_w, expected_h), interpolation=cv2.INTER_AREA)
#     if image.shape[-1] < expected_c:
#         pad = np.zeros((*image.shape[:2], expected_c - image.shape[-1]), dtype=image.dtype)
#         image = np.concatenate([image, pad], axis=-1)
#     elif image.shape[-1] > expected_c:
#         image = image[..., :expected_c]
#     image = image.astype(np.float32)
#     if image.size and np.nanmax(image) > 1.5:
#         image /= 255.0
#     return np.moveaxis(image, -1, 0).astype(np.float32)


# def tensor_to_numpy(value: Any) -> np.ndarray:
#     if hasattr(value, "detach"):
#         return value.detach().cpu().numpy()
#     return np.asarray(value)


# def load_policy_from_checkpoint(checkpoint: Path, device: Any):
#     import dill
#     import hydra
#     import torch

#     payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
#     cfg = payload["cfg"]
#     cls = hydra.utils.get_class(cfg._target_)
#     workspace = cls(cfg, output_dir=str(checkpoint.parent.parent))
#     workspace.load_payload(payload, exclude_keys=None, include_keys=None)
#     policy = workspace.ema_model if cfg.training.use_ema else workspace.model
#     policy.to(device)
#     policy.eval()
#     return cfg, policy


# class V9EERepWebsocketPolicy(_base_policy.BasePolicy):
#     def __init__(
#         self,
#         checkpoint: Path,
#         device: str,
#         gripper_qpos_mode: str,
#         seed: int,
#     ) -> None:
#         import torch
#         from omegaconf import OmegaConf
#         from sdp.model.common.rotation_transformer import RotationTransformer

#         self.torch = torch
#         self.device = torch.device(device)
#         self.cfg, self.policy = load_policy_from_checkpoint(checkpoint, self.device)
#         self.shape_meta = OmegaConf.to_container(self.cfg.shape_meta, resolve=True)
#         self.obs_shape_meta = self.shape_meta["obs"]
#         self.action_shape = shape_tuple(self.shape_meta["action"]["shape"])
#         self.n_obs_steps = int(getattr(self.policy, "n_obs_steps", self.cfg.n_obs_steps))

#         # v9 motion encoder needs full T=motion_history_steps frames BEFORE the
#         # main pipeline slices to n_obs_steps. Track enough history to cover
#         # both: motion encoder gets T=motion_history_steps, point_cloud / eef
#         # get sliced to last n_obs_steps inside predict_action.
#         motion_encoder = getattr(self.policy, "motion_encoder", None)
#         motion_steps = getattr(motion_encoder, "motion_history_steps", None) if motion_encoder is not None else None
#         self.motion_history_steps = int(motion_steps) if motion_steps is not None else self.n_obs_steps
#         self.history_steps = max(self.n_obs_steps, self.motion_history_steps)
#         self.obs_history: deque[Dict[str, np.ndarray]] = deque(maxlen=self.history_steps)
#         self.gripper_qpos_mode = gripper_qpos_mode
#         self.rng = np.random.default_rng(seed)
#         self.rotation_6d_to_axis_angle = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle")
#         self.point_cloud_shape = self._find_obs_shape("point_cloud")
#         if self.point_cloud_shape is None:
#             raise ValueError(
#                 "v9_ee_rep_serve_policy.py is for v9 EE-repulsion (AffordanceSTEPEGNNContactPhaseEERepulsion) checkpoints. "
#                 "This checkpoint has no point_cloud observation in cfg.shape_meta."
#             )

#         # ---- v9 EE-repulsion sanity check + hyperparam capture ----
#         self.policy_class_name = type(self.policy).__name__
#         expected_class = "AffordanceSTEPEGNNContactPhaseEERepulsion"
#         if self.policy_class_name != expected_class:
#             print(
#                 f"[v9_ee_rep_serve] WARNING: loaded policy class is {self.policy_class_name}, "
#                 f"expected {expected_class}. Proceeding anyway since predict_action interface "
#                 f"is the same; metadata.policy_class will reflect actual class."
#             )
#         self.v9_hyperparams = {
#             "ee_repulsion_temperature": _safe_attr(self.policy, "ee_repulsion_temperature"),
#             "ee_repulsion_floor": _safe_attr(self.policy, "ee_repulsion_floor"),
#             "slot_pool_K": _safe_attr(self.policy, "slot_pool_K"),
#             "max_cycles": _safe_attr(self.policy, "max_cycles"),
#             "anchor_temperature_anneal_to": _safe_attr(self.policy, "anchor_temperature_anneal_to"),
#             "use_affordance_selection": _safe_attr(self.policy, "use_affordance_selection"),
#             "use_anchor_canonicalization": _safe_attr(self.policy, "use_anchor_canonicalization"),
#             "use_motion_context": _safe_attr(self.policy, "use_motion_context"),
#             "canonicalize": _safe_attr(self.policy, "canonicalize"),
#             "score_entropy_weight": _safe_attr(self.policy, "score_entropy_weight"),
#             "slot_alpha_temp_final": _safe_attr(self.policy, "slot_alpha_temp_final"),
#             "affordance_rbf_d_max": _safe_attr(self.policy, "affordance_rbf_d_max"),
#             "n_layers": _safe_attr(self.policy, "n_layers"),
#             "k_neighbors": _safe_attr(self.policy, "k_neighbors"),
#         }
#         print(f"[v9_ee_rep_serve] policy_class = {self.policy_class_name}")
#         print(f"[v9_ee_rep_serve] n_obs_steps = {self.n_obs_steps}")
#         print(f"[v9_ee_rep_serve] motion_history_steps = {self.motion_history_steps}")
#         print(f"[v9_ee_rep_serve] history_steps (deque maxlen) = {self.history_steps}")
#         for k, v in self.v9_hyperparams.items():
#             if v is not None:
#                 print(f"[v9_ee_rep_serve]   {k} = {v}")

#     def _find_obs_shape(self, obs_type: str, key_name: Optional[str] = None) -> Optional[tuple[int, ...]]:
#         for key, attr in self.obs_shape_meta.items():
#             if key_name is not None and key == key_name:
#                 return shape_tuple(attr["shape"])
#             if attr.get("type", "low_dim") == obs_type:
#                 return shape_tuple(attr["shape"])
#         return None

#     def reset(self) -> None:
#         self.obs_history.clear()

#     def observation_to_entry(self, obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
#         entry: Dict[str, np.ndarray] = {}
#         for key, attr in self.obs_shape_meta.items():
#             obs_type = attr.get("type", "low_dim")
#             shape = shape_tuple(attr["shape"])
#             if key == "point_cloud" or obs_type == "point_cloud":
#                 entry[key] = fit_point_cloud(obs.get(key, obs.get("point_cloud")), shape, self.rng)
#             elif obs_type == "voxel":
#                 raise ValueError("v9_ee_rep_serve_policy.py does not serve voxel checkpoints; use a dedicated voxel/equi server.")
#             elif obs_type == "rgb":
#                 entry[key] = image_from_observation(obs, key, shape)
#             elif key.endswith("eef_pos"):
#                 entry[key] = pos_from_observation(obs)
#             elif key.endswith("eef_quat"):
#                 entry[key] = quat_from_observation(obs)
#             elif key.endswith("gripper_qpos"):
#                 entry[key] = gripper_qpos_from_observation(obs, self.gripper_qpos_mode)
#             elif key in obs:
#                 entry[key] = as_float_array(obs[key], key, shape)
#             else:
#                 raise KeyError(f"Unsupported or missing observation field: {key}")
#         return entry

#     def history_to_torch(self) -> Dict[str, Any]:
#         result = {}
#         for key in self.obs_history[0].keys():
#             arr = np.stack([entry[key] for entry in self.obs_history], axis=0)
#             arr = arr[None]
#             result[key] = self.torch.from_numpy(arr).to(self.device, dtype=self.torch.float32)
#         return result

#     def actions_to_7d(self, actions: np.ndarray) -> np.ndarray:
#         actions = np.asarray(actions, dtype=np.float32)
#         if actions.ndim == 1:
#             actions = actions[None]
#         action_dim = actions.shape[-1]
#         if action_dim == 7:
#             return actions.astype(np.float32)
#         if action_dim == 10:
#             pos = actions[:, :3]
#             rotvec = self.rotation_6d_to_axis_angle.forward(actions[:, 3:9]).astype(np.float32)
#             gripper = actions[:, 9:10]
#             return np.concatenate([pos, rotvec, gripper], axis=-1).astype(np.float32)
#         raise ValueError(f"Unsupported V9-EE-Rep action dimension: {action_dim}")

#     def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
#         entry = self.observation_to_entry(obs)
#         if len(self.obs_history) == 0:
#             # Cold start: pad full history with first entry so motion encoder
#             # (needs T=motion_history_steps) and main pipeline (needs T>=n_obs_steps)
#             # both have enough frames on the first inference call.
#             for _ in range(self.history_steps):
#                 self.obs_history.append(entry)
#         else:
#             self.obs_history.append(entry)

#         obs_dict = self.history_to_torch()
#         with self.torch.inference_mode():
#             result = self.policy.predict_action(obs_dict)
#             action_raw = tensor_to_numpy(result["action"])[0]
#             pred_raw = tensor_to_numpy(result.get("action_pred", result["action"]))[0]

#         action_7d = self.actions_to_7d(action_raw)
#         pred_7d = self.actions_to_7d(pred_raw)
#         response = {
#             "actions": action_7d.tolist(),
#             "predicted_trajs": pred_7d.tolist(),
#             "actions_raw": action_raw.tolist(),
#             "predicted_trajs_raw": pred_raw.tolist(),
#             "n_obs_steps": self.n_obs_steps,
#         }
#         if action_raw.shape[-1] == 10:
#             response["actions_10d"] = action_raw.tolist()
#             response["predicted_trajs_10d"] = pred_raw.tolist()
#         return response


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(description="Serve a trained V9 EE-repulsion (AffordanceSTEPEGNNContactPhaseEERepulsion) policy over the existing websocket protocol.")
#     parser.add_argument("--checkpoint", required=True, type=Path, help="Path to an v9_ee_rep latest.ckpt/best.ckpt file.")
#     parser.add_argument("--host", default="0.0.0.0")
#     parser.add_argument("--port", type=int, default=5001)
#     parser.add_argument("--device", default="cuda:0")
#     parser.add_argument("--gripper-qpos-mode", choices=("half_width", "duplicate_width", "width_zero"), default="half_width")
#     parser.add_argument("--seed", type=int, default=7)
#     return parser.parse_args()


# def main() -> None:
#     logging.basicConfig(level=logging.INFO, force=True)
#     args = parse_args()
#     from websocket import websocket_policy_server

#     policy = V9EERepWebsocketPolicy(
#         checkpoint=args.checkpoint.expanduser(),
#         device=args.device,
#         gripper_qpos_mode=args.gripper_qpos_mode,
#         seed=args.seed,
#     )
#     server = websocket_policy_server.WebsocketPolicyServer(
#         policy=policy,
#         host=args.host,
#         port=args.port,
#         metadata={
#             "policy": "v9_ee_rep",
#             "policy_class": policy.policy_class_name,
#             "checkpoint": str(args.checkpoint),
#             "n_obs_steps": policy.n_obs_steps,
#             "motion_history_steps": policy.motion_history_steps,
#             "history_steps": policy.history_steps,
#             "observation_keys": list(policy.obs_shape_meta.keys()),
#             "observation_mode": "point_cloud",
#             "point_cloud_shape": policy.point_cloud_shape,
#             "action_shape": policy.action_shape,
#             "action_format": "x y z rotvec_x rotvec_y rotvec_z gripper",
#             "v9_hyperparams": policy.v9_hyperparams,
#         },
#     )
#     print(f"Serving V9-EE-Rep policy on ws://{args.host}:{args.port}")
#     server.serve_forever()


# if __name__ == "__main__":
#     main()

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = SCRIPT_DIR.parents[1] if len(SCRIPT_DIR.parents) > 1 else SCRIPT_DIR.parent
PROJECT_ROOT = Path(os.environ.get("SDP_PROJECT_ROOT", DEFAULT_PROJECT_ROOT)).expanduser()
REALBOT_ROOT = Path(os.environ.get("SDP_REALBOT_ROOT", PROJECT_ROOT / "mics" / "realbot")).expanduser()
sys.path.insert(0, str(SCRIPT_DIR))
if REALBOT_ROOT != SCRIPT_DIR:
    sys.path.insert(1, str(REALBOT_ROOT))
sys.path.append(str(PROJECT_ROOT))

from websocket import base_policy as _base_policy  # noqa: E402


def shape_tuple(shape: Any) -> tuple[int, ...]:
    return tuple(int(x) for x in shape)


def _safe_attr(obj: Any, name: str) -> Any:
    value = getattr(obj, name, None)
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (int, float, bool, str)):
        return value
    return str(value)


def require_cv2():
    import cv2

    return cv2


def as_float_array(value: Any, name: str, shape: Optional[tuple[int, ...]] = None) -> np.ndarray:
    if value is None:
        raise KeyError(f"Missing observation field: {name}")
    arr = np.asarray(value, dtype=np.float32)
    if shape is not None:
        arr = arr.reshape(shape)
    return arr


def as_float_history(
    value: Any,
    name: str,
    frame_shape: tuple[int, ...],
    history_steps: int,
) -> np.ndarray:
    if value is None:
        raise KeyError(f"Missing observation history field: {name}")
    arr = np.asarray(value, dtype=np.float32)
    arr = arr.reshape((-1, *frame_shape))
    if arr.shape[0] == 0:
        raise ValueError(f"{name} history is empty")
    if arr.shape[0] < history_steps:
        pad = np.repeat(arr[:1], history_steps - arr.shape[0], axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    elif arr.shape[0] > history_steps:
        arr = arr[-history_steps:]
    return arr.astype(np.float32)


def normalize_quat_xyzw(quat: Any) -> np.ndarray:
    quat_arr = np.asarray(quat, dtype=np.float32).reshape(4)
    norm = np.linalg.norm(quat_arr)
    if norm < 1e-8:
        raise ValueError("Quaternion norm is zero.")
    return quat_arr / norm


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
        return normalize_quat_xyzw([qx, qy, qz, qw])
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


def image_from_observation(obs: Dict[str, Any], key: str, expected_shape: tuple[int, int, int]) -> np.ndarray:
    value = obs.get(key)
    if value is None and key == "robot0_eye_in_hand_image":
        value = obs.get("wrist_image", obs.get("eye_image"))
    if value is None and key == "agentview_image":
        value = obs.get("scene_image", obs.get("agentview_image"))
    if value is None:
        return np.zeros(expected_shape, dtype=np.float32)

    image = np.asarray(value)
    expected_c, expected_h, expected_w = expected_shape
    if image.ndim == 2:
        cv2 = require_cv2()
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim != 3:
        raise ValueError(f"{key} must be an image with 3 dims, got {image.shape}")
    if image.shape[0] in (1, 3, 4) and image.shape[0] != image.shape[-1]:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if image.shape[0] != expected_h or image.shape[1] != expected_w:
        cv2 = require_cv2()
        image = cv2.resize(image, (expected_w, expected_h), interpolation=cv2.INTER_AREA)
    if image.shape[-1] < expected_c:
        pad = np.zeros((*image.shape[:2], expected_c - image.shape[-1]), dtype=image.dtype)
        image = np.concatenate([image, pad], axis=-1)
    elif image.shape[-1] > expected_c:
        image = image[..., :expected_c]
    image = image.astype(np.float32)
    if image.size and np.nanmax(image) > 1.5:
        image /= 255.0
    return np.moveaxis(image, -1, 0).astype(np.float32)


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def set_policy_inference_steps(policy: Any, steps: Optional[int]) -> list[str]:
    if steps is None:
        return []
    steps = int(steps)
    touched: list[str] = []
    for name in ("num_inference_steps", "n_inference_steps", "num_diffusion_iters", "n_diffusion_steps"):
        if hasattr(policy, name):
            setattr(policy, name, steps)
            touched.append(name)
    scheduler = getattr(policy, "noise_scheduler", None) or getattr(policy, "scheduler", None)
    if scheduler is not None and hasattr(scheduler, "set_timesteps"):
        try:
            scheduler.set_timesteps(steps)
            touched.append("scheduler.set_timesteps")
        except Exception as exc:
            print(f"[v9_ee_rep_serve] WARNING: scheduler.set_timesteps failed: {exc}")
    return touched


def swap_to_ddim_scheduler(policy: Any) -> bool:
    """Replace the trained DDPMScheduler with a DDIMScheduler that uses the
    same num_train_timesteps / beta schedule / prediction_type, so the same
    trained network can be sampled in many fewer inference steps (typical
    5-10x speedup over reduced-step DDPM).

    Critical: copies ``prediction_type`` from the trained DDPM scheduler so
    epsilon-trained models stay epsilon-typed (do NOT blindly use the
    diffusers default ``epsilon`` — some configs train with ``sample``).
    """
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    old = getattr(policy, "noise_scheduler", None) or getattr(policy, "scheduler", None)
    if old is None:
        print("[v9_ee_rep_serve] WARNING: no noise_scheduler on policy, cannot swap to DDIM")
        return False
    if isinstance(old, DDIMScheduler):
        print("[v9_ee_rep_serve] scheduler is already DDIM, no swap needed")
        return True
    if not isinstance(old, DDPMScheduler):
        print(f"[v9_ee_rep_serve] WARNING: scheduler is {type(old).__name__}, expected DDPMScheduler. Skipping swap.")
        return False

    new = DDIMScheduler(
        num_train_timesteps=old.config.num_train_timesteps,
        beta_start=old.config.beta_start,
        beta_end=old.config.beta_end,
        beta_schedule=old.config.beta_schedule,
        clip_sample=old.config.clip_sample,
        prediction_type=old.config.prediction_type,   # critical: epsilon stays epsilon
        set_alpha_to_one=True,
        steps_offset=0,
    )
    if hasattr(policy, "noise_scheduler"):
        policy.noise_scheduler = new
    elif hasattr(policy, "scheduler"):
        policy.scheduler = new
    print(f"[v9_ee_rep_serve] swapped DDPMScheduler -> DDIMScheduler "
          f"(num_train_timesteps={new.config.num_train_timesteps}, "
          f"prediction_type={new.config.prediction_type}, "
          f"beta_schedule={new.config.beta_schedule})")
    return True


class V9EERepWebsocketPolicy(_base_policy.BasePolicy):
    def __init__(
        self,
        checkpoint: Path,
        device: str,
        gripper_qpos_mode: str,
        seed: int,
        num_inference_steps: Optional[int],
        timing_log: bool,
        use_ddim: bool = False,
    ) -> None:
        import torch
        from omegaconf import OmegaConf
        from sdp.model.common.rotation_transformer import RotationTransformer

        self.torch = torch
        self.device = torch.device(device)
        self.cfg, self.policy = load_policy_from_checkpoint(checkpoint, self.device)
        self.timing_log = timing_log
        # Swap DDPM -> DDIM BEFORE set_policy_inference_steps so the timestep
        # respacing applies to the new scheduler.
        self.use_ddim = bool(use_ddim)
        if self.use_ddim:
            swap_to_ddim_scheduler(self.policy)
        self.inference_step_overrides = set_policy_inference_steps(self.policy, num_inference_steps)
        self.shape_meta = OmegaConf.to_container(self.cfg.shape_meta, resolve=True)
        self.obs_shape_meta = self.shape_meta["obs"]
        self.action_shape = shape_tuple(self.shape_meta["action"]["shape"])
        self.n_obs_steps = int(getattr(self.policy, "n_obs_steps", self.cfg.n_obs_steps))

        motion_encoder = getattr(self.policy, "motion_encoder", None)
        motion_steps = getattr(motion_encoder, "motion_history_steps", None) if motion_encoder is not None else None
        self.motion_history_steps = int(motion_steps) if motion_steps is not None else self.n_obs_steps
        self.history_steps = max(self.n_obs_steps, self.motion_history_steps)
        self.obs_history: deque[Dict[str, np.ndarray]] = deque(maxlen=self.history_steps)
        self.gripper_qpos_mode = gripper_qpos_mode
        self.rng = np.random.default_rng(seed)
        self.rotation_6d_to_axis_angle = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle")
        self.point_cloud_shape = self._find_obs_shape("point_cloud")
        if self.point_cloud_shape is None:
            raise ValueError(
                "v9_ee_rep_serve_policy.py is for V9 EE-repulsion checkpoints. "
                "This checkpoint has no point_cloud observation in cfg.shape_meta."
            )

        self.policy_class_name = type(self.policy).__name__
        expected_class = "AffordanceSTEPEGNNContactPhaseEERepulsion"
        if self.policy_class_name != expected_class:
            print(
                f"[v9_ee_rep_serve] WARNING: loaded policy class is {self.policy_class_name}, "
                f"expected {expected_class}. Proceeding anyway."
            )
        self.v9_hyperparams = {
            "ee_repulsion_temperature": _safe_attr(self.policy, "ee_repulsion_temperature"),
            "ee_repulsion_floor": _safe_attr(self.policy, "ee_repulsion_floor"),
            "slot_pool_K": _safe_attr(self.policy, "slot_pool_K"),
            "max_cycles": _safe_attr(self.policy, "max_cycles"),
            "anchor_temperature_anneal_to": _safe_attr(self.policy, "anchor_temperature_anneal_to"),
            "use_affordance_selection": _safe_attr(self.policy, "use_affordance_selection"),
            "use_anchor_canonicalization": _safe_attr(self.policy, "use_anchor_canonicalization"),
            "use_motion_context": _safe_attr(self.policy, "use_motion_context"),
            "canonicalize": _safe_attr(self.policy, "canonicalize"),
            "score_entropy_weight": _safe_attr(self.policy, "score_entropy_weight"),
            "slot_alpha_temp_final": _safe_attr(self.policy, "slot_alpha_temp_final"),
            "affordance_rbf_d_max": _safe_attr(self.policy, "affordance_rbf_d_max"),
            "n_layers": _safe_attr(self.policy, "n_layers"),
            "k_neighbors": _safe_attr(self.policy, "k_neighbors"),
        }
        print(f"[v9_ee_rep_serve] policy_class = {self.policy_class_name}")
        print(f"[v9_ee_rep_serve] n_obs_steps = {self.n_obs_steps}")
        print(f"[v9_ee_rep_serve] motion_history_steps = {self.motion_history_steps}")
        print(f"[v9_ee_rep_serve] history_steps (deque maxlen) = {self.history_steps}")
        if num_inference_steps is not None:
            print(f"[v9_ee_rep_serve] num_inference_steps = {num_inference_steps}")
            print(f"[v9_ee_rep_serve] inference_step_overrides = {self.inference_step_overrides}")
        for k, v in self.v9_hyperparams.items():
            if v is not None:
                print(f"[v9_ee_rep_serve]   {k} = {v}")

    def _cuda_sync(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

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
            if key == "point_cloud" or obs_type == "point_cloud":
                entry[key] = fit_point_cloud(obs.get(key, obs.get("point_cloud")), shape, self.rng)
            elif obs_type == "voxel":
                raise ValueError("This server does not serve voxel checkpoints.")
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

    def client_history_for_key(self, obs: Dict[str, Any], key: str, frame_shape: tuple[int, ...]) -> Optional[np.ndarray]:
        history_keys = [f"{key}_history"]
        if key.startswith("robot0_"):
            history_keys.append(f"{key.removeprefix('robot0_')}_history")
        else:
            history_keys.append(f"robot0_{key}_history")
        for history_key in history_keys:
            if history_key in obs:
                return as_float_history(obs[history_key], history_key, frame_shape, self.history_steps)
        return None

    def history_to_torch(self, obs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result = {}
        for key, attr in self.obs_shape_meta.items():
            frame_shape = shape_tuple(attr["shape"])
            arr = None
            if obs is not None and (
                key.endswith("eef_pos") or key.endswith("eef_quat") or key.endswith("gripper_qpos")
            ):
                arr = self.client_history_for_key(obs, key, frame_shape)
            if arr is None:
                arr = np.stack([entry[key] for entry in self.obs_history], axis=0)
            arr = arr[None]
            result[key] = self.torch.from_numpy(arr).to(self.device, dtype=self.torch.float32)
        return result

    def actions_to_7d(self, actions: np.ndarray) -> np.ndarray:
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None]
        action_dim = actions.shape[-1]
        if action_dim == 7:
            return actions.astype(np.float32)
        if action_dim == 10:
            pos = actions[:, :3]
            rotvec = self.rotation_6d_to_axis_angle.forward(actions[:, 3:9]).astype(np.float32)
            gripper = actions[:, 9:10]
            return np.concatenate([pos, rotvec, gripper], axis=-1).astype(np.float32)
        raise ValueError(f"Unsupported V9-EE-Rep action dimension: {action_dim}")

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        entry = self.observation_to_entry(obs)
        t_entry = time.perf_counter()

        if len(self.obs_history) == 0:
            for _ in range(self.history_steps):
                self.obs_history.append(entry)
        else:
            self.obs_history.append(entry)

        obs_dict = self.history_to_torch(obs)
        self._cuda_sync()
        t_history = time.perf_counter()

        with self.torch.inference_mode():
            result = self.policy.predict_action(obs_dict)
            self._cuda_sync()
        t_predict = time.perf_counter()

        action_raw = tensor_to_numpy(result["action"])[0]
        pred_raw = tensor_to_numpy(result.get("action_pred", result["action"]))[0]
        action_7d = self.actions_to_7d(action_raw)
        pred_7d = self.actions_to_7d(pred_raw)
        t_post = time.perf_counter()

        timing = {
            "entry_ms": (t_entry - t0) * 1000,
            "history_to_torch_ms": (t_history - t_entry) * 1000,
            "predict_action_ms": (t_predict - t_history) * 1000,
            "postprocess_ms": (t_post - t_predict) * 1000,
            "total_ms": (t_post - t_total) * 1000,
        }
        if self.timing_log:
            print("[v9_timing] " + ", ".join(f"{k}={v:.1f}" for k, v in timing.items()), flush=True)

        response = {
            "actions": action_7d.tolist(),
            "predicted_trajs": pred_7d.tolist(),
            "actions_raw": action_raw.tolist(),
            "predicted_trajs_raw": pred_raw.tolist(),
            "n_obs_steps": self.n_obs_steps,
            "v9_timing": timing,
        }
        if action_raw.shape[-1] == 10:
            response["actions_10d"] = action_raw.tolist()
            response["predicted_trajs_10d"] = pred_raw.tolist()
        return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a trained V9 EE-repulsion policy over the existing websocket protocol."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to a V9 EE-repulsion checkpoint.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gripper-qpos-mode", choices=("half_width", "duplicate_width", "width_zero"), default="half_width")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-inference-steps", type=int, default=None,
                        help="Override the policy scheduler's inference steps (default = trained value).")
    parser.add_argument("--use-ddim", action="store_true",
                        help="Swap the trained DDPMScheduler for a DDIMScheduler with the same beta "
                             "schedule and prediction_type. Lets a DDPM-trained model be sampled in "
                             "5-20 inference steps without retraining.")
    parser.add_argument("--timing-log", action="store_true")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()
    from websocket import websocket_policy_server

    policy = V9EERepWebsocketPolicy(
        checkpoint=args.checkpoint.expanduser(),
        device=args.device,
        gripper_qpos_mode=args.gripper_qpos_mode,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        timing_log=args.timing_log,
        use_ddim=args.use_ddim,
    )
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata={
            "policy": "v9_ee_rep",
            "policy_class": policy.policy_class_name,
            "checkpoint": str(args.checkpoint),
            "n_obs_steps": policy.n_obs_steps,
            "motion_history_steps": policy.motion_history_steps,
            "history_steps": policy.history_steps,
            "observation_keys": list(policy.obs_shape_meta.keys()),
            "observation_mode": "point_cloud",
            "point_cloud_shape": policy.point_cloud_shape,
            "action_shape": policy.action_shape,
            "action_format": "x y z rotvec_x rotvec_y rotvec_z gripper",
            "v9_hyperparams": policy.v9_hyperparams,
            "inference_step_overrides": policy.inference_step_overrides,
        },
    )
    print(f"Serving V9-EE-Rep policy on ws://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
