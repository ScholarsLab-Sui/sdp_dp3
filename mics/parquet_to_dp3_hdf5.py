import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))

DEFAULT_DEPTH_SCALE = 0.001
DEFAULT_INTRINSICS = SCRIPT_DIR / "realsense_intrinsic.json"
DEFAULT_EXTRINSICS = SCRIPT_DIR / "2026_0503_forward.txt"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def decode_image(value: Any) -> Optional[np.ndarray]:
    if value is None or not isinstance(value, (bytes, bytearray)):
        return None
    image = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3:
        return None
    return image


def decode_depth(value: Any) -> Optional[np.ndarray]:
    if value is None or not isinstance(value, (bytes, bytearray)):
        return None
    try:
        depth = np.load(io.BytesIO(value), allow_pickle=False)
    except Exception:
        depth = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        return None
    return depth


def crop_for_recorder(
    depth: np.ndarray,
    color: Optional[np.ndarray],
    crop_size: int,
) -> tuple[np.ndarray, Optional[np.ndarray], int, int]:
    height, width = depth.shape
    crop_h = min(crop_size, height)
    crop_w = min(crop_size, width)
    start_y = max(0, (height - crop_h) // 2)
    start_x = max(0, (width - crop_w) // 2)
    depth_crop = depth[start_y : start_y + crop_h, start_x : start_x + crop_w]

    color_crop = None
    if color is not None:
        color_crop = cv2.resize(color, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
    return depth_crop, color_crop, start_x, start_y


def prepare_rgbd(
    depth: np.ndarray,
    color: Optional[np.ndarray],
    color_mode: str,
    crop_size: int,
) -> tuple[np.ndarray, Optional[np.ndarray], int, int]:
    if color_mode == "none" or color is None:
        return depth, None, 0, 0
    if color_mode == "recorder-crop":
        return crop_for_recorder(depth, color, crop_size)
    if color_mode == "resize-to-depth":
        resized = cv2.resize(color, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_LINEAR)
        return depth, resized, 0, 0
    raise ValueError(f"Unsupported color mode: {color_mode}")


def rgbd_to_cloud(
    depth: np.ndarray,
    color: Optional[np.ndarray],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float,
    min_depth: float,
    max_depth: float,
    stride: int,
    pixel_offset_x: int,
    pixel_offset_y: int,
) -> tuple[np.ndarray, np.ndarray]:
    depth = depth[::stride, ::stride]
    if color is not None:
        color = color[::stride, ::stride]

    z = depth.astype(np.float32) * depth_scale
    h, w = z.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    u = u * stride + pixel_offset_x
    v = v * stride + pixel_offset_y

    valid = (z >= min_depth) & (z <= max_depth)
    valid &= np.isfinite(z)

    x = (u.astype(np.float32) - cx) * z / fx
    y = (v.astype(np.float32) - cy) * z / fy
    points = np.stack((x[valid], y[valid], z[valid]), axis=1)

    if color is None:
        colors = np.full((points.shape[0], 3), 200, dtype=np.uint8)
    else:
        colors = color[valid]
        if colors.shape[1] == 4:
            colors = colors[:, :3]
        colors = colors.astype(np.uint8)
    return points, colors


def apply_transform(points: np.ndarray, transform: Optional[np.ndarray]) -> np.ndarray:
    if transform is None or points.size == 0:
        return points
    points_h = np.concatenate((points, np.ones((len(points), 1), dtype=points.dtype)), axis=1)
    return (transform @ points_h.T).T[:, :3]


def list_parquet_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".parquet":
            raise ValueError(f"Input file must be a parquet file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    pattern = "**/*.parquet" if recursive else "*.parquet"
    return sorted(path.glob(pattern))


def mapping_float(mapping: dict, *names: str) -> float:
    for name in names:
        if name in mapping:
            return float(mapping[name])
    raise KeyError(f"Missing one of {names}.")


def quaternion_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    quat = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm == 0:
        raise ValueError("Quaternion norm is zero.")
    qx, qy, qz, qw = quat / norm

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.asarray(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def pose_to_matrix(translation: dict, rotation: dict) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quaternion_to_matrix(
        mapping_float(rotation, "x", "qx"),
        mapping_float(rotation, "y", "qy"),
        mapping_float(rotation, "z", "qz"),
        mapping_float(rotation, "w", "qw"),
    )
    matrix[:3, 3] = [
        mapping_float(translation, "x"),
        mapping_float(translation, "y"),
        mapping_float(translation, "z"),
    ]
    return matrix


def transform_from_mapping(data: dict) -> np.ndarray:
    if "camera_transform" in data:
        return transform_from_mapping(data["camera_transform"])
    if "translation" in data and "rotation" in data:
        return pose_to_matrix(data["translation"], data["rotation"])
    if "transformation" in data:
        transform = data["transformation"]
        return pose_to_matrix(
            {"x": transform["x"], "y": transform["y"], "z": transform["z"]},
            {"x": transform["qx"], "y": transform["qy"], "z": transform["qz"], "w": transform["qw"]},
        )
    raise ValueError("Expected translation/rotation, transformation, camera_transform, or a 4x4 matrix.")


def parse_pose_text(text: str) -> np.ndarray:
    sections: dict[str, dict[str, float]] = {
        "translation": {},
        "rotation": {},
        "transformation": {},
    }
    current_section: Optional[str] = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if not value:
            current_section = key if key in sections else None
            continue
        if current_section not in sections:
            continue
        try:
            sections[current_section][key] = float(value)
        except ValueError:
            continue

    translation = sections["translation"]
    rotation = sections["rotation"]
    if all(key in translation for key in ("x", "y", "z")) and all(key in rotation for key in ("x", "y", "z", "w")):
        return pose_to_matrix(translation, rotation)

    transform = sections["transformation"]
    if all(key in transform for key in ("x", "y", "z", "qx", "qy", "qz", "qw")):
        return pose_to_matrix(
            {"x": transform["x"], "y": transform["y"], "z": transform["z"]},
            {"x": transform["qx"], "y": transform["qy"], "z": transform["qz"], "w": transform["qw"]},
        )

    raise ValueError("Could not find translation/rotation values in extrinsics file.")


def load_transform(path: Path, invert: bool) -> np.ndarray:
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, (list, tuple)):
        matrix = np.asarray(data, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"{path} must contain a 4x4 matrix.")
    elif isinstance(data, dict):
        matrix = transform_from_mapping(data)
    else:
        matrix = parse_pose_text(text)

    if invert:
        matrix = np.linalg.inv(matrix)
    return matrix


def load_intrinsics(path: Path, camera: str, depth_scale_override: Optional[float]) -> tuple[float, float, float, float, float]:
    data = json.loads(path.read_text())
    if camera in data:
        data = data[camera]
    elif not all(key in data for key in ("fx", "fy", "cx", "cy")):
        available = ", ".join(sorted(data.keys()))
        raise KeyError(f"No intrinsics for {camera!r}. Available entries: {available}")

    depth_scale = depth_scale_override
    if depth_scale is None:
        depth_scale = data.get("depth_scale", DEFAULT_DEPTH_SCALE)
    return float(data["fx"]), float(data["fy"]), float(data["cx"]), float(data["cy"]), float(depth_scale)


def first_present(row: pd.Series, names: list[str]) -> Any:
    for name in names:
        if name in row:
            return row[name]
    return None


def normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(quat)
    if norm == 0:
        raise ValueError("Quaternion norm is zero.")
    return quat / norm


def extract_pose_width(row: pd.Series, pose_keys: list[str], gripper_keys: list[str]) -> Optional[tuple[np.ndarray, float]]:
    pose_val = first_present(row, pose_keys)
    if pose_val is None:
        return None
    pose_arr = np.asarray(pose_val, dtype=np.float64).reshape(-1)
    if pose_arr.shape[0] < 7:
        return None

    pos = pose_arr[:3]
    quat_wxyz = pose_arr[3:7]
    quat_xyzw = normalize_quat_xyzw(np.asarray([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]))

    width_val = first_present(row, gripper_keys)
    width = 0.0
    if width_val is not None:
        width_arr = np.asarray(width_val, dtype=np.float64).reshape(-1)
        if width_arr.size > 0:
            width = float(width_arr[0])

    return np.concatenate([pos, quat_xyzw]), width


def rotation_distance(q0_xyzw: np.ndarray, q1_xyzw: np.ndarray) -> float:
    rot0 = Rotation.from_quat(q0_xyzw)
    rot1 = Rotation.from_quat(q1_xyzw)
    return float((rot1 * rot0.inv()).magnitude())


def filter_static_frames(
    rows: list[dict],
    pos_scale: float,
    eps_pos: float,
    eps_rot: float,
    gripper_threshold: float,
    keep_after_gripper: int,
) -> list[dict]:
    if not rows:
        return []

    filtered = [rows[0]]
    last_kept_pose = rows[0]["pose"]
    last_kept_width = rows[0]["width"]
    force_keep_counter = 0

    for row in rows[1:]:
        curr_pose = row["pose"]
        curr_width = row["width"]

        d_pos = np.linalg.norm((curr_pose[:3] - last_kept_pose[:3]) * pos_scale)
        d_rot = rotation_distance(last_kept_pose[3:7], curr_pose[3:7])
        d_width = abs(curr_width - last_kept_width)

        is_moving_gripper = d_width > gripper_threshold
        if is_moving_gripper:
            force_keep_counter = keep_after_gripper

        should_keep = (
            d_pos > eps_pos
            or d_rot > eps_rot
            or is_moving_gripper
            or force_keep_counter > 0
        )
        if should_keep:
            filtered.append(row)
            last_kept_pose = curr_pose
            last_kept_width = curr_width
            if force_keep_counter > 0:
                force_keep_counter -= 1

    return filtered


def gripper_commands(
    filtered_rows: list[dict],
    gripper_threshold: float,
    emit_only_on_edge: bool,
    clamp_len: int,
    debounce_steps: int,
    hold_close: bool,
) -> list[float]:
    commands = []
    last_trend = 0.0
    last_trigger_idx = -100000

    for i in range(len(filtered_rows) - 1):
        width_curr = filtered_rows[i]["width"]
        width_next = filtered_rows[i + 1]["width"]
        delta_width = width_next - width_curr

        if delta_width > gripper_threshold:
            trend = -1.0
        elif delta_width < -gripper_threshold:
            trend = 1.0
        else:
            trend = 0.0

        entering_motion = trend != 0.0 and trend != last_trend
        command = float(trend) if (not emit_only_on_edge or entering_motion) else 0.0
        last_trend = trend

        if i < clamp_len:
            command = 0.0

        if abs(command) > 0.5:
            if (i - last_trigger_idx) < debounce_steps:
                command = 0.0
            else:
                last_trigger_idx = i
        commands.append(command)

    if hold_close:
        holding = False
        for i, command in enumerate(commands):
            if command == 1.0:
                holding = True
            elif command == -1.0:
                commands[i] = 0.0
                holding = False
            elif holding:
                commands[i] = 1.0

    return commands


def resize_rgb(image: Optional[np.ndarray], size: int, input_color_order: str) -> np.ndarray:
    if image is None:
        return np.zeros((size, size, 3), dtype=np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    if input_color_order == "bgr":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif input_color_order != "rgb":
        raise ValueError(f"Unsupported image color order: {input_color_order}")
    if image.shape[0] != size or image.shape[1] != size:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image.astype(np.uint8)


def pointcloud_from_row(
    row: pd.Series,
    camera: str,
    intrinsics: tuple[float, float, float, float, float],
    transform: np.ndarray,
    z_min: float,
    min_depth: float,
    max_depth: float,
    stride: int,
    color_mode: str,
    recorder_crop_size: int,
    swap_color_channels: bool,
) -> tuple[np.ndarray, np.ndarray]:
    depth = decode_depth(row[f"{camera}/depth"])
    if depth is None:
        raise ValueError(f"Could not decode {camera}/depth")

    color = decode_image(row.get(f"{camera}/color"))
    if color is not None and swap_color_channels:
        color = color[..., ::-1]

    depth, color, offset_x, offset_y = prepare_rgbd(
        depth=depth,
        color=color,
        color_mode=color_mode,
        crop_size=recorder_crop_size,
    )
    fx, fy, cx, cy, depth_scale = intrinsics
    points, colors = rgbd_to_cloud(
        depth=depth,
        color=color,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        depth_scale=depth_scale,
        min_depth=min_depth,
        max_depth=max_depth,
        stride=max(1, stride),
        pixel_offset_x=offset_x,
        pixel_offset_y=offset_y,
    )
    points = apply_transform(points, transform)

    if z_min is not None:
        mask = points[:, 2] >= z_min
        points = points[mask]
        colors = colors[mask]
    if len(points) == 0:
        raise ValueError("Point cloud is empty after filtering")

    return points.astype(np.float32), colors.astype(np.uint8)


def sample_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    num_points: int,
    rng: np.random.Generator,
) -> np.ndarray:
    replace = len(points) < num_points
    indices = rng.choice(len(points), size=num_points, replace=replace)
    points = points[indices].astype(np.float32)
    colors = colors[indices].astype(np.float32) / 255.0
    return np.concatenate([points, colors], axis=-1).astype(np.float32)


def voxel_from_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    bounds: np.ndarray,
    resolution: int,
) -> np.ndarray:
    bounds = np.asarray(bounds, dtype=np.float32).reshape(2, 3)
    lower = bounds[0]
    upper = bounds[1]
    extent = upper - lower
    if np.any(extent <= 0):
        raise ValueError(f"Invalid voxel bounds: {bounds.reshape(-1).tolist()}")

    valid = np.all((points >= lower) & (points < upper), axis=1)
    voxel = np.zeros((4, resolution, resolution, resolution), dtype=np.uint8)
    if not np.any(valid):
        return voxel

    rel = (points[valid] - lower) / extent
    indices = np.floor(rel * resolution).astype(np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    ix, iy, iz = indices[:, 0], indices[:, 1], indices[:, 2]

    voxel[0, ix, iy, iz] = 1
    flat_idx = np.ravel_multi_index((ix, iy, iz), (resolution, resolution, resolution))
    rgb_sum = np.zeros((resolution ** 3, 3), dtype=np.float64)
    counts = np.zeros((resolution ** 3,), dtype=np.int64)
    np.add.at(rgb_sum, flat_idx, colors[valid].astype(np.float64))
    np.add.at(counts, flat_idx, 1)

    occupied = counts > 0
    averaged = np.zeros_like(rgb_sum, dtype=np.uint8)
    averaged[occupied] = np.clip(np.rint(rgb_sum[occupied] / counts[occupied, None]), 0, 255).astype(np.uint8)
    rgb_grid = averaged.reshape(resolution, resolution, resolution, 3)
    voxel[1] = rgb_grid[..., 0]
    voxel[2] = rgb_grid[..., 1]
    voxel[3] = rgb_grid[..., 2]
    return voxel


def gripper_qpos(width: float, mode: str) -> np.ndarray:
    if mode == "width_zero":
        return np.asarray([width, 0.0], dtype=np.float32)
    if mode == "duplicate_width":
        return np.asarray([width, width], dtype=np.float32)
    if mode == "half_width":
        return np.asarray([width * 0.5, width * 0.5], dtype=np.float32)
    raise ValueError(f"Unsupported gripper qpos mode: {mode}")


def build_episode(
    parquet_path: Path,
    args: argparse.Namespace,
    intrinsics: tuple[float, float, float, float, float],
    transform: np.ndarray,
    episode_idx: int,
) -> Optional[dict[str, np.ndarray]]:
    df = pd.read_parquet(parquet_path)
    if f"{args.pointcloud_camera}/depth" not in df.columns:
        raise KeyError(f"{parquet_path} has no {args.pointcloud_camera}/depth column")

    pose_keys = [f"{args.robot_prefix}/end_effector_position", "end_effector_position"]
    gripper_keys = [f"{args.robot_prefix}/gripper_width", "gripper_width"]
    raw_rows = []
    for row_idx, row in df.iterrows():
        pose_width = extract_pose_width(row, pose_keys, gripper_keys)
        if pose_width is None:
            continue
        pose, width = pose_width
        raw_rows.append({"row_idx": int(row_idx), "pose": pose, "width": width})

    filtered_rows = filter_static_frames(
        raw_rows,
        pos_scale=args.filter_pos_scale,
        eps_pos=args.eps_pos,
        eps_rot=args.eps_rot,
        gripper_threshold=args.gripper_threshold,
        keep_after_gripper=args.keep_after_gripper,
    )
    print(f"[{parquet_path.name}] raw={len(raw_rows)} filtered={len(filtered_rows)}")
    if len(filtered_rows) < 2:
        return None

    commands = gripper_commands(
        filtered_rows,
        gripper_threshold=args.gripper_threshold,
        emit_only_on_edge=not args.emit_every_gripper_step,
        clamp_len=args.gripper_clamp_len,
        debounce_steps=args.gripper_debounce_steps,
        hold_close=not args.no_gripper_hold_close,
    )

    final_rows = filtered_rows[:-1]
    actions = []
    eef_pos = []
    eef_quat = []
    gripper = []
    point_clouds = []
    voxels = []
    eye_images = []

    image_key = args.eye_image_key
    if image_key is None:
        image_key = f"{args.eye_camera}/color"
    fallback_image_key = f"{args.pointcloud_camera}/color"

    for local_idx, (curr, nxt, command) in enumerate(zip(final_rows, filtered_rows[1:], commands)):
        row = df.iloc[curr["row_idx"]]
        next_pose = nxt["pose"]
        action_pos = next_pose[:3] * args.action_pos_scale
        action_rotvec = Rotation.from_quat(next_pose[3:7]).as_rotvec()
        action = np.concatenate([action_pos, action_rotvec, [command]]).astype(np.float32)

        rng = np.random.default_rng(args.seed + episode_idx * 100000 + local_idx)
        scene_points, scene_colors = pointcloud_from_row(
            row=row,
            camera=args.pointcloud_camera,
            intrinsics=intrinsics,
            transform=transform,
            z_min=args.z_min,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            stride=args.stride,
            color_mode=args.color_mode,
            recorder_crop_size=args.recorder_crop_size,
            swap_color_channels=args.swap_pointcloud_color_channels,
        )
        point_cloud = sample_point_cloud(
            points=scene_points,
            colors=scene_colors,
            num_points=args.num_points,
            rng=rng,
        )
        if args.write_voxels:
            voxels.append(
                voxel_from_cloud(
                    points=scene_points,
                    colors=scene_colors,
                    bounds=np.asarray(args.voxel_bounds, dtype=np.float32),
                    resolution=args.voxel_resolution,
                )
            )

        image = decode_image(row.get(image_key))
        if image is None and fallback_image_key != image_key:
            image = decode_image(row.get(fallback_image_key))

        actions.append(action)
        eef_pos.append(curr["pose"][:3].astype(np.float32))
        eef_quat.append(curr["pose"][3:7].astype(np.float32))
        gripper.append(gripper_qpos(curr["width"], args.gripper_qpos_mode))
        point_clouds.append(point_cloud)
        eye_images.append(resize_rgb(image, args.image_size, args.eye_image_color_order))

    return {
        "actions": np.stack(actions, axis=0).astype(np.float32),
        "robot0_eef_pos": np.stack(eef_pos, axis=0).astype(np.float32),
        "robot0_eef_quat": np.stack(eef_quat, axis=0).astype(np.float32),
        "robot0_gripper_qpos": np.stack(gripper, axis=0).astype(np.float32),
        "point_cloud": np.stack(point_clouds, axis=0).astype(np.float32),
        "robot0_eye_in_hand_image": np.stack(eye_images, axis=0).astype(np.uint8),
        **({"voxels": np.stack(voxels, axis=0).astype(np.uint8)} if args.write_voxels else {}),
    }


def write_demo(data_group: h5py.Group, demo_idx: int, episode: dict[str, np.ndarray], source: Path, compression: Optional[str]) -> int:
    demo = data_group.create_group(f"demo_{demo_idx}")
    demo.attrs["source_parquet"] = str(source)
    demo.attrs["num_samples"] = int(episode["actions"].shape[0])
    demo.create_dataset("actions", data=episode["actions"], compression=compression)

    obs = demo.create_group("obs")
    obs.create_dataset("robot0_eef_pos", data=episode["robot0_eef_pos"], compression=compression)
    obs.create_dataset("robot0_eef_quat", data=episode["robot0_eef_quat"], compression=compression)
    obs.create_dataset("robot0_gripper_qpos", data=episode["robot0_gripper_qpos"], compression=compression)
    obs.create_dataset("point_cloud", data=episode["point_cloud"], compression=compression)
    if "voxels" in episode:
        obs.create_dataset("voxels", data=episode["voxels"], compression=compression)
    obs.create_dataset("robot0_eye_in_hand_image", data=episode["robot0_eye_in_hand_image"], compression=compression)
    return int(episode["actions"].shape[0])


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert real-robot parquet episodes into the DP3 robomimic-style point-cloud HDF5 dataset."
    )
    parser.add_argument("--input", required=True, type=Path, help="Parquet file or directory. One parquet is treated as one episode.")
    parser.add_argument("--output", required=True, type=Path, help="Merged output HDF5 path for DP3 training.")
    parser.add_argument("--recursive", action="store_true", help="Recursively scan input directory.")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--skip-errors", action="store_true")

    parser.add_argument("--pointcloud-camera", default="left_camera")
    parser.add_argument("--eye-camera", default="wrist_camera")
    parser.add_argument("--eye-image-key", default=None)
    parser.add_argument(
        "--eye-image-color-order",
        choices=("bgr", "rgb"),
        default="rgb",
        help=(
            "Channel order returned by decoding the eye image before saving it as RGB. "
            "The current realbot parquet eye images are RGB, so the default stores them unchanged as RGB."
        ),
    )
    parser.add_argument("--robot-prefix", default="fr3")
    parser.add_argument("--intrinsics-json", type=Path, default=DEFAULT_INTRINSICS)
    parser.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSICS)
    parser.add_argument("--invert-extrinsics", action="store_true")
    parser.add_argument("--depth-scale", type=float, default=None)

    parser.add_argument(
        "--num-points",
        type=int,
        default=1024,
        help="Number of points stored per frame. Keep this aligned with DP3 config point_cloud shape.",
    )
    parser.add_argument("--z-min", type=float, default=0.06)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=2.0)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--color-mode", choices=("recorder-crop", "resize-to-depth", "none"), default="recorder-crop")
    parser.add_argument("--recorder-crop-size", type=int, default=480)
    parser.add_argument("--swap-pointcloud-color-channels", action="store_true")
    parser.add_argument("--image-size", type=int, default=84)
    parser.add_argument(
        "--write-voxels",
        action="store_true",
        help="Also write obs/voxels for EquiDPUNet-style voxel training.",
    )
    parser.add_argument(
        "--voxel-resolution",
        type=int,
        default=64,
        help="Voxel grid resolution. EquiDPUNet configs expect 64.",
    )
    parser.add_argument(
        "--voxel-bounds",
        type=float,
        nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        default=(0.1, -0.4, 0.06, 0.9, 0.4, 0.86),
        help="Fixed world-space voxel bounds in meters.",
    )

    parser.add_argument("--filter-pos-scale", type=float, default=100.0)
    parser.add_argument("--eps-pos", type=float, default=1.0)
    parser.add_argument("--eps-rot", type=float, default=1e-3)
    parser.add_argument("--gripper-threshold", type=float, default=0.015)
    parser.add_argument("--keep-after-gripper", type=int, default=5)
    parser.add_argument("--emit-every-gripper-step", action="store_true")
    parser.add_argument("--gripper-clamp-len", type=int, default=8)
    parser.add_argument("--gripper-debounce-steps", type=int, default=8)
    parser.add_argument("--no-gripper-hold-close", action="store_true")
    parser.add_argument("--gripper-qpos-mode", choices=("half_width", "duplicate_width", "width_zero"), default="half_width")
    parser.add_argument("--action-pos-scale", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compression", default="gzip", choices=("gzip", "none"))
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    parquet_files = list_parquet_files(args.input.expanduser(), args.recursive)
    if args.max_episodes is not None:
        parquet_files = parquet_files[:args.max_episodes]
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {args.input}")
    if args.voxel_resolution <= 0:
        raise ValueError("--voxel-resolution must be positive.")
    voxel_bounds = np.asarray(args.voxel_bounds, dtype=np.float32).reshape(2, 3)
    if np.any(voxel_bounds[1] <= voxel_bounds[0]):
        raise ValueError("--voxel-bounds must be XMIN YMIN ZMIN XMAX YMAX ZMAX with max > min.")

    output = args.output.expanduser()
    ensure_dir(output.parent)
    intrinsics = load_intrinsics(args.intrinsics_json.expanduser(), args.pointcloud_camera, args.depth_scale)
    transform = load_transform(args.extrinsics.expanduser(), args.invert_extrinsics)
    compression = None if args.compression == "none" else args.compression

    print(f"Found {len(parquet_files)} parquet episode(s).")
    print(f"Output: {output}")
    print(f"Point cloud: camera={args.pointcloud_camera}, num_points={args.num_points}, z_min={args.z_min}")
    if args.write_voxels:
        print(f"Voxels: resolution={args.voxel_resolution}, bounds={list(args.voxel_bounds)}")

    total_samples = 0
    written = 0
    with h5py.File(output, "w") as h5:
        data_group = h5.create_group("data")
        h5.attrs["format"] = "dp3_realbot_point_cloud_voxel" if args.write_voxels else "dp3_realbot_point_cloud"
        h5.attrs["num_points"] = int(args.num_points)
        h5.attrs["pointcloud_camera"] = args.pointcloud_camera
        h5.attrs["z_min"] = float(args.z_min)
        h5.attrs["eye_image_input_color_order"] = args.eye_image_color_order
        h5.attrs["eye_image_stored_color_order"] = "rgb"
        h5.attrs["has_voxels"] = bool(args.write_voxels)
        if args.write_voxels:
            h5.attrs["voxel_resolution"] = int(args.voxel_resolution)
            h5.attrs["voxel_bounds"] = np.asarray(args.voxel_bounds, dtype=np.float32)
            h5.attrs["voxel_axis_order"] = "xyz"
            h5.attrs["voxel_channels"] = "occupancy,r,g,b"

        for parquet_path in parquet_files:
            try:
                episode = build_episode(parquet_path, args, intrinsics, transform, written)
                if episode is None:
                    print(f"[Skip] {parquet_path.name}: not enough valid frames")
                    continue
                total_samples += write_demo(data_group, written, episode, parquet_path, compression)
                print(f"[Write] demo_{written}: {parquet_path.name}, steps={episode['actions'].shape[0]}")
                written += 1
            except Exception as exc:
                if not args.skip_errors:
                    raise
                print(f"[Skip] {parquet_path.name}: {exc}")

        data_group.attrs["total"] = int(total_samples)
        data_group.attrs["num_demos"] = int(written)

    print(f"Done. Wrote {written}/{len(parquet_files)} demos, total samples={total_samples}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
