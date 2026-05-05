import argparse
import html as html_lib
import io
import math
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

warnings.filterwarnings("ignore", message="Pandas requires version .*")
import pandas as pd
import plotly.graph_objects as go

try:
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
except ImportError:
    st = None

    def get_script_run_ctx() -> None:
        return None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_HOST = "0.0.0.0"
APP_PORT = 3335

OBS_KEYS = (
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
    "point_cloud",
    "voxels",
    "robot0_eye_in_hand_image",
)
ACTION_NAMES = ("x", "y", "z", "rx", "ry", "rz", "gripper")
EEF_POS_NAMES = ("x", "y", "z")
EEF_QUAT_NAMES = ("qx", "qy", "qz", "qw")
GRIPPER_NAMES = ("left", "right")
POINT_CLOUD_NAMES = ("x", "y", "z", "r", "g", "b")
VOXEL_NAMES = ("occupancy", "r", "g", "b")
IMAGE_CHANNEL_NAMES = ("r", "g", "b", "a")


def cache_data(*args: Any, **kwargs: Any) -> Any:
    if st is None:
        def decorator(func: Any) -> Any:
            return func

        return decorator
    return st.cache_data(*args, **kwargs)


def initial_path() -> str:
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if args:
        return args[0]
    return ""


def resolve_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def natural_demo_key(name: str) -> Tuple[int, str]:
    match = re.search(r"(\d+)$", name)
    if match:
        return int(match.group(1)), name
    return sys.maxsize, name


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0:
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} PB"


def h5_value_to_python(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return h5_value_to_python(value.item())
        if value.size <= 16:
            return [h5_value_to_python(v) for v in value.reshape(-1)]
        return f"array shape={value.shape} dtype={value.dtype}"
    return value


def attrs_to_rows(attrs: h5py.AttributeManager, owner: str) -> List[Dict[str, Any]]:
    rows = []
    for key, value in attrs.items():
        rows.append(
            {
                "owner": owner,
                "key": key,
                "value": h5_value_to_python(value),
                "type": type(h5_value_to_python(value)).__name__,
            }
        )
    return rows


def shape_text(dataset: Optional[h5py.Dataset]) -> str:
    if dataset is None:
        return ""
    return " x ".join(str(dim) for dim in dataset.shape)


def dtype_text(dataset: Optional[h5py.Dataset]) -> str:
    if dataset is None:
        return ""
    return str(dataset.dtype)


def point_count_from_shape_text(text: str) -> int:
    parts = []
    for raw in text.split("x"):
        raw = raw.strip()
        if raw.isdigit():
            parts.append(int(raw))
    if len(parts) >= 2:
        return max(1, parts[1])
    return 1024


def dataset_or_none(group: Optional[h5py.Group], name: str) -> Optional[h5py.Dataset]:
    if group is None or name not in group:
        return None
    value = group[name]
    if isinstance(value, h5py.Dataset):
        return value
    return None


def group_or_none(group: Optional[h5py.Group], name: str) -> Optional[h5py.Group]:
    if group is None or name not in group:
        return None
    value = group[name]
    if isinstance(value, h5py.Group):
        return value
    return None


def sample_indices(length: int, max_frames: int) -> np.ndarray:
    if length <= 0:
        return np.asarray([], dtype=np.int64)
    max_frames = max(1, int(max_frames))
    if length <= max_frames:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, max_frames).round().astype(np.int64))


def safe_min(values: np.ndarray) -> Optional[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.min())


def safe_max(values: np.ndarray) -> Optional[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.max())


def safe_mean(values: np.ndarray) -> Optional[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.mean())


def safe_std(values: np.ndarray) -> Optional[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.std())


@cache_data(show_spinner=False)
def file_overview(path_text: str, mtime_ns: int) -> Dict[str, Any]:
    del mtime_ns
    path = Path(path_text)
    rows = []
    attrs = []
    demos = []
    with h5py.File(path, "r") as h5:
        attrs.extend(attrs_to_rows(h5.attrs, "/"))
        data_group = group_or_none(h5, "data")
        if data_group is not None:
            attrs.extend(attrs_to_rows(data_group.attrs, "/data"))
            demo_names = sorted(
                [name for name, value in data_group.items() if isinstance(value, h5py.Group)],
                key=natural_demo_key,
            )
            for demo_name in demo_names:
                demo = data_group[demo_name]
                obs = group_or_none(demo, "obs")
                actions = dataset_or_none(demo, "actions")
                point_cloud = dataset_or_none(obs, "point_cloud")
                voxels = dataset_or_none(obs, "voxels")
                image = dataset_or_none(obs, "robot0_eye_in_hand_image")
                eef_pos = dataset_or_none(obs, "robot0_eef_pos")
                eef_quat = dataset_or_none(obs, "robot0_eef_quat")
                gripper = dataset_or_none(obs, "robot0_gripper_qpos")
                num_samples = h5_value_to_python(demo.attrs.get("num_samples", actions.shape[0] if actions is not None else 0))
                demos.append(
                    {
                        "demo": demo_name,
                        "samples": int(num_samples),
                        "source": h5_value_to_python(demo.attrs.get("source_parquet", "")),
                        "actions": shape_text(actions),
                        "action_dtype": dtype_text(actions),
                        "eef_pos": shape_text(eef_pos),
                        "eef_quat": shape_text(eef_quat),
                        "gripper": shape_text(gripper),
                        "point_cloud": shape_text(point_cloud),
                        "point_cloud_dtype": dtype_text(point_cloud),
                        "voxels": shape_text(voxels),
                        "voxels_dtype": dtype_text(voxels),
                        "image": shape_text(image),
                        "image_dtype": dtype_text(image),
                    }
                )

        def visit(name: str, item: Any) -> None:
            path_name = "/" + name
            if isinstance(item, h5py.Dataset):
                rows.append(
                    {
                        "path": path_name,
                        "kind": "dataset",
                        "shape": shape_text(item),
                        "dtype": dtype_text(item),
                        "compression": item.compression or "",
                        "chunks": "" if item.chunks is None else str(item.chunks),
                        "size": int(item.size),
                    }
                )
                attrs.extend(attrs_to_rows(item.attrs, path_name))
            elif isinstance(item, h5py.Group):
                rows.append(
                    {
                        "path": path_name,
                        "kind": "group",
                        "shape": "",
                        "dtype": "",
                        "compression": "",
                        "chunks": "",
                        "size": "",
                    }
                )
                attrs.extend(attrs_to_rows(item.attrs, path_name))

        h5.visititems(visit)

    return {
        "tree": rows,
        "attrs": attrs,
        "demos": demos,
    }


@cache_data(show_spinner=False)
def load_demo_lowdim(path_text: str, mtime_ns: int, demo_name: str) -> Dict[str, Any]:
    del mtime_ns
    result: Dict[str, Any] = {"attrs": [], "arrays": {}, "missing": []}
    with h5py.File(path_text, "r") as h5:
        demo = h5["data"][demo_name]
        result["attrs"] = attrs_to_rows(demo.attrs, f"/data/{demo_name}")
        actions = dataset_or_none(demo, "actions")
        if actions is not None:
            result["arrays"]["actions"] = actions[:]
        else:
            result["missing"].append("actions")

        obs = group_or_none(demo, "obs")
        for key in OBS_KEYS:
            dataset = dataset_or_none(obs, key)
            if dataset is None:
                result["missing"].append(f"obs/{key}")
                continue
            if key in ("point_cloud", "voxels", "robot0_eye_in_hand_image"):
                result["arrays"][key] = {
                    "shape": dataset.shape,
                    "dtype": str(dataset.dtype),
                    "compression": dataset.compression,
                    "chunks": dataset.chunks,
                }
            else:
                result["arrays"][key] = dataset[:]
    return result


@cache_data(show_spinner=False)
def load_frame(path_text: str, mtime_ns: int, demo_name: str, frame_idx: int) -> Dict[str, Any]:
    del mtime_ns
    frame: Dict[str, Any] = {
        "point_cloud": None,
        "voxels": None,
        "image": None,
        "voxel_bounds": None,
        "voxel_axis_order": "xyz",
    }
    with h5py.File(path_text, "r") as h5:
        if "voxel_bounds" in h5.attrs:
            frame["voxel_bounds"] = np.asarray(h5.attrs["voxel_bounds"], dtype=np.float32)
        if "voxel_axis_order" in h5.attrs:
            frame["voxel_axis_order"] = str(h5_value_to_python(h5.attrs["voxel_axis_order"]))
        obs = h5["data"][demo_name].get("obs")
        if obs is not None and "point_cloud" in obs:
            frame["point_cloud"] = obs["point_cloud"][frame_idx]
        if obs is not None and "voxels" in obs:
            frame["voxels"] = obs["voxels"][frame_idx]
        if obs is not None and "robot0_eye_in_hand_image" in obs:
            frame["image"] = obs["robot0_eye_in_hand_image"][frame_idx]
    return frame


@cache_data(show_spinner=False)
def load_image_strip(
    path_text: str,
    mtime_ns: int,
    demo_name: str,
    frame_idx: int,
    radius: int,
) -> List[Tuple[int, np.ndarray]]:
    del mtime_ns
    images = []
    with h5py.File(path_text, "r") as h5:
        obs = h5["data"][demo_name].get("obs")
        if obs is None or "robot0_eye_in_hand_image" not in obs:
            return images
        dataset = obs["robot0_eye_in_hand_image"]
        start = max(0, frame_idx - radius)
        stop = min(dataset.shape[0], frame_idx + radius + 1)
        for idx in range(start, stop):
            images.append((idx, dataset[idx]))
    return images


@cache_data(show_spinner=False)
def sampled_obs_arrays(
    path_text: str,
    mtime_ns: int,
    demo_name: str,
    max_frames: int,
) -> Dict[str, Any]:
    del mtime_ns
    result: Dict[str, Any] = {"indices": np.asarray([], dtype=np.int64)}
    with h5py.File(path_text, "r") as h5:
        demo = h5["data"][demo_name]
        actions = dataset_or_none(demo, "actions")
        length = int(actions.shape[0]) if actions is not None else int(demo.attrs.get("num_samples", 0))
        indices = sample_indices(length, max_frames)
        result["indices"] = indices
        obs = group_or_none(demo, "obs")
        if actions is not None:
            result["actions"] = actions[indices]
        for key in OBS_KEYS:
            dataset = dataset_or_none(obs, key)
            if dataset is not None and len(indices) > 0:
                result[key] = dataset[indices]
    return result


@cache_data(show_spinner=False)
def global_sampled_stats(
    path_text: str,
    mtime_ns: int,
    max_frames_per_demo: int,
    include_point_cloud: bool,
) -> List[Dict[str, Any]]:
    del mtime_ns
    arrays: Dict[str, List[np.ndarray]] = {
        "actions": [],
        "robot0_eef_pos": [],
        "robot0_eef_quat": [],
        "robot0_gripper_qpos": [],
    }
    if include_point_cloud:
        arrays["point_cloud"] = []

    with h5py.File(path_text, "r") as h5:
        data_group = group_or_none(h5, "data")
        if data_group is None:
            return []
        demo_names = sorted(
            [name for name, value in data_group.items() if isinstance(value, h5py.Group)],
            key=natural_demo_key,
        )
        for demo_name in demo_names:
            demo = data_group[demo_name]
            actions = dataset_or_none(demo, "actions")
            length = int(actions.shape[0]) if actions is not None else int(demo.attrs.get("num_samples", 0))
            indices = sample_indices(length, max_frames_per_demo)
            if len(indices) == 0:
                continue
            if actions is not None:
                arrays["actions"].append(actions[indices])
            obs = group_or_none(demo, "obs")
            for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
                dataset = dataset_or_none(obs, key)
                if dataset is not None:
                    arrays[key].append(dataset[indices])
            if include_point_cloud:
                dataset = dataset_or_none(obs, "point_cloud")
                if dataset is not None:
                    arrays["point_cloud"].append(dataset[indices])

    rows: List[Dict[str, Any]] = []
    names = {
        "actions": ACTION_NAMES,
        "robot0_eef_pos": EEF_POS_NAMES,
        "robot0_eef_quat": EEF_QUAT_NAMES,
        "robot0_gripper_qpos": GRIPPER_NAMES,
        "point_cloud": POINT_CLOUD_NAMES,
    }
    for key, chunks in arrays.items():
        if not chunks:
            continue
        rows.extend(component_stats(key, np.concatenate(chunks, axis=0), names.get(key)))
    return rows


def downsample_points(
    point_cloud: np.ndarray,
    max_points: int,
    random_sample: bool,
    seed: int,
) -> np.ndarray:
    if point_cloud.shape[0] <= max_points:
        return point_cloud
    if random_sample:
        rng = np.random.default_rng(seed)
        indices = rng.choice(point_cloud.shape[0], size=max_points, replace=False)
        indices.sort()
    else:
        step = int(math.ceil(point_cloud.shape[0] / max_points))
        indices = np.arange(0, point_cloud.shape[0], step)[:max_points]
    return point_cloud[indices]


def split_point_cloud(point_cloud: np.ndarray, color_channels: str = "rgb") -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if point_cloud is None or point_cloud.size == 0:
        return np.empty((0, 3), dtype=np.float32), None
    points = np.asarray(point_cloud[:, :3], dtype=np.float32)
    colors = None
    if point_cloud.shape[1] >= 6:
        colors = np.asarray(point_cloud[:, 3:6], dtype=np.float32)
        if safe_max(colors) is not None and safe_max(colors) > 1.5:
            colors = colors / 255.0
        if color_channels == "bgr":
            colors = colors[..., ::-1]
        colors = np.clip(colors, 0.0, 1.0)
    return points, colors


def voxel_to_point_cloud(
    voxels: np.ndarray,
    bounds: Optional[np.ndarray] = None,
    color_channels: str = "rgb",
) -> np.ndarray:
    if voxels is None or voxels.size == 0:
        return np.empty((0, 6), dtype=np.float32)
    voxel_arr = np.asarray(voxels)
    if voxel_arr.ndim != 4 or voxel_arr.shape[0] < 1:
        return np.empty((0, 6), dtype=np.float32)

    occupied = voxel_arr[0] > 0
    indices = np.argwhere(occupied)
    if indices.size == 0:
        return np.empty((0, 6), dtype=np.float32)

    resolution = np.asarray(voxel_arr.shape[1:], dtype=np.float32)
    if bounds is not None:
        bounds_arr = np.asarray(bounds, dtype=np.float32).reshape(2, 3)
        lower = bounds_arr[0]
        upper = bounds_arr[1]
        points = lower + (indices.astype(np.float32) + 0.5) * ((upper - lower) / resolution)
    else:
        points = indices.astype(np.float32)

    colors = np.full((indices.shape[0], 3), 0.8, dtype=np.float32)
    if voxel_arr.shape[0] >= 4:
        colors = voxel_arr[1:4, indices[:, 0], indices[:, 1], indices[:, 2]].T.astype(np.float32)
        if safe_max(colors) is not None and safe_max(colors) > 1.5:
            colors /= 255.0
        if color_channels == "bgr":
            colors = colors[..., ::-1]
        colors = np.clip(colors, 0.0, 1.0)
    return np.concatenate([points.astype(np.float32), colors.astype(np.float32)], axis=-1)


def point_colors(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    color_mode: str,
) -> Tuple[Any, Optional[str]]:
    if color_mode == "rgb" and colors is not None:
        rgb = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb], None
    if color_mode == "x":
        return points[:, 0], "Turbo"
    if color_mode == "y":
        return points[:, 1], "Turbo"
    if color_mode == "index":
        return np.arange(points.shape[0]), "Viridis"
    return points[:, 2], "Viridis"


def camera_layout(view_mode: str) -> Optional[Dict[str, Any]]:
    if view_mode == "camera-optical":
        return {
            "eye": {"x": 0.0, "y": 0.0, "z": -2.5},
            "up": {"x": 0.0, "y": -1.0, "z": 0.0},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "projection": {"type": "perspective"},
        }
    if view_mode == "base-forward":
        return {
            "eye": {"x": -2.5, "y": 0.0, "z": 0.7},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
            "projection": {"type": "perspective"},
        }
    if view_mode == "top":
        return {
            "eye": {"x": 0.0, "y": -2.5, "z": 0.0},
            "up": {"x": 0.0, "y": 0.0, "z": 1.0},
            "center": {"x": 0.0, "y": 0.0, "z": 0.0},
        }
    return None


def pointcloud_figure(
    point_cloud: np.ndarray,
    frame_idx: int,
    lowdim: Dict[str, Any],
    max_points: int,
    random_sample: bool,
    point_size: float,
    opacity: float,
    color_mode: str,
    point_color_channels: str,
    view_mode: str,
    show_trajectory: bool,
) -> go.Figure:
    point_cloud = downsample_points(point_cloud, max_points, random_sample, seed=frame_idx)
    points, colors = split_point_cloud(point_cloud, point_color_channels)
    marker_color, colorscale = point_colors(points, colors, color_mode)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode="markers",
            name="point_cloud",
            marker={
                "size": point_size,
                "color": marker_color,
                "colorscale": colorscale,
                "opacity": opacity,
            },
        )
    )

    eef_pos = lowdim.get("robot0_eef_pos")
    actions = lowdim.get("actions")
    if isinstance(eef_pos, np.ndarray) and len(eef_pos) > 0:
        current = eef_pos[min(frame_idx, len(eef_pos) - 1)]
        fig.add_trace(
            go.Scatter3d(
                x=[current[0]],
                y=[current[1]],
                z=[current[2]],
                mode="markers",
                name="eef",
                marker={"size": 7, "color": "#ef4444", "symbol": "diamond"},
            )
        )
        if show_trajectory:
            traj_idx = sample_indices(len(eef_pos), 800)
            traj = eef_pos[traj_idx]
            fig.add_trace(
                go.Scatter3d(
                    x=traj[:, 0],
                    y=traj[:, 1],
                    z=traj[:, 2],
                    mode="lines",
                    name="eef trajectory",
                    line={"width": 4, "color": "#111827"},
                )
            )

        if isinstance(actions, np.ndarray) and actions.ndim == 2 and actions.shape[1] >= 3:
            target = actions[min(frame_idx, len(actions) - 1), :3]
            fig.add_trace(
                go.Scatter3d(
                    x=[target[0]],
                    y=[target[1]],
                    z=[target[2]],
                    mode="markers",
                    name="action xyz",
                    marker={"size": 6, "color": "#2563eb", "symbol": "circle"},
                )
            )
            fig.add_trace(
                go.Scatter3d(
                    x=[current[0], target[0]],
                    y=[current[1], target[1]],
                    z=[current[2], target[2]],
                    mode="lines",
                    name="eef to action",
                    line={"width": 5, "color": "#2563eb"},
                )
            )

    fig.update_layout(
        height=720,
        margin={"l": 0, "r": 0, "t": 20, "b": 0},
        legend={"orientation": "h", "y": 1.02, "x": 0.0},
        scene={
            "xaxis_title": "X (m)",
            "yaxis_title": "Y (m)",
            "zaxis_title": "Z (m)",
            "aspectmode": "data",
            "camera": camera_layout(view_mode),
        },
    )
    return fig


def series_figure(
    title: str,
    values: np.ndarray,
    names: Sequence[str],
    frame_idx: int,
    yaxis_title: str,
) -> go.Figure:
    fig = go.Figure()
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    for i in range(values.shape[1]):
        name = names[i] if i < len(names) else f"c{i}"
        fig.add_trace(go.Scatter(x=np.arange(values.shape[0]), y=values[:, i], mode="lines", name=name))
    fig.add_vline(x=frame_idx, line_width=2, line_dash="dash", line_color="#ef4444")
    fig.update_layout(
        title=title,
        height=260,
        margin={"l": 40, "r": 20, "t": 36, "b": 32},
        xaxis_title="frame",
        yaxis_title=yaxis_title,
        legend={"orientation": "h", "y": 1.12, "x": 0.0},
    )
    return fig


def component_stats(
    name: str,
    values: np.ndarray,
    component_names: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    arr = np.asarray(values)
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        flat = arr.reshape(-1, 1)
    else:
        flat = arr.reshape(-1, arr.shape[-1])

    rows = []
    for i in range(flat.shape[1]):
        col = flat[:, i].astype(np.float64, copy=False)
        component = component_names[i] if component_names is not None and i < len(component_names) else f"c{i}"
        rows.append(
            {
                "name": name,
                "component": component,
                "count": int(col.size),
                "finite": int(np.isfinite(col).sum()),
                "nan": int(np.isnan(col).sum()),
                "inf": int(np.isinf(col).sum()),
                "min": safe_min(col),
                "max": safe_max(col),
                "mean": safe_mean(col),
                "std": safe_std(col),
            }
        )
    return rows


def pointcloud_summary(point_cloud: Optional[np.ndarray]) -> List[Dict[str, Any]]:
    if point_cloud is None or point_cloud.size == 0:
        return []
    rows = component_stats("point_cloud", point_cloud, POINT_CLOUD_NAMES)
    points, colors = split_point_cloud(point_cloud)
    xyz_min = np.nanmin(points, axis=0)
    xyz_max = np.nanmax(points, axis=0)
    rows.append(
        {
            "name": "point_cloud",
            "component": "bbox_volume",
            "count": int(points.shape[0]),
            "finite": int(np.isfinite(points).all(axis=1).sum()),
            "nan": int(np.isnan(points).sum()),
            "inf": int(np.isinf(points).sum()),
            "min": None,
            "max": None,
            "mean": float(np.prod(np.maximum(xyz_max - xyz_min, 0.0))),
            "std": None,
        }
    )
    if colors is not None:
        rows.append(
            {
                "name": "point_cloud",
                "component": "has_rgb",
                "count": int(colors.shape[0]),
                "finite": int(np.isfinite(colors).all(axis=1).sum()),
                "nan": int(np.isnan(colors).sum()),
                "inf": int(np.isinf(colors).sum()),
                "min": safe_min(colors),
                "max": safe_max(colors),
                "mean": safe_mean(colors),
                "std": safe_std(colors),
            }
        )
    return rows


def voxel_channel_stats(name: str, voxels: np.ndarray) -> List[Dict[str, Any]]:
    arr = np.asarray(voxels)
    if arr.size == 0:
        return []
    if arr.ndim == 4:
        flat = arr.reshape(arr.shape[0], -1)
    elif arr.ndim == 5:
        flat = arr.transpose(1, 0, 2, 3, 4).reshape(arr.shape[1], -1)
    else:
        return component_stats(name, arr)

    rows = []
    for i in range(flat.shape[0]):
        col = flat[i].astype(np.float64, copy=False)
        component = VOXEL_NAMES[i] if i < len(VOXEL_NAMES) else f"c{i}"
        rows.append(
            {
                "name": name,
                "component": component,
                "count": int(col.size),
                "finite": int(np.isfinite(col).sum()),
                "nan": int(np.isnan(col).sum()),
                "inf": int(np.isinf(col).sum()),
                "min": safe_min(col),
                "max": safe_max(col),
                "mean": safe_mean(col),
                "std": safe_std(col),
            }
        )
    return rows


def voxel_summary(voxels: Optional[np.ndarray]) -> List[Dict[str, Any]]:
    if voxels is None or voxels.size == 0:
        return []
    arr = np.asarray(voxels)
    rows = voxel_channel_stats("voxels", arr)
    if arr.ndim == 4 and arr.shape[0] >= 1:
        occupied = arr[0] > 0
        rows.append(
            {
                "name": "voxels",
                "component": "occupied_cells",
                "count": int(arr[0].size),
                "finite": int(np.isfinite(arr[0]).sum()),
                "nan": int(np.isnan(arr[0]).sum()),
                "inf": int(np.isinf(arr[0]).sum()),
                "min": 0,
                "max": int(occupied.sum()),
                "mean": float(occupied.mean()),
                "std": None,
            }
        )
    return rows


def selected_frame_table(lowdim: Dict[str, Any], frame_idx: int) -> pd.DataFrame:
    rows = []
    arrays = lowdim.get("arrays", {})
    fields = [
        ("actions", ACTION_NAMES),
        ("robot0_eef_pos", EEF_POS_NAMES),
        ("robot0_eef_quat", EEF_QUAT_NAMES),
        ("robot0_gripper_qpos", GRIPPER_NAMES),
    ]
    for key, names in fields:
        value = arrays.get(key)
        if not isinstance(value, np.ndarray) or len(value) == 0:
            continue
        vector = np.asarray(value[min(frame_idx, len(value) - 1)]).reshape(-1)
        for i, number in enumerate(vector):
            component = names[i] if i < len(names) else f"c{i}"
            rows.append({"field": key, "component": component, "value": float(number)})
    return pd.DataFrame(rows)


def demo_quality_checks(demo_name: str, lowdim: Dict[str, Any], sampled: Dict[str, Any]) -> List[Dict[str, str]]:
    arrays = lowdim.get("arrays", {})
    checks: List[Dict[str, str]] = []

    def add(status: str, item: str, detail: str) -> None:
        checks.append({"status": status, "item": item, "detail": detail})

    actions = arrays.get("actions")
    if isinstance(actions, np.ndarray):
        add("ok" if actions.ndim == 2 and actions.shape[-1] >= 7 else "warn", "actions shape", str(actions.shape))
        add("ok" if np.isfinite(actions).all() else "error", "actions finite", f"nan={np.isnan(actions).sum()}, inf={np.isinf(actions).sum()}")
    else:
        add("error", "actions", "missing")

    expected_len = actions.shape[0] if isinstance(actions, np.ndarray) else None
    for key in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
        value = arrays.get(key)
        if not isinstance(value, np.ndarray):
            add("error", key, "missing")
            continue
        length_ok = expected_len is None or value.shape[0] == expected_len
        add("ok" if length_ok else "error", f"{key} length", f"{value.shape[0]} vs actions {expected_len}")
        add("ok" if np.isfinite(value).all() else "error", f"{key} finite", f"nan={np.isnan(value).sum()}, inf={np.isinf(value).sum()}")

    quat = arrays.get("robot0_eef_quat")
    if isinstance(quat, np.ndarray) and quat.size > 0:
        norms = np.linalg.norm(quat.reshape(-1, quat.shape[-1])[:, :4], axis=1)
        drift = np.abs(norms - 1.0)
        add(
            "ok" if safe_max(drift) is not None and safe_max(drift) < 1e-2 else "warn",
            "quaternion norm",
            f"min={safe_min(norms):.6f}, max={safe_max(norms):.6f}",
        )

    for key in ("point_cloud", "voxels", "robot0_eye_in_hand_image"):
        meta = arrays.get(key)
        sample = sampled.get(key)
        if not isinstance(meta, dict):
            add("error", key, "missing")
            continue
        shape = meta["shape"]
        length_ok = expected_len is None or shape[0] == expected_len
        add("ok" if length_ok else "error", f"{key} length", f"{shape[0]} vs actions {expected_len}")
        add("ok", f"{key} stored", f"shape={shape}, dtype={meta['dtype']}")
        if isinstance(sample, np.ndarray):
            add(
                "ok" if np.isfinite(sample).all() else "error",
                f"{key} sampled finite",
                f"sample_shape={sample.shape}, nan={np.isnan(sample).sum()}, inf={np.isinf(sample).sum()}",
            )

    point_cloud = sampled.get("point_cloud")
    if isinstance(point_cloud, np.ndarray) and point_cloud.size > 0:
        pcd_dim = point_cloud.shape[-1]
        add("ok" if pcd_dim in (3, 6) else "warn", "point cloud dim", f"last_dim={pcd_dim}")
        if pcd_dim >= 6:
            rgb = point_cloud[..., 3:6]
            rgb_min = safe_min(rgb)
            rgb_max = safe_max(rgb)
            status = "ok" if rgb_min is not None and rgb_max is not None and rgb_min >= -1e-4 and rgb_max <= 1.0001 else "warn"
            add(status, "point cloud rgb range", f"min={rgb_min}, max={rgb_max}")

    voxels = sampled.get("voxels")
    if isinstance(voxels, np.ndarray) and voxels.size > 0:
        shape_ok = voxels.ndim == 5 and voxels.shape[1] == 4
        add("ok" if shape_ok else "warn", "voxels shape", str(voxels.shape))
        occ = voxels[:, 0] > 0 if voxels.ndim == 5 else voxels > 0
        add("ok" if occ.any() else "warn", "voxels occupied", f"occupied={int(occ.sum())}, ratio={float(occ.mean()):.6f}")
        if voxels.ndim == 5 and voxels.shape[1] >= 4:
            rgb = voxels[:, 1:4]
            rgb_min = safe_min(rgb)
            rgb_max = safe_max(rgb)
            status = "ok" if rgb_min is not None and rgb_max is not None and rgb_min >= 0 and rgb_max <= 255 else "warn"
            add(status, "voxel rgb range", f"min={rgb_min}, max={rgb_max}")

    add("ok", "demo", demo_name)
    return checks


def stats_for_selected_demo(lowdim: Dict[str, Any], sampled: Dict[str, Any]) -> pd.DataFrame:
    arrays = lowdim.get("arrays", {})
    rows: List[Dict[str, Any]] = []
    if isinstance(arrays.get("actions"), np.ndarray):
        rows.extend(component_stats("actions", arrays["actions"], ACTION_NAMES))
    if isinstance(arrays.get("robot0_eef_pos"), np.ndarray):
        rows.extend(component_stats("robot0_eef_pos", arrays["robot0_eef_pos"], EEF_POS_NAMES))
    if isinstance(arrays.get("robot0_eef_quat"), np.ndarray):
        rows.extend(component_stats("robot0_eef_quat", arrays["robot0_eef_quat"], EEF_QUAT_NAMES))
    if isinstance(arrays.get("robot0_gripper_qpos"), np.ndarray):
        rows.extend(component_stats("robot0_gripper_qpos", arrays["robot0_gripper_qpos"], GRIPPER_NAMES))
    if isinstance(sampled.get("point_cloud"), np.ndarray):
        rows.extend(component_stats("point_cloud_sample", sampled["point_cloud"], POINT_CLOUD_NAMES))
    if isinstance(sampled.get("voxels"), np.ndarray):
        rows.extend(voxel_channel_stats("voxel_sample", sampled["voxels"]))
    if isinstance(sampled.get("robot0_eye_in_hand_image"), np.ndarray):
        rows.extend(component_stats("image_sample", sampled["robot0_eye_in_hand_image"], IMAGE_CHANNEL_NAMES))
    return pd.DataFrame(rows)


def frame_metrics(point_cloud: Optional[np.ndarray], voxels: Optional[np.ndarray], image: Optional[np.ndarray]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if point_cloud is not None and point_cloud.size > 0:
        points, colors = split_point_cloud(point_cloud)
        metrics["points"] = int(points.shape[0])
        metrics["pcd_dim"] = int(point_cloud.shape[-1])
        metrics["x"] = f"{safe_min(points[:, 0]):.3f} .. {safe_max(points[:, 0]):.3f}"
        metrics["y"] = f"{safe_min(points[:, 1]):.3f} .. {safe_max(points[:, 1]):.3f}"
        metrics["z"] = f"{safe_min(points[:, 2]):.3f} .. {safe_max(points[:, 2]):.3f}"
        metrics["rgb"] = "yes" if colors is not None else "no"
    if voxels is not None and voxels.size > 0:
        arr = np.asarray(voxels)
        metrics["voxels"] = " x ".join(str(dim) for dim in arr.shape)
        if arr.ndim == 4:
            metrics["occupied"] = f"{int((arr[0] > 0).sum()):,}"
    if image is not None:
        metrics["image"] = " x ".join(str(dim) for dim in image.shape)
        metrics["image_dtype"] = str(image.dtype)
    return metrics


def pointcloud_to_ply(point_cloud: np.ndarray, color_channels: str = "rgb") -> bytes:
    points, colors = split_point_cloud(point_cloud, color_channels)
    has_color = colors is not None
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {points.shape[0]}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_color:
        header.extend(
            [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        )
    header.append("end_header")
    buffer = io.StringIO()
    buffer.write("\n".join(header))
    buffer.write("\n")
    if has_color:
        rgb = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
        for point, color in zip(points, rgb):
            buffer.write(
                f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
    else:
        for point in points:
            buffer.write(f"{point[0]:.8f} {point[1]:.8f} {point[2]:.8f}\n")
    return buffer.getvalue().encode("ascii")


def display_cell(value: Any) -> str:
    value = h5_value_to_python(value)
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(display_cell(item) for item in value) + "]"
    if isinstance(value, dict):
        return str({key: display_cell(item) for key, item in value.items()})
    return str(value)


def arrow_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    fixed = df.copy()
    for column in fixed.columns:
        if fixed[column].dtype == object:
            fixed[column] = fixed[column].map(display_cell)
    return fixed


def show_dataframe(df: pd.DataFrame, hide_index: bool = True) -> None:
    safe_df = arrow_safe_dataframe(df)
    try:
        st.dataframe(safe_df, width="stretch", hide_index=hide_index)
    except TypeError:
        st.dataframe(safe_df, use_container_width=True, hide_index=hide_index)


def show_plotly(fig: go.Figure, target: Any = None) -> None:
    target = st if target is None else target
    try:
        target.plotly_chart(fig, width="stretch")
    except TypeError:
        target.plotly_chart(fig, use_container_width=True)


def render_overview(path: Path, overview: Dict[str, Any]) -> None:
    demos = overview["demos"]
    total_samples = sum(int(row["samples"]) for row in demos)
    file_size = path.stat().st_size

    st.subheader("Dataset")
    cols = st.columns(5)
    cols[0].metric("file", path.name)
    cols[1].metric("size", human_size(file_size))
    cols[2].metric("demos", f"{len(demos):,}")
    cols[3].metric("samples", f"{total_samples:,}")
    if demos:
        lengths = np.asarray([row["samples"] for row in demos])
        cols[4].metric("steps/demo", f"{lengths.mean():.1f}")
    else:
        cols[4].metric("steps/demo", "0")

    if demos:
        demo_df = pd.DataFrame(demos)
        show_dataframe(demo_df)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=demo_df["demo"], y=demo_df["samples"], name="samples"))
        fig.update_layout(
            height=280,
            margin={"l": 40, "r": 20, "t": 20, "b": 40},
            xaxis_title="demo",
            yaxis_title="samples",
        )
        show_plotly(fig)

    attrs = overview.get("attrs", [])
    if attrs:
        st.subheader("Attributes")
        show_dataframe(pd.DataFrame(attrs))


def render_episode(lowdim: Dict[str, Any], frame_idx: int) -> None:
    arrays = lowdim.get("arrays", {})
    attrs = lowdim.get("attrs", [])
    if attrs:
        st.subheader("Demo Attributes")
        show_dataframe(pd.DataFrame(attrs))

    st.subheader("Low-Dim Trajectories")
    actions = arrays.get("actions")
    eef_pos = arrays.get("robot0_eef_pos")
    eef_quat = arrays.get("robot0_eef_quat")
    gripper = arrays.get("robot0_gripper_qpos")

    left, right = st.columns(2)
    if isinstance(eef_pos, np.ndarray):
        show_plotly(series_figure("EEF position", eef_pos, EEF_POS_NAMES, frame_idx, "m"), left)
    if isinstance(eef_quat, np.ndarray):
        show_plotly(series_figure("EEF quaternion", eef_quat, EEF_QUAT_NAMES, frame_idx, "quat"), right)
    left, right = st.columns(2)
    if isinstance(actions, np.ndarray):
        show_plotly(series_figure("Action position", actions[:, :3], EEF_POS_NAMES, frame_idx, "stored xyz"), left)
        if actions.shape[1] >= 7:
            show_plotly(series_figure("Action rotvec + gripper", actions[:, 3:7], ("rx", "ry", "rz", "gripper"), frame_idx, "stored action"), right)
        else:
            show_plotly(series_figure("Actions", actions, ACTION_NAMES, frame_idx, "stored action"), right)
    if isinstance(gripper, np.ndarray):
        show_plotly(series_figure("Gripper qpos", gripper, GRIPPER_NAMES, frame_idx, "width"))


def render_frame(
    path: Path,
    mtime_ns: int,
    demo_name: str,
    frame_idx: int,
    lowdim: Dict[str, Any],
    frame: Dict[str, Any],
    max_points: int,
    random_sample: bool,
    point_size: float,
    opacity: float,
    color_mode: str,
    point_color_channels: str,
    view_mode: str,
    show_trajectory: bool,
    image_channels: str,
) -> None:
    point_cloud = frame.get("point_cloud")
    voxels = frame.get("voxels")
    image = image_for_display(frame.get("image"), image_channels)
    metrics = frame_metrics(point_cloud, voxels, image)
    if metrics:
        cols = st.columns(min(6, max(1, len(metrics))))
        for col, (key, value) in zip(cols, metrics.items()):
            col.metric(key, value)

    left, right = st.columns([3, 1])
    with left:
        cloud_tab, voxel_tab = st.tabs(["Point Cloud", "Voxels"])
    with cloud_tab:
        if point_cloud is None or point_cloud.size == 0:
            st.warning("No point_cloud dataset for this frame.")
        else:
            fig = pointcloud_figure(
                point_cloud=point_cloud,
                frame_idx=frame_idx,
                lowdim=lowdim.get("arrays", {}),
                max_points=max_points,
                random_sample=random_sample,
                point_size=point_size,
                opacity=opacity,
                color_mode=color_mode,
                point_color_channels=point_color_channels,
                view_mode=view_mode,
                show_trajectory=show_trajectory,
            )
            show_plotly(fig)
            st.download_button(
                "Download frame PLY",
                data=pointcloud_to_ply(point_cloud, point_color_channels),
                file_name=f"{demo_name}_frame_{frame_idx:05d}.ply",
                mime="application/octet-stream",
            )
    with voxel_tab:
        if voxels is None or voxels.size == 0:
            st.warning("No voxels dataset for this frame.")
        else:
            voxel_cloud = voxel_to_point_cloud(
                voxels,
                bounds=frame.get("voxel_bounds"),
                color_channels=point_color_channels,
            )
            if voxel_cloud.size == 0:
                st.warning("Voxel grid has no occupied cells.")
            else:
                fig = pointcloud_figure(
                    point_cloud=voxel_cloud,
                    frame_idx=frame_idx,
                    lowdim=lowdim.get("arrays", {}),
                    max_points=max_points,
                    random_sample=random_sample,
                    point_size=point_size,
                    opacity=opacity,
                    color_mode=color_mode,
                    point_color_channels="rgb",
                    view_mode=view_mode,
                    show_trajectory=show_trajectory,
                )
                show_plotly(fig)
                st.download_button(
                    "Download voxel PLY",
                    data=pointcloud_to_ply(voxel_cloud),
                    file_name=f"{demo_name}_frame_{frame_idx:05d}_voxels.ply",
                    mime="application/octet-stream",
                )
            summary = voxel_summary(voxels)
            if summary:
                st.subheader("Voxel Stats")
                show_dataframe(pd.DataFrame(summary))
    with right:
        st.subheader("Frame Values")
        table = selected_frame_table(lowdim, frame_idx)
        if len(table):
            show_dataframe(table)
        if image is not None:
            st.subheader("Eye Image")
            st.image(image, clamp=True)

    strip = load_image_strip(str(path), mtime_ns, demo_name, frame_idx, radius=4)
    if strip:
        st.subheader("Nearby Images")
        cols = st.columns(len(strip))
        for col, (idx, img) in zip(cols, strip):
            col.image(image_for_display(img, image_channels), caption=str(idx), clamp=True)


def render_statistics(
    path: Path,
    mtime_ns: int,
    demo_name: str,
    lowdim: Dict[str, Any],
    max_stat_frames: int,
) -> None:
    sampled = sampled_obs_arrays(str(path), mtime_ns, demo_name, max_stat_frames)
    checks = demo_quality_checks(demo_name, lowdim, sampled)
    st.subheader("Quality Checks")
    show_dataframe(pd.DataFrame(checks))

    st.subheader("Selected Demo Statistics")
    stats_df = stats_for_selected_demo(lowdim, sampled)
    if len(stats_df):
        show_dataframe(stats_df)

    point_cloud = sampled.get("point_cloud")
    if isinstance(point_cloud, np.ndarray) and point_cloud.size > 0:
        st.subheader("Sampled Point-Cloud Distributions")
        flat = point_cloud.reshape(-1, point_cloud.shape[-1])
        cols = st.columns(min(3, flat.shape[-1]))
        for i, name in enumerate(POINT_CLOUD_NAMES[: min(3, flat.shape[-1])]):
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=flat[:, i], nbinsx=80, name=name))
            fig.update_layout(
                height=250,
                margin={"l": 35, "r": 15, "t": 25, "b": 30},
                xaxis_title=name,
                yaxis_title="count",
            )
            show_plotly(fig, cols[i])

    voxels = sampled.get("voxels")
    if isinstance(voxels, np.ndarray) and voxels.size > 0 and voxels.ndim == 5:
        st.subheader("Sampled Voxel Distributions")
        channel_values = [voxels[:, i].reshape(-1) for i in range(min(voxels.shape[1], len(VOXEL_NAMES)))]
        cols = st.columns(len(channel_values))
        for i, values in enumerate(channel_values):
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=values, nbinsx=80, name=VOXEL_NAMES[i]))
            fig.update_layout(
                height=250,
                margin={"l": 35, "r": 15, "t": 25, "b": 30},
                xaxis_title=VOXEL_NAMES[i],
                yaxis_title="count",
            )
            show_plotly(fig, cols[i])

    include_global_pcd = st.checkbox("Include point_cloud in global sampled stats", value=False)
    if st.checkbox("Compute global sampled stats", value=False):
        rows = global_sampled_stats(str(path), mtime_ns, max_stat_frames, include_global_pcd)
        if rows:
            st.subheader("Global Sampled Statistics")
            show_dataframe(pd.DataFrame(rows))


def render_hdf5_tree(overview: Dict[str, Any]) -> None:
    st.subheader("HDF5 Tree")
    tree = overview.get("tree", [])
    if tree:
        show_dataframe(pd.DataFrame(tree))
    attrs = overview.get("attrs", [])
    if attrs:
        st.subheader("All Attributes")
        show_dataframe(pd.DataFrame(attrs))


def dataframe_to_html(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return '<p class="empty">empty</p>'
    return arrow_safe_dataframe(df).to_html(index=False, escape=True, classes="dataframe")


def metric_cards(metrics: Sequence[Tuple[str, Any]]) -> str:
    cards = []
    for label, value in metrics:
        cards.append(
            '<div class="metric">'
            f'<div class="metric-label">{html_lib.escape(str(label))}</div>'
            f'<div class="metric-value">{html_lib.escape(str(value))}</div>'
            "</div>"
        )
    return '<div class="metrics">' + "\n".join(cards) + "</div>"


def figure_to_html(fig: go.Figure, include_plotlyjs: bool) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=include_plotlyjs, config={"responsive": True})


def image_figure(image: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Image(z=image))
    fig.update_layout(
        height=360,
        margin={"l": 0, "r": 0, "t": 20, "b": 0},
        xaxis={"showticklabels": False},
        yaxis={"showticklabels": False},
    )
    return fig


def image_for_display(image: Optional[np.ndarray], stored_channels: str) -> Optional[np.ndarray]:
    if image is None:
        return None
    if image.ndim == 3 and image.shape[-1] >= 3 and stored_channels == "bgr":
        converted = image.copy()
        converted[..., :3] = converted[..., :3][..., ::-1]
        return converted
    return image


def detected_image_channels(overview: Dict[str, Any], fallback: str = "rgb") -> str:
    for row in overview.get("attrs", []):
        if row.get("owner") == "/" and row.get("key") == "eye_image_stored_color_order":
            value = str(row.get("value", "")).lower()
            if value in ("rgb", "bgr"):
                return value
    return fallback


def resolve_demo_for_export(overview: Dict[str, Any], requested: Optional[str]) -> str:
    demos = [row["demo"] for row in overview.get("demos", [])]
    if not demos:
        raise ValueError("No /data/demo_* groups found.")
    if not requested:
        return demos[0]
    if requested in demos:
        return requested
    if requested.isdigit():
        idx = int(requested)
        if 0 <= idx < len(demos):
            return demos[idx]
        demo_name = f"demo_{idx}"
        if demo_name in demos:
            return demo_name
    raise ValueError(f"Unknown demo {requested!r}. Available: {', '.join(demos[:10])}")


def write_static_report(
    hdf5_path: Path,
    output_path: Path,
    demo_request: Optional[str],
    frame_idx: int,
    max_points: int,
    max_stat_frames: int,
    image_channels: str,
    point_color_channels: str,
) -> Path:
    hdf5_path = hdf5_path.resolve()
    output_path = output_path.expanduser()
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mtime_ns = hdf5_path.stat().st_mtime_ns
    overview = file_overview(str(hdf5_path), mtime_ns)
    if image_channels == "auto":
        image_channels = detected_image_channels(overview)
    demo_name = resolve_demo_for_export(overview, demo_request)
    demo_meta = next(row for row in overview["demos"] if row["demo"] == demo_name)
    frame_idx = max(0, min(int(frame_idx), int(demo_meta["samples"]) - 1))

    lowdim = load_demo_lowdim(str(hdf5_path), mtime_ns, demo_name)
    frame = load_frame(str(hdf5_path), mtime_ns, demo_name, frame_idx)
    sampled = sampled_obs_arrays(str(hdf5_path), mtime_ns, demo_name, max_stat_frames)

    include_plotlyjs = True

    def add_figure(title: str, fig: go.Figure) -> str:
        nonlocal include_plotlyjs
        html = (
            f"<section><h2>{html_lib.escape(title)}</h2>"
            f"{figure_to_html(fig, include_plotlyjs)}</section>"
        )
        include_plotlyjs = False
        return html

    demos = overview["demos"]
    total_samples = sum(int(row["samples"]) for row in demos)
    sections = [
        "<!doctype html>",
        "<html><head><meta charset=\"utf-8\">",
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
        f"<title>DP3 HDF5 Report - {html_lib.escape(hdf5_path.name)}</title>",
        """
<style>
:root { color-scheme: light; font-family: Inter, Segoe UI, Arial, sans-serif; }
body { margin: 0; color: #111827; background: #f8fafc; }
main { max-width: 1440px; margin: 0 auto; padding: 28px; }
h1 { margin: 0 0 4px; font-size: 30px; }
h2 { margin: 28px 0 12px; font-size: 20px; }
h3 { margin: 22px 0 10px; font-size: 16px; }
.path { color: #475569; margin-bottom: 20px; word-break: break-all; }
.metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 14px 0; }
.metric { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; }
.metric-label { color: #64748b; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.metric-value { font-size: 20px; font-weight: 650; margin-top: 4px; overflow-wrap: anywhere; }
section { background: white; border: 1px solid #e5e7eb; border-radius: 8px; padding: 18px; margin: 18px 0; }
table.dataframe { border-collapse: collapse; width: 100%; font-size: 13px; }
table.dataframe th, table.dataframe td { border-bottom: 1px solid #e5e7eb; padding: 7px 9px; text-align: left; vertical-align: top; }
table.dataframe th { background: #f1f5f9; color: #334155; position: sticky; top: 0; }
.table-wrap { overflow-x: auto; max-height: 520px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
.empty { color: #64748b; }
</style>
""",
        "</head><body><main>",
        f"<h1>DP3 HDF5 Report</h1><div class=\"path\">{html_lib.escape(str(hdf5_path))}</div>",
        metric_cards(
            [
                ("file", hdf5_path.name),
                ("size", human_size(hdf5_path.stat().st_size)),
                ("demos", len(demos)),
                ("samples", total_samples),
                ("selected demo", demo_name),
                ("selected frame", frame_idx),
            ]
        ),
        "<section><h2>Demos</h2><div class=\"table-wrap\">",
        dataframe_to_html(pd.DataFrame(demos)),
        "</div></section>",
    ]

    if demos:
        demo_df = pd.DataFrame(demos)
        fig = go.Figure(go.Bar(x=demo_df["demo"], y=demo_df["samples"], name="samples"))
        fig.update_layout(height=320, margin={"l": 40, "r": 20, "t": 20, "b": 50}, xaxis_title="demo", yaxis_title="samples")
        sections.append(add_figure("Episode Lengths", fig))

    point_cloud = frame.get("point_cloud")
    if isinstance(point_cloud, np.ndarray) and point_cloud.size > 0:
        sections.append(
            add_figure(
                "Selected Frame Point Cloud",
                pointcloud_figure(
                    point_cloud=point_cloud,
                    frame_idx=frame_idx,
                    lowdim=lowdim.get("arrays", {}),
                    max_points=max_points,
                    random_sample=False,
                    point_size=2.0,
                    opacity=0.95,
                    color_mode="rgb",
                    point_color_channels=point_color_channels,
                    view_mode="base-forward",
                    show_trajectory=True,
                ),
            )
        )
        sections.extend(
            [
                "<section><h2>Selected Frame Point-Cloud Stats</h2><div class=\"table-wrap\">",
                dataframe_to_html(pd.DataFrame(pointcloud_summary(point_cloud))),
                "</div></section>",
            ]
        )

    voxels = frame.get("voxels")
    if isinstance(voxels, np.ndarray) and voxels.size > 0:
        voxel_cloud = voxel_to_point_cloud(
            voxels,
            bounds=frame.get("voxel_bounds"),
            color_channels=point_color_channels,
        )
        if voxel_cloud.size > 0:
            sections.append(
                add_figure(
                    "Selected Frame Voxels",
                    pointcloud_figure(
                        point_cloud=voxel_cloud,
                        frame_idx=frame_idx,
                        lowdim=lowdim.get("arrays", {}),
                        max_points=max_points,
                        random_sample=False,
                        point_size=2.5,
                        opacity=0.9,
                        color_mode="rgb",
                        point_color_channels="rgb",
                        view_mode="base-forward",
                        show_trajectory=True,
                    ),
                )
            )
        sections.extend(
            [
                "<section><h2>Selected Frame Voxel Stats</h2><div class=\"table-wrap\">",
                dataframe_to_html(pd.DataFrame(voxel_summary(voxels))),
                "</div></section>",
            ]
        )

    image = frame.get("image")
    if isinstance(image, np.ndarray):
        sections.append(add_figure("Selected Frame Eye Image", image_figure(image_for_display(image, image_channels))))

    value_table = selected_frame_table(lowdim, frame_idx)
    sections.extend(
        [
            "<section><h2>Selected Frame Values</h2><div class=\"table-wrap\">",
            dataframe_to_html(value_table),
            "</div></section>",
        ]
    )

    arrays = lowdim.get("arrays", {})
    plot_sections = []
    if isinstance(arrays.get("robot0_eef_pos"), np.ndarray):
        plot_sections.append(add_figure("EEF Position", series_figure("EEF position", arrays["robot0_eef_pos"], EEF_POS_NAMES, frame_idx, "m")))
    if isinstance(arrays.get("robot0_eef_quat"), np.ndarray):
        plot_sections.append(add_figure("EEF Quaternion", series_figure("EEF quaternion", arrays["robot0_eef_quat"], EEF_QUAT_NAMES, frame_idx, "quat")))
    if isinstance(arrays.get("actions"), np.ndarray):
        actions = arrays["actions"]
        plot_sections.append(add_figure("Action Position", series_figure("Action position", actions[:, :3], EEF_POS_NAMES, frame_idx, "stored xyz")))
        if actions.shape[1] >= 7:
            plot_sections.append(add_figure("Action Rotvec And Gripper", series_figure("Action rotvec + gripper", actions[:, 3:7], ("rx", "ry", "rz", "gripper"), frame_idx, "stored action")))
        else:
            plot_sections.append(add_figure("Actions", series_figure("Actions", actions, ACTION_NAMES, frame_idx, "stored action")))
    if isinstance(arrays.get("robot0_gripper_qpos"), np.ndarray):
        plot_sections.append(add_figure("Gripper Qpos", series_figure("Gripper qpos", arrays["robot0_gripper_qpos"], GRIPPER_NAMES, frame_idx, "width")))
    sections.extend(plot_sections)

    checks = pd.DataFrame(demo_quality_checks(demo_name, lowdim, sampled))
    stats = stats_for_selected_demo(lowdim, sampled)
    sections.extend(
        [
            "<section><h2>Quality Checks</h2><div class=\"table-wrap\">",
            dataframe_to_html(checks),
            "</div></section>",
            "<section><h2>Selected Demo Statistics</h2><div class=\"table-wrap\">",
            dataframe_to_html(stats),
            "</div></section>",
            "<section><h2>HDF5 Tree</h2><div class=\"table-wrap\">",
            dataframe_to_html(pd.DataFrame(overview.get("tree", []))),
            "</div></section>",
            "<section><h2>Attributes</h2><div class=\"table-wrap\">",
            dataframe_to_html(pd.DataFrame(overview.get("attrs", []))),
            "</div></section>",
        ]
    )

    sections.append("</main></body></html>")
    output_path.write_text("\n".join(sections), encoding="utf-8")
    return output_path


def main() -> None:
    if st is None:
        raise RuntimeError("Streamlit is not installed. Use --export-html to create a standalone report.")
    st.set_page_config("DP3 HDF5 Viewer", layout="wide")
    st.sidebar.title("DP3 HDF5")

    path_text = st.sidebar.text_input("HDF5 path", value=initial_path(), placeholder="path/to/dataset.hdf5")
    if not path_text.strip():
        st.info("Set an HDF5 path in the sidebar.")
        return

    path = resolve_path(path_text)
    if not path.exists():
        st.error(f"File not found: {path}")
        return
    if path.suffix.lower() not in (".h5", ".hdf5"):
        st.warning(f"Opening {path.name}; expected .h5 or .hdf5.")

    try:
        mtime_ns = path.stat().st_mtime_ns
        overview = file_overview(str(path), mtime_ns)
    except Exception as exc:
        st.error(f"Could not read HDF5: {exc}")
        return

    demos = overview.get("demos", [])
    demo_names = [row["demo"] for row in demos]
    if not demo_names:
        render_overview(path, overview)
        st.error("No /data/demo_* groups found.")
        return

    st.sidebar.divider()
    demo_name = st.sidebar.selectbox("Demo", demo_names, index=0)
    demo_meta = next(row for row in demos if row["demo"] == demo_name)
    num_frames = int(demo_meta["samples"])
    frame_idx = st.sidebar.slider("Frame", 0, max(0, num_frames - 1), 0)

    st.sidebar.divider()
    st.sidebar.subheader("Point Cloud")
    default_render_points = min(50_000, point_count_from_shape_text(demo_meta["point_cloud"]))
    max_points = st.sidebar.number_input(
        "Rendered points",
        min_value=1,
        max_value=200_000,
        value=default_render_points,
        step=256,
    )
    random_sample = st.sidebar.checkbox("Random sample", value=False)
    point_size = st.sidebar.slider("Point size", 0.5, 6.0, 2.0, step=0.1)
    opacity = st.sidebar.slider("Opacity", 0.1, 1.0, 0.95, step=0.05)
    color_mode = st.sidebar.selectbox(
        "Color",
        options=["rgb", "z", "x", "y", "index"],
        format_func=lambda value: {
            "rgb": "RGB if available",
            "z": "Z depth",
            "x": "X coordinate",
            "y": "Y coordinate",
            "index": "Point index",
        }[value],
    )
    point_color_channels = st.sidebar.selectbox(
        "Point cloud stored colors",
        options=["rgb", "bgr"],
        index=0,
        format_func=lambda value: {
            "rgb": "RGB / as stored",
            "bgr": "BGR / swap R-B for display",
        }[value],
    )
    view_mode = st.sidebar.selectbox(
        "Initial view",
        options=["base-forward", "camera-optical", "top", "free"],
        format_func=lambda value: {
            "base-forward": "Base forward",
            "camera-optical": "Camera optical",
            "top": "Top",
            "free": "Plotly default",
        }[value],
    )
    show_trajectory = st.sidebar.checkbox("Show EEF trajectory", value=True)

    st.sidebar.divider()
    detected_eye_channels = detected_image_channels(overview)
    image_channels = st.sidebar.selectbox(
        "Eye image stored channels",
        options=["rgb", "bgr"],
        index=0 if detected_eye_channels == "rgb" else 1,
        format_func=lambda value: {
            "rgb": "RGB / as stored",
            "bgr": "BGR / swap R-B for display",
        }[value],
    )

    st.sidebar.divider()
    max_stat_frames = st.sidebar.slider("Stats sample frames", 1, 300, 50)

    st.title("DP3 HDF5 Viewer")
    st.caption(str(path))

    try:
        lowdim = load_demo_lowdim(str(path), mtime_ns, demo_name)
        frame = load_frame(str(path), mtime_ns, demo_name, frame_idx)
    except Exception as exc:
        st.error(f"Could not load selected demo/frame: {exc}")
        return

    tabs = st.tabs(["Overview", "Episode", "Frame", "Statistics", "HDF5"])
    with tabs[0]:
        render_overview(path, overview)
    with tabs[1]:
        render_episode(lowdim, frame_idx)
    with tabs[2]:
        render_frame(
            path=path,
            mtime_ns=mtime_ns,
            demo_name=demo_name,
            frame_idx=frame_idx,
            lowdim=lowdim,
            frame=frame,
            max_points=max_points,
            random_sample=random_sample,
            point_size=point_size,
            opacity=opacity,
            color_mode=color_mode,
            point_color_channels=point_color_channels,
            view_mode=view_mode,
            show_trajectory=show_trajectory,
            image_channels=image_channels,
        )
    with tabs[3]:
        render_statistics(path, mtime_ns, demo_name, lowdim, max_stat_frames)
    with tabs[4]:
        render_hdf5_tree(overview)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize DP3 HDF5 datasets generated by parquet_to_dp3_hdf5.py.")
    parser.add_argument("hdf5", nargs="?", help="Path to the converted HDF5 dataset.")
    parser.add_argument("--host", default=APP_HOST)
    parser.add_argument("--port", type=int, default=APP_PORT)
    parser.add_argument(
        "--export-html",
        nargs="?",
        const="",
        default=None,
        help="Generate a standalone HTML report instead of launching Streamlit. Optionally pass an output path.",
    )
    parser.add_argument("--demo", default=None, help="Demo name, demo index, or demo_N for static HTML export.")
    parser.add_argument("--frame", type=int, default=0, help="Frame index for static HTML export.")
    parser.add_argument("--max-points", type=int, default=50_000, help="Max rendered point-cloud points for static HTML export.")
    parser.add_argument("--stat-frames", type=int, default=50, help="Sampled frames for statistics in static HTML export.")
    parser.add_argument(
        "--image-channels",
        choices=("auto", "rgb", "bgr"),
        default="auto",
        help="Stored channel order for eye images in static HTML export.",
    )
    parser.add_argument(
        "--point-cloud-channels",
        choices=("rgb", "bgr"),
        default="rgb",
        help="Stored color channel order for point_cloud RGB columns in static HTML export.",
    )
    return parser.parse_args(argv)


def launch_streamlit() -> None:
    args = parse_args()
    if args.export_html is not None or st is None:
        if not args.hdf5:
            raise SystemExit("Pass an HDF5 path to generate a static HTML report.")
        hdf5_path = resolve_path(args.hdf5)
        if args.export_html:
            output_path = Path(args.export_html)
        else:
            output_path = hdf5_path.with_name(f"{hdf5_path.stem}_dp3_report.html")
        report_path = write_static_report(
            hdf5_path=hdf5_path,
            output_path=output_path,
            demo_request=args.demo,
            frame_idx=args.frame,
            max_points=args.max_points,
            max_stat_frames=args.stat_frames,
            image_channels=args.image_channels,
            point_color_channels=args.point_cloud_channels,
        )
        print(f"Wrote HTML report: {report_path}")
        if st is None:
            print("Install streamlit to use the fully interactive viewer: python -m pip install streamlit")
        return

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.address",
        args.host,
        "--server.port",
        str(args.port),
    ]
    if args.hdf5:
        cmd.extend(["--", args.hdf5])
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    if get_script_run_ctx() is None:
        launch_streamlit()
    else:
        main()
