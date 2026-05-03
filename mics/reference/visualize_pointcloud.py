import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POINT_CLOUD = PROJECT_ROOT / "datasets" / "point_cloud" / "left_frame00000.ply"
DEFAULT_INTRINSICS = PROJECT_ROOT / "calib" / "realsense_intrinsics.json"
DEFAULT_EXTRINSICS = PROJECT_ROOT / "calib" / "2026_0503_正前方.txt"
APP_HOST = "0.0.0.0"
APP_PORT = 3334

sys.path.append(str(PROJECT_ROOT))
from script.parquet_to_pointcloud import (  # noqa: E402
    DEFAULT_DEPTH_SCALE,
    apply_transform,
    camera_names,
    decode_depth,
    decode_image,
    prepare_rgbd,
    rgbd_to_cloud,
)


def initial_path() -> Path:
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if args:
        return Path(args[0]).expanduser()
    return DEFAULT_POINT_CLOUD


def resolve_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def parse_ply_header(path: Path) -> tuple[str, int, list[str], int]:
    fmt = ""
    vertex_count = 0
    vertex_properties: list[str] = []
    in_vertex_element = False

    with path.open("r", encoding="ascii", errors="strict") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            parts = line.split()
            if line_no == 1 and line != "ply":
                raise ValueError(f"{path} is not a PLY file.")

            if parts[:1] == ["format"] and len(parts) >= 2:
                fmt = parts[1]
            elif parts[:2] == ["element", "vertex"] and len(parts) == 3:
                vertex_count = int(parts[2])
                in_vertex_element = True
            elif parts[:1] == ["element"] and parts[1:2] != ["vertex"]:
                in_vertex_element = False
            elif in_vertex_element and parts[:1] == ["property"] and len(parts) >= 3:
                vertex_properties.append(parts[-1])
            elif line == "end_header":
                return fmt, vertex_count, vertex_properties, line_no

    raise ValueError(f"{path} has no end_header.")


def read_ascii_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    fmt, vertex_count, properties, header_lines = parse_ply_header(path)
    if fmt != "ascii":
        raise ValueError(f"Only ASCII PLY is supported without Open3D. Got format={fmt!r}.")
    if vertex_count <= 0:
        return np.empty((0, 3), dtype=np.float32), None

    data = np.loadtxt(path, skiprows=header_lines, max_rows=vertex_count, dtype=np.float32)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    prop_index = {name: i for i, name in enumerate(properties)}
    missing = [name for name in ("x", "y", "z") if name not in prop_index]
    if missing:
        raise ValueError(f"Missing PLY vertex properties: {missing}")

    points = data[:, [prop_index["x"], prop_index["y"], prop_index["z"]]]
    if all(name in prop_index for name in ("red", "green", "blue")):
        colors = data[:, [prop_index["red"], prop_index["green"], prop_index["blue"]]]
        colors = np.clip(colors, 0, 255).astype(np.uint8)
    else:
        colors = None
    return points, colors


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        return read_ascii_ply(path)
    except UnicodeDecodeError:
        pass
    except ValueError as exc:
        if "Only ASCII PLY" not in str(exc):
            raise

    try:
        import open3d as o3d
    except ImportError as exc:
        raise ValueError("Binary PLY needs Open3D. Install open3d or export ASCII PLY.") from exc

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)
    colors = None
    if cloud.has_colors():
        colors = np.clip(np.asarray(cloud.colors) * 255, 0, 255).astype(np.uint8)
    return points, colors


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


def mapping_float(mapping: dict, *names: str) -> float:
    for name in names:
        if name in mapping:
            return float(mapping[name])
    raise KeyError(f"Missing one of {names}.")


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
    current_section: str | None = None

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


def load_transform(path: Path) -> np.ndarray:
    text = path.read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, (list, tuple)):
        matrix = np.asarray(data, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"{path} must contain a 4x4 matrix.")
        return matrix
    if isinstance(data, dict):
        return transform_from_mapping(data)

    return parse_pose_text(text)


def downsample(
    points: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
    random_sample: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    if len(points) <= max_points:
        return points, colors

    if random_sample:
        rng = np.random.default_rng(0)
        indices = rng.choice(len(points), size=max_points, replace=False)
        indices.sort()
    else:
        step = int(np.ceil(len(points) / max_points))
        indices = np.arange(0, len(points), step)[:max_points]

    sampled_colors = colors[indices] if colors is not None else None
    return points[indices], sampled_colors


def filter_min_z(
    points: np.ndarray,
    colors: np.ndarray | None,
    min_z: float | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    if min_z is None or len(points) == 0:
        return points, colors

    mask = points[:, 2] >= min_z
    filtered_colors = colors[mask] if colors is not None else None
    return points[mask], filtered_colors


def color_values(points: np.ndarray, colors: np.ndarray | None) -> tuple[list[str] | np.ndarray, str | None]:
    if colors is None:
        return points[:, 2], "Viridis"
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in colors], None


def pointcloud_figure(
    points: np.ndarray,
    colors: np.ndarray | None,
    point_size: float,
    opacity: float,
    view_mode: str,
) -> go.Figure:
    marker_colors, colorscale = color_values(points, colors)
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker=dict(
                    size=point_size,
                    color=marker_colors,
                    colorscale=colorscale,
                    opacity=opacity,
                ),
            )
        ]
    )

    camera = None
    if view_mode == "camera-optical":
        camera = dict(
            eye=dict(x=0.0, y=0.0, z=-2.5),
            up=dict(x=0.0, y=-1.0, z=0.0),
            center=dict(x=0.0, y=0.0, z=0.0),
            projection=dict(type="perspective"),
        )
    elif view_mode == "base-forward":
        camera = dict(
            eye=dict(x=-2.5, y=0.0, z=0.7),
            up=dict(x=0.0, y=0.0, z=1.0),
            center=dict(x=0.0, y=0.0, z=0.0),
            projection=dict(type="perspective"),
        )
    elif view_mode == "top":
        camera = dict(
            eye=dict(x=0.0, y=-2.5, z=0.0),
            up=dict(x=0.0, y=0.0, z=1.0),
            center=dict(x=0.0, y=0.0, z=0.0),
        )

    fig.update_layout(
        height=760,
        margin=dict(l=0, r=0, t=20, b=0),
        scene=dict(
            xaxis_title="X (m)",
            yaxis_title="Y (m)",
            zaxis_title="Z (m)",
            aspectmode="data",
            camera=camera,
        ),
    )
    return fig


@st.cache_data(show_spinner=False)
def cached_read_ply(path: str, mtime_ns: int) -> tuple[np.ndarray, np.ndarray | None]:
    del mtime_ns
    return read_ply(Path(path))


@st.cache_data(show_spinner=False)
def cached_read_parquet(path: str, mtime_ns: int) -> pd.DataFrame:
    del mtime_ns
    return pd.read_parquet(path)


def load_intrinsics(path: Path, camera: str, depth_scale_override: float | None) -> tuple[float, float, float, float, float]:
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


def cloud_from_frame(
    row: pd.Series,
    camera: str,
    intrinsics: tuple[float, float, float, float, float],
    min_depth: float,
    max_depth: float,
    stride: int,
    color_mode: str,
    recorder_crop_size: int,
    transform: np.ndarray | None,
    swap_color_channels: bool,
) -> tuple[np.ndarray, np.ndarray]:
    depth = decode_depth(row[f"{camera}/depth"])
    color = decode_image(row.get(f"{camera}/color"))
    if depth is None:
        raise ValueError(f"Could not decode {camera}/depth.")
    if color is not None and swap_color_channels:
        color = color[..., ::-1]

    depth, color, offset_x, offset_y = prepare_rgbd(depth, color, color_mode, recorder_crop_size)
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
    return points, colors


def trajectory_cloud(
    df: pd.DataFrame,
    camera: str,
    frame_idx: int,
    accumulate: bool,
    frame_step: int,
    intrinsics: tuple[float, float, float, float, float],
    min_depth: float,
    max_depth: float,
    stride: int,
    color_mode: str,
    recorder_crop_size: int,
    transform: np.ndarray | None,
    swap_color_channels: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not accumulate:
        return cloud_from_frame(
            df.iloc[frame_idx],
            camera,
            intrinsics,
            min_depth,
            max_depth,
            stride,
            color_mode,
            recorder_crop_size,
            transform,
            swap_color_channels,
        )

    points_list = []
    colors_list = []
    for idx in range(0, frame_idx + 1, max(1, frame_step)):
        points, colors = cloud_from_frame(
            df.iloc[idx],
            camera,
            intrinsics,
            min_depth,
            max_depth,
            stride,
            color_mode,
            recorder_crop_size,
            transform,
            swap_color_channels,
        )
        if len(points):
            points_list.append(points)
            colors_list.append(colors)

    if not points_list:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    return np.vstack(points_list), np.vstack(colors_list)


def render_cloud(
    title: str,
    points: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
    random_sample: bool,
    point_size: float,
    opacity: float,
    view_mode: str,
    min_z: float | None,
    frame_text: str | None = None,
    title_level: str = "title",
) -> None:
    if title_level == "subheader":
        st.subheader(title)
    else:
        st.title(title)

    if len(points) == 0:
        st.warning("Point cloud is empty.")
        return

    filtered_points, filtered_colors = filter_min_z(points, colors, min_z)
    if len(filtered_points) == 0:
        st.warning("Point cloud is empty after Z filtering.")
        return

    sampled_points, sampled_colors = downsample(filtered_points, filtered_colors, max_points, random_sample)

    columns = st.columns(5 if frame_text else 4)
    columns[0].metric("Points", f"{len(points):,}")
    columns[1].metric("After Z", f"{len(filtered_points):,}")
    columns[2].metric("Rendered", f"{len(sampled_points):,}")
    columns[3].metric("Colors", "yes" if filtered_colors is not None else "z-depth")
    if frame_text:
        columns[4].metric("Frame", frame_text)

    mins = filtered_points.min(axis=0)
    maxs = filtered_points.max(axis=0)
    st.caption(
        f"x [{mins[0]:.3f}, {maxs[0]:.3f}] m, "
        f"y [{mins[1]:.3f}, {maxs[1]:.3f}] m, "
        f"z [{mins[2]:.3f}, {maxs[2]:.3f}] m"
    )

    fig = pointcloud_figure(sampled_points, sampled_colors, point_size, opacity, view_mode)
    st.plotly_chart(fig, use_container_width=True)


def render_cloud_views(
    title: str,
    points: np.ndarray,
    colors: np.ndarray | None,
    max_points: int,
    random_sample: bool,
    point_size: float,
    opacity: float,
    view_mode: str,
    min_z: float | None,
    world_transform: np.ndarray | None,
    world_label: str | None,
    frame_text: str | None = None,
) -> None:
    if world_transform is None:
        render_cloud(
            title=title,
            points=points,
            colors=colors,
            max_points=max_points,
            random_sample=random_sample,
            point_size=point_size,
            opacity=opacity,
            view_mode=view_mode,
            min_z=min_z,
            frame_text=frame_text,
        )
        return

    st.title(title)
    st.caption(f"World cloud uses extrinsics: {world_label}")

    world_points = apply_transform(points, world_transform)
    camera_column, world_column = st.columns(2)
    camera_view_mode = "camera-optical" if view_mode == "base-forward" else view_mode
    with camera_column:
        render_cloud(
            title="Camera coordinates",
            points=points,
            colors=colors,
            max_points=max_points,
            random_sample=random_sample,
            point_size=point_size,
            opacity=opacity,
            view_mode=camera_view_mode,
            min_z=min_z,
            frame_text=frame_text,
            title_level="subheader",
        )
    with world_column:
        render_cloud(
            title="World coordinates",
            points=world_points,
            colors=colors,
            max_points=max_points,
            random_sample=random_sample,
            point_size=point_size,
            opacity=opacity,
            view_mode=view_mode,
            min_z=min_z,
            frame_text=frame_text,
            title_level="subheader",
        )


def sidebar_common_controls() -> tuple[int, bool, float, float, str, float | None]:
    max_points = st.sidebar.slider("Max points", 1_000, 300_000, 80_000, step=1_000)
    random_sample = st.sidebar.checkbox("Random sample", value=False)
    point_size = st.sidebar.slider("Point size", 0.5, 5.0, 1.5, step=0.1)
    opacity = st.sidebar.slider("Opacity", 0.1, 1.0, 1.0, step=0.05)
    view_mode = st.sidebar.selectbox(
        "Initial view",
        options=["base-forward", "camera-optical", "free", "top"],
        format_func=lambda value: {
            "base-forward": "Base forward",
            "camera-optical": "Camera optical",
            "free": "Plotly default",
            "top": "Top",
        }[value],
        key="initial_view_v2",
        index=0,
    )
    st.sidebar.divider()
    st.sidebar.subheader("Z filter")
    use_min_z = st.sidebar.checkbox("Exclude points below Z", value=False)
    min_z = None
    if use_min_z:
        min_z = st.sidebar.number_input("Min Z (m)", value=0.0, step=0.01, format="%.3f")
    return max_points, random_sample, point_size, opacity, view_mode, min_z


def sidebar_world_controls() -> tuple[np.ndarray | None, str | None]:
    st.sidebar.divider()
    st.sidebar.subheader("World coordinates")

    default_extrinsics = str(DEFAULT_EXTRINSICS) if DEFAULT_EXTRINSICS.exists() else ""
    show_world = st.sidebar.checkbox("Show world point cloud", value=bool(default_extrinsics))
    extrinsics_text = st.sidebar.text_input("Extrinsics txt/YAML/JSON", value=default_extrinsics)
    invert_transform = st.sidebar.checkbox(
        "Invert extrinsics",
        value=False,
        key="invert_extrinsics_v2",
        help="Enable this if your file stores world/base -> camera instead of camera -> world/base.",
    )

    if not show_world:
        return None, None
    if not extrinsics_text.strip():
        st.sidebar.warning("Set an extrinsics file to show the world point cloud.")
        return None, None

    path = resolve_path(extrinsics_text)
    if not path.exists():
        st.sidebar.error(f"Extrinsics not found: {path}")
        return None, None

    try:
        transform = load_transform(path)
        if invert_transform:
            transform = np.linalg.inv(transform)
    except Exception as exc:
        st.sidebar.error(f"Could not load extrinsics: {exc}")
        return None, None

    direction = "inverted" if invert_transform else "direct"
    return transform, f"{path.name} ({direction})"


def render_parquet(
    path: Path,
    max_points: int,
    random_sample: bool,
    point_size: float,
    opacity: float,
    view_mode: str,
    min_z: float | None,
    world_transform: np.ndarray | None,
    world_label: str | None,
) -> None:
    df = cached_read_parquet(str(path), path.stat().st_mtime_ns)
    names = camera_names(df)
    if not names:
        st.error(f"No */depth columns found in {path}.")
        return

    st.sidebar.divider()
    st.sidebar.subheader("Trajectory")
    camera = st.sidebar.selectbox("Camera", names, index=0)
    frame_idx = st.sidebar.slider("Frame", 0, len(df) - 1, 0)
    st.progress((frame_idx + 1) / len(df), text=f"Frame {frame_idx + 1} / {len(df)}")
    accumulate = st.sidebar.checkbox("Accumulate 0..frame", value=False)
    frame_step = st.sidebar.number_input("Accumulate step", min_value=1, value=5, step=1)

    intrinsics_default = str(DEFAULT_INTRINSICS) if DEFAULT_INTRINSICS.exists() else ""
    intrinsics_path = resolve_path(st.sidebar.text_input("Intrinsics JSON", value=intrinsics_default))
    if not intrinsics_path.exists():
        st.error(f"Intrinsics JSON not found: {intrinsics_path}")
        return

    depth_scale_text = st.sidebar.text_input("Depth scale override", value="")
    depth_scale_override = float(depth_scale_text) if depth_scale_text.strip() else None
    min_depth = st.sidebar.number_input("Min depth (m)", min_value=0.0, value=0.05, step=0.01)
    max_depth = st.sidebar.number_input("Max depth (m)", min_value=0.01, value=2.0, step=0.1)
    stride = st.sidebar.number_input("Pixel stride", min_value=1, value=4, step=1)
    color_mode = st.sidebar.selectbox(
        "Color/depth alignment",
        options=["recorder-crop", "resize-to-depth", "none"],
        index=0,
    )
    recorder_crop_size = st.sidebar.number_input("Recorder crop size", min_value=1, value=480, step=1)
    swap_color_channels = st.sidebar.checkbox("Swap color channels", value=False)
    try:
        intrinsics = load_intrinsics(intrinsics_path, camera, depth_scale_override)
        with st.spinner("Generating point cloud..."):
            points, colors = trajectory_cloud(
                df=df,
                camera=camera,
                frame_idx=frame_idx,
                accumulate=accumulate,
                frame_step=int(frame_step),
                intrinsics=intrinsics,
                min_depth=float(min_depth),
                max_depth=float(max_depth),
                stride=int(stride),
                color_mode=color_mode,
                recorder_crop_size=int(recorder_crop_size),
                transform=None,
                swap_color_channels=swap_color_channels,
            )
    except Exception as exc:
        st.error(str(exc))
        return

    title = f"{path.name} / {camera}"
    render_cloud_views(
        title=title,
        points=points,
        colors=colors,
        max_points=max_points,
        random_sample=random_sample,
        point_size=point_size,
        opacity=opacity,
        view_mode=view_mode,
        min_z=min_z,
        world_transform=world_transform,
        world_label=world_label,
        frame_text=f"{frame_idx + 1}/{len(df)}",
    )


def main() -> None:
    st.set_page_config("Point Cloud Viewer", layout="wide")

    st.sidebar.title("Point Cloud")
    path_text = st.sidebar.text_input("PLY or parquet path", value=str(initial_path()))
    path = resolve_path(path_text)

    max_points, random_sample, point_size, opacity, view_mode, min_z = sidebar_common_controls()
    world_transform, world_label = sidebar_world_controls()

    if not path.exists():
        st.error(f"File not found: {path}")
        return

    if path.suffix.lower() == ".parquet":
        render_parquet(
            path,
            max_points,
            random_sample,
            point_size,
            opacity,
            view_mode,
            min_z,
            world_transform,
            world_label,
        )
        return

    points, colors = cached_read_ply(str(path), path.stat().st_mtime_ns)
    render_cloud_views(
        title=path.name,
        points=points,
        colors=colors,
        max_points=max_points,
        random_sample=random_sample,
        point_size=point_size,
        opacity=opacity,
        view_mode=view_mode,
        min_z=min_z,
        world_transform=world_transform,
        world_label=world_label,
    )


def launch_streamlit() -> None:
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.address",
        APP_HOST,
        "--server.port",
        str(APP_PORT),
    ]
    if len(sys.argv) > 1:
        cmd.extend(["--", *sys.argv[1:]])
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    if get_script_run_ctx() is None:
        launch_streamlit()
    else:
        main()

# python script/visualize_pointcloud.py datasets/point_cloud/left_frame00000.ply
# python script/visualize_pointcloud.py path/to/episode_00000.parquet