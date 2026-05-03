import argparse
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


DEFAULT_DEPTH_SCALE = 0.001


def decode_image(value: Any) -> np.ndarray | None:
    if value is None or not isinstance(value, (bytes, bytearray)):
        return None
    image = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3:
        return None
    return image


def decode_depth(value: Any) -> np.ndarray | None:
    if value is None or not isinstance(value, (bytes, bytearray)):
        return None
    try:
        depth = np.load(io.BytesIO(value), allow_pickle=False)
    except Exception:
        depth = cv2.imdecode(np.frombuffer(value, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        return None
    return depth


def camera_names(df: pd.DataFrame) -> list[str]:
    names = []
    for column in df.columns:
        if column.endswith("/depth"):
            names.append(column.rsplit("/", 1)[0])
    return sorted(names)


def load_matrix(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())
    matrix = np.asarray(data, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"{path} must contain a 4x4 matrix.")
    return matrix


def resolve_intrinsics(args: argparse.Namespace) -> tuple[float, float, float, float, float]:
    if args.intrinsics_json is not None:
        data = json.loads(args.intrinsics_json.read_text())
        if args.camera in data:
            data = data[args.camera]
        depth_scale = args.depth_scale if args.depth_scale is not None else data.get("depth_scale", DEFAULT_DEPTH_SCALE)
        return float(data["fx"]), float(data["fy"]), float(data["cx"]), float(data["cy"]), float(depth_scale)

    values = (args.fx, args.fy, args.cx, args.cy)
    if any(value is None for value in values):
        raise ValueError(
            "Camera intrinsics are required. Pass --fx --fy --cx --cy, "
            "or pass --intrinsics-json."
        )
    depth_scale = args.depth_scale if args.depth_scale is not None else DEFAULT_DEPTH_SCALE
    return float(args.fx), float(args.fy), float(args.cx), float(args.cy), float(depth_scale)


def crop_for_recorder(
    depth: np.ndarray,
    color: np.ndarray | None,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray | None, int, int]:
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
    color: np.ndarray | None,
    color_mode: str,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray | None, int, int]:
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
    color: np.ndarray | None,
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


def apply_transform(points: np.ndarray, transform: np.ndarray | None) -> np.ndarray:
    if transform is None or points.size == 0:
        return points
    points_h = np.concatenate((points, np.ones((len(points), 1), dtype=points.dtype)), axis=1)
    return (transform @ points_h.T).T[:, :3]


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a PLY point cloud from an episode parquet RGBD frame."
    )
    parser.add_argument("parquet", type=Path, help="Path to episode_XXXXX.parquet.")
    parser.add_argument("--camera", default=None, help="Camera prefix, e.g. left_camera or wrist_camera.")
    parser.add_argument("--frame", type=int, default=0, help="Frame index in the parquet file.")
    parser.add_argument("--output", type=Path, default=None, help="Output .ply path.")
    parser.add_argument("--list-cameras", action="store_true", help="Print cameras found in the parquet and exit.")

    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--cx", type=float, default=None)
    parser.add_argument("--cy", type=float, default=None)
    parser.add_argument(
        "--intrinsics-json",
        type=Path,
        default=None,
        help='JSON with either {"fx":..., "fy":..., "cx":..., "cy":...} or {"left_camera": {...}}.',
    )
    parser.add_argument(
        "--transform-json",
        type=Path,
        default=None,
        help="Optional 4x4 extrinsic transform JSON applied to output points.",
    )

    parser.add_argument(
        "--depth-scale",
        type=float,
        default=None,
        help=f"Meters per raw depth unit. Defaults to JSON depth_scale or {DEFAULT_DEPTH_SCALE}.",
    )
    parser.add_argument("--min-depth", type=float, default=0.05, help="Minimum valid depth in meters.")
    parser.add_argument("--max-depth", type=float, default=2.0, help="Maximum valid depth in meters.")
    parser.add_argument("--stride", type=int, default=2, help="Use every Nth pixel to reduce point count.")
    parser.add_argument(
        "--color-mode",
        choices=("recorder-crop", "resize-to-depth", "none"),
        default="recorder-crop",
        help="How to match stored color to stored depth.",
    )
    parser.add_argument(
        "--recorder-crop-size",
        type=int,
        default=480,
        help="Crop size used by roby.common.recorder before resizing color to 256.",
    )
    parser.add_argument(
        "--swap-color-channels",
        action="store_true",
        help="Swap RGB/BGR channels before writing colors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.parquet)
    names = camera_names(df)

    if args.list_cameras:
        print("\n".join(names))
        return
    if not names:
        raise ValueError(f"No */depth columns found in {args.parquet}.")

    if args.camera is None:
        args.camera = names[0]
    if args.camera not in names:
        raise ValueError(f"Camera {args.camera!r} not found. Available: {names}")
    if args.frame < 0 or args.frame >= len(df):
        raise IndexError(f"--frame must be between 0 and {len(df) - 1}.")

    fx, fy, cx, cy, depth_scale = resolve_intrinsics(args)
    row = df.iloc[args.frame]
    depth = decode_depth(row[f"{args.camera}/depth"])
    color = decode_image(row.get(f"{args.camera}/color"))
    if depth is None:
        raise ValueError(f"Could not decode {args.camera}/depth at frame {args.frame}.")
    if color is not None and args.swap_color_channels:
        color = color[..., ::-1]

    depth, color, offset_x, offset_y = prepare_rgbd(
        depth=depth,
        color=color,
        color_mode=args.color_mode,
        crop_size=args.recorder_crop_size,
    )
    points, colors = rgbd_to_cloud(
        depth=depth,
        color=color,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        depth_scale=depth_scale,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        stride=max(1, args.stride),
        pixel_offset_x=offset_x,
        pixel_offset_y=offset_y,
    )
    transform = load_matrix(args.transform_json) if args.transform_json is not None else None
    points = apply_transform(points, transform)

    output = args.output
    if output is None:
        output = args.parquet.with_name(f"{args.parquet.stem}_{args.camera}_frame{args.frame:05d}.ply")
    write_ply(output, points, colors)
    print(f"Wrote {len(points)} points to {output}")


if __name__ == "__main__":
    main()


# python script/parquet_to_pointcloud.py datasets/test_data/aligned.parquet \
#   --camera left_camera \
#   --frame 0 \
#   --intrinsics-json calib/realsense_intrinsics.json \
#   --output datasets/point_cloud/left_frame00000.ply
