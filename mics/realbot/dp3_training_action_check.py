from __future__ import annotations

import argparse
import html
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ACTION_NAMES = ("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper")
DEFAULT_DATASET = Path("/hard_data/user_dataset/huangliqi_dataset/sdp/two_cup/data.hdf5")
DEFAULT_OUTPUT = SCRIPT_DIR / "dp3_training_action_report.html"


@dataclass
class InferenceResult:
    demo_name: str
    frame_indices: np.ndarray
    eef_pos: np.ndarray
    gt_actions_7d: np.ndarray
    pred_actions_7d: np.ndarray
    pred_full_7d: np.ndarray
    gt_compare_7d: np.ndarray
    pos_error: np.ndarray
    rot_error_rad: np.ndarray
    gripper_error: np.ndarray


def numeric_demo_sort_key(name: str) -> Tuple[int, str]:
    if name.startswith("demo_"):
        suffix = name.split("_", 1)[1]
        if suffix.isdigit():
            return int(suffix), name
    return 10**9, name


def resolve_demo_name(h5: h5py.File, demo: Optional[str], demo_index: int) -> str:
    demos = sorted(h5["data"].keys(), key=numeric_demo_sort_key)
    if not demos:
        raise ValueError("No demos found under /data.")
    if demo is not None:
        if demo not in h5["data"]:
            raise KeyError(f"Demo {demo!r} not found. Available examples: {demos[:5]}")
        return demo
    if demo_index < 0 or demo_index >= len(demos):
        raise IndexError(f"--demo-index {demo_index} out of range; dataset has {len(demos)} demos.")
    return demos[demo_index]


def load_policy_from_checkpoint(checkpoint: Path, device: str):
    import dill
    import hydra
    import torch

    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(checkpoint.parent.parent))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    torch_device = torch.device(device)
    policy.to(torch_device)
    policy.eval()
    return cfg, policy, torch_device


def actions_10d_to_7d(actions_10d: np.ndarray) -> np.ndarray:
    from sdp.model.common.rotation_transformer import RotationTransformer

    actions_10d = np.asarray(actions_10d, dtype=np.float32)
    if actions_10d.ndim == 1:
        actions_10d = actions_10d[None]
    if actions_10d.shape[-1] != 10:
        raise ValueError(f"Expected 10D DP3 action, got shape {actions_10d.shape}.")

    transformer = RotationTransformer(from_rep="rotation_6d", to_rep="axis_angle")
    pos = actions_10d[..., :3]
    rotvec = transformer.forward(actions_10d[..., 3:9]).astype(np.float32)
    gripper = actions_10d[..., 9:10]
    return np.concatenate([pos, rotvec, gripper], axis=-1).astype(np.float32)


def actions_to_7d(actions: np.ndarray, name: str) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape[-1] == 7:
        return actions
    if actions.shape[-1] == 10:
        return actions_10d_to_7d(actions)
    raise ValueError(f"{name} must be 7D rotvec or 10D rotation_6d actions, got shape {actions.shape}.")


def normalize_quat_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-8)
    return quat / norm


def rotation_error(rotvec_a: np.ndarray, rotvec_b: np.ndarray) -> np.ndarray:
    try:
        from scipy.spatial.transform import Rotation

        rot_a = Rotation.from_rotvec(rotvec_a)
        rot_b = Rotation.from_rotvec(rotvec_b)
        return (rot_b * rot_a.inv()).magnitude().astype(np.float32)
    except Exception:
        return np.linalg.norm(rotvec_a - rotvec_b, axis=-1).astype(np.float32)


def to_torch_obs(obs_history: Dict[str, np.ndarray], device: Any) -> Dict[str, Any]:
    import torch

    result = {}
    for key, value in obs_history.items():
        arr = np.asarray(value, dtype=np.float32)[None]
        result[key] = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    return result


def prepare_obs_window(obs_group: h5py.Group, frame_idx: int, n_obs_steps: int, obs_keys: Iterable[str]) -> Dict[str, np.ndarray]:
    start = frame_idx - n_obs_steps + 1
    result: Dict[str, np.ndarray] = {}

    for key in obs_keys:
        if key not in obs_group:
            continue
        dataset = obs_group[key]
        frames = []
        for t in range(start, frame_idx + 1):
            src_idx = min(max(t, 0), dataset.shape[0] - 1)
            value = dataset[src_idx]
            if key.endswith("_image"):
                value = np.asarray(value)
                if value.ndim == 3 and value.shape[-1] in (1, 3, 4):
                    value = value[..., :3]
                    value = np.moveaxis(value, -1, 0).astype(np.float32) / 255.0
            frames.append(np.asarray(value, dtype=np.float32))
        arr = np.stack(frames, axis=0)
        if key == "robot0_eef_quat":
            arr = normalize_quat_xyzw(arr)
        result[key] = arr
    return result


def expected_obs_keys(cfg: Any) -> List[str]:
    keys = []
    for key, attr in cfg.shape_meta.obs.items():
        obs_type = attr.get("type", "low_dim")
        if obs_type == "rgb":
            continue
        keys.append(key)
    # DP3 currently ignores image observations in predict_action. Keep point
    # cloud and lowdim fields aligned with training while avoiding image IO.
    return keys


def frame_range(length: int, start: int, num_frames: Optional[int], stride: int) -> np.ndarray:
    if start < 0 or start >= length:
        raise IndexError(f"--start {start} out of range for demo length {length}.")
    end = length if num_frames is None else min(length, start + num_frames)
    indices = np.arange(start, end, max(1, stride), dtype=np.int64)
    if indices.size == 0:
        raise ValueError("No frames selected.")
    return indices


def run_demo_inference(
    dataset_path: Path,
    demo_name: str,
    cfg: Any,
    policy: Any,
    device: Any,
    start: int,
    num_frames: Optional[int],
    stride: int,
    compare_step: int,
    num_inference_steps: Optional[int],
) -> InferenceResult:
    import torch

    original_steps = getattr(policy, "num_inference_steps", None)
    if num_inference_steps is not None and hasattr(policy, "num_inference_steps"):
        policy.num_inference_steps = int(num_inference_steps)

    n_obs_steps = int(getattr(policy, "n_obs_steps", cfg.n_obs_steps))
    obs_keys = expected_obs_keys(cfg)
    pred_actions = []
    pred_full = []

    with h5py.File(dataset_path, "r") as h5:
        demo_group = h5["data"][demo_name]
        obs_group = demo_group["obs"]
        gt_actions = actions_to_7d(demo_group["actions"][:], "HDF5 actions")
        eef_pos = obs_group["robot0_eef_pos"][:].astype(np.float32)
        indices = frame_range(len(gt_actions), start, num_frames, stride)

        for frame_idx in indices:
            obs_np = prepare_obs_window(obs_group, int(frame_idx), n_obs_steps, obs_keys)
            obs_torch = to_torch_obs(obs_np, device)
            with torch.inference_mode():
                action_dict = policy.predict_action(obs_torch)
            action_10d = action_dict["action"].detach().cpu().numpy()[0]
            pred_10d = action_dict["action_pred"].detach().cpu().numpy()[0]
            pred_actions.append(actions_10d_to_7d(action_10d))
            pred_full.append(actions_10d_to_7d(pred_10d))

    if num_inference_steps is not None and original_steps is not None:
        policy.num_inference_steps = original_steps

    pred_actions_7d = np.stack(pred_actions, axis=0)
    pred_full_7d = np.stack(pred_full, axis=0)
    action_step = min(max(compare_step, 0), pred_actions_7d.shape[1] - 1)
    pred_compare = pred_actions_7d[:, action_step]

    gt_indices = np.minimum(indices + action_step, len(gt_actions) - 1)
    gt_compare = gt_actions[gt_indices]

    pos_error = np.linalg.norm(pred_compare[:, :3] - gt_compare[:, :3], axis=-1)
    rot_error_rad = rotation_error(pred_compare[:, 3:6], gt_compare[:, 3:6])
    gripper_error = np.abs(pred_compare[:, 6] - gt_compare[:, 6])

    return InferenceResult(
        demo_name=demo_name,
        frame_indices=indices,
        eef_pos=eef_pos,
        gt_actions_7d=gt_actions,
        pred_actions_7d=pred_actions_7d,
        pred_full_7d=pred_full_7d,
        gt_compare_7d=gt_compare,
        pos_error=pos_error.astype(np.float32),
        rot_error_rad=rot_error_rad.astype(np.float32),
        gripper_error=gripper_error.astype(np.float32),
    )


def finite_stats(values: np.ndarray) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def metrics_dict(result: InferenceResult) -> Dict[str, Any]:
    return {
        "demo": result.demo_name,
        "num_frames": int(result.frame_indices.size),
        "position_error_m": finite_stats(result.pos_error),
        "rotation_error_rad": finite_stats(result.rot_error_rad),
        "rotation_error_deg": finite_stats(np.rad2deg(result.rot_error_rad)),
        "gripper_error": finite_stats(result.gripper_error),
        "pred_xyz_min": result.pred_actions_7d[:, :, :3].reshape(-1, 3).min(axis=0).tolist(),
        "pred_xyz_max": result.pred_actions_7d[:, :, :3].reshape(-1, 3).max(axis=0).tolist(),
        "gt_xyz_min": result.gt_actions_7d[:, :3].min(axis=0).tolist(),
        "gt_xyz_max": result.gt_actions_7d[:, :3].max(axis=0).tolist(),
    }


def worst_rows(result: InferenceResult, top_k: int = 12, compare_step: int = 0) -> List[Dict[str, Any]]:
    if result.frame_indices.size == 0:
        return []
    score = result.pos_error + 0.05 * result.rot_error_rad + 0.01 * result.gripper_error
    order = np.argsort(-score)[:top_k]
    rows = []
    action_step = min(max(compare_step, 0), result.pred_actions_7d.shape[1] - 1)
    pred = result.pred_actions_7d[:, action_step]
    for i in order:
        rows.append(
            {
                "frame": int(result.frame_indices[i]),
                "pos_err_m": float(result.pos_error[i]),
                "rot_err_deg": float(np.rad2deg(result.rot_error_rad[i])),
                "gripper_err": float(result.gripper_error[i]),
                "pred_xyz": [float(x) for x in pred[i, :3]],
                "gt_xyz": [float(x) for x in result.gt_compare_7d[i, :3]],
            }
        )
    return rows


def table_html(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return "<p>No rows.</p>"
    headers = list(rows[0].keys())
    parts = ["<table>", "<thead><tr>"]
    parts.extend(f"<th>{html.escape(str(h))}</th>" for h in headers)
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for h in headers:
            value = row[h]
            if isinstance(value, float):
                text = f"{value:.6g}"
            else:
                text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else str(value)
            parts.append(f"<td>{html.escape(text)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def warning_rows(result: InferenceResult, args: argparse.Namespace) -> List[Dict[str, Any]]:
    max_pos = float(np.max(result.pos_error)) if result.pos_error.size else float("nan")
    max_rot_deg = float(np.max(np.rad2deg(result.rot_error_rad))) if result.rot_error_rad.size else float("nan")
    max_gripper = float(np.max(result.gripper_error)) if result.gripper_error.size else float("nan")
    checks = [
        ("position max error", max_pos, args.pos_warn_m, "m"),
        ("rotation max error", max_rot_deg, args.rot_warn_deg, "deg"),
        ("gripper max error", max_gripper, args.gripper_warn, ""),
    ]
    rows = []
    for name, value, threshold, unit in checks:
        status = "WARN" if np.isfinite(value) and value > threshold else "OK"
        rows.append(
            {
                "status": status,
                "check": name,
                "value": f"{value:.6g} {unit}".strip(),
                "threshold": f"{threshold:.6g} {unit}".strip(),
            }
        )
    return rows


def make_figures(result: InferenceResult, compare_step: int):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    frames = result.frame_indices
    action_step = min(max(compare_step, 0), result.pred_actions_7d.shape[1] - 1)
    pred = result.pred_actions_7d[:, action_step]
    gt = result.gt_compare_7d

    fig3d = go.Figure()
    fig3d.add_trace(
        go.Scatter3d(
            x=result.eef_pos[:, 0],
            y=result.eef_pos[:, 1],
            z=result.eef_pos[:, 2],
            mode="lines",
            name="obs eef trajectory",
            line=dict(color="#777777", width=4),
        )
    )
    fig3d.add_trace(
        go.Scatter3d(
            x=gt[:, 0],
            y=gt[:, 1],
            z=gt[:, 2],
            mode="lines+markers",
            name="ground truth action xyz",
            line=dict(color="#2ca02c", width=5),
            marker=dict(size=3),
        )
    )
    fig3d.add_trace(
        go.Scatter3d(
            x=pred[:, 0],
            y=pred[:, 1],
            z=pred[:, 2],
            mode="lines+markers",
            name="predicted action xyz",
            line=dict(color="#d62728", width=5),
            marker=dict(size=3),
        )
    )
    fig3d.update_layout(
        title="3D trajectory comparison",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        legend=dict(orientation="h"),
        margin=dict(l=0, r=0, b=0, t=45),
        height=620,
    )

    fig_series = make_subplots(
        rows=4,
        cols=2,
        subplot_titles=("x", "y", "z", "rotvec_x", "rotvec_y", "rotvec_z", "gripper", "position error"),
        vertical_spacing=0.08,
    )
    positions = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1)]
    for dim, (row, col) in enumerate(positions):
        fig_series.add_trace(
            go.Scatter(x=frames, y=gt[:, dim], mode="lines", name=f"gt {ACTION_NAMES[dim]}", line=dict(color="#2ca02c")),
            row=row,
            col=col,
        )
        fig_series.add_trace(
            go.Scatter(x=frames, y=pred[:, dim], mode="lines", name=f"pred {ACTION_NAMES[dim]}", line=dict(color="#d62728")),
            row=row,
            col=col,
        )
    fig_series.add_trace(
        go.Scatter(x=frames, y=result.pos_error, mode="lines", name="pos err m", line=dict(color="#1f77b4")),
        row=4,
        col=2,
    )
    fig_series.update_layout(title="Action components over time", height=960, legend=dict(orientation="h"))
    fig_series.update_xaxes(title_text="frame")

    fig_error = make_subplots(
        rows=3,
        cols=1,
        subplot_titles=("position error (m)", "rotation error (deg)", "gripper error"),
        shared_xaxes=True,
    )
    fig_error.add_trace(go.Scatter(x=frames, y=result.pos_error, mode="lines", name="position"), row=1, col=1)
    fig_error.add_trace(go.Scatter(x=frames, y=np.rad2deg(result.rot_error_rad), mode="lines", name="rotation"), row=2, col=1)
    fig_error.add_trace(go.Scatter(x=frames, y=result.gripper_error, mode="lines", name="gripper"), row=3, col=1)
    fig_error.update_layout(title="Prediction error", height=720, showlegend=False)
    fig_error.update_xaxes(title_text="frame", row=3, col=1)

    return fig3d, fig_series, fig_error


def write_html_report(
    output: Path,
    result: InferenceResult,
    args: argparse.Namespace,
    cfg: Any,
    checkpoint: Path,
    dataset: Path,
) -> None:
    import plotly.io as pio

    fig3d, fig_series, fig_error = make_figures(result, args.compare_step)
    metrics = metrics_dict(result)
    worst = worst_rows(result, args.top_k, args.compare_step)
    warnings = warning_rows(result, args)

    title = f"DP3 Training Data Action Check - {result.demo_name}"
    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 28px; color: #1f2933; }
    h1 { margin-bottom: 0.25rem; }
    h2 { margin-top: 2rem; }
    .muted { color: #667085; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin: 18px 0; }
    .metric { border: 1px solid #d0d5dd; border-radius: 8px; padding: 12px 14px; background: #ffffff; }
    .metric .label { color: #667085; font-size: 13px; }
    .metric .value { font-size: 24px; font-weight: 650; margin-top: 4px; }
    table { border-collapse: collapse; width: 100%; font-size: 14px; }
    th, td { border: 1px solid #d0d5dd; padding: 8px; text-align: left; vertical-align: top; }
    th { background: #f2f4f7; }
    code, pre { background: #f2f4f7; border-radius: 6px; }
    pre { padding: 12px; overflow-x: auto; }
    """

    metric_cards = [
        ("frames", metrics["num_frames"]),
        ("pos mean / max (m)", f"{metrics['position_error_m']['mean']:.4g} / {metrics['position_error_m']['max']:.4g}"),
        ("rot mean / max (deg)", f"{metrics['rotation_error_deg']['mean']:.4g} / {metrics['rotation_error_deg']['max']:.4g}"),
        ("gripper mean / max", f"{metrics['gripper_error']['mean']:.4g} / {metrics['gripper_error']['max']:.4g}"),
    ]
    cards_html = "".join(
        f"<div class='metric'><div class='label'>{html.escape(label)}</div><div class='value'>{html.escape(str(value))}</div></div>"
        for label, value in metric_cards
    )

    config_summary = {
        "checkpoint": str(checkpoint),
        "dataset": str(dataset),
        "demo": result.demo_name,
        "device": args.device,
        "n_obs_steps": int(getattr(cfg, "n_obs_steps", getattr(cfg, "dataset_obs_steps", -1))),
        "n_action_steps": int(getattr(cfg, "n_action_steps", result.pred_actions_7d.shape[1])),
        "compare_step": int(args.compare_step),
        "frame_start": int(result.frame_indices[0]),
        "frame_end": int(result.frame_indices[-1]),
        "stride": int(args.stride),
    }

    html_text = "\n".join(
        [
            "<!doctype html><html><head><meta charset='utf-8'>",
            f"<title>{html.escape(title)}</title>",
            f"<style>{css}</style>",
            "</head><body>",
            f"<h1>{html.escape(title)}</h1>",
            "<p class='muted'>Predicted actions are converted from DP3 10D rotation_6d output back to executable 7D rotvec actions before comparison.</p>",
            f"<div class='grid'>{cards_html}</div>",
            "<h2>Run Config</h2>",
            f"<pre>{html.escape(json.dumps(config_summary, indent=2, ensure_ascii=False))}</pre>",
            "<h2>Metrics</h2>",
            f"<pre>{html.escape(json.dumps(metrics, indent=2, ensure_ascii=False))}</pre>",
            "<h2>Safety Warnings</h2>",
            table_html(warnings),
            "<h2>Worst Frames</h2>",
            table_html(worst),
            "<h2>3D Trajectory</h2>",
            pio.to_html(fig3d, include_plotlyjs="cdn", full_html=False),
            "<h2>Action Time Series</h2>",
            pio.to_html(fig_series, include_plotlyjs=False, full_html=False),
            "<h2>Errors</h2>",
            pio.to_html(fig_error, include_plotlyjs=False, full_html=False),
            "</body></html>",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html_text, encoding="utf-8")


def save_npz(output: Path, result: InferenceResult, metrics: Dict[str, Any]) -> None:
    npz_path = output.with_suffix(".npz")
    np.savez_compressed(
        npz_path,
        demo_name=np.asarray(result.demo_name),
        frame_indices=result.frame_indices,
        eef_pos=result.eef_pos,
        gt_actions_7d=result.gt_actions_7d,
        gt_compare_7d=result.gt_compare_7d,
        pred_actions_7d=result.pred_actions_7d,
        pred_full_7d=result.pred_full_7d,
        pos_error=result.pos_error,
        rot_error_rad=result.rot_error_rad,
        gripper_error=result.gripper_error,
        metrics_json=np.asarray(json.dumps(metrics, ensure_ascii=False)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained DP3 checkpoint on observations from its HDF5 training data and visualize predicted-vs-ground-truth trajectories."
    )
    parser.add_argument("--checkpoint", required=True, type=Path, help="Path to latest.ckpt/best.ckpt.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, type=Path, help="DP3 HDF5 training dataset.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, type=Path, help="Output HTML report path.")
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--demo", default=None, help="Demo name such as demo_0. Overrides --demo-index.")
    parser.add_argument("--demo-index", default=0, type=int, help="Demo index to visualize.")
    parser.add_argument("--start", default=0, type=int, help="First frame inside the selected demo.")
    parser.add_argument("--num-frames", default=200, type=int, help="Number of frames to evaluate. Use -1 for all frames.")
    parser.add_argument("--stride", default=1, type=int, help="Evaluate every Nth frame.")
    parser.add_argument(
        "--compare-step",
        default=0,
        type=int,
        help="Which returned action step to compare against ground truth. 0 compares the immediate action.",
    )
    parser.add_argument("--num-inference-steps", default=None, type=int, help="Override policy.num_inference_steps for faster checks.")
    parser.add_argument("--top-k", default=12, type=int, help="Number of worst frames listed in the report.")
    parser.add_argument("--pos-warn-m", default=0.05, type=float, help="Warn in the report if max position error is above this many meters.")
    parser.add_argument("--rot-warn-deg", default=20.0, type=float, help="Warn in the report if max rotation error is above this many degrees.")
    parser.add_argument("--gripper-warn", default=0.8, type=float, help="Warn in the report if max gripper error is above this value.")
    parser.add_argument("--no-npz", action="store_true", help="Do not save the raw arrays next to the HTML report.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    dataset = args.dataset.expanduser()
    output = args.output.expanduser()
    num_frames = None if args.num_frames is not None and args.num_frames < 0 else args.num_frames

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not dataset.exists():
        raise FileNotFoundError(dataset)

    cfg, policy, device = load_policy_from_checkpoint(checkpoint, args.device)
    with h5py.File(dataset, "r") as h5:
        demo_name = resolve_demo_name(h5, args.demo, args.demo_index)

    result = run_demo_inference(
        dataset_path=dataset,
        demo_name=demo_name,
        cfg=cfg,
        policy=policy,
        device=device,
        start=args.start,
        num_frames=num_frames,
        stride=args.stride,
        compare_step=args.compare_step,
        num_inference_steps=args.num_inference_steps,
    )
    metrics = metrics_dict(result)

    write_html_report(
        output=output,
        result=result,
        args=args,
        cfg=cfg,
        checkpoint=checkpoint,
        dataset=dataset,
    )
    if not args.no_npz:
        save_npz(output, result, metrics)

    print(f"Report written to: {output}")
    if not args.no_npz:
        print(f"Raw arrays written to: {output.with_suffix('.npz')}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
