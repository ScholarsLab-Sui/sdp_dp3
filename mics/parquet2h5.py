import os
import sys
import argparse
from typing import Dict, Any, Iterable, List, Optional

from PIL import Image
import pyarrow.parquet as pq
import numpy as np
import cv2  # pip install opencv-python
import h5py

# 你的函数：返回 (3,) 的旋转差值向量（单位需与你的阈值 eps_rot 匹配）
from transform_ultils import relative_rotation_and_euler

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def iter_rows(parquet_path: str, batch_size: int = 64) -> Iterable[Dict[str, Any]]:
    pf = pq.ParquetFile(parquet_path)
    for rg in range(pf.num_row_groups):
        for batch in pf.iter_batches(row_groups=[rg], batch_size=batch_size):
            d = batch.to_pydict()
            n = len(next(iter(d.values()))) if d else 0
            for i in range(n):
                yield {k: v[i] for k, v in d.items()}

def export_steps(
    parquet_path: str,
    out_root: str,
    left_key: str = "left_camera/color",
    wrist_key: str = "wrist_camera/color",
    front_key: str = "front_camera/color",
    save_front: bool = False,
    # thresholds
    pos_scale: float = 100.0,
    eps_pos: float = 0.05,
    eps_rot: float = 1e-3,
    gripper_threshold: float = 0.015,
    keep_after_gripper: int = 5,
    emit_only_on_edge: bool = True,
    hdf5_path: Optional[str] = None,
) -> None:
    base = os.path.splitext(os.path.basename(parquet_path))[0]
    # episode_dir = os.path.join(out_root, base)
    # ensure_dir(episode_dir)

    raw_steps: List[Dict[str, Any]] = []

    def _to_numpy_uint8_rgb(data: Any) -> Optional[np.ndarray]:
        if data is None: return None
        try:
            buf = np.frombuffer(data, dtype=np.uint8)
        except Exception:
            return None
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None: return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _extract_pose_and_width(step_dict):
        width_val = 0.0
        gw = step_dict.get("gripper_width", None)
        if gw is not None:
            a = np.array(gw).reshape(-1)
            if a.size > 0: width_val = float(a[0])
        
        pose_val = step_dict.get("end_effector_position", None)
        if pose_val is None:
            return None, width_val
        
        pose_arr = np.array(pose_val, dtype=float).reshape(-1)
        if pose_arr.shape[0] < 7:
            return None, width_val
            
        pos = pose_arr[:3]
        quat_wxyz = pose_arr[3:7] 
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        pose_xyzw = np.concatenate([pos, quat_xyzw])
        return pose_xyzw, width_val

    # ==========================================
    # Phase 1: Load All Raw Data
    # ==========================================
    # print(f"Loading {base}...")
    for row in iter_rows(parquet_path):
        step: Dict[str, Any] = {}
        if "fr3/end_effector_position" in row: step["end_effector_position"] = row["fr3/end_effector_position"]
        elif "end_effector_position" in row: step["end_effector_position"] = row["end_effector_position"]
        else: step["end_effector_position"] = None

        if "fr3/joint_positions" in row: step["joint_positions"] = row["fr3/joint_positions"]
        elif "joint_positions" in row: step["joint_positions"] = row["joint_positions"]
        else: step["joint_positions"] = None

        if "fr3/joint_velocities" in row: step["joint_velocities"] = row["fr3/joint_velocities"]
        elif "joint_velocities" in row: step["joint_velocities"] = row["joint_velocities"]
        else: step["joint_velocities"] = None

        if "fr3/gripper_width" in row: step["gripper_width"] = row["fr3/gripper_width"]
        elif "gripper_width" in row: step["gripper_width"] = row["gripper_width"]
        else: step["gripper_width"] = None

        step["image"] = _to_numpy_uint8_rgb(row.get(left_key))
        step["wrist_image"] = _to_numpy_uint8_rgb(row.get(wrist_key))
        if save_front:
            step["front_image"] = _to_numpy_uint8_rgb(row.get(front_key))

        p7, w = _extract_pose_and_width(step)
        if p7 is not None:
            step["end_effector_position"] = np.concatenate([p7, [w]])
            raw_steps.append(step)

    if not raw_steps:
        # print("No valid steps found.")
        return

    # ==========================================
    # Phase 2: Filtering
    # ==========================================
    filtered_steps: List[Dict[str, Any]] = []
    filtered_steps.append(raw_steps[0])
    last_kept_pose = raw_steps[0]["end_effector_position"]
    force_keep_counter = 0 

    for i in range(1, len(raw_steps)):
        curr_step = raw_steps[i]
        curr_pose_w = curr_step["end_effector_position"]
        
        last_pos = last_kept_pose[:3] * pos_scale
        last_rot = last_kept_pose[3:7]
        last_width = last_kept_pose[7]

        curr_pos = curr_pose_w[:3] * pos_scale
        curr_rot = curr_pose_w[3:7]
        curr_width = curr_pose_w[7]

        d_pos_norm = np.linalg.norm(curr_pos - last_pos)
        d_euler = relative_rotation_and_euler(last_rot, curr_rot)
        d_rot_norm = np.linalg.norm(d_euler)
        d_width = abs(curr_width - last_width)

        is_moving_pos = d_pos_norm > eps_pos
        is_moving_rot = d_rot_norm > eps_rot
        is_moving_gripper = d_width > gripper_threshold

        if is_moving_gripper:
            force_keep_counter = keep_after_gripper
        
        should_keep = is_moving_pos or is_moving_rot or is_moving_gripper or (force_keep_counter > 0)

        if should_keep:
            filtered_steps.append(curr_step)
            last_kept_pose = curr_pose_w
            if force_keep_counter > 0:
                force_keep_counter -= 1

    print(f"[{base}] Raw Steps: {len(raw_steps)} -> Filtered Steps: {len(filtered_steps)}")

    if len(filtered_steps) < 2:
        print("Not enough steps.")
        return

    # ==========================================
    # Phase 3: Action Calculation (With Debounce)
    # ==========================================
    final_steps: List[Dict[str, Any]] = []

    last_trend = 0
    first_gripper_seen = False
    clamp_len = 8 
    
    # --- [新增] 去抖动状态变量 ---
    last_trigger_idx = -100  # 初始化为很久以前，确保第一次动作能触发
    debounce_steps = 8       # 设置不应期步数
    
    for i in range(len(filtered_steps) - 1):
        s_curr = filtered_steps[i]
        s_next = filtered_steps[i+1]

        pose_curr = s_curr["end_effector_position"]
        pose_next = s_next["end_effector_position"]

        # --- A. Gripper ---
        w_curr = pose_curr[7]
        w_next = pose_next[7]
        delta_w = w_next - w_curr

        if delta_w > gripper_threshold:
            curr_trend = -1.0
        elif delta_w < -gripper_threshold:
            curr_trend = 1.0
        else:
            curr_trend = 0.0

        entering_motion = (curr_trend != 0 and curr_trend != last_trend)
        
        if emit_only_on_edge:
            gb_raw = float(curr_trend) if entering_motion else 0.0
        else:
            gb_raw = float(curr_trend)
        
        last_trend = curr_trend

        # Clamp Logic (初始静默)
        if (not first_gripper_seen) and (abs(gb_raw) > 0.5):
            first_gripper_seen = True
        
        if i < clamp_len:
             gb_raw = 0.0

        gb = gb_raw

        # --- [新增] Debounce Logic (去抖动) ---
        # 如果当前试图输出动作 (gb != 0)
        if abs(gb) > 0.5:
            # 检查距离上一次触发的步数
            if (i - last_trigger_idx) < debounce_steps:
                # 距离太近 (< 8步)，强制改为0
                gb = 0.0
            else:
                # 距离足够，允许输出，并更新触发时间
                last_trigger_idx = i
        # ------------------------------------

        # --- B. Pose Action ---
        pos_curr_scaled = pose_curr[:3] * pos_scale
        rot_curr = pose_curr[3:7] 

        pos_next_scaled = pose_next[:3] * pos_scale
        rot_next = pose_next[3:7] 

        d_pos = pos_next_scaled - pos_curr_scaled
        d_rot = relative_rotation_and_euler(rot_curr, rot_next) 

        action = np.concatenate([d_pos, d_rot, [gb]]) 

        s_curr["action"] = action
        final_steps.append(s_curr)
        
    disable = False  # 是否已经遇到 1，并且还没遇到 -1
    for step in final_steps:
        action = step["action"]
        gb = action[-1]
        if gb == 1:
            # 遇到 1，本步保持 1，从下一步开始置 0
            disable = True
        elif gb == -1:
            # 遇到 -1，恢复正常
            action[-1] = 0.0
            disable = False
        else:
            # 普通情况
            if disable:
                action[-1] = 1.0

        step["action"] = action
            
    #filtered_steps中保存着每步的数据和动作
    # 4. 保存为 HDF5
    n_steps = len(final_steps)
    with h5py.File(hdf5_path, 'w') as f:
        # action dataset
        action_arr = np.stack([s['action'] for s in final_steps], axis=0)
        f.create_dataset('action', data=action_arr, dtype=np.float32)

        # observations group
        obs_grp = f.create_group('observations')
        # images
        img_grp = obs_grp.create_group('images')
        img_grp.create_dataset('wrist', data=np.stack([s['wrist_image'] for s in final_steps], axis=0), dtype=np.uint8)
        img_grp.create_dataset('front', data=np.stack([s['image'] for s in final_steps], axis=0), dtype=np.uint8)
        # robot states
        obs_grp.create_dataset('qpos', data=np.stack([s['joint_positions'] for s in final_steps], axis=0), dtype=np.float32)
        obs_grp.create_dataset('qvel', data=np.stack([s['joint_velocities'] for s in final_steps], axis=0), dtype=np.float32)

    print(f"Saved HDF5 episode: {hdf5_path} (original: {len(raw_steps)}, filtered steps: {n_steps})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export steps from a parquet into a single episode.npy with selected fields and per-step actions.")
    ap.add_argument("--path", default="/hard_data/user_dataset/huangliqi_dataset/real_robot/Stack_Cube_2", help="Path to a parquet file or a directory containing parquet files")
    ap.add_argument("--out", default="/hard_data/user_dataset/huangliqi_dataset/rdt_franka_fr3/Stack_Cube_2/hdf5", help="Output root directory")
    ap.add_argument("--wrist-key", default="wrist_camera/color", help="Column key for wrist image")
    ap.add_argument("--front-key", default="front_camera/color", help="Column key for front image")
    ap.add_argument("--left-key", default="left_camera/color", help="Column key for left image")
    ap.add_argument("--save-front", action="store_true", help="Whether to decode and save front image into episode.npy")
    # thresholds / behavior
    ap.add_argument("--pos-scale", type=float, default=100.0)
    ap.add_argument("--eps-pos", type=float, default=1.0)
    ap.add_argument("--eps-rot", type=float, default=1e-3)
    ap.add_argument("--gripper-threshold", type=float, default=0.015)
    ap.add_argument("--keep-after-gripper", type=int, default=5)
    ap.add_argument(
        "--emit-only-on-edge",
        action="store_true",
        help="Emit gripper action only on trend edges (recommended).",
    )
    args = ap.parse_args(argv)

    args = ap.parse_args(argv)

    src_path = os.path.abspath(args.path)
    out_root = os.path.abspath(args.out)
    ensure_dir(out_root)

    # 1. 统一收集文件列表
    files_to_process = []
    if os.path.isdir(src_path):
        print(f"[Info] Scanning directory: {src_path}")
        for f in os.listdir(src_path):
            if f.endswith(".parquet"):
                files_to_process.append(os.path.join(src_path, f))
        files_to_process.sort()
    elif os.path.isfile(src_path):
        if src_path.endswith(".parquet"):
            files_to_process.append(src_path)
        else:
            print(f"[Error] The input file must end with .parquet: {src_path}")
            return 1
    else:
        print(f"[Error] Path does not exist: {src_path}")
        return 1
    
     # 2. 统一循环处理
    print(f"Found {len(files_to_process)} files. Processing (With Debounce, Filtered)...")
    
    success_count = 0
    for idx, fp in enumerate(files_to_process):
        hdf5_path = os.path.join(out_root, f'episode_{idx}.hdf5')
        print(f"[{idx+1}/{len(files_to_process)}] Processing: {os.path.basename(fp)}", end="\r")
        export_steps(
                parquet_path=fp,
                out_root=out_root,
                left_key=args.left_key,
                wrist_key=args.wrist_key,
                front_key=args.front_key,
                save_front=args.save_front,
                pos_scale=args.pos_scale,
                eps_pos=args.eps_pos,
                eps_rot=args.eps_rot,
                gripper_threshold=args.gripper_threshold,
                keep_after_gripper=args.keep_after_gripper,
                emit_only_on_edge=args.emit_only_on_edge,
                hdf5_path=hdf5_path,
            )
        success_count += 1
        # except Exception as e:
        #     print(f"\n[Error] Failed to process {fp}. Reason: {e}")
            # import traceback; traceback.print_exc()

    print(f"\nAll Done. Successfully processed {success_count}/{len(files_to_process)} files.")
    return 0



if __name__ == "__main__":
    sys.exit(main())