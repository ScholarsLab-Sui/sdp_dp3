import argparse
import logging
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

warnings.filterwarnings("ignore", message="Pandas requires version .*")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CALIB_DIR = PROJECT_ROOT / "calib"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(CALIB_DIR))

try:
    import typing_extensions as _typing_extensions

    if not hasattr(_typing_extensions, "override"):
        _typing_extensions.override = lambda func: func
except Exception:
    pass

from utils import websocket_client_policy  # noqa: E402

from utils.parquet_to_dp3_hdf5 import (  # noqa: E402
    DEFAULT_DEPTH_SCALE,
    apply_transform,
    load_intrinsics,
    load_transform,
    prepare_rgbd,
    rgbd_to_cloud,
    voxel_from_cloud,
)


DEFAULT_INTRINSICS = CALIB_DIR / "realsense_intrinsics.json"
DEFAULT_EXTRINSICS = CALIB_DIR / "2026_0503_正前方.txt"
DEFAULT_VOXEL_BOUNDS = (0.1, -0.4, 0.06, 0.9, 0.4, 0.86)


@dataclass
class FR3Config:
    robot_id: str = "fr3"
    robot_ip: str = "172.16.0.2"
    load_gripper: bool = True
    relative_dynamics_factor: float = 0.05
    buffer_size: int = 10
    home: bool = True
    initial_end_pose: tuple[float, float, float, float, float, float, float] = (
        0.4707543519985666,
        -0.02776023399946076,
        0.29950666236991815,
        1.0,
        0.0,
        0.0,
        0.0,
    )

    scene_camera_id: Optional[str] = "233522073398"
    wrist_camera_id: Optional[str] = "112322074840"
    fps: int = 15
    width: int = 640
    height: int = 480
    camera_buffer: int = 5
    img_update_rate: int = 15

    action_mode: str = "POSITION_DELTA"
    asynchronous: bool = False


@dataclass
class TaskConfig:
    server_host: str = "10.184.17.133"
    server_port: int = 5001
    task_description: str = "two_cup"
    run_seconds: float = 600.0
    control_hz: int = 5
    execute_actions: bool = True
    action_horizon: int = 8
    merge_count: int = 4
    action_input: str = "absolute"
    gripper_close_threshold: float = 0.9


@dataclass
class PointCloudConfig:
    camera_name: str = "left_camera"
    intrinsics_json: Path = DEFAULT_INTRINSICS
    extrinsics: Path = DEFAULT_EXTRINSICS
    invert_extrinsics: bool = False
    depth_scale: Optional[float] = None
    min_depth: float = 0.05
    max_depth: float = 2.0
    z_min: float = 0.06
    stride: int = 2
    color_mode: str = "recorder-crop"
    recorder_crop_size: int = 480
    color_order: str = "rgb"
    num_points: int = 1024
    seed: int = 7


@dataclass
class VoxelConfig(PointCloudConfig):
    voxel_resolution: int = 64
    voxel_bounds: tuple[float, float, float, float, float, float] = DEFAULT_VOXEL_BOUNDS
    image_size: int = 84
    require_wrist_image: bool = True


def frame_field(frame: Any, *names: str) -> Any:
    for name in names:
        if hasattr(frame, name):
            value = getattr(frame, name)
            if value is not None:
                return value
        if isinstance(frame, dict) and name in frame and frame[name] is not None:
            return frame[name]
    return None


def image_to_rgb(image: np.ndarray, color_order: str) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[-1] == 4:
        image = image[..., :3]
    if color_order == "bgr":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if color_order != "rgb":
        raise ValueError(f"Unsupported color order: {color_order}")
    return image.astype(np.uint8)


def resize_rgb_hwc(image: np.ndarray, size: int, color_order: str) -> np.ndarray:
    rgb = image_to_rgb(image, color_order)
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.uint8)


def parse_eef_state(state: Any) -> tuple[np.ndarray, np.ndarray]:
    pose = np.asarray(getattr(state, "end_effector_position"), dtype=np.float32).reshape(-1)
    if pose.size < 7:
        raise ValueError(f"end_effector_position must have 7 values, got {pose.shape}")
    pos = pose[:3].astype(np.float32)
    qw, qx, qy, qz = pose[3:7]
    quat_xyzw = np.asarray([qx, qy, qz, qw], dtype=np.float32)
    norm = np.linalg.norm(quat_xyzw)
    if norm < 1e-8:
        raise ValueError("EEF quaternion norm is zero.")
    return pos, quat_xyzw / norm


def gripper_qpos_from_width(width: Any) -> np.ndarray:
    width = float(np.asarray(width, dtype=np.float32).reshape(-1)[0])
    return np.asarray([0.5 * width, 0.5 * width], dtype=np.float32)


class VoxelBuilder:
    def __init__(self, cfg: VoxelConfig) -> None:
        self.cfg = cfg
        self.intrinsics = load_intrinsics(cfg.intrinsics_json.expanduser(), cfg.camera_name, cfg.depth_scale)
        self.transform = load_transform(cfg.extrinsics.expanduser(), cfg.invert_extrinsics)
        self.voxel_bounds = np.asarray(cfg.voxel_bounds, dtype=np.float32).reshape(2, 3)

    def build_cloud_arrays(self, depth: np.ndarray, color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        color = image_to_rgb(color, self.cfg.color_order)
        depth, color, offset_x, offset_y = prepare_rgbd(
            depth=np.asarray(depth),
            color=color,
            color_mode=self.cfg.color_mode,
            crop_size=self.cfg.recorder_crop_size,
        )
        fx, fy, cx, cy, depth_scale = self.intrinsics
        points, colors = rgbd_to_cloud(
            depth=depth,
            color=color,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            depth_scale=depth_scale if depth_scale is not None else DEFAULT_DEPTH_SCALE,
            min_depth=self.cfg.min_depth,
            max_depth=self.cfg.max_depth,
            stride=max(1, int(self.cfg.stride)),
            pixel_offset_x=offset_x,
            pixel_offset_y=offset_y,
        )
        points = apply_transform(points, self.transform)
        if self.cfg.z_min is not None:
            mask = points[:, 2] >= self.cfg.z_min
            points = points[mask]
            colors = colors[mask]
        if len(points) == 0:
            raise ValueError("Point cloud is empty after filtering.")
        return points.astype(np.float32), colors.astype(np.uint8)

    def build_voxel(self, depth: np.ndarray, color: np.ndarray) -> np.ndarray:
        points, colors = self.build_cloud_arrays(depth, color)
        return voxel_from_cloud(
            points=points,
            colors=colors,
            bounds=self.voxel_bounds,
            resolution=int(self.cfg.voxel_resolution),
        )


class EquiDPPolicyClient:
    def __init__(self, cfg: TaskConfig) -> None:
        self.cfg = cfg
        self.policy_client = websocket_client_policy.WebsocketClientPolicy(cfg.server_host, cfg.server_port)
        self.server_metadata = self.policy_client.get_server_metadata()

    def inference(self, observation: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        observation = dict(observation)
        observation["task_description"] = self.cfg.task_description
        result = self.policy_client.infer(observation)
        return np.asarray(result["actions"], dtype=np.float32), np.asarray(result["predicted_trajs"], dtype=np.float32)


class EquiDPRealBotClient:
    def __init__(self, robot_cfg: FR3Config, task_cfg: TaskConfig, voxel_cfg: VoxelConfig) -> None:
        self.robot_cfg = robot_cfg
        self.task_cfg = task_cfg
        self.voxel_cfg = voxel_cfg
        self.voxel_builder = VoxelBuilder(voxel_cfg)
        self.policy_client = EquiDPPolicyClient(task_cfg)
        self.scene_camera = None
        self.wrist_camera = None
        self.robot = None
        self.scene_color = None
        self.scene_depth = None
        self.wrist_color = None
        self.current_gripper_state = 0
        self._sensor_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads = []
        self._load_action_mapping()
        self.setup_hardware()
        print(f"EquiDP server metadata: {self.policy_client.server_metadata}")

    def _load_action_mapping(self) -> None:
        try:
            from algo.utils.action_mapping import (  # type: ignore
                absolute_joint_action_mapping,
                absolute_position_action_mapping,
                delta_absolute_position_action_mapping,
                delta_joint_action_mapping,
            )
        except Exception as exc:
            raise ImportError("Could not import algo.utils.action_mapping in the robot environment.") from exc

        self.action_mapping = {
            "POSITION_DELTA": delta_absolute_position_action_mapping.__get__(self),
            "JOINT_DELTA": delta_joint_action_mapping.__get__(self),
            "POSITION_ABSOLUTE": absolute_position_action_mapping.__get__(self),
            "JOINT_ABSOLUTE": absolute_joint_action_mapping.__get__(self),
        }

    def setup_hardware(self) -> None:
        from roby.hardware.cameras.realsense.camera_realsense import RealSenseCamera, RealSenseCameraConfig
        from roby.hardware.robots.fr3.robot_fr3 import FR3Robot, FR3RobotConfig

        robot_conf = FR3RobotConfig(
            id=self.robot_cfg.robot_id,
            robot_ip=self.robot_cfg.robot_ip,
            load_gripper=self.robot_cfg.load_gripper,
            relative_dynamics_factor=self.robot_cfg.relative_dynamics_factor,
            buffer_size=self.robot_cfg.buffer_size,
            initial_joint=None,
            initial_end_pose=list(self.robot_cfg.initial_end_pose),
        )
        self.robot = FR3Robot(robot_conf)
        self.robot.connect()
        state = self.robot.read_state()
        self.robot._start_read_thread()
        try:
            gripper_width = float(np.asarray(getattr(state, "gripper_width"), dtype=np.float32).reshape(-1)[0])
            self.current_gripper_state = 1 if gripper_width < 0.02 else 0
        except Exception:
            self.current_gripper_state = 0
        if self.robot_cfg.home:
            self.robot.home()
            self.robot.gripper.open(0.1)
            self.current_gripper_state = 0

        def create_camera(serial: Optional[str], use_depth: bool = False):
            if serial is None:
                return None
            cam_cfg = RealSenseCameraConfig(
                fps=self.robot_cfg.fps,
                width=self.robot_cfg.width,
                height=self.robot_cfg.height,
                buffer_size=self.robot_cfg.camera_buffer,
                serial_number_or_name=serial,
                use_depth=use_depth,
            )
            cam = RealSenseCamera(cam_cfg)
            cam.connect()
            cam._start_read_thread()
            return cam

        self.scene_camera = create_camera(self.robot_cfg.scene_camera_id, use_depth=True)
        self.wrist_camera = create_camera(self.robot_cfg.wrist_camera_id)

    def update_sensors(self) -> None:
        period = 1.0 / max(1, int(self.robot_cfg.img_update_rate))
        next_t = time.time()
        while not self._stop_event.is_set():
            scene_color = None
            scene_depth = None
            wrist_color = None
            if self.scene_camera and not self.scene_camera.frame_buffer.empty():
                frame = self.scene_camera.frame_buffer.queue[-1]
                scene_color = frame_field(frame, "color", "rgb", "image")
                scene_depth = frame_field(frame, "depth", "depth_image", "depth_frame")
            if self.wrist_camera and not self.wrist_camera.frame_buffer.empty():
                frame = self.wrist_camera.frame_buffer.queue[-1]
                wrist_color = frame_field(frame, "color", "rgb", "image")

            with self._sensor_lock:
                if scene_color is not None:
                    self.scene_color = np.asarray(scene_color).copy()
                if scene_depth is not None:
                    self.scene_depth = np.asarray(scene_depth).copy()
                if wrist_color is not None:
                    self.wrist_color = np.asarray(wrist_color).copy()

            next_t += period
            time.sleep(max(next_t - time.time(), 0.001))

    def read_observation(self) -> Dict[str, Any]:
        with self._sensor_lock:
            scene_color = None if self.scene_color is None else self.scene_color.copy()
            scene_depth = None if self.scene_depth is None else self.scene_depth.copy()
            wrist_color = None if self.wrist_color is None else self.wrist_color.copy()
        if scene_color is None or scene_depth is None:
            raise RuntimeError("Waiting for scene camera color/depth frames.")
        if wrist_color is None and self.voxel_cfg.require_wrist_image:
            raise RuntimeError("Waiting for wrist camera color frames.")

        state = self.robot.read_state()
        eef_pos, eef_quat = parse_eef_state(state)
        if wrist_color is None:
            in_hand_image = np.zeros((self.voxel_cfg.image_size, self.voxel_cfg.image_size, 3), dtype=np.uint8)
        else:
            in_hand_image = resize_rgb_hwc(wrist_color, self.voxel_cfg.image_size, self.voxel_cfg.color_order)

        return {
            "voxels": self.voxel_builder.build_voxel(scene_depth, scene_color),
            "robot0_eye_in_hand_image": in_hand_image,
            "robot0_eef_pos": eef_pos,
            "robot0_eef_quat": eef_quat,
            "robot0_gripper_qpos": gripper_qpos_from_width(getattr(state, "gripper_width")),
            "gripper_width": float(np.asarray(getattr(state, "gripper_width")).reshape(-1)[0]),
            "qpos": np.asarray(getattr(state, "joint_positions"), dtype=np.float32),
        }

    def _gripper_command_to_target(self, command: float) -> float:
        command = float(command)
        if command >= self.task_cfg.gripper_close_threshold:
            return 1.0
        return 0.0

    def convert_rotation_for_robot(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if self.robot_cfg.action_mode in ("POSITION_DELTA", "POSITION_ABSOLUTE") and action.size < 7:
            raise ValueError(f"EquiDP position action expects at least 7 values, got {action.size}")

        if self.robot_cfg.action_mode == "POSITION_DELTA":
            gripper_target = self._gripper_command_to_target(action[-1])
            if self.task_cfg.action_input == "absolute":
                state = self.robot.read_state()
                current_pos, current_quat = parse_eef_state(state)
                current_rot = R.from_quat(current_quat)
                target_rot = R.from_rotvec(action[3:6])
                delta_pos = action[:3] - current_pos
                delta_quat = (current_rot.inv() * target_rot).as_quat()
            elif self.task_cfg.action_input == "delta":
                delta_pos = action[:3]
                delta_quat = R.from_rotvec(action[3:6]).as_quat()
            else:
                raise ValueError(f"Unsupported EquiDP action input mode: {self.task_cfg.action_input}")
            return np.concatenate([delta_pos, delta_quat, [gripper_target]]).astype(np.float32)

        if self.robot_cfg.action_mode == "POSITION_ABSOLUTE":
            euler_deg = R.from_rotvec(action[3:6]).as_euler("xyz", degrees=True)
            return np.concatenate([action[:3], euler_deg, [action[-1]]]).astype(np.float32)

        return action

    def merge_actions(self, actions: np.ndarray) -> np.ndarray:
        merge_count = max(1, int(self.task_cfg.merge_count))
        if len(actions) == 0:
            raise ValueError("No actions returned by EquiDP policy.")
        if merge_count == 1 or len(actions) < merge_count:
            return actions
        merged = []
        for start in range(0, len(actions), merge_count):
            chunk = actions[start : start + merge_count]
            if self.task_cfg.action_input == "delta":
                pos = np.sum(chunk[:, :3], axis=0)
                composed_rot = R.identity()
                for rotvec in chunk[:, 3:6]:
                    composed_rot = composed_rot * R.from_rotvec(rotvec)
                rot = composed_rot.as_rotvec()
            else:
                pos = chunk[-1, :3]
                rot = chunk[-1, 3:6]
            gripper = chunk[-1, 6:7]
            merged.append(np.concatenate([pos, rot, gripper], axis=0))
        return np.asarray(merged, dtype=np.float32)

    def move(self, action: np.ndarray, execute: bool = True) -> None:
        robot_action = self.convert_rotation_for_robot(action)
        if self.robot_cfg.action_mode == "POSITION_DELTA":
            delta_rotvec = R.from_quat(robot_action[3:7]).as_rotvec()
            print(
                "EquiDP delta action:",
                np.concatenate([robot_action[:3], delta_rotvec, robot_action[-1:]]),
            )
        else:
            print("EquiDP robot action:", robot_action)

        gripper_state_before_mapping = self.current_gripper_state
        mapped = self.action_mapping[self.robot_cfg.action_mode](robot_action)
        if not execute:
            self.current_gripper_state = gripper_state_before_mapping
        if mapped.cartesian_positions is not None:
            print(f"FR3 mapped cartesian ({mapped.action_mode}): {np.asarray(mapped.cartesian_positions)}")
        elif mapped.joint_positions is not None:
            print(f"FR3 mapped joints ({mapped.action_mode}): {np.asarray(mapped.joint_positions)}")
        if not execute:
            print("DRY RUN: not sending action to robot.")
            return
        self.robot.send_action(mapped, asynchronous=self.robot_cfg.asynchronous)

    def control_loop(self) -> None:
        period = 1.0 / max(1, int(self.task_cfg.control_hz))
        next_t = time.time()
        while not self._stop_event.is_set():
            try:
                obs = self.read_observation()
                actions, predicted = self.policy_client.inference(obs)
                del predicted
                actions = self.merge_actions(actions[: self.task_cfg.action_horizon])
                print(f"EquiDP merged actions: {len(actions)} from horizon {self.task_cfg.action_horizon}")
                print(f"EquiDP merged action[0]: {actions[0]}")
                for action in actions:
                    self.move(action, execute=self.task_cfg.execute_actions)
            except RuntimeError as exc:
                print(exc)
            except Exception as exc:
                logging.exception("EquiDP control loop failed: %s", exc)

            next_t += period
            sleep_time = next_t - time.time()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_t = time.time()

    def run(self) -> None:
        self._threads = [
            threading.Thread(target=self.update_sensors, name="update_sensors", daemon=True),
            threading.Thread(target=self.control_loop, name="equidp_control_loop", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        start = time.time()
        try:
            while True:
                if self.task_cfg.run_seconds and time.time() - start > self.task_cfg.run_seconds:
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            print("Stopping due to KeyboardInterrupt.")
        finally:
            self.close()

    def close(self) -> None:
        self._stop_event.set()
        for thread in self._threads:
            thread.join(timeout=1.0)
        for cam in (self.scene_camera, self.wrist_camera):
            try:
                if cam is not None:
                    cam.disconnect()
            except Exception:
                pass
        try:
            if self.robot is not None:
                self.robot.disconnect()
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealBot client for EquiDP voxel websocket policy inference.")
    parser.add_argument("--server-host", default=TaskConfig.server_host)
    parser.add_argument("--server-port", type=int, default=TaskConfig.server_port)
    parser.add_argument("--task-description", default=TaskConfig.task_description)
    parser.add_argument("--run-seconds", type=float, default=TaskConfig.run_seconds)
    parser.add_argument("--control-hz", type=int, default=TaskConfig.control_hz)
    parser.add_argument("--dry-run", action="store_true", help="Run inference but do not send actions to the robot.")
    parser.add_argument("--action-horizon", type=int, default=TaskConfig.action_horizon)
    parser.add_argument("--merge-count", type=int, default=TaskConfig.merge_count)
    parser.add_argument("--gripper-close-threshold", type=float, default=TaskConfig.gripper_close_threshold)
    parser.add_argument(
        "--action-input",
        choices=("absolute", "delta"),
        default=TaskConfig.action_input,
        help="Interpret EquiDP position actions as absolute target poses or delta poses before robot mapping.",
    )

    parser.add_argument("--robot-ip", default=FR3Config.robot_ip)
    parser.add_argument("--scene-camera-id", default=FR3Config.scene_camera_id)
    parser.add_argument("--wrist-camera-id", default=FR3Config.wrist_camera_id)
    parser.add_argument(
        "--action-mode",
        choices=("POSITION_DELTA", "JOINT_DELTA", "POSITION_ABSOLUTE", "JOINT_ABSOLUTE"),
        default=FR3Config.action_mode,
    )
    parser.add_argument("--no-home", action="store_true")

    parser.add_argument("--intrinsics-json", type=Path, default=DEFAULT_INTRINSICS)
    parser.add_argument("--camera-name", default=PointCloudConfig.camera_name)
    parser.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSICS)
    parser.add_argument("--invert-extrinsics", action="store_true")
    parser.add_argument("--depth-scale", type=float, default=None)
    parser.add_argument("--min-depth", type=float, default=PointCloudConfig.min_depth)
    parser.add_argument("--max-depth", type=float, default=PointCloudConfig.max_depth)
    parser.add_argument("--z-min", type=float, default=PointCloudConfig.z_min)
    parser.add_argument("--stride", type=int, default=PointCloudConfig.stride)
    parser.add_argument("--color-mode", choices=("recorder-crop", "resize-to-depth", "none"), default=PointCloudConfig.color_mode)
    parser.add_argument("--recorder-crop-size", type=int, default=PointCloudConfig.recorder_crop_size)
    parser.add_argument("--color-order", choices=("rgb", "bgr"), default=PointCloudConfig.color_order)
    parser.add_argument("--image-size", type=int, default=VoxelConfig.image_size)
    parser.add_argument("--allow-missing-wrist-image", action="store_true")
    parser.add_argument("--voxel-resolution", type=int, default=VoxelConfig.voxel_resolution)
    parser.add_argument(
        "--voxel-bounds",
        type=float,
        nargs=6,
        default=DEFAULT_VOXEL_BOUNDS,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = parse_args()
    robot_cfg = FR3Config(
        robot_ip=args.robot_ip,
        scene_camera_id=args.scene_camera_id,
        wrist_camera_id=args.wrist_camera_id,
        action_mode=args.action_mode,
        home=not args.no_home,
    )
    task_cfg = TaskConfig(
        server_host=args.server_host,
        server_port=args.server_port,
        task_description=args.task_description,
        run_seconds=args.run_seconds,
        control_hz=args.control_hz,
        execute_actions=not args.dry_run,
        action_horizon=args.action_horizon,
        merge_count=args.merge_count,
        action_input=args.action_input,
        gripper_close_threshold=args.gripper_close_threshold,
    )
    voxel_cfg = VoxelConfig(
        camera_name=args.camera_name,
        intrinsics_json=args.intrinsics_json,
        extrinsics=args.extrinsics,
        invert_extrinsics=args.invert_extrinsics,
        depth_scale=args.depth_scale,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        z_min=args.z_min,
        stride=args.stride,
        color_mode=args.color_mode,
        recorder_crop_size=args.recorder_crop_size,
        color_order=args.color_order,
        image_size=args.image_size,
        require_wrist_image=not args.allow_missing_wrist_image,
        voxel_resolution=args.voxel_resolution,
        voxel_bounds=tuple(args.voxel_bounds),
    )
    client = EquiDPRealBotClient(robot_cfg, task_cfg, voxel_cfg)
    client.run()


if __name__ == "__main__":
    main()
