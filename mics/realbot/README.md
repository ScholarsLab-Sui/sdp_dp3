# DP3 真机运行说明

这个目录放 DP3 的真机 WebSocket 运行代码。通信方式总体参考 RDT 的 server/client，观测字段和动作格式按照 DP3 当前训练与 `eval.py` 推理逻辑来组织。

## 文件说明

- `dp3_serve_policy.py`：在 GPU 机器上启动，加载 DP3 checkpoint，并提供策略推理服务。
- `dp3_client.py`：在机器人机器上启动，读取 FR3 与 RealSense 数据，构造 DP3 观测，向 server 请求动作，并可选择下发给机器人。
- `websocket/`：直接复用 reference 里的 WebSocket 传输代码，DP3 相关逻辑不要写进这个目录。

## 通信格式

client 每次发送一个 observation dict：

```text
point_cloud             float32 [N, 6], xyzrgb
robot0_eef_pos          float32 [3]
robot0_eef_quat         float32 [4], xyzw
robot0_gripper_qpos     float32 [2]
gripper_width           float
qpos                    float32 [7], optional/debug
task_description        str, optional/debug
```

server 返回：

```text
actions                 float32 [n_action_steps, 7]
predicted_trajs          float32 [horizon, 7]
actions_10d              float32 [n_action_steps, 10], debug
predicted_trajs_10d      float32 [horizon, 10], debug
```

可执行的 7 维动作格式是：

```text
[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]
```

点云格式是 `[x, y, z, r, g, b]`，颜色通道为 RGB，颜色值归一化到 `0..1`。如果训练时使用 `1024 * 6` 点云，`6` 就是 `xyzrgb` 六个通道。

## 启动 Server

在能加载 DP3 checkpoint 的 GPU 机器上运行：

```bash
cd /path/to/SDP_liqi

python mics/realbot/dp3_serve_policy.py \
  --checkpoint /path/to/latest.ckpt \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 5001
```

server 加载模型的流程对齐 `eval.py`：

1. 读取 `payload["cfg"]`
2. 根据 `cfg._target_` 实例化 workspace
3. 调用 `workspace.load_payload(...)`
4. 如果 `cfg.training.use_ema=True`，使用 `workspace.ema_model`，否则使用 `workspace.model`

## 启动 Client

在机器人机器上运行。第一次建议先 dry run，只采集传感器并调用策略，不下发动作：

```bash
cd /path/to/SDP_liqi

python mics/realbot/dp3_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --dry-run
```

确认观测和动作数值正常后，再去掉 `--dry-run` 真机执行：

```bash
python mics/realbot/dp3_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001
```

更稳的第一次真机执行命令：

```bash
python mics/realbot/dp3_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --control-hz 2 \
  --action-horizon 1
```

## 关键默认参数

```text
robot_ip              172.16.0.2
scene_camera_id       233522073398
wrist_camera_id       112322074840
action_mode           POSITION_ABSOLUTE
camera_name           left_camera
intrinsics_json       mics/realsense_intrinsic.json
extrinsics            mics/2026_0503_正前方.txt
num_points            1024
color_order           rgb
color_mode            recorder-crop
control_hz            5
action_horizon        2
```

常用覆盖参数示例：

```bash
python mics/realbot/dp3_client.py \
  --server-host <SERVER_IP> \
  --scene-camera-id 233522073398 \
  --wrist-camera-id 112322074840 \
  --robot-ip 172.16.0.2 \
  --control-hz 5 \
  --action-horizon 2
```

## 标定与数据一致性

client 在线生成点云时复用了 `mics/parquet_to_dp3_hdf5.py` 里的 RGB-D 与点云处理函数。下面这些参数需要和生成 HDF5 训练数据时保持一致：

```text
--intrinsics-json
--camera-name
--extrinsics
--invert-extrinsics
--depth-scale
--min-depth
--max-depth
--z-min
--stride
--color-mode
--recorder-crop-size
--color-order
--num-points
```

当前 parquet/HDF5 的 eye 图片按 RGB 处理并保存；真机在线相机如果返回 BGR，再把 client 的 `--color-order` 改成 `bgr`。训练时如果使用 `--num-points 1024`，真机运行也保持 `--num-points 1024`。

## 上机前检查

去掉 `--dry-run` 前至少确认：

1. server 日志显示加载的是目标 checkpoint。
2. client 能采到非空 point cloud。
3. `actions[0]` 的位置数值在机器人工作空间尺度内，不是厘米或像素尺度。
4. `--action-mode` 与 FR3 侧 7D 动作解析方式一致。
5. 点云坐标系和训练数据转换时的坐标系一致。
6. 机器人已回到安全初始位姿，工作空间清空。
7. 第一次真机执行使用较低 `--control-hz` 和较小 `--action-horizon`。

## 常见问题

`ModuleNotFoundError: websockets.asyncio`

安装较新的 `websockets` 包，或者确认当前运行环境和 reference realbot 环境一致。

`Point cloud is empty after filtering`

检查深度图是否正常，以及 `--depth-scale`、`--min-depth`、`--max-depth`、`--z-min`、外参文件是否正确。

颜色看起来红蓝反了

训练数据的 parquet/HDF5 图片默认按 RGB 处理。真机相机 API 如果实际返回 BGR，需要在 client 运行时加 `--color-order bgr`。

机器人朝奇怪的方向运动

检查 `--extrinsics` 和 `--invert-extrinsics`。在线点云坐标系必须和 HDF5 转换、训练时使用的坐标系一致。

返回里有 10D 动作

真机执行使用 `actions`，不要直接使用 `actions_10d`。server 会把 DP3 内部 10D 动作转换为可执行的 7D rotvec 格式。
