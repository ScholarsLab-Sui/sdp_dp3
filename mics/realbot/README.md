# DP3 / SDP 真机运行说明

这个目录放 DP3 和 SDP 的真机 WebSocket 运行代码。通信方式总体参考 RDT 的 server/client，模型加载和动作推理对齐 `eval.py`：加载 checkpoint payload，按 `cfg._target_` 实例化 workspace，`load_payload`，选择 `ema_model` 或 `model`，最后调用 `policy.predict_action`。

## 文件说明

- `dp3_serve_policy.py`：在 GPU 机器上启动，加载 DP3 checkpoint，并提供策略推理服务。
- `dp3_client.py`：在机器人机器上启动，读取 FR3 与 RealSense 数据，构造 DP3 观测，向 server 请求动作，并可选择下发给机器人。
- `sdp_serve_policy.py`：在 GPU 机器上启动，加载 SDP/STEP checkpoint，并提供策略推理服务。
- `sdp_client.py`：在机器人机器上启动，读取 FR3 与 RealSense 数据，构造 SDP 观测，向 server 请求动作，并可选择下发给机器人。
- `equidp_serve_policy.py`：在 GPU 机器上启动，加载 EquiDP voxel checkpoint，并提供策略推理服务。
- `equidp_client.py`：在机器人机器上启动，读取 FR3 与 RealSense 数据，构造 EquiDP voxel 观测，向 server 请求动作，并可选择下发给机器人。
- `websocket/`：直接复用 reference 里的 WebSocket 传输代码，DP3 相关逻辑不要写进这个目录。

训练脚本和部署入口对应关系：

```text
scripts/train_realbot_dp3.sh                         dp3_serve_policy.py      dp3_client.py
scripts/train_realbot_sdp.sh                         sdp_serve_policy.py      sdp_client.py
scripts/train_realbot_equi_diffusion_unet_voxel_abs.sh equidp_serve_policy.py equidp_client.py
```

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
intrinsics_json       calib/realsense_intrinsics.json
extrinsics            calib/2026_0503_正前方.txt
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

client 在线生成点云时复用真机项目里的 `utils/parquet_to_dp3_hdf5.py` RGB-D 与点云处理函数。下面这些参数需要和生成 HDF5 训练数据时保持一致：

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

## SDP Server

SDP server 的 checkpoint 加载方式和 `eval.py` 一致。这里的 SDP 指 `sdp_ddpm_5layer` / `sdp_ddim_5layer` 这类 STEP policy：

```text
sdp_ddpm_5layer / STEP    point_cloud + proprio
```

`train_equi_diffusion_unet_voxel_abs.yaml` 走的是 `DiffusionEquiUNetPolicyVoxel`，属于 equi/voxel 配置，不是这个 `sdp_client.py` 的目标。如果要部署这条 voxel 策略，应该另起一个 equi/voxel client/server，或者在命名上明确区分。

启动示例：

```bash
cd /path/to/SDP_liqi

python mics/realbot/sdp_serve_policy.py \
  --checkpoint /path/to/latest.ckpt \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 5001
```

server 会从 checkpoint 的 `cfg.shape_meta` 读取点云尺寸，并在 websocket metadata 里返回 `observation_mode=point_cloud`。策略内部的 10D action 会按 eval runner 的 `abs_action` 逻辑转成真机执行用的 7D：

```text
[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]
```

## SDP Client

第一次建议 dry run：

```bash
cd /path/to/SDP_liqi

python mics/realbot/sdp_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --dry-run
```

更稳的第一次真机执行：

```bash
python mics/realbot/sdp_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --control-hz 2 \
  --action-horizon 1 \
  --merge-count 1
```

SDP client 在线生成点云时复用真机项目里的 `utils/parquet_to_dp3_hdf5.py`，这些参数需要和训练 HDF5 转换时保持一致：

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

## EquiDP Voxel Server

`train_realbot_equi_diffusion_unet_voxel_abs.sh` 对应 `train_equi_diffusion_unet_voxel_abs.yaml`，policy 是 `DiffusionEquiUNetPolicyVoxel`，观测为：

```text
voxels                    uint8/float32 [4, 64, 64, 64]
robot0_eye_in_hand_image  uint8/float32 [3, 84, 84] after server preprocessing
robot0_eef_pos            float32 [3]
robot0_eef_quat           float32 [4], xyzw
robot0_gripper_qpos       float32 [2]
```

启动示例：

```bash
cd /path/to/SDP_liqi

python mics/realbot/equidp_serve_policy.py \
  --checkpoint /path/to/latest.ckpt \
  --device cuda:0 \
  --host 0.0.0.0 \
  --port 5001
```

server 会验证 checkpoint 的 `cfg.shape_meta` 里存在 `voxels`，并把内部 10D action 转成真机执行用的 7D：

```text
[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]
```

## EquiDP Voxel Client

第一次建议 dry run：

```bash
cd /path/to/SDP_liqi

python mics/realbot/equidp_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --dry-run
```

更稳的第一次真机执行：

```bash
python mics/realbot/equidp_client.py \
  --server-host <SERVER_IP> \
  --server-port 5001 \
  --control-hz 2 \
  --action-horizon 1 \
  --merge-count 1
```

EquiDP client 在线生成 voxel 和 wrist image 时同样复用真机项目里的 `utils/parquet_to_dp3_hdf5.py` RGB-D 处理。下面这些参数要和生成 `data_voxel.hdf5` 时保持一致：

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
--image-size
--voxel-resolution
--voxel-bounds
```

默认会等待 wrist camera 图像，因为 `robot0_eye_in_hand_image` 是 EquiDP voxel policy 的实际输入。调试时可以加 `--allow-missing-wrist-image` 用零图占位，但真机执行不建议这样跑。
