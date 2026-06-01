# 真机 DP3 训练说明

这份文档记录拿到当前代码后，如何把真机采集数据转成训练集、如何启动训练、这次训练实际用了哪些参数，以及训练相关代码改了什么。

## 训练流程总览

当前真机训练走的是这条链路：

```text
真机 parquet episode
  -> mics/parquet_to_dp3_hdf5.py
  -> robomimic-style HDF5
  -> train_realbot.py --config-name=dp3
  -> data/outputs/dp3/<task>/<run>/checkpoints/latest.ckpt
```

核心点：

- 数据格式使用 DP3 的 point cloud 配置：`point_cloud` 是 `[1024, 6]`，也就是 `xyzrgb`。
- 观测包含 `point_cloud`、`robot0_eye_in_hand_image`、`robot0_eef_pos`、`robot0_eef_quat`、`robot0_gripper_qpos`。
- 原始 HDF5 里动作是 7 维 `[x, y, z, rotvec_x, rotvec_y, rotvec_z, gripper]`。
- 训练配置 `sdp/config/dp3.yaml` 里 `task: mimicgen_pc_abs`，所以 dataset 会把绝对动作的 rotvec 转成 6D rotation，模型内部实际动作维度是 10。
- 真机数据没有仿真环境，所以训练入口用 `train_realbot.py`，它会关掉 rollout / validation / sample eval，只做 imitation loss 训练并定期保存 checkpoint。

## 1. 本地实际使用环境

当前这份真机 DP3 训练在本机实际用的是已有 conda 环境 `maniskill260128`，不是仓库自带 `conda_environment.yaml` 里声明的原始 `sdp` 环境。

```text
workspace: /home/sxy/code/260517_dp3
project: /home/sxy/code/260517_dp3/sdp_hlq
conda env: maniskill260128
python: /home/sxy/miniconda3/envs/maniskill260128/bin/python
python version: 3.9.25
torch: 2.8.0+cu128
torchvision: 0.23.0
CUDA runtime package: nvidia-cuda-runtime-cu12 12.8.90
cuDNN package: nvidia-cudnn-cu12 9.10.2.21
GPU seen by nvidia-smi: NVIDIA GeForce RTX 4080, 16376 MiB
NVIDIA driver: 580.159.03
OS/kernel: Linux 6.17.0-29-generic, glibc 2.39
```

当前环境里训练相关的关键包版本：

```text
numpy: 1.26.4
h5py: 3.14.0
hydra-core: 1.2.0
omegaconf: 2.3.0
diffusers: 0.11.1
zarr: 2.12.0
opencv-python: 4.13.0.90
scipy: 1.13.1
scikit-learn: 1.6.1
einops: 0.4.1
wandb: 0.17.0
dill: 0.3.5.1
tqdm: 4.67.1
```

推荐直接用这个 Python：

```bash
cd /home/sxy/code/260517_dp3

/home/sxy/miniconda3/envs/maniskill260128/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果自己手动进环境：

```bash
conda activate maniskill260128
cd /home/sxy/code/260517_dp3
```

注意：

- 这个本地环境主要用于 `train_realbot.py` 真机数据训练。真机训练会关闭 rollout / validation / sample eval，所以不依赖 robomimic/robosuite 仿真环境。
- 本地探测时，`pandas`、`pyarrow`、`robomimic`、`robosuite`、`open3d` 不在 `maniskill260128` 里。`mics/parquet_to_dp3_hdf5.py` 读 parquet 需要 `pandas` 和 parquet engine；如果转换数据时报 `No module named pandas` 或 parquet engine 相关错误，要给这个环境补 `pandas pyarrow`，或者换一个已经装好这两个包的转换环境。
- 如果在 VS Code / Codex 这类受限进程里看到 `torch.cuda.is_available()` 返回 `False`，同时伴随 `Can't initialize NVML`，先以普通终端里的 `nvidia-smi` 和真实训练日志为准；训练脚本仍按 `training.device=cuda:${GPU}` 启动。

训练脚本有两种写法：

- 推荐用 `sdp_hlq/scripts/train_hug_cup_realbot_dp3_local.sh`，这个脚本会自己定位项目目录，从哪里启动都比较稳。
- 也可以直接运行 `sdp_hlq/train_realbot.py`，适合临时改参数。

## 2. 把 parquet 转成 DP3 HDF5

转换脚本：

```bash
cd /home/sxy/code/260517_dp3/sdp_hlq

/home/sxy/miniconda3/envs/maniskill260128/bin/python mics/parquet_to_dp3_hdf5.py \
  --input /path/to/parquet_dir \
  --output data/datasets/hdf5/hug_cup_260513_hlq_pc_abs_from_raw.hdf5 \
  --recursive \
  --skip-errors \
  --pointcloud-camera left_camera \
  --eye-camera wrist_camera \
  --intrinsics-json mics/realsense_intrinsic.json \
  --extrinsics mics/2026_0503_forward.txt \
  --num-points 1024 \
  --z-min 0.06 \
  --min-depth 0.05 \
  --max-depth 2.0 \
  --stride 2 \
  --color-mode recorder-crop \
  --recorder-crop-size 480 \
  --eye-image-color-order rgb \
  --gripper-qpos-mode half_width
```

如果要同时给 voxel 版 EquiDP 训练准备 `obs/voxels`，加：

```bash
  --write-voxels \
  --voxel-resolution 64 \
  --voxel-bounds 0.1 -0.4 0.06 0.9 0.4 0.86
```

转换后 HDF5 结构大致是：

```text
data/
  demo_0/
    actions
    obs/
      point_cloud
      robot0_eye_in_hand_image
      robot0_eef_pos
      robot0_eef_quat
      robot0_gripper_qpos
  demo_1/
  ...
```

注意保持这些参数和部署 client 一致：外参、内参、depth scale、点云过滤范围、`num_points`、颜色顺序。训练和真机在线推理的点云坐标系不一致时，模型会明显乱动。

## 3. 推荐训练命令

最省事的方式是跑本地脚本：

```bash
cd /home/sxy/code/260517_dp3/sdp_hlq

bash scripts/train_hug_cup_realbot_dp3_local.sh
```

这个脚本默认使用：

```text
PYTHON=/home/sxy/miniconda3/envs/maniskill260128/bin/python
TASK_NAME=hug_cup_260513
DATASET_PATH=sdp_hlq/data/datasets/hdf5/hug_cup_260513_hlq_pc_abs_from_raw.hdf5
N_DEMO=50
SEED=7
GPU=0
BATCH_SIZE=8
NUM_WORKERS=4
NUM_EPOCHS=1000
CHECKPOINT_EVERY=50
logging.mode=disabled
```

临时换任务、数据、GPU 或 epoch，可以用环境变量覆盖：

```bash
TASK_NAME=my_task \
DATASET_PATH=/abs/path/to/my_task_pc_abs.hdf5 \
GPU=1 \
BATCH_SIZE=8 \
NUM_EPOCHS=300 \
CHECKPOINT_EVERY=25 \
RUN_NAME=trial_my_task_dp3 \
bash scripts/train_hug_cup_realbot_dp3_local.sh
```

脚本内部实际调用的是：

```bash
/home/sxy/miniconda3/envs/maniskill260128/bin/python sdp_hlq/train_realbot.py --config-name=dp3 \
  task_name=hug_cup_260513 \
  dataset_path=/home/sxy/code/260517_dp3/sdp_hlq/data/datasets/hdf5/hug_cup_260513_hlq_pc_abs_from_raw.hdf5 \
  n_demo=50 \
  training.device=cuda:0 \
  training.seed=7 \
  training.num_epochs=1000 \
  training.max_train_steps=null \
  training.resume=False \
  training.checkpoint_every=50 \
  task.dataset.val_ratio=0.0 \
  dataloader.batch_size=8 \
  dataloader.num_workers=4 \
  val_dataloader.batch_size=8 \
  val_dataloader.num_workers=4 \
  checkpoint.save_ckpt=True \
  checkpoint.topk.k=0 \
  logging.mode=disabled \
  logging.project=DP3_RealBot \
  logging.name=0518_full1000_dp3_hug_cup_260513_50_7 \
  hydra.run.dir=sdp_hlq/data/outputs/dp3/hug_cup_260513/0518_full1000_dp3_hug_cup_260513_50_7
```

## 4. 这次实际跑过的训练

当前目录里能看到一次完整训练：

```text
task_name: hug_cup_260513
dataset_path: /home/sxy/code/260517_dp3/sdp_hlq/data/datasets/hdf5/hug_cup_260513_hlq_pc_abs_from_raw.hdf5
n_demo: 50
seed: 7
device: cuda:0
batch_size: 8
num_workers: 4
num_epochs: 1000
checkpoint_every: 50
run_name: 0518_full1000_dp3_hug_cup_260513_50_7
```

训练日志显示：

```text
point cloud shape: [1024, 6]
state shape: 9
DP3 UNet parameters: 2.55e8
loaded frames: 4073
batches per epoch: 466
```

输出位置：

```text
sdp_hlq/logs/0518_full1000_dp3_hug_cup_260513_50_7_train.txt
sdp_hlq/data/outputs/dp3/hug_cup_260513/0518_full1000_dp3_hug_cup_260513_50_7/
```

重要产物：

```text
checkpoints/latest.ckpt
checkpoints/epoch=0050.ckpt
checkpoints/epoch=0100.ckpt
...
checkpoints/epoch=1000.ckpt
.hydra/config.yaml
.hydra/overrides.yaml
```

部署或评估时一般优先用：

```text
sdp_hlq/data/outputs/dp3/hug_cup_260513/0518_full1000_dp3_hug_cup_260513_50_7/checkpoints/latest.ckpt
```

## 5. 怎么看训练是否正常

训练开始阶段应该看到类似信息：

```text
[DP3Encoder] point cloud shape: [1024, 6]
[DP3Encoder] state shape: 9
[DiffusionUnetHybridPointcloudPolicy] use_pc_color: True
[RealBot] rollout/validation/sample eval are disabled.
```

检查日志：

```bash
tail -f sdp_hlq/logs/<RUN_NAME>_train.txt
```

检查 checkpoint：

```bash
find sdp_hlq/data/outputs/dp3/<TASK_NAME>/<RUN_NAME>/checkpoints -maxdepth 1 -type f | sort
```

如果只是 smoke test，不想完整训练，可以加：

```bash
MAX_TRAIN_STEPS=5 NUM_EPOCHS=2 RUN_NAME=smoke_test bash scripts/train_hug_cup_realbot_dp3_local.sh
```

## 6. 训练相关改动

当前工作区里和训练直接相关的改动主要有这些：

1. `mics/parquet_to_dp3_hdf5.py`
   - 默认外参从 `mics/2026_0503_正前方.txt` 改成了 `mics/2026_0503_forward.txt`，避免中文文件名在脚本、服务器或远程同步里出问题。
   - 脚本负责把真机 parquet 转成 DP3 能读的 robomimic-style HDF5。
   - 写入 point cloud、eye image、末端位姿、夹爪状态和动作。
   - 支持静止帧过滤、夹爪开合动作生成、点云采样、可选 voxel 输出。

2. `train_realbot.py`
   - 用 `TrainRealBotWorkspace` 跑真机数据训练，不依赖仿真环境。
   - 会把 `cfg.task.env_runner` 置空，避免训练时启动 robomimic/mujoco evaluation。
   - 训练 loop 只做 dataloader、normalizer、loss、optimizer、EMA、checkpoint。
   - 保存 checkpoint 时用 `-train_loss` 作为伪 `test_mean_score`，这样可以复用原来的 checkpoint manager。
   - 增加了 `torch.cuda.init()`，提前初始化 CUDA，减少某些环境里首次 CUDA lazy init 卡住或报错的概率。

3. `scripts/train_hug_cup_realbot_dp3_local.sh`
   - 新增本地训练脚本。
   - 会自动计算 `SDP_ROOT` 和 `WORKSPACE_ROOT`，不依赖你必须从某个目录启动。
   - 默认训练 `hug_cup_260513`，使用 `batch_size=8`、`num_workers=4`、`1000` epoch、每 `50` epoch 保存一次。
   - 关闭 wandb online logging：`logging.mode=disabled`。

4. `scripts/train_realbot_dp3.sh`
   - 默认任务从 `realbot_two_cup` 改成 `realbot_flower`。
   - 默认数据从 `/hard_data/user_dataset/huangliqi_dataset/sdp/two_cup/data.hdf5` 改成 `/hard_data/user_dataset/huangliqi_dataset/sdp/flower/data.hdf5`。
   - 默认 GPU 从 `cuda:2` 改成 `cuda:3`。
   - 这个脚本里有 `cd ..`，它假设从 `sdp_hlq/scripts` 目录启动；如果从仓库根直接 `bash scripts/train_realbot_dp3.sh`，路径可能不对。

5. `mics/realbot/` 相关 server/client
   - 推理部署入口在 `mics/realbot/dp3_serve_policy.py` 和 `mics/realbot/dp3_client.py`。
   - 训练得到的 `latest.ckpt` 可以交给 server 加载。
   - client 在线生成观测时，外参、内参、点云数量、颜色顺序必须和 HDF5 转换时保持一致。

## 7. 常见问题

`Point cloud is empty after filtering`

检查 `--depth-scale`、`--min-depth`、`--max-depth`、`--z-min`、外参方向和相机名。尤其是 `--extrinsics` 和 `--invert-extrinsics`，坐标系反了会把点云过滤空。

`point_cloud shape` 不匹配

`sdp/config/task/mimicgen_pc_abs.yaml` 里写的是 `[1024, 6]`，转换数据时也必须是 `--num-points 1024`，并且必须有 RGB 三通道。

显存不够

先降：

```bash
BATCH_SIZE=4 NUM_WORKERS=2 bash scripts/train_hug_cup_realbot_dp3_local.sh
```

还不够再考虑改 `sdp/config/dp3.yaml` 里的 `down_dims` 或 `encoder_output_dim`。

想接着训练

用同一个输出目录，并设置：

```bash
training.resume=True
hydra.run.dir=/path/to/existing/run
```

如果用脚本，可以临时直接跑完整命令，或者改脚本里的 `training.resume=False`。

wandb 不想联网

保持：

```text
logging.mode=disabled
```

想记录到 wandb，就改成：

```text
logging.mode=online
logging.project=DP3_RealBot
```
