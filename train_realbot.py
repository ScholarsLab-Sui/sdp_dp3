"""
Usage:
Training real-robot datasets without simulator evaluation:
python train_realbot.py --config-name=dp3 dataset_path=/path/to/realbot_pc_abs.hdf5
"""

import sys

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import copy
import os
import pathlib
import random
import time

os.environ['WANDB_API_KEY'] = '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'

import hydra
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader

from sdp.common.checkpoint_util import TopKCheckpointManager
from sdp.common.pytorch_util import dict_apply, optimizer_to
from sdp.dataset.base_dataset import BaseImageDataset
from sdp.model.diffusion.ema_model import EMAModel
from sdp.model.common.lr_scheduler import get_scheduler
from sdp.workspace.base_workspace import BaseWorkspace

if torch.cuda.is_available():
    torch.cuda.init()

max_steps = {
    'stack_d1': 400,
    'stack_d3': 400,
    'stack_three_d1': 400,
    'square_d2': 400,
    'square_d3': 400,
    'square_d4': 400,
    'threading_d2': 400,
    'threading_d3': 400,
    'threading_d4': 400,
    'coffee_d2': 400,
    'coffee_d3': 400,
    'coffee_d4': 400,
    'three_piece_assembly_d2': 500,
    'three_piece_assembly_d3': 500,
    'three_piece_assembly_d4': 500,
    'hammer_cleanup_d1': 500,
    'mug_cleanup_d1': 500,
    'kitchen_d1': 800,
    'nut_assembly_d0': 500,
    'pick_place_d0': 1000,
    'coffee_preparation_d1': 800,
    'tool_hang': 700,
    'can': 400,
    'lift': 400,
    'square': 400,
}


def get_ws_x_center(task_name):
    if task_name.startswith('kitchen_') or task_name.startswith('hammer_cleanup_'):
        return -0.2
    else:
        return 0.


def get_ws_y_center(task_name):
    return 0.


OmegaConf.register_new_resolver("get_max_steps", lambda x: max_steps[x], replace=True)
OmegaConf.register_new_resolver("get_ws_x_center", get_ws_x_center, replace=True)
OmegaConf.register_new_resolver("get_ws_y_center", get_ws_y_center, replace=True)
OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainRealBotWorkspace(BaseWorkspace):
    """Generic training loop for real-robot data where no eval environment exists."""

    include_keys = ['global_step', 'epoch']
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model = hydra.utils.instantiate(cfg.policy)

        self.ema_model = None
        if cfg.training.use_ema:
            try:
                self.ema_model = copy.deepcopy(self.model)
            except Exception:
                self.ema_model = hydra.utils.instantiate(cfg.policy)

        self.optimizer = self._make_optimizer(cfg)
        self.global_step = 0
        self.epoch = 0

    def _make_optimizer(self, cfg: OmegaConf):
        optimizer_cfg = cfg.optimizer
        if '_target_' in optimizer_cfg:
            return hydra.utils.instantiate(
                optimizer_cfg, params=self.model.parameters())
        if hasattr(self.model, 'get_optimizer'):
            optimizer_kwargs = OmegaConf.to_container(
                optimizer_cfg, resolve=True)
            return self.model.get_optimizer(**optimizer_kwargs)

        optimizer_kwargs = OmegaConf.to_container(
            optimizer_cfg, resolve=True)
        if 'learning_rate' in optimizer_kwargs and 'lr' not in optimizer_kwargs:
            optimizer_kwargs['lr'] = optimizer_kwargs.pop('learning_rate')
        return torch.optim.AdamW(self.model.parameters(), **optimizer_kwargs)

    @staticmethod
    def _unpack_loss(loss_result):
        if isinstance(loss_result, (tuple, list)):
            raw_loss = loss_result[0]
            loss_dict = loss_result[1] if len(loss_result) > 1 else {}
        else:
            raw_loss = loss_result
            loss_dict = {}
        if loss_dict is None:
            loss_dict = {}
        if not isinstance(loss_dict, dict):
            loss_dict = {'loss_aux': loss_dict}
        return raw_loss, loss_dict

    @staticmethod
    def _to_log_value(value):
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            return value.item()
        return value

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        if cfg.training.debug:
            cfg.training.num_epochs = 100
            cfg.training.max_train_steps = 10
            cfg.training.checkpoint_every = 1
            verbose = True
        else:
            verbose = False

        if cfg.training.resume:
            latest_ckpt_path = self.get_checkpoint_path()
            if latest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {latest_ckpt_path}")
                self.load_checkpoint(path=latest_ckpt_path, map_location='cpu')

        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset), print(
            f"dataset must be BaseDataset, got {type(dataset)}")

        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1
        )

        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        cfg.logging.name = str(cfg.logging.name)
        cprint("-----------------------------", "yellow")
        cprint(f"[WandB] group: {cfg.logging.group}", "yellow")
        cprint(f"[WandB] name: {cfg.logging.name}", "yellow")
        cprint("[RealBot] rollout/validation/sample eval are disabled.", "yellow")
        cprint("-----------------------------", "yellow")

        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        while self.epoch < cfg.training.num_epochs:
            step_log = dict()
            train_losses = list()
            with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
                    leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    t1 = time.time()
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                    t1_1 = time.time()
                    raw_loss, loss_dict = self._unpack_loss(
                        self.model.compute_loss(batch))
                    loss = raw_loss / cfg.training.gradient_accumulate_every
                    loss.backward()

                    t1_2 = time.time()
                    if self.global_step % cfg.training.gradient_accumulate_every == 0:
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        lr_scheduler.step()
                    t1_3 = time.time()

                    if cfg.training.use_ema:
                        ema.step(self.model)
                    t1_4 = time.time()

                    raw_loss_cpu = raw_loss.item()
                    tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                    train_losses.append(raw_loss_cpu)
                    step_log = {
                        'train_loss': raw_loss_cpu,
                        'global_step': self.global_step,
                        'epoch': self.epoch,
                        'lr': lr_scheduler.get_last_lr()[0]
                    }
                    t1_5 = time.time()
                    step_log.update({
                        key: self._to_log_value(value)
                        for key, value in loss_dict.items()
                    })
                    t2 = time.time()

                    if verbose:
                        print(f"total one step time: {t2-t1:.3f}")
                        print(f" compute loss time: {t1_2-t1_1:.3f}")
                        print(f" step optimizer time: {t1_3-t1_2:.3f}")
                        print(f" update ema time: {t1_4-t1_3:.3f}")
                        print(f" logging time: {t1_5-t1_4:.3f}")

                    is_last_batch = batch_idx == (len(train_dataloader) - 1)
                    if not is_last_batch:
                        wandb_run.log(step_log, step=self.global_step)
                        self.global_step += 1

                    if (cfg.training.max_train_steps is not None) \
                        and batch_idx >= (cfg.training.max_train_steps - 1):
                        break

            train_loss = np.mean(train_losses)
            step_log['train_loss'] = train_loss
            step_log['test_mean_score'] = -train_loss

            epoch_to_save = self.epoch + 1
            save_ckpt = cfg.checkpoint.get('save_ckpt', True)
            if (epoch_to_save % cfg.training.checkpoint_every) == 0 and save_ckpt:
                periodic_ckpt_path = pathlib.Path(self.output_dir).joinpath(
                    'checkpoints', f'epoch={epoch_to_save:04d}.ckpt')
                self.save_checkpoint(path=periodic_ckpt_path, use_thread=False)

                if cfg.checkpoint.get('save_last_ckpt', True):
                    self.save_checkpoint(use_thread=False)
                if cfg.checkpoint.get('save_last_snapshot', False):
                    self.save_snapshot()

                metric_dict = dict()
                for key, value in step_log.items():
                    new_key = key.replace('/', '_')
                    metric_dict[new_key] = value
                metric_dict['epoch'] = epoch_to_save

                topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                if topk_ckpt_path is not None:
                    self.save_checkpoint(path=topk_ckpt_path, use_thread=False)

            wandb_run.log(step_log, step=self.global_step)
            self.global_step += 1
            self.epoch += 1
            del step_log


def prepare_realbot_config(cfg: OmegaConf):
    OmegaConf.set_struct(cfg, False)
    if 'task' in cfg and 'env_runner' in cfg.task:
        cfg.task.env_runner = None
    return cfg


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'sdp', 'config'))
)
def main(cfg: OmegaConf):
    prepare_realbot_config(cfg)
    OmegaConf.resolve(cfg)

    workspace = TrainRealBotWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
