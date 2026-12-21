"""Train DPWC with PyTorch Lightning.

    python -m psmareg.train --config configs/abl3_les1_fu.yaml [train.epochs=10 ...]

Each epoch draws `steps_per_epoch` shuffled training pairs. Checkpoints (Lightning format) go to
<output_dir>/checkpoints/epoch=NNNNN.ckpt every `save_every` epochs; TensorBoard logs to
<output_dir>/logs. Use `python -m psmareg.export` to turn a checkpoint into a slim release file.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import matplotlib
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from .config import Config, load_config, to_dict
from .data import build_datasets
from .losses import RegistrationLoss
from .model import DPWCRegistration, load_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class RegistrationModule(pl.LightningModule):
    def __init__(self, cfg: Config):
        super().__init__()
        self.save_hyperparameters(to_dict(cfg))
        self.cfg = cfg
        self.model = DPWCRegistration(cfg.model)
        self.loss = RegistrationLoss(cfg.loss, self.model.warp)

    def forward(self, moving, fixed):
        return self.model(moving, fixed)

    def _step(self, batch, stage: str):
        flow, bck_flow = self(batch["moving_ct"], batch["fixed_ct"])
        total, terms = self.loss(batch["moving_ct"], batch["fixed_ct"], batch["moving_ct_label"],
                                 batch["fixed_ct_label"], flow, bck_flow,
                                 lesion_mask=batch.get("lesion_mask"),
                                 moving_lesion_mask=batch.get("moving_lesion_mask"))
        bsz = flow.shape[0]
        self.log(f"{stage}/total", total, on_step=False, on_epoch=True, batch_size=bsz, prog_bar=stage == "train")
        self.log(f"{stage}/dice_score", 1 - terms["dice"], on_step=False, on_epoch=True, batch_size=bsz)
        for name, value in terms.items():
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True, batch_size=bsz)
        vis = self.cfg.train.vis_every
        if vis and self.current_epoch % vis == 0 and self._is_first_batch:
            self._log_images(stage, batch, flow)
        return total

    def on_train_epoch_start(self):
        self._is_first_batch = True

    def on_validation_epoch_start(self):
        self._is_first_batch = True

    def training_step(self, batch, batch_idx):
        loss = self._step(batch, "train")
        self._is_first_batch = False
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch, "val")
        self._is_first_batch = False
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.cfg.train.lr)

    @torch.no_grad()
    def _log_images(self, stage, batch, flow):
        """Mid-slice panel (moving, fixed, moved, warped grid) to TensorBoard."""
        if self.logger is None:
            return
        moving, fixed = batch["moving_ct"][:1], batch["fixed_ct"][:1]
        grid = torch.zeros_like(moving)
        grid[..., ::10, :, :] = 1
        grid[..., :, ::10, :] = 1
        grid[..., :, :, ::10] = 1
        panels = {"moving": moving, "fixed": fixed, "moved": self.model.warp(moving, flow[:1]),
                  "warped grid": self.model.warp(grid, flow[:1])}
        idx = moving.shape[2] // 2
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        for ax, (title, vol) in zip(axes, panels.items()):
            ax.imshow(np.rot90(vol[0, 0, idx].float().cpu().numpy()), cmap="gray")
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{stage} epoch {self.current_epoch}: {batch['subject'][0]}_{batch['timepoint'][0]}")
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        image = plt.imread(io.BytesIO(buf.getvalue()))[..., :3]
        self.logger.experiment.add_image(f"images/{stage}", image.transpose(2, 0, 1), self.current_epoch)


def train(cfg: Config) -> RegistrationModule:
    pl.seed_everything(cfg.train.seed)
    torch.backends.cudnn.benchmark = True
    t = cfg.train
    module = RegistrationModule(cfg)
    if t.init_weights:
        load_weights(module.model, t.init_weights)

    use_lesions = cfg.loss.lambda_lesion > 0
    train_set, val_set = build_datasets(cfg.data, lesion_masks=use_lesions)
    train_loader = DataLoader(train_set, batch_size=t.batch_size, shuffle=True, num_workers=t.num_workers,
                              drop_last=True)
    val_loader = DataLoader(val_set, batch_size=t.batch_size, shuffle=False, num_workers=t.num_workers)

    out = Path(t.output_dir)
    callbacks = [ModelCheckpoint(dirpath=out / "checkpoints", filename="{epoch:05d}", save_top_k=-1,
                                 every_n_epochs=t.save_every),
                 LearningRateMonitor(logging_interval="epoch")]
    trainer = pl.Trainer(
        max_epochs=t.epochs,
        limit_train_batches=t.steps_per_epoch,
        check_val_every_n_epoch=max(t.val_every, 1),
        limit_val_batches=0 if t.val_every == 0 else None,
        num_sanity_val_steps=0,
        accelerator=t.accelerator,
        devices=1,
        logger=TensorBoardLogger(save_dir=str(out), name="logs"),
        callbacks=callbacks,
        log_every_n_steps=1,
        default_root_dir=str(out),
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=t.resume)
    return module


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config (see configs/)")
    p.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.epochs=10")
    args = p.parse_args(argv)
    train(load_config(args.config, args.overrides))


if __name__ == "__main__":
    main()
