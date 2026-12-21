"""Config loading and a tiny end-to-end Lightning run (CPU, random weights)."""

from pathlib import Path

import pytest
import torch

from psmareg import load_pretrained
from psmareg.config import load_config
from psmareg.train import train

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configs_load(path):
    cfg = load_config(path)
    assert cfg.loss.lambda_cycle == 0 or cfg.model.bidirectional


def test_overrides_and_unknown_keys():
    cfg = load_config(None, ["train.epochs=3", "augmentation.elastic_prob=0", "model.img_size=[64,64,96]"])
    assert cfg.train.epochs == 3 and cfg.data.augmentation.elastic_prob == 0 and cfg.model.img_size == (64, 64, 96)
    with pytest.raises(KeyError):
        load_config(None, ["loss.lambda_typo=1"])


def test_train_smoke(data_cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)   # CPU-only run, even on GPU machines
    cfg = load_config(None, ["model.img_size=[32,32,48]", "model.encoder_channels=[4,8,8,8,8]",
                             "model.decoder_channels=[8,8,8,8]", "model.corr_radius=[0,1,1,1]",
                             "loss.num_classes=5", "loss.dice_k=2", "loss.lesion_mask=followup",
                             "train.epochs=2", "train.steps_per_epoch=2", "train.save_every=1",
                             "train.num_workers=0", "train.accelerator=cpu", "train.val_every=1", "train.vis_every=1",
                             f"train.output_dir={tmp_path}"])
    cfg.data = data_cfg
    train(cfg)
    ckpts = sorted((tmp_path / "checkpoints").glob("*.ckpt"))
    assert [c.name for c in ckpts] == ["epoch=00000.ckpt", "epoch=00001.ckpt"]
    model = load_pretrained(ckpts[-1])
    assert model.cfg.encoder_channels == (4, 8, 8, 8, 8)
    with torch.no_grad():
        flow, _ = model(torch.rand(1, 1, 32, 32, 48), torch.rand(1, 1, 32, 32, 48))
    assert flow.shape == (1, 3, 32, 32, 48)
