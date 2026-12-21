"""Experiment configuration: one YAML file with sections model, loss, data, augmentation, train.

Any field left out keeps its dataclass default; unknown keys are an error. Command-line overrides
use dotted keys, e.g. `train.epochs=10 loss.lambda_cycle=0`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .augmentation import AugmentConfig
from .data import DataConfig
from .losses import LossConfig
from .model import ModelConfig


@dataclass
class TrainConfig:
    output_dir: str = "runs/my_run"            # checkpoints in <output_dir>/checkpoints, TensorBoard logs in <output_dir>/logs
    epochs: int = 300
    steps_per_epoch: int = 100
    lr: float = 1e-4                           # Adam, constant
    batch_size: int = 1
    num_workers: int = 2
    seed: int = 42
    accelerator: str = "auto"                  # "auto", "gpu" or "cpu"
    save_every: int = 50                       # epochs between checkpoints
    val_every: int = 0                         # epochs between validation passes; 0 = no validation
    vis_every: int = 25                        # epochs between TensorBoard image panels; 0 = off
    init_weights: str | None = None            # start from these weights (fresh optimizer)
    resume: str | None = None                  # resume a Lightning checkpoint (weights, optimizer, epoch)


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls, values: dict):
    values = dict(values or {})
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(names)
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    out = {}
    for k, v in values.items():
        default = getattr(cls(), k)
        if dataclasses.is_dataclass(default):
            out[k] = _build(type(default), v)
        else:
            out[k] = tuple(v) if isinstance(v, list) else v
    return cls(**out)


def _set(d: dict, dotted: str, value):
    *parents, leaf = dotted.split(".")
    for p in parents:
        d = d.setdefault(p, {})
    d[leaf] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    raw = raw or {}
    if "augmentation" in raw:                  # top-level section for readability; lives in data
        raw.setdefault("data", {})["augmentation"] = raw.pop("augmentation")
    for item in overrides or []:
        key, _, value = item.partition("=")
        if key.startswith("augmentation."):
            key = "data." + key
        _set(raw, key, yaml.safe_load(value))
    return _build(Config, raw)


def to_dict(cfg: Config) -> dict:
    d = asdict(cfg)
    d["augmentation"] = d["data"].pop("augmentation")
    return d


__all__ = ["AugmentConfig", "Config", "DataConfig", "LossConfig", "ModelConfig", "TrainConfig", "load_config", "to_dict"]
