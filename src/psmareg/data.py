"""PSMAReg training pairs.

Inputs:
- `dataset_dir`: the PSMAReg data folder with `PSMAReg_dataset.json`. Its `training_paired` entries
  give the baseline (fixed) CT, CT label and PET lesion label of each subject.
- `manifest`: CSV from the rigid-alignment step, one row per follow-up timepoint, with columns
  subject, timepoint, moved_ct, moved_ct_label, moved_pet_label (follow-up images rigidly
  resampled onto the baseline grid; paths relative to `data_root`) and optional split/status
  columns (only rows with split == training_paired and status == ok are used).

The network learns the residual deformation on top of the rigid alignment.
"""

from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import AugmentConfig, PairAugmentation
from .preprocessing import ct_window_normalize, remove_bed


@dataclass
class DataConfig:
    dataset_dir: str = "data/PSMAReg"
    manifest: str = "data/rigid/manifest.csv"
    data_root: str = "."                       # manifest paths are relative to this
    val_fraction: float = 0.2                  # subject-level hold-out
    split_seed: int = 42
    train_on_all_subjects: bool = False        # also train on the held-out subjects
    ct_window: tuple[float, float] = (-300.0, 300.0)
    remove_bed: bool = True
    cache_dir: str | None = "data/cache/bed_removed"   # bed removal takes ~6 s per volume; cached
    augment: bool = True
    augmentation: AugmentConfig = field(default_factory=AugmentConfig)


def load_manifest(path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r.get("status", "ok") == "ok" and r.get("split", "training_paired") == "training_paired"]


def load_dataset_entries(dataset_dir) -> dict[str, dict]:
    with open(Path(dataset_dir) / "PSMAReg_dataset.json") as f:
        return {e["subject"]: e for e in json.load(f)["training_paired"]}


def split_subjects(subjects, val_fraction=0.2, seed=42) -> tuple[list[str], list[str]]:
    """Deterministic subject-level split (follow-ups of one subject share the baseline scan)."""
    subjects = sorted(set(subjects))
    random.Random(seed).shuffle(subjects)
    n_val = max(1, round(len(subjects) * val_fraction))
    return sorted(subjects[n_val:]), sorted(subjects[:n_val])


def _rel(path: str) -> str:
    return str(path).removeprefix("./")


def _save_atomic(path: Path, volume: np.ndarray, affine) -> None:
    """Write via a temp file + os.replace, so parallel workers never read a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp{os.getpid()}.{path.name}"
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), affine), str(tmp))
    os.replace(tmp, path)


class PSMARegPairDataset(Dataset):
    """(fixed = baseline, moving = rigidly aligned follow-up) CT pairs with organ labels.

    Sample keys: fixed_ct, moving_ct (1, D, H, W) float in [0, 1]; fixed_ct_label, moving_ct_label
    (1, D, H, W) int64; with `lesion_masks`, lesion_mask (baseline PET lesions) and
    moving_lesion_mask (follow-up PET lesions on the moving grid), float {0, 1}; subject, timepoint.
    """

    def __init__(self, rows, entries, cfg: DataConfig, lesion_masks=False, augment=False):
        self.rows, self.entries, self.cfg = rows, entries, cfg
        self.lesion_masks = lesion_masks
        self.augment = PairAugmentation(cfg.augmentation, lesion_masks) if augment else None
        self.dataset_dir, self.data_root = Path(cfg.dataset_dir), Path(cfg.data_root)

    def __len__(self):
        return len(self.rows)

    def _ct(self, path: Path, cache_key: Path) -> np.ndarray:
        cache = Path(self.cfg.cache_dir) / cache_key if (self.cfg.remove_bed and self.cfg.cache_dir) else None
        if cache is not None and cache.exists():
            return ct_window_normalize(nib.load(str(cache)).get_fdata(dtype=np.float32), self.cfg.ct_window)
        nii = nib.load(str(path))
        volume = nii.get_fdata(dtype=np.float32)
        if self.cfg.remove_bed:
            volume = remove_bed(volume)
            if cache is not None:
                _save_atomic(cache, volume, nii.affine)
        return ct_window_normalize(volume, self.cfg.ct_window)

    @staticmethod
    def _label(path: Path) -> np.ndarray:
        return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.int64)

    def __getitem__(self, idx):
        row = self.rows[idx]
        entry = self.entries[row["subject"]]
        t = lambda a: torch.from_numpy(a).unsqueeze(0)  # noqa: E731
        sample = {
            "moving_ct": t(self._ct(self.data_root / row["moved_ct"], Path("moving") / row["moved_ct"])),
            "fixed_ct": t(self._ct(self.dataset_dir / _rel(entry["Baseline CT"]),
                                   Path("fixed") / _rel(entry["Baseline CT"]))),
            "moving_ct_label": t(self._label(self.data_root / row["moved_ct_label"])),
            "fixed_ct_label": t(self._label(self.dataset_dir / _rel(entry["Baseline CT Label"]))),
            "subject": row["subject"],
            "timepoint": str(row["timepoint"]).zfill(2),
        }
        if self.lesion_masks:
            fixed_les = self._label(self.dataset_dir / _rel(entry["Baseline PET Label"]))
            moving_les = self._label(self.data_root / row["moved_pet_label"])
            sample["lesion_mask"] = t((fixed_les > 0).astype(np.float32))
            sample["moving_lesion_mask"] = t((moving_les > 0).astype(np.float32))
        if self.augment is not None:
            sample = self.augment(sample)
        return sample


def build_datasets(cfg: DataConfig, lesion_masks: bool = False):
    """(train, val) datasets. Only the training set is augmented; with train_on_all_subjects the
    validation subjects are also trained on, so validation scores are no longer held-out."""
    rows = load_manifest(cfg.manifest)
    entries = load_dataset_entries(cfg.dataset_dir)
    train_subj, val_subj = split_subjects((r["subject"] for r in rows), cfg.val_fraction, cfg.split_seed)
    train_rows = rows if cfg.train_on_all_subjects else [r for r in rows if r["subject"] in set(train_subj)]
    val_rows = [r for r in rows if r["subject"] in set(val_subj)]
    return (PSMARegPairDataset(train_rows, entries, cfg, lesion_masks, augment=cfg.augment),
            PSMARegPairDataset(val_rows, entries, cfg, lesion_masks, augment=False))
