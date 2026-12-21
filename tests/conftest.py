"""Shared fixtures: a tiny synthetic PSMAReg-like dataset folder."""

import csv
import json

import nibabel as nib
import numpy as np
import pytest

from psmareg.data import DataConfig

SHAPE = (32, 32, 48)   # divisible by 16 (coarsest pyramid level)
SUBJECTS = [f"PSMARegPSMA_{i:04d}" for i in range(10)]


def _nii(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))


@pytest.fixture
def data_cfg(tmp_path):
    rng = np.random.default_rng(0)
    entries, rows = [], []
    for s in SUBJECTS:
        for name in ("ct", "ct_label", "pet_label"):
            hu = rng.uniform(-1000, 1000, SHAPE).astype(np.float32)
            lab = rng.integers(0, 5, SHAPE).astype(np.float32)
            _nii(tmp_path / "ds" / f"{s}_{name}.nii.gz", hu if name == "ct" else lab)
            _nii(tmp_path / "rigid" / f"{s}_01_{name}.nii.gz", hu if name == "ct" else lab)
        entries.append({"subject": s, "Baseline CT": f"./{s}_ct.nii.gz", "Baseline CT Label": f"./{s}_ct_label.nii.gz",
                        "Baseline PET Label": f"./{s}_pet_label.nii.gz"})
        rows.append({"subject": s, "timepoint": "1", "moved_ct": f"rigid/{s}_01_ct.nii.gz",
                     "moved_ct_label": f"rigid/{s}_01_ct_label.nii.gz", "moved_pet_label": f"rigid/{s}_01_pet_label.nii.gz",
                     "split": "training_paired", "status": "ok"})
    (tmp_path / "ds" / "PSMAReg_dataset.json").write_text(json.dumps({"training_paired": entries}))
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return DataConfig(dataset_dir=str(tmp_path / "ds"), manifest=str(tmp_path / "manifest.csv"),
                      data_root=str(tmp_path), remove_bed=False, cache_dir=None)
