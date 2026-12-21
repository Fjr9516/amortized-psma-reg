#!/usr/bin/env python3
"""Rigidly align every follow-up scan to its baseline scan (ANTs) and write the training manifest.

For each (baseline, follow-up t) pair in the chosen splits of PSMAReg_dataset.json:
  1. ANTs Rigid registration of the follow-up CT to the baseline CT, estimated on bed-removed,
     windowed ([-300, 300] HU), 2x-downsampled CTs (faster, same accuracy as full resolution), with a
     fixed random seed and one thread per pair (otherwise ANTs runs differ by up to ~0.6 mm);
  2. the transform is applied at full resolution on the baseline grid to the follow-up CT
     (linear, air = -1024 HU outside the follow-up field of view), PET (linear) and CT/PET labels
     (nearest);
  3. outputs go to <out-dir>/<split>/<subject>/<subject_id>_00_<subject_id>_<t>_{moved_ct,
     moved_ct_label,moved_pet,moved_pet_label}.nii.gz plus the transform (_rigid.mat).
<out-dir>/manifest.csv lists one row per pair (paths relative to --data-root), read by
psmareg.data. Rigid rather than affine: scans of the same patient should not be scaled, and
affine search stretched pairs with very different fields of view.

Needs antspyx: pip install -e ".[prepare]"

    python scripts/prepare/rigid_align.py --dataset-dir data/PSMAReg --out-dir data/rigid [--workers 4]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")   # parallelism is one process per pair

import ants  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import zoom  # noqa: E402

from psmareg.preprocessing import ct_window_normalize, remove_bed  # noqa: E402

CT_FILL_HU = -1024.0          # air outside the follow-up field of view
FOLLOWUP_CT = re.compile(r"^Follow-up (\d+) CT$")


def ants_image(volume, spacing, factor=1):
    """ANTs image in a fixed synthetic frame (origin 0, direction diag(-1, -1, 1)), the same for
    the registration and the full-resolution resampling, so the transform applies to both."""
    image = ants.from_numpy(np.asarray(volume, dtype=np.float32))
    image.set_spacing(tuple(float(s) * factor for s in spacing))
    image.set_origin((0.0, 0.0, 0.0))
    image.set_direction(np.diag([-1.0, -1.0, 1.0]))
    return image


def search_image(ct, spacing, factor, window):
    pre = ct_window_normalize(remove_bed(ct), window)
    if factor != 1:
        pre = zoom(pre, zoom=(1.0 / factor,) * 3, order=1).astype(np.float32)
    return ants_image(pre, spacing, factor)


def resolve(dataset_dir: Path, rel: str) -> Path:
    return dataset_dir / str(rel).removeprefix("./")


def align_pair(job):
    args, split, entry, tp = job
    subject = entry["subject"]
    sid = subject.split("_")[-1]
    tag = f"{sid}_00_{sid}_{tp}"
    out = args.out_dir / split / subject
    moved_ct_path = out / f"{tag}_moved_ct.nii.gz"
    rel = lambda p: os.path.relpath(p, args.data_root)  # noqa: E731
    row = {"split": split, "subject": subject, "subject_id": sid, "timepoint": tp}
    if moved_ct_path.exists() and not args.overwrite:
        return {**row, "status": "exists"}

    ants.config.set_ants_deterministic(True, args.seed)   # fixed seed, one ITK thread
    t0 = time.time()
    fixed_nii = nib.load(str(resolve(args.dataset_dir, entry["Baseline CT"])))
    moving_nii = nib.load(str(resolve(args.dataset_dir, entry[f"Follow-up {tp} CT"])))
    fixed_ct, moving_ct = fixed_nii.get_fdata(dtype=np.float32), moving_nii.get_fdata(dtype=np.float32)
    spacing = tuple(float(s) for s in fixed_nii.header.get_zooms()[:3])

    reg = ants.registration(
        fixed=search_image(fixed_ct, spacing, args.downsample, args.ct_window),
        moving=search_image(moving_ct, spacing, args.downsample, args.ct_window),
        type_of_transform="Rigid", aff_metric="mattes", aff_sampling=64, verbose=False,
    )
    transform = reg["fwdtransforms"][0]
    fixed_full = ants_image(fixed_ct, spacing)
    out.mkdir(parents=True, exist_ok=True)

    def apply(volume, path, interp, dtype, fill=0.0):
        moved = ants.apply_transforms(fixed=fixed_full, moving=ants_image(volume, spacing),
                                      transformlist=[transform], interpolator=interp, defaultvalue=fill)
        nib.save(nib.Nifti1Image(moved.numpy().astype(dtype), fixed_nii.affine, fixed_nii.header), str(path))
        return rel(path)

    row["moved_ct"] = apply(moving_ct, moved_ct_path, "linear", np.float32, CT_FILL_HU)
    for key, name, interp, dtype in ((f"Follow-up {tp} PET", "moved_pet", "linear", np.float32),
                                     (f"Follow-up {tp} CT Label", "moved_ct_label", "nearestNeighbor", np.int16),
                                     (f"Follow-up {tp} PET Label", "moved_pet_label", "nearestNeighbor", np.int16)):
        if key in entry:
            vol = nib.load(str(resolve(args.dataset_dir, entry[key]))).get_fdata(dtype=np.float32)
            row[name] = apply(vol, out / f"{tag}_{name}.nii.gz", interp, dtype)
    mat = out / f"{tag}_rigid.mat"
    ants.write_transform(ants.read_transform(transform), str(mat))
    row.update(transform=rel(mat), status="ok", seconds=round(time.time() - t0, 1))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, required=True, help="folder with PSMAReg_dataset.json")
    p.add_argument("--out-dir", type=Path, default=Path("data/rigid"))
    p.add_argument("--data-root", type=Path, default=Path("."), help="manifest paths are relative to this")
    p.add_argument("--splits", nargs="+", default=["training_paired"],
                   choices=["training_paired", "validation_paired"])
    p.add_argument("--subjects", nargs="*", default=None, help="only these subjects (full id or number)")
    p.add_argument("--downsample", type=int, default=2, help="downsampling of the registration search only")
    p.add_argument("--ct-window", nargs=2, type=float, default=[-300.0, 300.0])
    p.add_argument("--seed", type=int, default=42, help="ANTs random seed (metric sampling); fixed for reproducibility")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    dataset = json.loads((args.dataset_dir / "PSMAReg_dataset.json").read_text())
    jobs = []
    for split in args.splits:
        for entry in dataset.get(split, []):
            if args.subjects and not {entry["subject"], entry["subject"].split("_")[-1]} & set(args.subjects):
                continue
            jobs += [(args, split, entry, m.group(1)) for k in sorted(entry) if (m := FOLLOWUP_CT.match(k))]
    print(f"{len(jobs)} pairs -> {args.out_dir}", flush=True)

    rows = []
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap(align_pair, jobs), 1):
            rows.append(row)
            print(f"[{i}/{len(jobs)}] {row['subject']} t{row['timepoint']}: {row['status']}", flush=True)

    manifest = args.out_dir / "manifest.csv"
    old = {}
    if manifest.exists():   # keep rows of pairs not redone in this call
        with manifest.open(newline="") as f:
            old = {(r["subject"], r["timepoint"]): r for r in csv.DictReader(f)}
    for r in rows:
        if r["status"] == "ok" or (r["subject"], r["timepoint"]) not in old:
            old[(r["subject"], r["timepoint"])] = r
    fields = ["split", "subject", "subject_id", "timepoint", "status", "moved_ct", "moved_ct_label",
              "moved_pet", "moved_pet_label", "transform", "seconds"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(old.values(), key=lambda r: (r["split"], r["subject"], r["timepoint"])))
    print("wrote", manifest)


if __name__ == "__main__":
    main()
