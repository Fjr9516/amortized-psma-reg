#!/usr/bin/env python3
"""Five official PSMAReg metrics of a model on the held-out training subjects.

    python scripts/eval/evaluate.py --model MODEL.pt --config configs/abl3_les1_fu.yaml \
        --scoring-dir /path/to/Learn2Reg26_PSMA/psmareg_scoring_program --out results.csv

Pairs: the held-out subjects of the config's subject split (80/20, seed 42: 29 subjects), one pair
per subject (baseline -> first follow-up, as in the challenge and our paper); --all-followups uses
every follow-up, --subjects picks subjects (from either split).

Field: the rigid transform saved by scripts/prepare/rigid_align.py, composed with the network's
residual field as in psmareg-register (total = residual + rigid sampled at the residual's
locations), at full resolution on the fixed grid. The network input is the stored rigidly moved CT, preprocessed as in training.

Metrics: the organizers' scoring program (not included here; clone
https://github.com/JHU-MedImage-Reg/Learn2Reg26_PSMA and pass its psmareg_scoring_program folder):
CT-label Dice and HD95 (TotalSegmentator labels), MTV and TLG percent errors (follow-up PET lesion
labels and PET), and percent non-diffeomorphic volume (NDV) inside the body, computed as in its
scoring.py. PET organ-group Dice is not computed: its labels are not available for training data.

Output: one CSV row per pair, and a summary (means; medians for MTV/TLG, as in our tables).
Needs antspyx (to read the rigid transforms): pip install -e ".[prepare]"
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from psmareg.config import load_config
from psmareg.data import PSMARegPairDataset, _rel, load_dataset_entries, load_manifest, split_subjects
from psmareg.model import load_pretrained
from psmareg.register import compose_fields, rigid_field_from_transform

METRICS = ["DSC", "HD95", "MTV Percent Error", "TLG Percent Error", "Percent NDV"]
MEDIAN_METRICS = {"MTV Percent Error", "TLG Percent Error"}


def import_scoring(scoring_dir: Path, dataset_dir: Path):
    """Import the organizers' scoring.py as a module. Its import-time code looks up the reference,
    prediction and output folders, so point them at the dataset and an empty temporary folder."""
    if not (scoring_dir / "scoring.py").exists():
        raise FileNotFoundError(f"{scoring_dir}/scoring.py not found; pass the psmareg_scoring_program folder")
    tmp = tempfile.mkdtemp(prefix="psmareg_scoring_")
    os.environ["CODABENCH_REF_DIR"] = str(dataset_dir)
    os.environ["CODABENCH_RES_DIR"] = tmp
    os.environ["CODABENCH_OUTPUT_DIR"] = tmp
    if not hasattr(np, "Inf"):          # its surface_distance package uses np.Inf (removed in NumPy 2)
        np.Inf = np.inf
    sys.path.insert(0, str(scoring_dir))
    import scoring  # noqa: E402
    return scoring


def select_rows(rows, cfg, subjects=None, all_followups=False):
    if subjects:   # full ids (PSMARegPSMA_0015) or numbers (0015), as in rigid_align.py
        wanted = set(subjects)
        rows = [r for r in rows if {r["subject"], r["subject"].split("_")[-1]} & wanted]
    else:
        _, held_out = split_subjects((r["subject"] for r in rows), cfg.val_fraction, cfg.split_seed)
        rows = [r for r in rows if r["subject"] in set(held_out)]
    rows = sorted(rows, key=lambda r: (r["subject"], int(r["timepoint"])))
    if not all_followups:
        first = {}
        for r in rows:
            first.setdefault(r["subject"], r)
        rows = list(first.values())
    return rows


def load(path: Path) -> np.ndarray:
    return nib.load(str(path)).get_fdata()


@torch.no_grad()
def score_pair(scoring, field, entry, tp, dataset_dir, device):
    """The per-subject computation of the organizers' scoring.py, on a full-resolution field."""
    get = lambda key: load(dataset_dir / _rel(entry[key]))  # noqa: E731
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)[None, None]  # noqa: E731
    warp = scoring.SpatialTransformer(size=tuple(field.shape[2:]), mode="nearest").to(device)

    fixed_label_nii = nib.load(str(dataset_dir / _rel(entry["Baseline CT Label"])))
    fixed_label = fixed_label_nii.get_fdata()
    moving_label = get(f"Follow-up {tp} CT Label")
    warped_label = torch.round(warp(t(moving_label), field))[0, 0].cpu().numpy()
    spacing = tuple(float(s) for s in fixed_label_nii.header.get_zooms()[:3])
    out = {
        "DSC": scoring.compute_average_ct_label_dice(fixed_label, moving_label, warped_label),
        "HD95": scoring.compute_average_ct_label_hd95(fixed_label, moving_label, warped_label, spacing),
    }

    lesions, pet = t(get(f"Follow-up {tp} PET Label")), t(get(f"Follow-up {tp} PET"))
    warped_lesions, warped_pet = warp(lesions, field), warp(pet, field)
    mtv_before = torch.count_nonzero(lesions > 0).item()
    mtv_after = torch.count_nonzero(warped_lesions > 0).item()
    tlg_before = torch.sum((lesions > 0).float() * pet).item()
    tlg_after = torch.sum((warped_lesions > 0).float() * warped_pet).item()
    out["MTV Percent Error"] = 100 * abs(mtv_after - mtv_before) / max(mtv_before, 1e-6)
    out["TLG Percent Error"] = 100 * abs(tlg_after - tlg_before) / max(tlg_before, 1e-6)

    disp = field[0].cpu().numpy()
    body = get("Baseline CT")[1:-1, 1:-1, 1:-1]
    body = (body - body.min()) / (body.max() - body.min() + 1e-8) > 0
    jac_dets = scoring.dd.calc_jac_dets(disp + scoring.dd.get_identity_grid(disp))
    _, _, non_diff_volume, _ = scoring.dd.calc_measurements(jac_dets, body)
    out["Percent NDV"] = float(non_diff_volume / np.sum(body) * 100)
    return out


def summarize(results):
    lines = []
    for m in METRICS:
        v = np.array([r[m] for r in results], dtype=float)
        v = v[np.isfinite(v)]
        stat, name = (np.median(v), "median") if m in MEDIAN_METRICS else (v.mean(), "mean")
        lines.append(f"  {m:18s} {name:6s} {stat:10.4f}   (mean {v.mean():.4f}, median {np.median(v):.4f}, n={v.size})")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="release file (.pt), training checkpoint (.ckpt), or hf://<user>/<repo>/<file>")
    p.add_argument("--config", required=True, help="training config (data paths and subject split)")
    p.add_argument("--scoring-dir", required=True, type=Path, help="the organizers' psmareg_scoring_program folder")
    p.add_argument("--out", type=Path, default=None, help="per-pair CSV")
    p.add_argument("--subjects", nargs="+", default=None,
                   help="evaluate these subjects (full id or number) instead of the held-out split")
    p.add_argument("--all-followups", action="store_true", help="every follow-up, not only the first")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("overrides", nargs="*", help="config overrides, e.g. data.manifest=...")
    args = p.parse_args(argv)
    if args.subjects:   # overrides given after --subjects end up in it; move them back
        args.overrides += [s for s in args.subjects if "=" in s]
        args.subjects = [s for s in args.subjects if "=" not in s] or None

    cfg = load_config(args.config, args.overrides).data
    dataset_dir, data_root = Path(cfg.dataset_dir), Path(cfg.data_root)
    scoring = import_scoring(args.scoring_dir.resolve(), dataset_dir.resolve())
    model = load_pretrained(args.model, args.device).eval()
    entries = load_dataset_entries(dataset_dir)
    rows = select_rows(load_manifest(cfg.manifest), cfg, args.subjects, args.all_followups)
    images = PSMARegPairDataset(rows, entries, cfg, augment=False)
    print(f"{len(rows)} pairs, model {args.model}, device {args.device}")

    import ants  # noqa: E402  (antspyx, needed by rigid_field_from_transform anyway)

    results = []
    for i, row in enumerate(rows):
        sample = images[i]
        fixed, moving = sample["fixed_ct"][None].to(args.device), sample["moving_ct"][None].to(args.device)
        with torch.no_grad():
            flow, _ = model(moving, fixed)
            spacing = nib.load(str(dataset_dir / _rel(entries[row["subject"]]["Baseline CT"]))).header.get_zooms()[:3]
            rigid = rigid_field_from_transform(ants.read_transform(str(data_root / row["transform"])),
                                               fixed.shape[2:], tuple(float(s) for s in spacing)).to(args.device)
            field = compose_fields(flow, rigid)   # as in psmareg-register
        tp = str(row["timepoint"]).zfill(2)
        metrics = score_pair(scoring, field, entries[row["subject"]], tp, dataset_dir, args.device)
        results.append({"subject": row["subject"], "timepoint": tp, **metrics})
        print(f"[{i + 1}/{len(rows)}] {row['subject']} {tp}: "
              + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()), flush=True)

    print("Summary:\n" + summarize(results))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["subject", "timepoint", *METRICS])
            w.writeheader()
            w.writerows(results)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
