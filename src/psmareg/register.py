"""Register a follow-up CT to a baseline CT: ANTs rigid + one DPWC forward pass.

    psmareg-register --model MODEL.pt FIXED_CT.nii.gz MOVING_CT.nii.gz OUTPUT_FIELD.nii.gz [--moved-ct MOVED.nii.gz]

Pipeline (follows our Learn2Reg 2026 test-phase container):
  1. remove the CT bed; ANTs Rigid registration on windowed, 2x-downsampled CTs;
  2. the rigid transform as a full-resolution voxel displacement field (computed at the search
     resolution, upsampled trilinearly); the windowed moving CT is warped with it;
  3. DPWC predicts the residual field between the rigidly warped moving CT and the fixed CT;
  4. total field = residual + rigid field sampled at the residual's locations (deformable after rigid),
     with the rigid field extended beyond the volume edge (border padding).
Output: displacement field in voxels, shape (3, D, H, W), on the fixed image grid (affine of the fixed
CT): moving image value at x + field(x) belongs at fixed voxel x. This is the PSMAReg submission
format. Inputs must be on the PSMAReg grid (192 x 192 x 288). PET is not used.

Needs antspyx: pip install -e ".[prepare]"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import zoom

from .model import DPWCRegistration, load_pretrained
from .preprocessing import ct_window_normalize, remove_bed

CT_WINDOW = (-300.0, 300.0)
DOWNSAMPLE = 2          # rigid search only


def _ants():
    try:
        import ants
    except ImportError as e:
        raise ImportError('psmareg-register needs antspyx: pip install -e ".[prepare]"') from e
    return ants


def _search_image(ants, ct_pre, spacing):
    low = zoom(ct_window_normalize(ct_pre, CT_WINDOW), zoom=(1.0 / DOWNSAMPLE,) * 3, order=1).astype(np.float32)
    image = ants.from_numpy(low)
    image.set_spacing(tuple(float(s) * DOWNSAMPLE for s in spacing))
    image.set_origin((0.0, 0.0, 0.0))
    image.set_direction(np.diag([-1.0, -1.0, 1.0]))
    return image


def _rigid_to_voxel_field(transform, ref_image, fullres_spacing) -> np.ndarray:
    """ANTs rigid transform -> voxel displacement (full-resolution voxel units) on the search grid,
    channel last."""
    params = np.asarray(transform.parameters, dtype=np.float32)
    center = np.asarray(transform.fixed_parameters, dtype=np.float32)[:3]
    matrix, translation = params[:9].reshape(3, 3), params[9:12]
    shape = tuple(int(v) for v in ref_image.shape)
    spacing_lr = np.asarray(ref_image.spacing, dtype=np.float32)
    direction = np.asarray(ref_image.direction, dtype=np.float32)
    origin = np.asarray(ref_image.origin, dtype=np.float32)
    grids = np.meshgrid(*[np.arange(s, dtype=np.float32) for s in shape], indexing="ij")
    index = np.stack(grids, axis=-1).reshape(-1, 3)
    physical = origin + (index * spacing_lr).dot(direction.T)
    moved = (physical - center).dot(matrix.T) + center + translation
    disp = (moved - physical).astype(np.float32)
    return (disp.dot(direction) / np.asarray(fullres_spacing, dtype=np.float32)).reshape(shape + (3,))


def rigid_field_from_transform(transform, shape, spacing) -> torch.Tensor:
    """Full-resolution voxel displacement field (1, 3, D, H, W) of an ANTs rigid transform estimated on
    our search grid (2x downsampled, synthetic frame): computed on the search grid, upsampled trilinearly."""
    ants = _ants()
    shape_lr = tuple(int(round(n / DOWNSAMPLE)) for n in shape)   # = scipy.ndimage.zoom output shape
    ref = ants.from_numpy(np.zeros(shape_lr, dtype=np.float32))
    ref.set_spacing(tuple(float(s) * DOWNSAMPLE for s in spacing))
    ref.set_origin((0.0, 0.0, 0.0))
    ref.set_direction(np.diag([-1.0, -1.0, 1.0]))
    field_lr = _rigid_to_voxel_field(transform, ref, spacing)
    field_lr = torch.from_numpy(np.moveaxis(field_lr, -1, 0)).unsqueeze(0)
    return F.interpolate(field_lr, size=tuple(shape), mode="trilinear", align_corners=False)


def rigid_field(fixed_pre, moving_pre, spacing, seed: int | None = 42) -> torch.Tensor:
    """Full-resolution rigid displacement field (1, 3, D, H, W) from bed-removed HU volumes.
    seed: fixed ANTs seed + one thread (reproducible); None = ANTs default (runs differ slightly)."""
    ants = _ants()
    if seed is not None:
        ants.config.set_ants_deterministic(True, seed)
    fixed_lr, moving_lr = _search_image(ants, fixed_pre, spacing), _search_image(ants, moving_pre, spacing)
    reg = ants.registration(fixed=fixed_lr, moving=moving_lr, type_of_transform="Rigid",
                            aff_metric="mattes", aff_sampling=64, verbose=False)
    return rigid_field_from_transform(ants.read_transform(reg["fwdtransforms"][0]), fixed_pre.shape, spacing)


def warp_volume(volume: torch.Tensor, field: torch.Tensor, mode: str = "bilinear",
                padding_mode: str = "zeros") -> torch.Tensor:
    """Sample volume (1, C, D, H, W) at identity + field (voxels); padding_mode as in grid_sample."""
    shape = volume.shape[2:]
    identity = torch.stack(torch.meshgrid(*[torch.arange(s, dtype=torch.float32, device=field.device)
                                            for s in shape], indexing="ij"))
    grid = identity.unsqueeze(0) + field
    grid = torch.stack([grid[:, i] * 2 / (s - 1) - 1 for i, s in enumerate(shape)], dim=-1)[..., [2, 1, 0]]
    return F.grid_sample(volume, grid, align_corners=True, mode=mode, padding_mode=padding_mode)


def compose_fields(residual: torch.Tensor, rigid: torch.Tensor) -> torch.Tensor:
    """Total field of the residual (deformable) transform applied after the rigid one:
    residual + rigid sampled at the residual's locations. Border padding: outside the volume the
    smooth rigid field is extended from its edge, so the total field has no jump at the field of view."""
    return residual + warp_volume(rigid, residual, padding_mode="border")


@torch.no_grad()
def register_pair(model: DPWCRegistration, fixed_ct: np.ndarray, moving_ct: np.ndarray, spacing,
                  seed: int | None = 42, timings: dict | None = None) -> torch.Tensor:
    """Total displacement field (1, 3, D, H, W), voxels, from raw HU volumes on the same grid."""
    timings = {} if timings is None else timings
    if tuple(fixed_ct.shape) != tuple(model.cfg.img_size) or fixed_ct.shape != moving_ct.shape:
        raise ValueError(f"inputs must both be {tuple(model.cfg.img_size)}, got {fixed_ct.shape} and {moving_ct.shape}")
    device = next(model.parameters()).device
    t = time.time()
    fixed_pre, moving_pre = remove_bed(fixed_ct), remove_bed(moving_ct)
    timings["bed_removal"] = time.time() - t

    t = time.time()
    rigid = rigid_field(fixed_pre, moving_pre, spacing, seed)
    timings["rigid"] = time.time() - t

    t = time.time()
    to_t = lambda a: torch.from_numpy(ct_window_normalize(a, CT_WINDOW))[None, None]  # noqa: E731
    moving_rigid = warp_volume(to_t(moving_pre), rigid)
    flow, _ = model(moving_rigid.to(device), to_t(fixed_pre).to(device))
    timings["network"] = time.time() - t

    t = time.time()
    total = compose_fields(flow, rigid.to(device))
    timings["compose"] = time.time() - t
    return total.cpu()


def save_field(path, field: torch.Tensor, reference: nib.Nifti1Image) -> None:
    spacing = reference.header.get_zooms()[:3]
    image = nib.Nifti1Image(field[0].numpy().astype(np.float32), reference.affine)
    image.header["pixdim"][1:4] = [float(s) for s in spacing]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(path))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("fixed_ct", help="baseline CT (NIfTI)")
    p.add_argument("moving_ct", help="follow-up CT (NIfTI), same grid as fixed_ct")
    p.add_argument("output", help="output displacement field (NIfTI, 3 x D x H x W, voxels)")
    p.add_argument("--model", required=True, help="release file (.pt), training checkpoint (.ckpt), or hf://<user>/<repo>/<file>")
    p.add_argument("--moved-ct", default=None, help="also save the moving CT warped onto the fixed grid (HU)")
    p.add_argument("--seed", type=int, default=42, help="ANTs seed; -1 = unseeded (as in the challenge container)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    t0 = time.time()
    model = load_pretrained(args.model, args.device)
    fixed_nii, moving_nii = nib.load(args.fixed_ct), nib.load(args.moving_ct)
    fixed, moving = fixed_nii.get_fdata(dtype=np.float32), moving_nii.get_fdata(dtype=np.float32)
    spacing = tuple(float(s) for s in fixed_nii.header.get_zooms()[:3])
    timings = {}
    field = register_pair(model, fixed, moving, spacing, None if args.seed < 0 else args.seed, timings)
    save_field(args.output, field, fixed_nii)
    if args.moved_ct:
        # shift by 1024 HU so that zero padding becomes air (-1024 HU) outside the follow-up field of view
        moved = warp_volume(torch.from_numpy(moving + 1024.0)[None, None], field) - 1024.0
        nib.save(nib.Nifti1Image(moved[0, 0].numpy(), fixed_nii.affine, fixed_nii.header), args.moved_ct)
    timings["total"] = time.time() - t0
    print(f"wrote {args.output}  ({', '.join(f'{k} {v:.1f}s' for k, v in timings.items())})")


if __name__ == "__main__":
    main()
