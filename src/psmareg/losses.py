"""Training losses.

- `LNCC`, `grad_loss` and `sparse_dice_loss` are adapted from MIR
  (https://github.com/junyuchen245/MIR, Apache License 2.0): image_similarity/NCC.py (NCC_fp16),
  deformation_regularizer/GlobalRegularizers.py (Grad3d), image_similarity/Dice.py
  (sparse_dice_from_int_labels). Changes: reduced to the 3D settings used here.
- `cycle_loss`, `jacobian_determinant` and `lesion_jacobian_loss` are ours.

All fields are voxel displacements of shape (B, 3, D, H, W); `warp(x, flow)` resamples x at
identity + flow (trilinear).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


class LNCC(nn.Module):
    """Negative squared local normalized cross-correlation over a cubic window."""

    def __init__(self, win: int = 9, eps: float = 1e-5):
        super().__init__()
        self.win, self.eps = win, eps

    def forward(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
        c = y_true.shape[1]
        filt = torch.ones(c, 1, *[self.win] * 3, device=y_true.device, dtype=y_true.dtype) / self.win ** 3
        conv = lambda x: F.conv3d(x, filt, padding=self.win // 2, groups=c)  # noqa: E731
        mu_x, mu_y = conv(y_true), conv(y_pred)
        sigma_x = conv(y_true * y_true) - mu_x.pow(2)
        sigma_y = conv(y_pred * y_pred) - mu_y.pow(2)
        sigma_xy = conv(y_true * y_pred) - mu_x * mu_y
        return -(sigma_xy.pow(2) / (sigma_x * sigma_y + self.eps)).mean()


def grad_loss(flow: torch.Tensor, penalty: str = "l2") -> torch.Tensor:
    """Mean finite-difference gradient penalty of a field (l1 or l2)."""
    diffs = [flow[:, :, 1:] - flow[:, :, :-1], flow[:, :, :, 1:] - flow[:, :, :, :-1],
             flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]]
    diffs = [d.abs() if penalty == "l1" else d.pow(2) for d in diffs]
    return sum(d.mean() for d in diffs) / 3.0


def _sample_classes(fixed_lab: torch.Tensor, num_classes: int, k: int, present_only: bool) -> list[int]:
    if present_only:
        pool = [c for c in torch.unique(fixed_lab).tolist() if c != 0] or list(range(num_classes))
    else:
        pool = list(range(1, num_classes))
    if len(pool) >= k:
        return random.sample(pool, k)
    extra = [c for c in range(1, num_classes) if c not in pool]
    return pool + extra[:k - len(pool)]


def sparse_dice_loss(moving_lab: torch.Tensor, fixed_lab: torch.Tensor, flow: torch.Tensor, warp,
                     num_classes: int, k: int = 16, present_only: bool = True) -> torch.Tensor:
    """1 - mean soft Dice over k classes sampled (without replacement, uniformly, no background)
    per step, so the full one-hot of all classes is never built. Moving labels are warped as
    k binary masks with trilinear interpolation, so the loss has a gradient w.r.t. flow."""
    idx = torch.tensor(_sample_classes(fixed_lab, num_classes, k, present_only), device=flow.device)
    k_hot = lambda lab: (lab.long() == idx.view(1, -1, 1, 1, 1)).float()  # noqa: E731  (B,1,..)->(B,k,..)
    src = warp(k_hot(moving_lab), flow).clamp(0, 1)
    tgt = k_hot(fixed_lab)
    inter = (src * tgt).sum(dim=(2, 3, 4))
    union = src.sum(dim=(2, 3, 4)) + tgt.sum(dim=(2, 3, 4))
    return 1 - (2 * inter / (union + 1e-5)).mean()


def cycle_loss(flow: torch.Tensor, bck_flow: torch.Tensor, warp) -> torch.Tensor:
    """Inverse consistency: both compositions of the forward and backward fields should be zero
    displacement. Mean squared residual (voxel^2), averaged over the two directions."""
    fwd = flow + warp(bck_flow, flow)
    bck = bck_flow + warp(flow, bck_flow)
    return 0.5 * (fwd.pow(2).mean() + bck.pow(2).mean())


def jacobian_determinant(flow: torch.Tensor) -> torch.Tensor:
    """det(I + grad u) with central differences; (B, 3, D, H, W) -> (B, D, H, W)."""
    grid = torch.meshgrid(*[torch.arange(s, device=flow.device, dtype=flow.dtype) for s in flow.shape[2:]],
                          indexing="ij")
    coords = flow + torch.stack(grid).unsqueeze(0)
    (a0, a1, a2), (b0, b1, b2), (c0, c1, c2) = [torch.gradient(coords[:, i], dim=(1, 2, 3)) for i in range(3)]
    return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)


def lesion_jacobian_loss(flow: torch.Tensor, lesion_mask: torch.Tensor) -> torch.Tensor:
    """Mean (det J - 1)^2 inside the lesion mask (B, 1, D, H, W): penalizes local volume change at
    lesions, which the MTV/TLG metrics measure, while allowing rigid-like lesion motion. Zero (still
    attached to the graph) when the mask is empty."""
    mask = lesion_mask.squeeze(1) > 0
    if not bool(mask.any()):
        return flow.sum() * 0.0
    return (jacobian_determinant(flow)[mask] - 1.0).pow(2).mean()


def negative_jacobian_fraction(flow: torch.Tensor) -> torch.Tensor:
    """Fraction of voxels with det J <= 0 (a cheap training-time proxy for the NDV metric)."""
    with torch.no_grad():
        return (jacobian_determinant(flow) <= 0).float().mean()


@dataclass
class LossConfig:
    """Loss weights and settings. The defaults are those of the released models."""

    ncc_win: int = 9
    lambda_ncc: float = 1.0
    lambda_dice: float = 1.0
    dice_k: int = 16
    dice_present_only: bool = True
    num_classes: int = 118
    lambda_grad: float = 1.0
    grad_penalty: str = "l2"
    lambda_cycle: float = 0.01                 # needs a bidirectional model; 0 = off
    lambda_lesion: float = 1.0                 # 0 = off
    lesion_mask: str = "followup"              # "followup" (follow-up lesions warped by flow) or "baseline"
    lesion_followup_threshold: float = 0.1


class RegistrationLoss(nn.Module):
    """Total training loss. forward(...) -> (total, dict of the unweighted terms for logging)."""

    def __init__(self, cfg: LossConfig, warp: nn.Module):
        super().__init__()
        if cfg.lesion_mask not in ("baseline", "followup"):
            raise ValueError(f"lesion_mask must be 'baseline' or 'followup', got {cfg.lesion_mask!r}")
        self.cfg, self.warp, self.ncc = cfg, warp, LNCC(cfg.ncc_win)

    def forward(self, moving, fixed, moving_lab, fixed_lab, flow, bck_flow=None,
                lesion_mask=None, moving_lesion_mask=None):
        c = self.cfg
        moved = self.warp(moving, flow)
        terms = {"ncc": self.ncc(fixed, moved),
                 "dice": sparse_dice_loss(moving_lab, fixed_lab, flow, self.warp, c.num_classes, c.dice_k,
                                          c.dice_present_only),
                 "grad": grad_loss(flow, c.grad_penalty)}
        total = c.lambda_ncc * terms["ncc"] + c.lambda_dice * terms["dice"] + c.lambda_grad * terms["grad"]
        if c.lambda_cycle > 0:
            if bck_flow is None:
                raise ValueError("lambda_cycle > 0 needs the backward field (bidirectional model)")
            terms["cycle"] = cycle_loss(flow, bck_flow, self.warp)
            total = total + c.lambda_cycle * terms["cycle"]
        if c.lambda_lesion > 0:
            if c.lesion_mask == "followup":
                with torch.no_grad():
                    mask = (self.warp(moving_lesion_mask, flow) > c.lesion_followup_threshold).float()
            else:
                mask = lesion_mask
            terms["lesion"] = lesion_jacobian_loss(flow, mask)
            total = total + c.lambda_lesion * terms["lesion"]
        terms["neg_jac_fraction"] = negative_jacobian_fraction(flow)
        return total, terms
