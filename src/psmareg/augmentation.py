"""Training-time geometric augmentation of a (fixed, moving) pair, applied in this order:

1. `RandBodyTruncated`: zero a z-margin at one end of ONE image (and its labels), simulating the
   field-of-view differences between baseline and follow-up scans.
2. A shared `RandAffined` (rotation + translation) applied identically to all images and labels:
   pose variation that keeps the pair's correspondence.
3. `RandElasticOneSided`: elastic deformation of ONE image (and its labels): new non-rigid
   correspondence the network must register.

Images use bilinear and labels/masks nearest interpolation. Keys of a sample: fixed_ct,
fixed_ct_label, moving_ct, moving_ct_label and, if loaded, lesion_mask (fixed side) and
moving_lesion_mask. As in training, elastic deformation of the fixed side does not warp
lesion_mask.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from monai.transforms import Rand3DElasticd, RandAffined
from monai.transforms.transform import RandomizableTransform

TRAIN_GRID_SPACING_MM = (2.7344, 2.7344, 3.27)   # voxel spacing of the PSMAReg CT grid


@dataclass
class AugmentConfig:
    """Probabilities and ranges. The defaults are those of the released models."""

    truncate_prob: float = 0.75
    truncate_margin_mm_range: tuple[float, float] = (10.0, 90.0)
    affine_prob: float = 0.5
    rotate_range_deg: tuple[float, float, float] = (1.71, 2.08, 3.56)
    translate_range_mm: tuple[float, float, float] = (15.6, 42.5, 50.1)
    elastic_prob: float = 0.3
    elastic_sigma_range: tuple[float, float] = (8.0, 12.0)            # voxels
    elastic_magnitude_range: tuple[float, float] = (50.0, 150.0)      # voxels


class RandBodyTruncated(RandomizableTransform):
    """Zero a margin (mm) at the low or high z end of the fixed or the moving CT, its label and its
    lesion mask. CT is filled with 0, which is air after windowing."""

    def __init__(self, prob=0.75, margin_mm_range=(10.0, 90.0), spacing_z=TRAIN_GRID_SPACING_MM[2]):
        RandomizableTransform.__init__(self, prob)
        self.margin_mm_range = margin_mm_range
        self.spacing_z = spacing_z

    def randomize(self, data=None):
        super().randomize(data)
        self._side = self.R.choice(("fixed", "moving"))
        self._end = self.R.choice(("low", "high"))
        self._margin_mm = self.R.uniform(*self.margin_mm_range)

    def __call__(self, data):
        d = dict(data)
        self.randomize()
        if not self._do_transform:
            return d
        z = d[f"{self._side}_ct"].shape[-1]
        k = min(int(round(self._margin_mm / self.spacing_z)), z - 1)
        if k <= 0:
            return d
        z_slice = slice(0, k) if self._end == "low" else slice(z - k, z)
        mask_key = "lesion_mask" if self._side == "fixed" else "moving_lesion_mask"
        for key, fill in ((f"{self._side}_ct", 0.0), (f"{self._side}_ct_label", 0), (mask_key, 0.0)):
            if key in d:
                d[key] = d[key].clone()
                d[key][..., z_slice] = fill
        return d


class RandElasticOneSided(RandomizableTransform):
    """Elastic deformation of the fixed or the moving side only (chosen at random)."""

    def __init__(self, prob=0.3, sigma_range=(8.0, 12.0), magnitude_range=(50.0, 150.0),
                 include_moving_lesion_mask=False):
        RandomizableTransform.__init__(self, prob)
        extra = {"fixed": [], "moving": ["moving_lesion_mask"] if include_moving_lesion_mask else []}
        self._elastic = {
            side: Rand3DElasticd(
                keys=[f"{side}_ct", f"{side}_ct_label"] + extra[side],
                mode=["bilinear", "nearest"] + ["nearest"] * len(extra[side]),
                sigma_range=sigma_range, magnitude_range=magnitude_range, prob=1.0, padding_mode="zeros",
            )
            for side in ("fixed", "moving")
        }

    def randomize(self, data=None):
        super().randomize(data)
        self._side = self.R.choice(("fixed", "moving"))

    def __call__(self, data):
        d = dict(data)
        self.randomize()
        if not self._do_transform:
            return d
        return self._elastic[self._side](d)


class PairAugmentation:
    """truncate -> shared affine -> one-sided elastic; returns plain tensors with the input dtypes."""

    def __init__(self, cfg: AugmentConfig, lesion_masks: bool = False, spacing=TRAIN_GRID_SPACING_MM):
        keys = ["fixed_ct", "fixed_ct_label", "moving_ct", "moving_ct_label"]
        modes = ["bilinear", "nearest", "bilinear", "nearest"]
        if lesion_masks:
            keys += ["lesion_mask", "moving_lesion_mask"]
            modes += ["nearest", "nearest"]
        self.truncate = RandBodyTruncated(cfg.truncate_prob, cfg.truncate_margin_mm_range, spacing[2])
        self.affine = RandAffined(
            keys=keys, mode=modes, prob=cfg.affine_prob, padding_mode="zeros",
            rotate_range=tuple(float(r) * (np.pi / 180.0) for r in cfg.rotate_range_deg),
            translate_range=tuple(mm / sp for mm, sp in zip(cfg.translate_range_mm, spacing)),   # voxels
        )
        self.elastic = RandElasticOneSided(cfg.elastic_prob, cfg.elastic_sigma_range, cfg.elastic_magnitude_range,
                                           include_moving_lesion_mask=lesion_masks)

    def __call__(self, sample: dict) -> dict:
        d = self.elastic(self.affine(self.truncate(sample)))
        plain = lambda x: x.as_tensor() if hasattr(x, "as_tensor") else x  # noqa: E731  (MONAI MetaTensor)
        for key in ("fixed_ct", "moving_ct", "lesion_mask", "moving_lesion_mask"):
            if key in d:
                d[key] = plain(d[key]).float()
        for key in ("fixed_ct_label", "moving_ct_label"):
            d[key] = plain(d[key]).round().long()
        return d
