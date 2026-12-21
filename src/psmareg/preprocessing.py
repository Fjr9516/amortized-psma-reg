"""CT preprocessing: bed removal and intensity windowing.

`remove_bed` and its helpers are copied unchanged from the official PSMAReg ConvexAdam baseline
(Learn2Reg26_PSMA, convexadam_psmareg_baseline/estimate_displacements.py, Junyu Chen, MIT License).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def ct_window_normalize(volume: np.ndarray, window=(-300.0, 300.0)) -> np.ndarray:
    """Clip HU to `window` and rescale to [0, 1]; non-finite voxels become 0."""
    lo, hi = float(window[0]), float(window[1])
    if hi <= lo:
        raise ValueError(f"Invalid CT window: {window}")
    volume = np.asarray(volume, dtype=np.float32)
    out = (np.clip(volume, lo, hi) - lo) / (hi - lo)
    out[~np.isfinite(volume)] = 0.0
    return out.astype(np.float32)


def get_largest_cc(segmentation):
    labels, num_labels = ndimage.label(segmentation)
    if num_labels == 0:
        return np.zeros_like(segmentation, dtype=bool)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(np.argmax(counts))


def slice_center_mask(shape):
    center_mask = np.zeros(shape, dtype=bool)
    x0 = int(round(shape[0] * 0.2))
    x1 = int(round(shape[0] * 0.8))
    y0 = int(round(shape[1] * 0.2))
    y1 = int(round(shape[1] * 0.8))
    center_mask[x0:x1, y0:y1] = True
    return center_mask


def slice_border_hits(component):
    return int(component[0, :].sum() + component[-1, :].sum() + component[:, 0].sum() + component[:, -1].sum())


def component_extent(coords):
    return coords.max(axis=0) - coords.min(axis=0) + 1


def select_body_components(mask2d, center_mask, prev_support):
    labels, num_labels = ndimage.label(mask2d)
    if num_labels == 0:
        return np.zeros_like(mask2d, dtype=bool)
    selected = np.zeros_like(mask2d, dtype=bool)
    support = None if prev_support is None else ndimage.binary_dilation(prev_support, structure=np.ones((9, 9), dtype=bool))
    fallback_component = np.zeros_like(mask2d, dtype=bool)
    fallback_score = -np.inf
    for label_idx in range(1, num_labels + 1):
        component = labels == label_idx
        coords = np.argwhere(component)
        area = int(coords.shape[0])
        if area < 64:
            continue
        extent = component_extent(coords)
        if int(extent.min()) < 6:
            continue
        center_hits = int(np.logical_and(component, center_mask).sum())
        border_hits = slice_border_hits(component)
        overlap_hits = 0 if support is None else int(np.logical_and(component, support).sum())
        score = float(area + 4 * center_hits + 8 * extent.min() + 6 * overlap_hits - 3 * border_hits)
        if support is not None and overlap_hits > 0:
            selected |= component
            continue
        if center_hits > 0 and border_hits < int(0.35 * max(area, 1)):
            selected |= component
            continue
        if score > fallback_score:
            fallback_score = score
            fallback_component = component
    if selected.sum() == 0:
        selected = fallback_component
    return selected


def remove_bed(img):
    """Replace everything outside the tracked body (table, air) with the 0.5th HU percentile."""
    img = np.asarray(img, dtype=np.float32).copy()
    body_candidate = img >= -700
    body_candidate = ndimage.binary_opening(body_candidate, structure=np.ones((3, 3, 3), dtype=bool))
    tracked_mask = np.zeros_like(body_candidate, dtype=bool)
    center_mask = slice_center_mask(body_candidate.shape[:2])
    mid_slice = body_candidate.shape[2] // 2
    prev_support = None
    for z_idx in range(mid_slice, -1, -1):
        current = select_body_components(body_candidate[:, :, z_idx], center_mask, prev_support)
        tracked_mask[:, :, z_idx] = current
        if current.any():
            prev_support = current
    prev_support = None
    for z_idx in range(mid_slice + 1, body_candidate.shape[2]):
        current = select_body_components(body_candidate[:, :, z_idx], center_mask, prev_support)
        tracked_mask[:, :, z_idx] = current
        if current.any():
            prev_support = current
    if tracked_mask.sum() == 0:
        tracked_mask = get_largest_cc(body_candidate)
    else:
        tracked_mask = ndimage.binary_fill_holes(tracked_mask)
        tracked_mask = get_largest_cc(tracked_mask)
    tracked_mask = ndimage.binary_closing(tracked_mask, structure=np.ones((5, 5, 3), dtype=bool))
    tracked_mask = ndimage.binary_fill_holes(tracked_mask)
    tracked_mask = ndimage.binary_dilation(tracked_mask, structure=np.ones((3, 3, 3), dtype=bool))
    img[tracked_mask == 0] = np.percentile(img, 0.5)
    return img
