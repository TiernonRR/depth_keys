"""Selective recovery of local surface height on the 100 Hz Helios rig.

Input frames are background-subtracted, undistorted positive millimeters.
Pixels and thresholds were validated at 640 x 480. A finite estimate can
still require review. Only review_bits == 0 may enter automatic fusion.
"""

import warnings

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BAD_XY, SPARSE, UNSEEN, GAP, THIN, DISAGREE, IMPLANT, AMBIGUOUS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
)
FLAG_KEY = (
    "1 weak XY, 2 sparse fit, 4 persistent or limited support, 8 gap or edge, "
    "16 affected head or thin feature, 32 unstable, 64 implant, 128 ambiguous elevation"
)
THIN_NODES = {"snout", "left_ear", "right_ear", "tail_tip", "tail_middle"}
RADIUS = 14
SIDE = 2 * RADIUS + 1
BATCH = 64


def _crop(image, xy):
    """Center the patch on the nearest pixel. Zero padding is missing data."""
    h, w = image.shape
    x, y = (
        np.rint(np.nan_to_num(xy, nan=-SIDE).clip(-SIDE, max(w, h) + SIDE))
        .astype(int)
        .T
    )
    d = np.arange(-RADIUS, RADIUS + 1)
    u, v = x[:, None] + d, y[:, None] + d
    inside = ((u >= 0) & (u < w))[:, None, :] & ((v >= 0) & (v < h))[:, :, None]
    patches = image[v.clip(0, h - 1)[:, :, None], u.clip(0, w - 1)[:, None, :]]
    return np.where(inside, patches, 0)


def _median(pixels, mask):
    """Masked row medians. Sorting uint8 keeps empty patches inexpensive."""
    rows = np.where(mask, pixels, 255).reshape(len(pixels), -1)
    rows.sort(axis=1)
    n = mask.sum((1, 2))
    i = np.arange(len(rows))
    lo = rows[i, (n - 1) // 2].astype(np.float32)
    hi = rows[i, n // 2]
    return np.where(n, (lo + hi) / 2, np.nan)


def _flanks(patches):
    """Exclude bright pixels and a two-pixel fringe, preserving broad elevations."""
    broad = ((patches >= 55) & (patches <= 105)).mean((1, 2)) > 0.49
    cap = np.where(broad, 105, 65)[:, None, None]
    bright = (patches >= cap).astype(np.uint8)
    # Stack with a blank margin to stop dilation crossing between patches.
    padded = np.pad(bright, ((0, 0), (2, 2), (0, 0))).reshape(-1, SIDE)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(padded, kernel).reshape(len(bright), -1, SIDE)[:, 2:-2]
    return (patches >= 5) & (mask == 0)


def _quadratic(patches, flank):
    """Regularized quadratic fit, reweighted three times to suppress outliers."""
    y, x = (
        np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1].astype(np.float32) / RADIUS
    )
    r2 = x * x + y * y
    design = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1).reshape(
        -1, 6
    )
    valid = flank & (r2 < 1.09)
    base = _median(patches, valid)
    weight = np.exp(-1.4 * r2).reshape(1, -1) * valid.reshape(len(valid), -1)
    z = (
        patches.reshape(len(patches), -1).astype(np.float32)
        - np.nan_to_num(base)[:, None]
    )
    residual = z
    penalty = np.diag(np.array([0.001, 0.45, 0.45, 1.0, 1.0, 1.0], np.float32))
    for scale in (15, 10, 7):
        w = weight / (1 + (residual / scale) ** 2) ** 2
        lhs = design.T[None] @ (w[:, :, None] * design) + penalty
        rhs = ((w * z) @ design)[:, :, None]
        beta = np.linalg.solve(lhs, rhs)
        residual = z - (design[None] @ beta)[:, :, 0]
    estimate = base + np.clip(beta[:, 0, 0], -18, 18)
    return np.where(valid.sum((1, 2)) >= 12, estimate, np.nan)


def _spatial(patches, method):
    """Use a 3 x 3 median unless a narrow high return or a hole triggers recovery."""
    core = patches[:, 13:16, 13:16]
    height = _median(core, (core >= 4) & (core <= 135))
    peak = patches[:, 11:18, 11:18].max((1, 2))
    # Order statistics at 25, 70, 90 and 98 percent of the 29 x 29 patch,
    # including zeros. Broad, fairly level raised surfaces pass through.
    ranks = [210, 588, 756, 823]
    q25, q70, q90, q98 = np.partition(patches.reshape(len(patches), -1), ranks, axis=1)[
        :, ranks
    ].T.astype(np.float32)
    plateau = (q70 >= 55) & (q98 <= 110) & (q98 - q90 <= 14)
    hit = ((peak >= 65) & ~plateau) | ~np.isfinite(height)
    bits = np.zeros(len(patches), np.uint8)
    if hit.any():
        affected = patches[hit]
        keep = _flanks(affected)
        support = keep.sum((1, 2))
        value = (
            _quadratic(affected, keep)
            if method == "quadratic"
            else _median(affected, keep)
        )
        weak = (support < 12) | ~np.isfinite(value)
        if weak.any():
            # Only available to adjacent windows. Never publish this fallback.
            nearby = affected[weak]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "All-NaN slice encountered")
                value[weak] = np.nanquantile(
                    np.where((nearby >= 4) & (nearby <= 110), nearby, np.nan),
                    0.35,
                    axis=(1, 2),
                )
        height[hit] = value
        bits[hit] = (weak * SPARSE) | ((support < 60) * UNSEEN)
    return height, hit, bits, peak >= 55, q25, q70


def _window(patches, tracks, shape, thin, marked, method):
    """Evaluate all complete five-frame neighborhoods in one batch."""
    v, t, k = tracks.shape[:3]
    spatial = _spatial(patches.reshape(-1, SIDE, SIDE), method)
    z, hit, bits, bright, q25, q70 = [a.reshape(v, t, k) for a in spatial]
    z[marked] = np.nan
    windows = sliding_window_view(z, 5, axis=1)
    center = np.s_[:, 2:-2]
    values = z[center].copy()
    flags = bits[center].copy()
    suspect = hit[center]
    # Only suspect centers are temporally filtered. Clear, short peaks survive.
    if suspect.any():
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice encountered")
            values[suspect] = np.nanmedian(windows[suspect], axis=-1)
    flags[~np.isfinite(values) & ~marked[center]] |= SPARSE
    flags[sliding_window_view(hit | marked, 5, axis=1).all(-1)] |= UNSEEN
    flags[suspect & thin] |= THIN
    flags[marked[center]] |= IMPLANT
    flags[
        (~suspect & bright[center] & ((values > q25[center] + 12) | (values >= 65)))
        | (suspect & (q70[center] >= 55) & (values < 30))
    ] |= AMBIGUOUS
    span = np.max(np.where(np.isfinite(windows), windows, -np.inf), axis=-1) - np.min(
        np.where(np.isfinite(windows), windows, np.inf), axis=-1
    )
    flags[(suspect | bright[center]) & (span > 18)] |= DISAGREE

    x, y, p = np.moveaxis(tracks, -1, 0)
    h, w = shape
    valid = (
        (x >= RADIUS)
        & (x <= w - 1 - RADIUS)
        & (y >= RADIUS)
        & (y <= h - 1 - RADIUS)
        & np.isfinite(tracks).all(-1)
        & (p >= 0.22)
    )
    steps = np.linalg.norm(np.diff(tracks[..., :2], axis=1), axis=-1)
    good = (
        sliding_window_view(valid, 5, axis=1).all(-1)
        & (p[center] >= 0.4)
        & (sliding_window_view(steps, 4, axis=1).max(-1) <= 18)
    )
    flags[~good] |= BAD_XY
    values[(flags & (BAD_XY | SPARSE | IMPLANT)) != 0] = np.nan
    return values, suspect, flags


def recover_heights(
    frames, tracks, time_s, frame_ids, node_names, *, method="quadratic", implant=None
):
    """Return local height, suspect and review bits, each V x T x K.

    frames yields one tuple of V uint8 images per time. tracks has shape
    V x T x K x 3 (u, v, score), frame_ids is V x T, time_s is T. Optional
    implant is a Boolean V x T x K mask. Do not combine different sessions.
    No interpolation across missing acquisitions or the two end frames.
    """
    tracks, time_s, ids = map(np.asarray, (tracks, time_s, frame_ids))
    if (
        tracks.ndim != 4
        or tracks.shape[-1] != 3
        or method not in ("quadratic", "median")
    ):
        raise ValueError("Use V x T x K x 3 tracks and quadratic or median recovery")
    v, n, k = tracks.shape[:3]
    marked = np.zeros((v, n, k), bool) if implant is None else np.asarray(implant)
    if (
        not v
        or n < 5
        or not k
        or k != len(node_names)
        or k != len(set(node_names))
        or time_s.shape != (n,)
        or ids.shape != (v, n)
        or ids.dtype.kind not in "iu"
        or not np.isfinite(time_s).all()
        or marked.dtype != bool
        or marked.shape != (v, n, k)
    ):
        raise ValueError(
            "Need at least five frames with aligned timestamps, IDs, nodes and mask"
        )
    thin = np.array([name in THIN_NODES for name in node_names])
    dt = np.diff(time_s)
    contiguous = (dt > 0.005) & (dt < 0.015) & (np.diff(ids, axis=1) == 1).all(0)
    complete = sliding_window_view(contiguous, 4).all(-1)
    height = np.full((v, n, k), np.nan, np.float32)
    suspect = np.zeros((v, n, k), bool)
    flags = np.full((v, n, k), GAP, np.uint8)
    stream = iter(frames)
    shape = None
    # Carry four small patch rows across blocks. Never buffer a video.
    patches = np.empty((v, BATCH + 4, k, SIDE, SIDE), np.uint8)
    for start in range(0, n - 4, BATCH):
        end = min(n, start + BATCH + 4)
        for t in range(start + (4 if start else 0), end):
            images = next(stream, None)
            if images is None or len(images) != v:
                raise ValueError("Missing video frame or camera")
            shape = shape or images[0].shape
            for i, image in enumerate(images):
                if len(shape) != 2 or image.dtype != np.uint8 or image.shape != shape:
                    raise ValueError("Expected equally sized uint8 millimeter images")
                patches[i, t - start] = _crop(image, tracks[i, t, :, :2])
        data = np.s_[:, start:end]
        out = np.s_[:, start + 2 : end - 2]
        height[out], suspect[out], flags[out] = _window(
            patches[:, : end - start], tracks[data], shape, thin, marked[data], method
        )
        patches[:, :4] = patches[:, end - start - 4 : end - start].copy()
    if next(stream, None) is not None:
        raise ValueError("More video frames than timestamps")
    gap = np.r_[True, True, ~complete, True, True]
    height[:, gap] = np.nan
    suspect[:, gap] = False
    flags[:, gap] = GAP
    flags[marked] |= IMPLANT
    return height, suspect, flags
