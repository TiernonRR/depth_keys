"""Selective recovery of local surface height on the 100 Hz Helios rig.

Input frames are background-subtracted, undistorted positive millimeters.
Pixels and thresholds were validated at 640 x 480. A finite estimate can
still require review. Only review_bits == 0 may enter automatic fusion.
"""

import warnings
from fractions import Fraction

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BAD_XY, SPARSE, UNSEEN, GAP, THIN, DISAGREE, AMBIGUOUS = (
    1,
    2,
    4,
    8,
    16,
    32,
    128,
)
THIN_NODES = {"snout", "left_ear", "right_ear", "tail_tip", "tail_middle"}
RADIUS = 14
SIDE = 2 * RADIUS + 1
BATCH = 64


def _crop(image, xy):
    """Center the patch on the nearest pixel. Zero padding is missing data."""
    h, w = image.shape
    x, y = np.rint(np.nan_to_num(xy, nan=-SIDE).clip(-SIDE, max(w, h) + SIDE)).astype(int).T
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
    y, x = np.mgrid[-RADIUS : RADIUS + 1, -RADIUS : RADIUS + 1].astype(np.float32) / RADIUS
    r2 = x * x + y * y
    design = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=-1).reshape(-1, 6)
    valid = flank & (r2 < 1.09)
    base = _median(patches, valid)
    weight = np.exp(-1.4 * r2).reshape(1, -1) * valid.reshape(len(valid), -1)
    z = patches.reshape(len(patches), -1).astype(np.float32) - np.nan_to_num(base)[:, None]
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


def _spatial(patches):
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
        value = _quadratic(affected, keep)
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


def _window(patches, tracks, shape, thin):
    """Evaluate all complete five-frame neighborhoods in one batch."""
    v, t, k = tracks.shape[:3]
    spatial = _spatial(patches.reshape(-1, SIDE, SIDE))
    z, hit, bits, bright, q25, q70 = [a.reshape(v, t, k) for a in spatial]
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
    flags[~np.isfinite(values)] |= SPARSE
    flags[sliding_window_view(hit, 5, axis=1).all(-1)] |= UNSEEN
    flags[suspect & thin] |= THIN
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
    values[(flags & (BAD_XY | SPARSE)) != 0] = np.nan
    return values, suspect, flags


def _aligned_frames(path, rows):
    """Read in native AVI order, select the exact same source rows as the merge."""
    import av

    valid = rows[rows >= 0]
    if np.any(np.diff(valid) <= 0) or np.any(valid >= len(rows)) or np.any(rows < -1):
        raise ValueError("Invalid cable source row mapping")
    blank = np.zeros((480, 640), np.uint8)
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1:
            raise ValueError("Expected one depth stream per camera")
        stream = movie.streams.video[0]
        codec = stream.codec_context
        if (
            codec.name != "ffv1"
            or codec.pix_fmt != "gray"
            or (codec.height, codec.width) != blank.shape
            or stream.frames != len(rows)
            or stream.time_base != Fraction(1, 100)
        ):
            raise ValueError("Expected 640 x 480 gray FFV1 at 100 Hz, one frame per timestamp")
        codec.thread_count = 2
        codec.thread_type = "FRAME"
        frames = iter(movie.decode(video=0))
        expected = 0

        def read():
            nonlocal expected
            frame = next(frames, None)
            if frame is None or frame.pts != expected:
                raise ValueError(f"Missing or out-of-order {path.name} row {expected}")
            expected += 1
            return frame

        for row in rows:
            if row == -1:
                yield blank
                continue
            while expected < row:
                read()
            yield read().to_ndarray()
        # An offset can leave a tail of unused observations. Still check the AVI.
        while expected < len(rows):
            read()
        if next(frames, None) is not None:
            raise ValueError("Extra frames beyond the trigger table")


def recover(path, rows, tracks, good, nodes):
    """Estimate one camera's local surface on the paired reference timeline."""
    n, k = tracks.shape[:2]
    if n < 5 or len(rows) != n or len(good) != n - 1 or len(nodes) != k:
        raise ValueError("Need five or more aligned frames and matching keypoints")
    thin = np.isin(nodes, list(THIN_NODES))
    height = np.full((n, k), np.nan, np.float32)
    suspect = np.zeros((n, k), bool)
    flags = np.full((n, k), GAP, np.uint8)
    # Carry the four shared patch rows, never the entire video.
    patches = np.empty((1, BATCH + 4, k, SIDE, SIDE), np.uint8)
    frames = _aligned_frames(path, rows)
    try:
        for start in range(0, n - 4, BATCH):
            end = min(n, start + BATCH + 4)
            for t in range(start + (4 if start else 0), end):
                patches[0, t - start] = _crop(next(frames), tracks[t, :, :2])
            h, s, b = _window(patches[:, : end - start], tracks[None, start:end], (480, 640), thin)
            dst = slice(start + 2, end - 2)
            height[dst], suspect[dst], flags[dst] = h[0], s[0], b[0]
            patches[:, :4] = patches[:, end - start - 4 : end - start].copy()
        if next(frames, None) is not None:
            raise ValueError("Extra aligned depth frames")
    finally:
        frames.close()
    gap = np.r_[True, True, ~sliding_window_view(good, 4).all(-1), True, True]
    height[gap], suspect[gap], flags[gap] = np.nan, False, GAP
    return height, suspect, flags
