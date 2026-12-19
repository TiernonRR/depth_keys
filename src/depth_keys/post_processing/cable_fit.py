"""Clock-aware evaluation of the pinned Markovids temporal and bone stages.

The temporal objective is the same banded weighted least-squares system for
each coordinate. The bone loops follow the pinned branch, including its use
of *iteration-start* lengths when correcting adjacent links. Fit only the ten connected body
and ear nodes. The three tail nodes form a separate component in this preset.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
from numba import njit
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt, maximum_filter1d
from scipy.signal import savgol_coeffs

TORSO = (
    "back_bottom",
    "back_middle_lower",
    "back_middle_upper",
    "back_top",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
)
CORE = TORSO + ("left_ear", "right_ear")


@dataclass(frozen=True)
class Temporal:
    lambda_jerk: float = 3e-8
    lambda_accel: float = 1e-8
    lambda_velocity: float = 0.0
    lambda_snap: float = 0.0
    max_gap_fill: int = 30
    fps: float = 100.0

    @property
    def penalties(self):
        return self.lambda_velocity, self.lambda_accel, self.lambda_jerk, self.lambda_snap


@dataclass(frozen=True)
class Bone:
    passes: int = 2
    iterations: int = 10
    correction_rate: float = 0.75
    violation_threshold: float = 1.5


def ranges(active, good):
    """Maximal active [start, stop) spans with contiguous camera IDs and time."""
    if len(active) != len(good) + 1:
        raise ValueError("Expected T samples and T-1 transition flags")
    start = np.flatnonzero(active & ~np.r_[False, active[:-1] & good])
    stop = np.flatnonzero(active & ~np.r_[active[1:] & good, False]) + 1
    return zip(start, stop, strict=True)


def allowed(raw, good, max_gap):
    """Fill only short interior holes. Never join holes spanning a recording break."""
    ok = np.isfinite(raw[..., 2])
    support = ok.copy()
    for k in range(ok.shape[1]):
        for a, b in ranges(~ok[:, k], good):
            if a and b < len(raw) and good[a - 1] and good[b - 1] and b - a <= max_gap:
                support[a:b, k] = True
    return support


@lru_cache(maxsize=160)
def regularization(n, temporal):
    """Return lower-band storage of the sum of rate-scaled D.T @ D penalties."""
    order = max(i for i, w in enumerate((0, *temporal.penalties)) if w > 0)
    band = np.zeros((min(order + 1, n), n))
    for d, penalty in enumerate(temporal.penalties, 1):
        if n <= d or penalty == 0:
            continue
        rate = penalty * temporal.fps ** (2 * d)
        filt = np.array([(-1) ** i * comb(d, i) for i in range(d + 1)])
        for j in range(d + 1):
            for i in range(j, d + 1):
                band[i - j, j : n - d + j] += rate * filt[i] * filt[j]
    band.flags.writeable = False
    return band


def interpolate(track, confidence):
    """Reproduce the 0.1 measurement weight and nearest score decay for interior gaps."""
    weights = confidence.copy()
    scores = confidence.copy()
    missing = np.flatnonzero(~np.isfinite(track[:, 0]))
    if not len(missing):
        return track, weights, scores
    xyz = track.copy()
    obs = np.flatnonzero(np.isfinite(track[:, 0]))
    right = np.searchsorted(obs, missing)
    i, j = obs[right - 1], obs[right]
    f = ((missing - i) / (j - i))[:, None]
    xyz[missing] = (1 - f) * track[i] + f * track[j]
    weights[missing] *= 0.1
    near = np.where(missing - i <= j - missing, i, j)
    scores[missing] = confidence[near] * np.exp(-np.abs(missing - near) / 10)
    return xyz, weights, scores


def temporal_stage(raw, confidence, good, temporal=Temporal(), *, support=None):
    """Solve three right-hand sides at once. Exclude short unsupported runs."""
    if raw.shape != (*confidence.shape, 3) or len(good) != len(raw) - 1:
        raise ValueError("Mismatched input dimensions")
    if min(temporal.penalties) < 0 or max(temporal.penalties) <= 0 or temporal.fps <= 0:
        raise ValueError("Use a positive regularization and sampling rate")
    if support is None:
        support = allowed(raw, good, temporal.max_gap_fill)
    result = np.full(raw.shape, np.nan, dtype=float)
    out_score = np.zeros_like(confidence, dtype=float)
    required = min(d for d, w in enumerate(temporal.penalties, 1) if w > 0)
    for k in range(raw.shape[1]):
        for a, b in ranges(support[:, k], good):
            if b - a < 3:
                continue
            s = np.s_[a:b, k]
            values = raw[s].astype(float)
            conf = confidence[s].astype(float)
            if np.count_nonzero(np.isfinite(values[:, 0]) & (conf > 0)) < max(3, required):
                continue
            x, weights, propagated = interpolate(values, conf)
            mat = regularization(b - a, temporal).copy(order="F")
            mat[0] += weights
            result[s] = solveh_banded(
                mat, weights[:, None] * x, lower=True, overwrite_ab=True, check_finite=False
            )
            out_score[s] = propagated
    return result, out_score


def targets(xyz, conf, edges):
    """Vectorized Markovids robust length fit. Estimate only from this input movie."""
    use, means, stds = [], [], []
    for i, j in edges:
        length = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
        valid = (conf[:, i] >= 0.3) & (conf[:, j] >= 0.3) & (length > 1) & (length < 200)
        x = length[valid]
        if len(x) < 10:
            continue
        med = np.median(x)
        res = np.abs(x - med)
        mad = np.median(res)
        keep = res < 3 * mad
        if keep.sum() > 50:
            x = x[keep]
            med = np.median(x)
            mad = np.median(np.abs(x - med))
        use.append((i, j))
        means.append(med)
        stds.append(mad * 1.4826)
    return np.array(use, dtype=np.int64).reshape(-1, 2), np.array(means), np.array(stds)


@njit(cache=True)
def _adjust(xyz, conf, edges, means, stds, passes, iterations, rate, threshold):
    """Equivalent frame-wise loop. Shared nodes are updated in skeleton order."""
    lengths = np.empty(len(edges))
    before = np.empty((xyz.shape[1], 3))
    for t in range(len(xyz)):
        pos = xyz[t]
        for _pass in range(passes):
            for k in range(len(pos)):
                for d in range(3):
                    before[k, d] = pos[k, d]
            for _iteration in range(iterations):
                change = False
                for m in range(len(edges)):
                    i, j = edges[m]
                    norm = 0.0
                    for d in range(3):
                        norm += (pos[j, d] - pos[i, d]) ** 2
                    length = np.sqrt(norm)
                    if abs(length - means[m]) / (stds[m] + 1e-6) > threshold:
                        lengths[m] = max(length, 1e-8)
                        change = True
                    else:
                        lengths[m] = 0.0
                if not change:
                    break
                for m in range(len(edges)):
                    if lengths[m] == 0:
                        continue
                    i, j = edges[m]
                    total = conf[t, i] + conf[t, j] + 1e-8
                    w1, w2 = 1 - conf[t, i] / total, 1 - conf[t, j] / total
                    s = w1 + w2 + 1e-8
                    w1, w2 = w1 / s, w2 / s
                    r1 = (means[m] / 2) * (1 + w1 - w2)
                    r2 = (means[m] / 2) * (1 + w2 - w1)
                    for d in range(3):
                        a, b = pos[i, d], pos[j, d]
                        mu = w2 * a + w1 * b
                        direction = (b - a) / lengths[m]
                        pos[i, d] = (1 - rate) * a + rate * (mu - direction * r1)
                        pos[j, d] = (1 - rate) * b + rate * (mu + direction * r2)
            for k in range(len(pos)):
                if np.isfinite(pos[k, 0]):
                    travel = 0.0
                    for d in range(3):
                        travel += (pos[k, d] - before[k, d]) ** 2
                    conf[t, k] *= 0.5 + 0.5 * np.exp(-np.sqrt(travel) / 5)
                else:
                    conf[t, k] *= 0.5


def bone_stage(xyz, conf, geometry, bone=Bone()):
    fit = xyz.copy()
    scores = conf.copy()
    if bone.passes > 0:
        _adjust(
            fit,
            scores,
            *geometry,
            bone.passes,
            bone.iterations,
            bone.correction_rate,
            bone.violation_threshold,
        )
    return fit, scores


@njit(cache=True)
def _final(xyz, good, kernel):
    """Adaptive Savitzky-Golay pass for non-tail nodes, split on gaps and breaks."""
    n = len(xyz)
    half = len(kernel) // 2
    out = xyz.copy()
    for k in range(xyz.shape[1]):
        a = 0
        while a < n:
            if not np.isfinite(xyz[a, k, 0]):
                a += 1
                continue
            b = a + 1
            while b < n and good[b - 1] and np.isfinite(xyz[b, k, 0]):
                b += 1
            if b - a >= len(kernel):
                for t in range(a, b):
                    x = y = z = 0.0
                    for i in range(len(kernel)):
                        j = min(b - 1, max(a, t + i - half))
                        x += kernel[i] * xyz[j, k, 0]
                        y += kernel[i] * xyz[j, k, 1]
                        z += kernel[i] * xyz[j, k, 2]
                    out[t, k, 0] = x
                    out[t, k, 1] = y
                    out[t, k, 2] = z
            a = b
    return out


def finish(xyz, good, window=9):
    if not window:
        return xyz
    return _final(xyz, good, savgol_coeffs(window, 3))


def retain_support(fit, original):
    """Leave unsupported spans and the input missingness as delivered by the preset."""
    return np.where(np.isfinite(fit) & np.isfinite(original), fit, original).astype("f4")


def support_distance(raw, good):
    """Zero at raw holes, movie ends and both sides of a discontinuity for this track."""
    if raw.ndim != 3 or raw.shape[2] != 3 or len(good) != len(raw) - 1:
        raise ValueError("Need T x K x 3 coordinates and T-1 clock flags")
    usable = np.isfinite(raw).all(-1)
    usable[0] = usable[-1] = False
    gap = np.flatnonzero(~good)
    usable[gap] = usable[gap + 1] = False
    return np.stack([distance_transform_edt(mask).astype(np.int32) for mask in usable.T], axis=1)


def taper(baseline, proposed, distance, width=30):
    """Ramp linearly from the existing camera repair to the guarded fit in XYZ."""
    if not (
        width > 0 and proposed.shape == baseline.shape and distance.shape == proposed.shape[:2]
    ):
        raise ValueError("Check taper width and shapes")
    if not np.array_equal(np.isfinite(proposed), np.isfinite(baseline)):
        raise ValueError("Tapering must not alter available observations")
    alpha = np.clip(distance / width, 0, 1).astype("f4")
    mixed = baseline.copy()
    joint = (alpha > 0) & (alpha < 1)
    mixed[joint] += alpha[joint, None] * (proposed[joint] - baseline[joint])
    mixed[alpha == 1] = proposed[alpha == 1]
    return mixed, alpha


def edges_for(config):
    """Lock the model to the 100 Hz cable preset used in the evaluation."""
    post = config["post_processing"]
    edges = [(a, b) for a, b, _ in config["skeleton"] if a in CORE or b in CORE]
    expected = [
        ("back_middle_lower", "back_middle_upper"),
        ("back_middle_upper", "back_top"),
        ("left_ear", "right_ear"),
        ("left_shoulder", "right_shoulder"),
        ("left_hip", "right_hip"),
        ("back_top", "left_shoulder"),
        ("back_top", "right_shoulder"),
        ("back_bottom", "left_hip"),
        ("back_bottom", "right_hip"),
    ]
    if (
        edges != expected
        or config["proc_order"] != ["temporal", "bone", "bone", "final_smooth"]
        or Temporal(fps=config["fps"], **post["temporal_regularization"]) != Temporal()
        or Bone(**post["bone_length_regularization"]) != Bone()
        or post["post_align_sgolay"] != dict(window_length=7, polyorder=3)
        or not set(CORE).issubset(post["incl_kpoints_post_processing"])
    ):
        raise ValueError("Use example_configs/default_cable/config_cable.toml for guard_tapered")
    return np.array([(CORE.index(a), CORE.index(b)) for a, b in edges])


def guard_tapered(raw, baseline, confidence, suspect, good, edges):
    """Use a one-sided optical-depth residual. Restore unscaled bone scores."""
    if raw.shape != baseline.shape or suspect.shape != raw.shape[:2]:
        raise ValueError("Camera-repaired XYZ and suspect flags must agree")
    nearby = np.zeros_like(suspect)
    for a, b in ranges(np.ones(len(raw), bool), good):
        nearby[a:b] = maximum_filter1d(suspect[a:b], 5, axis=0, mode="constant")
    pilot, _ = temporal_stage(raw, np.where(nearby, 0.001, 1) * confidence, good)
    excess = np.where(nearby, pilot[..., 2] - raw[..., 2], np.nan)
    mask = excess > 6.0
    xyz, _ = temporal_stage(raw, np.where(mask, 0.001, 1) * confidence, good)
    _, scores = temporal_stage(raw, confidence, good)
    lengths = targets(xyz, scores, edges)
    adjusted, _ = bone_stage(xyz, scores, lengths)
    proposed = retain_support(finish(adjusted, good), baseline)
    trajectory, alpha = taper(baseline, proposed, support_distance(raw, good))
    return trajectory, mask, excess, alpha
