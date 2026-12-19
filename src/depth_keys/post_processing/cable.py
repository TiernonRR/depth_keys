"""Opt-in guard_tapered fit for checked three-camera v1 Helios merges.

Add an independent trajectory to the staged HDF5. The ordinary merge, its
camera caches, its clock, and its calibration remain unchanged.
"""

import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import cv2
import h5py
import joblib
import numpy as np
import tifffile
import toml

from .alignment import MERGED, _transforms
from .cable_fit import CORE, edges_for, guard_tapered
from .cable_surface import BAD_XY, GAP, recover

LOG = logging.getLogger(__name__)
OUTPUT = "merged_keypoints_conservative"


def validate(config, order, cameras, t, ids):
    """Require the rig, nodes and acquisition evidence used in the validation."""
    if len(t) < 5 or not 0.009 < np.median(np.diff(t)) < 0.011:
        raise ValueError("Conservative cable processing requires 100 Hz Helios data")
    ref = config["reference_camera"]
    if set(cameras) != set(ids) or any(
        not np.array_equal(np.diff(ids[c]), np.diff(ids[ref])) for c in cameras
    ):
        raise ValueError("Need frame_id columns advancing together for every camera")
    if not set(CORE).issubset(order):
        raise ValueError("Missing torso or ear landmarks. Use the default_cable nodes.toml")
    edges_for(config)
    try:
        import av  # noqa: F401
    except ImportError as exc:
        raise ImportError("Install the cable extra with pip install -e '.[cable]'") from exc


def _geometry(source, cameras, meta, options):
    """Keep only the static part of the study's multiview surface registration."""
    issues = []
    transforms = _transforms(meta, cameras, meta["reference_camera"], issues)
    if issues:
        raise ValueError("Cable recovery requires rigid transforms. " + " ".join(issues))
    result = []
    for c in cameras:
        raw = tifffile.imread(source / "_bground" / (c + ".tiff"))
        if raw.shape != (480, 640) or raw.dtype != np.uint16:
            raise ValueError("Expected 640 x 480 uint16 quarter-mm Helios backgrounds")
        K = np.asarray(options["intrinsics_matrix"][c], float)
        dist = np.asarray(options["distortion_coefficients"][c], float).ravel()
        bg = np.rint(cv2.undistort(raw.astype(float), K, dist)) / 4
        result.append((bg, np.linalg.inv(K), *transforms[c]))
    return result


def _common(tracks, heights, flags, geometry):
    """Use only reviewed surfaces. Discard any set with a pair over 15 mm apart."""
    xyz = np.full((*heights.shape, 3), np.nan)
    for v, (bg, inv, rotation, shift) in enumerate(geometry):
        x, y, score = np.moveaxis(tracks[v].astype(float), -1, 0)
        ok = (flags[v] == 0) & (heights[v] > 0) & (score >= 0.4)
        u, w = np.where(ok, x, 0), np.where(ok, y, 0)
        z = bg[w.astype(int), u.astype(int)] - heights[v]
        rays = np.stack([u, w, np.ones_like(w)], axis=-1) @ inv.T
        local = rays * np.where(ok & (z > 0), z, np.nan)[..., None]
        xyz[v] = local @ rotation.T + shift
    valid = np.isfinite(xyz).all(-1)
    weight = np.where(valid, tracks[..., 2], 0).astype(float) ** 2
    weight /= np.maximum(weight.sum(0), 1e-12)
    common = (np.where(valid[..., None], xyz, 0) * weight[..., None]).sum(0)
    common[~valid.any(0)] = np.nan
    for i, j in combinations(range(len(geometry)), 2):
        common[np.linalg.norm(xyz[i] - xyz[j], axis=-1) > 15.0] = np.nan
    return common


def _repair(original, eligible, xyz, geometry):
    """Only reduce an overestimate on its own camera ray. Preserve XY and score."""
    bg, inv, rotation, shift = geometry
    use = eligible & np.isfinite(xyz).all(-1) & np.isfinite(original).all(-1)
    rows, nodes = np.nonzero(use)
    points = (xyz[rows, nodes] - shift) @ rotation
    u, v, h, _ = original[rows, nodes].astype(float).T
    z = points[:, 2]
    target = bg[v.astype(int), u.astype(int)] - z
    ray = np.column_stack((u, v, np.ones(len(u)))) @ inv.T
    distance = np.linalg.norm(points - z[:, None] * ray, axis=1)
    apply = (z > 0) & (target >= 4) & (target <= 135) & (h > target + 15) & (distance <= 15)
    result = np.full(eligible.shape, np.nan, np.float32)
    result[rows[apply], nodes[apply]] = target[apply]
    return result


def _measure(source, cameras, views, cols, rows, good, geometry):
    """Read only native depth windows from the corresponding source rows."""
    original = np.stack([views[c][:, cols] for c in cameras])
    tracks = original[..., [0, 1, 3]]

    def read(v):
        path = source / "_proc" / (cameras[v] + ".avi")
        return recover(path, rows[v], tracks[v], good, CORE)

    # One bounded stream per camera. Avoid holding a whole video in memory.
    with ThreadPoolExecutor(max_workers=3) as pool:
        measured = list(pool.map(read, range(len(cameras))))
    heights, hit, flags = (np.stack(x) for x in zip(*measured, strict=True))
    eligible = hit & ((flags & (BAD_XY | GAP)) == 0) & (tracks[..., 2] >= 0.4)
    replacement = np.full(eligible.shape, np.nan, np.float32)
    for start in range(0, len(good) + 1, 2048):
        sl = slice(start, start + 2048)
        common = _common(tracks[:, sl], heights[:, sl], flags[:, sl], geometry)
        for v, params in enumerate(geometry):
            replacement[v, sl] = _repair(original[v, sl], eligible[v, sl], common, params)
    return replacement, eligible.any(0)


def _remerge(register, config_path, source, stage, options, views, order, meta, t, cols, heights):
    """Run the same Markovids merge with a frozen transform and edited local Z only."""
    target = stage.resolve() / "repaired"
    target.mkdir()
    directory = source / "_proc" / options["kpoints_save_dir"]
    for v, c in enumerate(meta["cameras"]):
        shutil.copyfile(directory / (c + ".toml"), target / (c + ".toml"))
        edited = views[c].copy()
        r, k = np.nonzero(np.isfinite(heights[v]))
        edited[r, cols[k], 2] = heights[v, r, k]
        joblib.dump(edited, target / (c + ".pkl.gz"))
    rigid = target / "transforms.toml"
    rigid.write_text(toml.dumps(meta["transforms"]), encoding="utf-8")
    result = target / "merge"
    args = dict(
        options, kpoints_save_dir=str(target), alt_save_dir=str(result), transforms_path=str(rigid)
    )
    register(config_path, str(source), **args)
    check = toml.load(result / (MERGED + ".toml"))
    if (
        check["cameras"] != meta["cameras"]
        or check["reference_camera"] != meta["reference_camera"]
        or check["kpoints"]["node_names"] != order
        or check["transforms"] != meta["transforms"]
    ):
        raise ValueError("Cable remerge changed camera order, labels or calibration")
    with h5py.File(result / (MERGED + ".h5")) as h:
        if h["device_timestamp_ref"].shape != t.shape or not np.allclose(
            h["device_timestamp_ref"][:], t, rtol=0, atol=1e-6
        ):
            raise ValueError("Cable remerge changed reference clock")
        raw = h["merged_keypoints_raw"][:][:, cols]
        smooth = h["merged_keypoints_smooth"][:]
        scores = h["merged_keypoints_confidence"][:][:, cols]
        confidence = np.nan_to_num(np.fmax.reduce(scores, -1))
    return raw, smooth, confidence


def add_trajectory(register, config_path, source, stage, options, views, order, meta, t, ids, rows):
    """Attach a separate conservative result without changing the preset arrays."""
    cameras = meta["cameras"]
    cols = np.array([order.index(k) for k in CORE])
    dt = np.diff(t)
    good = (dt > 0.005) & (dt < 0.015)
    for c in cameras:
        good &= np.diff(ids[c]) == 1
    geometry = _geometry(source, cameras, meta, options)
    LOG.info("Recovering native depth around ten body and ear landmarks")
    heights, suspect = _measure(source, cameras, views, cols, rows, good, geometry)
    LOG.info("Merging repaired camera heights with the same rigid transforms")
    raw, smooth, confidence = _remerge(
        register, config_path, source, stage, options, views, order, meta, t, cols, heights
    )
    LOG.info("Fitting the conservative trajectory")
    trajectory, mask, excess, alpha = guard_tapered(
        raw, smooth[:, cols], confidence, suspect, good, edges_for(toml.load(config_path))
    )
    with h5py.File(stage / (MERGED + ".h5"), "r+") as h:
        result = h["merged_keypoints_smooth"][:]
        if smooth.shape != result.shape or not np.array_equal(
            np.isfinite(trajectory), np.isfinite(result[:, cols])
        ):
            raise ValueError("Conservative merge changed the available observations")
        result[:, cols] = trajectory
        ds = h.create_dataset(OUTPUT, data=result, compression="gzip")
        ds.attrs["recipe"] = "guard_tapered"
        ds.attrs["nodes"] = order
        # Diagnostics use the ten fitted nodes in CORE order, not the full skeleton.
        for key, data in (
            ("cable_repaired_height_mm", heights),
            ("cable_suspect", suspect),
            ("cable_pilot_excess_mm", excess.astype("f4")),
            ("cable_downweighted", mask),
            ("cable_taper", alpha),
        ):
            ds = h.create_dataset(key, data=data, compression="lzf", shuffle=True)
            ds.attrs["nodes"] = list(CORE)
            if data.ndim == 3:
                ds.attrs["cameras"] = cameras
    return dict(
        schema=1,
        recipe="guard_tapered",
        output_dataset=OUTPUT,
        baseline_dataset="merged_keypoints_smooth",
        nodes=list(CORE),
        cameras=cameras,
        calibration="same fixed transforms as checked merge",
        surface="five-frame quadratic",
        minimum_excess_mm=15,
        max_ray_distance_mm=15,
        max_disagreement_mm=15,
        suspect_pad_rows=2,
        pilot_excess_mm=6,
        temporal_multiplier=0.001,
        bone_passes=2,
        taper_rows=30,
        repaired_observations=int(np.isfinite(heights).sum()),
        suspect_points=int(suspect.sum()),
        downweighted_points=int(mask.sum()),
    )
