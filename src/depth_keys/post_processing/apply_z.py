"""Apply recovered optical Z to a copy of a legacy merge and preserve its layout."""

import hashlib
import logging
import os
import shutil
import tempfile
import tomllib
from pathlib import Path

import h5py
import numpy as np

from .surface_io import read_clock
from .surface_z import BAD_XY, GAP, IMPLANT

FIELDS = ("merged_keypoints_raw", "merged_keypoints_smooth")
ORIGINAL = "z_original"
RAW_LIMIT_MM = 15.0
SMOOTH_STEP_MM = 4.0


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _names(values):
    names = list(values)
    _require(
        names
        and all(isinstance(x, str) and x for x in names)
        and len(set(names)) == len(names),
        "Expected unique, nonempty camera and node names",
    )
    return names


def _match(session, version, merged, meta, surface):
    """Verify that all rows and both optical frames refer to this recording."""
    attrs = surface.attrs
    _require(
        attrs["schema"] == "depth_keys.surface.v1"
        and isinstance(attrs["complete"], (bool, np.bool_))
        and attrs["complete"],
        "Expected a complete recover-z file",
    )
    proc = session / "_proc"
    _require(
        attrs["session"] == session.name
        and attrs["version_num"] == version
        and attrs["sync_sha256"] == _sha256(proc / "sync_metadata.toml"),
        "Session, prediction version or sync metadata differ",
    )
    cameras = _names(surface["cameras"].asstr()[:])
    _require(
        len(cameras) <= 3
        and set(cameras) == set(_names(meta["cameras"]))
        and attrs["reference_camera"] == meta["reference_camera"]
        and meta["reference_camera"] in cameras,
        "Camera set or optical reference differs",
    )
    time, ids = read_clock(proc / "timestamps.txt", cameras)
    t = len(time)
    _require(
        np.array_equal(surface["frame"][:], np.arange(t))
        and np.array_equal(surface["frame_id"][:], ids),
        "Need the full recording with matching frame IDs",
    )
    for clock in (surface["time_s"], merged["device_timestamp_ref"]):
        _require(
            clock.shape == (t,) and np.allclose(clock[:], time, rtol=0, atol=1e-6),
            "Reference timestamps differ",
        )
    names = _names(meta["kpoints"]["node_names"])
    selected = _names(surface["node_names"].asstr()[:])
    _require(
        set(selected) <= set(names) or set(names) <= set(selected),
        "Landmarks must match by name or form a subset",
    )
    _require(ORIGINAL not in merged, "This file already contains z_original")
    for name in FIELDS:
        _require(
            isinstance(merged.get(name, getlink=True), h5py.HardLink),
            f"Expected a local dataset at {name}",
        )
        data = merged[name]
        _require(
            isinstance(data, h5py.Dataset)
            and h5py.h5o.get_info(data.id).rc == 1
            and not data.external
            and not data.is_virtual
            and data.shape == (t, len(names), 3)
            and data.dtype.kind == "f",
            f"Expected a self-contained floating T x K x 3 dataset at {name}",
        )
    return names, selected, (len(cameras), t, len(selected))


def _estimates(surface, shape, minimum):
    """Return optical coordinates and possible contacts, indexed as in the sidecar."""
    v, t, k = shape
    status = surface["status"][:]
    xyz = surface["common_xyz_mm"][:]
    hit = surface["suspect"][:]
    flags = surface["review_bits"][:]
    weights = surface["weight"][:]
    _require(
        surface["xy_height_score"].shape == (*shape, 4),
        "Expected V x T x K x 4 camera measurements",
    )
    scores = surface["xy_height_score"][..., 3]
    _require(
        xyz.shape == (t, k, 3)
        and xyz.dtype.kind == "f"
        and status.shape == (t, k)
        and hit.shape == flags.shape == weights.shape == scores.shape == shape
        and status.dtype.kind in "iu"
        and hit.dtype.kind == "b"
        and flags.dtype.kind in "iu"
        and 1 <= minimum <= v,
        "Inconsistent dimensions, QC fields or minimum camera count",
    )
    accepted = (status > 0) & (status <= v)
    used = weights > 0
    _require(
        np.isin(status, [0, *range(1, v + 1), 4]).all()
        and np.isfinite(weights).all()
        and np.all(weights >= 0)
        and np.array_equal(used.sum(0), np.where(accepted, status, 0))
        and np.allclose(weights.sum(0), accepted.astype(float), atol=1e-6, rtol=0)
        and not np.any(used & ((flags != 0) | ~np.isfinite(scores) | (scores < 0.4)))
        and np.isfinite(xyz[accepted]).all()
        and (xyz[..., 2][accepted] > 0).all(),
        "Inconsistent registration status, weights or optical depth",
    )
    # A rejected view can identify an occlusion. Its depth must never enter the estimate.
    credible = (
        np.isfinite(scores)
        & (scores >= 0.4)
        & ((flags & (BAD_XY | GAP | IMPLANT)) == 0)
    )
    contact = (hit & credible).any(axis=0)
    xyz[~accepted | (status < minimum)] = np.nan
    return xyz, contact


def _repair_raw(before, estimate, contact):
    """A cable shortens optical depth. Reject edits that cause large new jumps."""
    use = (
        contact
        & np.isfinite(before)
        & np.isfinite(estimate)
        & (estimate > before + RAW_LIMIT_MM)
    )
    after = np.where(use, estimate, before)
    limit = np.maximum(RAW_LIMIT_MM, abs(np.diff(before, axis=0)))
    # A rejected point can expose a new boundary. Recheck its neighbors only.
    row, node = np.nonzero(abs(np.diff(after, axis=0)) > limit)
    while row.size:
        high = row + (after[row + 1, node] > after[row, node])
        indices = np.unique(high * before.shape[1] + node)
        high, node = np.divmod(indices, before.shape[1])
        after[high, node] = before[high, node]
        row = np.concatenate((high - 1, high))
        node = np.tile(node, 2)
        ok = (row >= 0) & (row < len(limit))
        row, node = row[ok], node[ok]
        bad = abs(after[row + 1, node] - after[row, node]) > limit[row, node]
        row, node = row[bad], node[bad]
    return after


def _repair_smooth(before, estimate, raw_change):
    """Taper each correction over five supported rows and cap new step sizes."""
    valid = np.isfinite(estimate) & np.isfinite(before) & np.isfinite(raw_change)
    # Triangular [1,2,3,2,1] / 9. No borrowing across gaps or rejected views.
    change = np.where(valid, raw_change, 0)
    spread = 3 * change
    for step in (1, -1):
        d, ok, y = change[::step], valid[::step], spread[::step]
        y[1:] += 2 * d[:-1]
        y[2:] += d[:-2] * ok[1:-1]
    # Retain any smoothing the original pipeline already achieved.
    ceiling = np.maximum(0, estimate - before)
    after = np.where(valid, before + np.minimum(ceiling, spread / 9), before)
    # A forward and a reverse pass bound the transition back to the old track.
    for step in (1, -1):
        x, y = before[::step], after[::step]
        limit = np.maximum(SMOOTH_STEP_MM, abs(np.diff(x, axis=0)))
        for j in np.flatnonzero((y[1:] > x[1:]).any(axis=1)):
            y[j + 1] = np.maximum(x[j + 1], np.fmin(y[j + 1], y[j] + limit[j]))
    return after


def _update(merged, surface, names, selected, shape, policy, minimum, digest):
    from markovids.pcl.post_processing import apply_final_smoothing

    xyz, contact = _estimates(surface, shape, minimum)
    src = [i for i, name in enumerate(selected) if name in names]
    dst = [names.index(selected[i]) for i in src]
    raw, smooth = (merged[key] for key in FIELDS)
    baseline = [field[:][:, dst] for field in (raw, smooth)]
    prior = [arr[..., 2] for arr in baseline]
    # Preserve unprocessed nodes, e.g. the snout in a 14-node cable recording.
    same = ((prior[0] == prior[1]) | (np.isnan(prior[0]) & np.isnan(prior[1]))).all(0)
    filtered = apply_final_smoothing(xyz, selected)
    estimates = []
    for arr, new in zip(baseline, (xyz, filtered)):
        z = new[:, src, 2].astype(arr.dtype)
        z[~np.isfinite(arr).all(-1) | ~np.isfinite(z) | (z <= 0)] = np.nan
        estimates.append(z)
    if policy == "cable":
        new_raw = _repair_raw(prior[0], estimates[0], contact[:, src])
        new_smooth = _repair_smooth(prior[1], estimates[1], new_raw - prior[0])
    else:
        new_raw, new_smooth = estimates
    new_smooth[:, same] = new_raw[:, same]
    old = np.full(raw.shape[:2] + (2,), np.nan, np.result_type(raw.dtype, smooth.dtype))
    for i, (array, after) in enumerate(((raw, new_raw), (smooth, new_smooth))):
        before = prior[i]
        after = after.astype(array.dtype)
        change = (
            np.isfinite(baseline[i]).all(-1) & np.isfinite(after) & (after != before)
        )
        old[:, dst, i] = np.where(change, before, np.nan)
        corrected = array[..., 2]
        corrected[:, dst] = np.where(change, after, before)
        array[..., 2] = corrected
    saved = merged.create_dataset(ORIGINAL, data=old, compression="gzip", shuffle=True)
    saved.attrs.update(
        schema="depth_keys.z_original.v1",
        channels="merged_keypoints_raw,merged_keypoints_smooth",
        units="reference optical depth in mm, NaN means unchanged",
        policy=policy,
        min_views=minimum,
        raw_threshold_mm=RAW_LIMIT_MM if policy == "cable" else 0.0,
        method=surface.attrs["method"],
        registration=surface.attrs["registration"],
        transform_sha256=surface.attrs["transform_sha256"],
        input_sha256=digest,
        surface_sha256=_sha256(Path(surface.filename)),
        smooth_step_mm=SMOOTH_STEP_MM if policy == "cable" else 0.0,
        smoothing="triangular bounded"
        if policy == "cable"
        else "markovids.apply_final_smoothing",
    )
    return tuple(int(np.isfinite(old[..., i]).sum()) for i in range(2))


def _verify(source, candidate):
    """Reconstruct both original arrays, including their missing-value pattern."""
    with h5py.File(source, "r") as before, h5py.File(candidate, "r") as after:
        _require(
            set(after) == set(before) | {ORIGINAL}, "Unexpected change to merge keys"
        )
        for i, name in enumerate(FIELDS):
            old = before[name][:]
            new = after[name][:]
            saved = after[ORIGINAL][..., i]
            mask = np.isfinite(saved)
            changed = (old[..., 2] != new[..., 2]) & ~(
                np.isnan(old[..., 2]) & np.isnan(new[..., 2])
            )
            _require(
                np.array_equal(mask, changed) and np.isfinite(new[..., 2][mask]).all(),
                "Incorrect replacement mask",
            )
            new[..., 2][mask] = saved[mask]
            _require(
                np.array_equal(old, new, equal_nan=True), "Cannot restore original XYZ"
            )


def _install(temp, source, backup, digest):
    # Concurrent jobs can build candidates, but only one can install for a given input.
    lock = source.with_suffix(".apply-z.lock")
    lock.touch(exist_ok=False)
    try:
        _require(_sha256(source) == digest, "Merge changed before install")
        backup.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, backup.open("xb") as new:
            shutil.copyfileobj(src, new)
            new.flush()
            os.fsync(new.fileno())
        _require(
            _sha256(backup) == digest and _sha256(source) == digest,
            "Backup verification failed or source changed",
        )
        os.replace(temp, source)
    finally:
        lock.unlink()


def _stage_background(session, source, reference, scratch):
    """Mirror markolab-segment's floor lookup, with the adjacent TIFF first."""
    name = reference + ".tiff"
    _require(
        Path(name).name == name and "\\" not in name,
        "Expected a reference camera basename",
    )
    for path in (source.parent / name, session / "_bground" / name):
        if path.is_file():
            _require(
                path.resolve().is_relative_to(session),
                "Expected a reference TIFF within the session",
            )
            staged = scratch / name
            shutil.copyfile(path, staged)
            _require(
                _sha256(staged) == _sha256(path),
                "Reference TIFF changed during export",
            )
            return staged
    logging.getLogger(__name__).warning(
        "No reference TIFF found. Supply %s beside the staged HDF5 before "
        "running markolab-segment-merge-kpms.",
        name,
    )
    return None


def apply_z(
    session,
    surface,
    *,
    output_dir=None,
    in_place=False,
    backup=None,
    version_num=1,
    policy="cable",
    min_views=1,
):
    """Stage the merge and available reference TIFF, or install with a backup."""
    session = Path(session).resolve()
    surface = Path(surface).resolve()
    folder = session / "_proc" / f"_kpoints_v{version_num}_3d"
    source = folder / "merged_keypoints.h5"
    metadata = source.with_suffix(".toml")
    _require(policy in ("cable", "supported"), "Expected cable or supported policy")
    _require(
        not source.is_symlink() and source.resolve().is_relative_to(session),
        "Expected a local merge within the session",
    )
    if in_place:
        _require(
            backup is not None and output_dir is None,
            "Use --in-place with a new --backup outside the session",
        )
        dest = source
        backup = Path(backup).resolve()
        _require(
            not backup.is_relative_to(session) and not backup.exists(),
            "Backup must be a new file outside the session",
        )
    else:
        _require(
            output_dir is not None and backup is None,
            "Supply a new --output-dir or --in-place with --backup",
        )
        dest = Path(output_dir).resolve() / source.name
        _require(
            not dest.parent.is_relative_to(session) and not dest.parent.exists(),
            "Output directory must be new and outside the session",
        )
    meta_bytes = metadata.read_bytes()
    meta = tomllib.loads(meta_bytes.decode())
    digest = _sha256(source)
    with h5py.File(surface, "r") as recovery:
        with h5py.File(source, "r") as merged:
            match = _match(session, version_num, merged, meta, recovery)
        parent = dest.parent if in_place else dest.parent.parent
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".apply-z-", dir=parent) as scratch:
            # A temporary merge must never match a downstream *.h5 discovery glob.
            temp = Path(scratch) / "candidate.tmp"
            shutil.copyfile(source, temp)
            _require(_sha256(temp) == digest, "Merge changed during copy")
            with h5py.File(temp, "r+") as candidate:
                counts = _update(candidate, recovery, *match, policy, min_views, digest)
            _verify(source, temp)
            shutil.copymode(source, temp)
            _require(
                metadata.read_bytes() == meta_bytes, "Metadata changed during export"
            )
            if in_place:
                _install(temp, source, backup, digest)
            else:
                background = _stage_background(
                    session, source, meta["reference_camera"], Path(scratch)
                )
                dest.parent.mkdir()
                dest.with_suffix(".toml").write_bytes(meta_bytes)
                if background is not None:
                    os.replace(background, dest.parent / background.name)
                # Publish the discoverable filename only after its companions.
                os.replace(temp, dest)
    return dest, counts
