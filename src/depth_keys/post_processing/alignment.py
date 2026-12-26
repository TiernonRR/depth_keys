"""Diagnostics for synchronized multiview depth keypoints before publishing a merge.

Views are joined by camera name and AVI row. Absolute device clock origins
are camera-specific. System time and observed movement supply separate checks.
Registration is measured before the merge's per-frame bias correction.
"""

import ast
import csv
import json
import logging
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import cv2
import h5py
import joblib
import numpy as np
import tifffile
import toml

from . import repeats

DEFAULTS = {
    "max_skew_ms": 6.0,
    "max_median_reprojection_px": 8.0,
    "max_median_3d_mm": 10.0,
}
REPORT = "alignment_qc.json"
MERGED = "merged_keypoints"
LOG = logging.getLogger(__name__)


def _limits(config):
    limits = DEFAULTS.copy()
    for key, value in config.get("alignment_checks", {}).items():
        if key not in DEFAULTS or not isinstance(value, (float, int)) or isinstance(value, bool):
            raise ValueError(f"Invalid alignment_checks setting {key}")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Expected a positive finite alignment_checks.{key}")
        limits[key] = float(value)
    return limits


def _read_columns(path, names):
    """Read only named clock fields. Never interpret the column order as camera order."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(header) != len(set(header)) or "device_timestamp_ref" not in header:
            raise ValueError("Expected unique clock columns including device_timestamp_ref")
        use = [(i, key) for i, key in enumerate(header) if key in names]
        columns = {key: [] for _, key in use}
        for row, fields in enumerate(reader):
            if len(fields) != len(header):
                raise ValueError(f"Incomplete timestamp row {row}")
            for i, key in use:
                columns[key].append(fields[i])
    return columns


def _number(values, key):
    try:
        a = np.asarray(values, dtype=float)
    except ValueError as exc:
        raise ValueError(f"Non-numeric timestamp data for {key}") from exc
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite timestamp data for {key}")
    return a


def _max_run(mask):
    """Length of the longest uninterrupted sequence of suspect timestamps."""
    edge = np.diff(np.r_[0, mask, 0])
    return int((np.flatnonzero(edge == -1) - np.flatnonzero(edge == 1)).max(initial=0))


def check_clock(path, cameras, reference, report, *, pairing=None, frame_id_qc="strict",
                camera_files=None, correct_camera_timing=False):
    """Return the original timeline and valid intervals. Defer skew alerts for pairing."""
    if frame_id_qc not in ("strict", "relaxed"):
        raise ValueError("frame_id_qc must be strict or relaxed")
    relaxed = frame_id_qc == "relaxed"
    issues = report["issues"]
    keys = ("frame_id", "frame_index", "device_timestamp", "system_timestamp")
    tolerance = report["limits"]["max_skew_ms"]
    names = {str((name, field)) for name in cameras for field in keys}
    columns = _read_columns(Path(path), names | {"device_timestamp_ref"})
    t = _number(columns["device_timestamp_ref"], "device_timestamp_ref")
    delta = np.diff(t)
    if not len(delta) or (delta <= 0).any():
        raise ValueError("The reference clock needs at least two strictly increasing rows")
    dt = float(np.median(delta))
    good = (delta > 0.5 * dt) & (delta < 1.5 * dt)
    report["rows"] = len(t)
    report["median_interval_ms"] = 1000 * dt
    report["clock_breaks"] = int((~good).sum())
    invalid = []
    steps = {}
    frame_ids = {}
    system = {}
    devices, indices_by_camera, host_issues = {}, {}, {}
    alerts = {}
    verified = {}
    details = report["timing"] = {}
    for name in cameras:
        record = details[name] = {}
        key = str((name, "frame_id"))
        if key in columns:
            ids = np.asarray(columns[key], dtype=np.int64)
            if (ids < 0).any():
                raise ValueError(f"{name} has negative trigger numbers")
            frame_ids[name] = ids
            increments = np.diff(ids)
            bad = np.flatnonzero(increments <= 0) + 1
            if len(bad):
                if not relaxed:
                    invalid.append((int(bad[0]), f"{name} has repeated or reversed frame IDs"))
                record["first_invalid_id_row"] = int(bad[0])
                record["invalid_id_steps"] = int(len(bad))
            record["skipped_ids"] = int(np.maximum(0, increments - 1).sum())
            steps[name] = increments
            if not relaxed:
                good &= increments == 1
        elif not relaxed:
            issues.append(f"{name} has no frame_id column")
        key = str((name, "frame_index"))
        if key in columns:
            indices = np.asarray(columns[key], dtype=np.int64)
            indices_by_camera[name] = indices
            bad = np.flatnonzero(np.diff(indices) <= 0) + 1
            if len(bad):
                record["first_invalid_index_row"] = int(bad[0])
                record["invalid_index_steps"] = int(len(bad))
                if (relaxed and pairing is not None and camera_files is not None
                        and np.any(np.diff(indices) == 0)):
                    clock = []
                    for field in ("device_timestamp", "system_timestamp"):
                        column = str((name, field))
                        clock.append(_number(columns[column], column) if column in columns else None)
                    verified[name] = repeats.verify(
                        name, camera_files[name], indices, frame_ids.get(name), *clock,
                        t, tolerance, correct=correct_camera_timing,
                    )
                    record.update(verified_repeats=int(len(bad)),
                                  max_continuous_drift_ms=verified[name].drift_ms)
                else:
                    invalid.append(
                        (int(bad[0]), f"{name} has repeated or reversed source frame indices")
                    )
                    good[bad - 1] = False
        key = str((name, "device_timestamp"))
        if key in columns:
            raw = _number(columns[key], key)
            devices[name] = raw
            if name not in verified and (np.diff(raw) <= 0).any():
                issues.append(f"{name} device timestamps do not advance")
                good &= np.diff(raw) > 0
            # Different hardware clocks can have unrelated starting values.
            drift = 1000 * ((raw - raw[0]) - (t - t[0]))
            jumps = np.abs(np.diff(drift)) > tolerance
            record["device_interval_mismatches"] = int(jumps.sum())
            record["max_abs_drift_ms"] = float(np.max(np.abs(drift)))
            if name not in verified and (jumps.any() or record["max_abs_drift_ms"] > tolerance):
                issues.append(
                    f"{name} elapsed device time diverges from the row clock "
                    f"by up to {record['max_abs_drift_ms']:.2f} ms"
                )
            if name not in verified:
                good &= ~jumps
        key = str((name, "system_timestamp"))
        if key in columns:
            system[name] = _number(columns[key], key)
            advancing = np.diff(system[name]) > 0
            record["nonincreasing_system_steps"] = int((~advancing).sum())
            if name in verified:
                advancing |= verified[name].repeated[1:]
            if not advancing.all():
                host_issues[name] = f"{name} system timestamps do not advance"
                issues.append(host_issues[name])
                good &= advancing
        else:
            issues.append(f"{name} has no system_timestamp column. Clock offset is unverified")
    # Compare only fresh observations at the same slot. A missing camera
    # contributes no value to the clock estimates.
    aligned = {c: verified[c].take(s) if c in verified else s for c, s in system.items()}
    for name in cameras:
        if name == reference:
            continue
        record = details[name]
        if name in steps and reference in steps:
            bad = np.flatnonzero(steps[name] != steps[reference]) + 1
            record["unequal_steps"] = len(bad)
            if len(bad):
                record["first_unequal_row"] = int(bad[0])
                if not relaxed:
                    issues.append(
                        f"{name} frame IDs advance differently at {len(bad)} intervals "
                        f"starting at AVI row {bad[0]}"
                    )
        if name in system and reference in system:
            diff = aligned[name] - aligned[reference]
            if not np.isfinite(diff).any():
                raise ValueError("No shared system times to check camera timing")
            offset = float(np.nanmedian(diff))
            p95 = float(np.nanpercentile(np.abs(diff), 95))
            outside = np.abs(diff) * 1000 > tolerance
            record.update(
                median_skew_ms=offset * 1000,
                p95_abs_skew_ms=p95 * 1000,
                skewed_rows=int(outside.sum()),
                longest_skew_run=_max_run(outside),
                suggested_offset_rows=int(np.rint(-offset / dt)),
            )
            if p95 * 1000 > tolerance or record["longest_skew_run"] >= 5:
                alerts[name] = (
                    f"{name} system time differs from {reference} by a median "
                    f"{offset * 1000:+.2f} ms (95th absolute percentile {p95 * 1000:.2f} ms, "
                    f"{record['skewed_rows']} rows over {tolerance:g} ms)"
                )
    unreliable = set(frame_ids) != set(cameras) or any(
        info.get("invalid_id_steps") or info.get("unequal_steps") for info in details.values()
    )
    if relaxed and unreliable:
        if set(indices_by_camera) != set(cameras) or set(devices) != set(cameras):
            raise ValueError("Relaxing frame IDs requires frame indices and device clocks for every view")
        # Do not let corrupted trigger labels create artificial breaks in movement.
        # Real gaps in recording time and source frame indices remain barriers.
        for name, values in indices_by_camera.items():
            if name in verified:
                # A verified hole in one view is not a gap in the other cameras.
                aligned_indices = verified[name].take(values.astype(float))
                step = np.diff(aligned_indices)
                good &= ~np.isfinite(step) | (step == 1)
            else:
                good &= np.diff(values) == 1
        LOG.warning("Unreliable frame IDs. Use reference_row within this session, not external trigger joins.")
    elif relaxed:
        good &= steps[reference] == 1
    report["discontinuous_intervals"] = int((~good).sum())
    if pairing is None or invalid:
        issues.extend(alerts.values())
    else:
        pairing.update(system=system, aligned=aligned, repeats=verified, alerts=alerts, frame_ids=frame_ids,
                       devices=devices, indices=indices_by_camera, host_issues=host_issues,
                       frame_id_qc=frame_id_qc, unreliable_ids=unreliable)
    if invalid:
        report["first_invalid_row"] = min(invalid)[0]
        raise ValueError(
            ". ".join(f"{message} starting at AVI row {row}" for row, message in sorted(invalid))
        )
    return t, good


def check_motion(ref_xy, other_xy, good, *, radius=8, step=5, probe=None, all_pairs=False):
    """Compare displacement vectors on the same uninterrupted points for every lag.

    Positive offsets select a later row of the other camera. A stationary
    subject, short clip or insufficient common tracking gives no lag estimate.
    """
    n = len(ref_xy)
    # Compare the original neighborhood with the one proposed by the clock.
    # Keep the same support at every lag, even for a large clock proposal.
    centers = [0]
    if probe is not None and abs(probe) >= radius:
        centers.append(probe)
    lags = sorted({c + i for c in centers for i in range(-radius, radius + 1)})
    lo, hi = lags[0], lags[-1]
    length = step + hi - lo
    if n <= length:
        return None
    valid = np.isfinite(other_xy).all(-1)
    x = ref_xy[step:] - ref_xy[:-step]
    # Require one uninterrupted acquisition segment across the full span.
    # Checking the two ends of each span avoids allocating a shift-sized matrix.
    segment = np.r_[0, np.cumsum(~good)]
    allowed = segment[length:] == segment[:-length]
    windows = np.lib.stride_tricks.sliding_window_view(
        valid, step + 2 * radius + 1, axis=0
    ).all(-1)
    count = n - length
    overlap = windows[:count] & windows[-count:]
    r, k = np.where(allowed[:, None] & overlap & np.isfinite(x[-lo:-hi]).all(-1))
    if len(r) < 30 or np.unique(r).size < 10:
        return None
    # Keep support identical across all lags. Sparse exclusions can change
    # which outliers land on the sampling grid, so use every pair for those runs.
    if not all_pairs and len(r) > 100000:
        sample = np.linspace(0, len(r) - 1, 100000, dtype=int)
        r, k = r[sample], k[sample]
    r = r - lo
    a = x[r, k]
    a = a - a.mean(0)
    power = np.sum(a * a)
    if power < len(a):  # less than one pixel RMS change
        return None
    scores = {}
    for lag in lags:
        b = other_xy[r + lag + step, k] - other_xy[r + lag, k]
        b -= b.mean(0)
        energy = np.sum(b * b)
        if energy < len(b):
            return None
        dot = np.sum(a * b)
        if probe is not None:
            # Before fitting a transform the camera axes may be rotated in the image.
            # Maximize the dot product over in-plane rotations, with no reflection.
            cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            dot = np.hypot(dot, cross)
        scores[lag] = float(dot / np.sqrt(power * energy))
    best = max(lags, key=lambda lag: (scores[lag], -abs(lag)))
    result = dict(
        pairs=len(r),
        shift_rows=best,
        peak_at_boundary=(best - 1 not in scores or best + 1 not in scores),
        zero_correlation=scores[0],
        best_correlation=scores[best],
    )
    if probe is not None:
        result["clock_correlation"] = scores[probe]
        result["search_ranges_inclusive"] = [[c - radius, c + radius] for c in centers]
    return result


def _image_tracks(view, matrix, rotation, target):
    """Express image tracks in common axes without using potentially occluded depths."""
    camera = np.asarray(matrix, dtype=float)
    transform = np.asarray(target, dtype=float) @ rotation @ np.linalg.inv(camera)
    uv = view[..., :2].astype(float)
    score = view[..., 3]
    usable = np.isfinite(uv).all(-1) & np.isfinite(score) & (score >= 0.45)
    rays = np.column_stack((uv[usable], np.ones(usable.sum()))) @ transform.T
    valid = rays[:, 2] > 1e-6
    xy = np.full_like(uv, np.nan)
    rows, points = np.where(usable)
    xy[rows[valid], points[valid]] = rays[valid, :2] / rays[valid, 2:]
    return xy


def plan_pairing(views, intrinsics, good, report, pairing, *, requested):
    """Map output row to source row in at most one view. A missing match is -1."""
    ref = report["reference"]
    timing = report["timing"]
    n = report["rows"]
    dt = report["median_interval_ms"]
    tol = report["limits"]["max_skew_ms"]
    system, alerts = pairing["aligned"], pairing["alerts"]
    log = report["time_alignment"] = dict(
        schema=1,
        requested=requested,
        applied=False,
        status="not_requested",
        reference_camera=ref,
        reference_timestamp="device_timestamp_ref",
        reference_clock_unchanged=True,
        reference_shift_ms=0.0,
        rows=n,
        median_interval_ms=dt,
        max_skew_ms=tol,
        min_match_fraction=0.90,
        min_eligible_match_fraction=0.98,
        nominal_offset_definition="applied_offset_rows * median_interval_ms",
        observation_shift_definition=(
            "Median camera system time at output row minus camera system time at source row (ms)"
        ),
        skew_definition="Camera minus reference system time (ms)",
        mapping="source_row = output_row + applied_offset_rows",
        missing="Zero-based [start, stop) output ranges with no camera sample",
        cameras={},
    )
    for name, rec in timing.items():
        log["cameras"][name] = dict(
            applied_offset_rows=0,
            nominal_offset_ms=0.0,
            observation_shift_rows=0,
            observation_shift_ms=0.0,
            withheld_rows=0,
            **{
                k: rec[k]
                for k in ("median_skew_ms", "p95_abs_skew_ms", "suggested_offset_rows")
                if k in rec
            },
        )

    def decline(reason):
        log.update(status="declined", reason=reason)
        report["issues"].append("No camera timing correction applied. " + reason)
        return None

    if not requested:
        return None
    strict_ids = pairing.get("frame_id_qc", "strict") == "strict"
    if set(system) != set(views) or (strict_ids and any("skipped_ids" not in r for r in timing.values())):
        return decline("Need frame IDs and system timestamps for every view.")
    if strict_ids and any(r.get("unequal_steps") for r in timing.values()):
        return decline("Frame IDs do not advance together.")
    if not alerts:
        log.update(status="within_tolerance")
        return None
    if len(views) < 3 or len(alerts) != 1:
        return decline("Need one camera with skew and two or more mutually aligned views.")
    name = next(iter(alerts))
    shift = timing[name]["suggested_offset_rows"]
    if shift == 0 or abs(timing[name]["median_skew_ms"]) <= tol:
        return decline("No persistent whole-row clock offset outside tolerance.")
    if n - abs(shift) < log["min_match_fraction"] * n:
        return decline("The proposed offset alone would leave fewer than 90% of rows matched.")

    rows = np.arange(n)
    idx = rows + shift
    inside = (idx >= 0) & (idx < n)
    segment = np.r_[0, np.cumsum(~good)]
    src = idx.clip(0, n - 1)
    eligible = inside & (segment == segment[src])
    anchor = system[ref].copy()
    if pairing["repeats"]:
        # When the reference exposure is absent, use another unshifted
        # camera for this skew check only. Never replace the stored clock.
        for other in system:
            if other not in (name, ref):
                anchor = np.where(np.isfinite(anchor), anchor, system[other])
        eligible &= np.isfinite(anchor) & np.isfinite(system[name][src])
    skew_ms = 1000 * (system[name][src] - anchor)
    keep = eligible & (np.abs(skew_ms) <= tol)
    if (
        keep.sum() < log["min_match_fraction"] * n
        or keep.sum() < log["min_eligible_match_fraction"] * eligible.sum()
    ):
        return decline("Too few continuous rows agree on a single clock offset.")

    tracks = [
        _image_tracks(views[c], intrinsics[c], np.eye(3), intrinsics[ref]) for c in (ref, name)
    ]
    motion = check_motion(*tracks, good, radius=9, probe=shift, all_pairs=bool(pairing["repeats"]))
    if motion is None:
        return decline("Insufficient shared movement to confirm the clock offset.")
    log["motion_before"] = motion
    if (
        abs(motion["shift_rows"] - shift) > 1
        or motion["peak_at_boundary"]
        or motion["clock_correlation"] < 0.5
        or motion["clock_correlation"] - motion["zero_correlation"] < 0.03
    ):
        return decline(
            f"Movement does not confirm {shift:+d} rows. Peak {motion['shift_rows']:+d} rows "
            f"(boundary={motion['peak_at_boundary']}), correlation "
            f"{motion['clock_correlation']:.3f} at the proposal vs "
            f"{motion['zero_correlation']:.3f} at zero. Need an interior peak within one row, "
            "correlation ≥0.50 and improvement ≥0.03."
        )

    log.update(status="applied", applied=True, camera=name)
    edges = np.flatnonzero(np.diff(np.r_[0, ~keep, 0])).reshape(-1, 2)
    log["cameras"][name].update(
        applied_offset_rows=shift,
        nominal_offset_ms=shift * dt,
        observation_shift_rows=-shift,
        observation_shift_ms=-1000 * float(np.nanmedian(system[name][idx[keep]] - system[name][keep])),
        matched_rows=int(keep.sum()),
        withheld_rows=int((~keep).sum()),
        withheld_output_ranges=edges.tolist(),
        median_skew_after_ms=float(np.median(skew_ms[keep])),
        p95_abs_skew_after_ms=float(np.percentile(abs(skew_ms[keep]), 95)),
        max_abs_skew_after_ms=float(np.max(abs(skew_ms[keep]))),
    )
    return np.where(keep, idx, -1)


def _isolated_reversal(event, pairing, timing, idx, good):
    """Require an isolated bad host sample inside an already excluded pairing window."""
    camera = event["camera"]
    if (idx is None or not timing["requested"] or not timing["applied"]
            or timing["camera"] != camera or camera == timing["reference_camera"]
            or event["step_ms"] >= 0):
        return False
    start, stop = event["output_start"], event["output_stop"]
    n = len(idx)
    # Both endpoints of the bad host step and every match across it must
    # already be absent. The pairs directly before and after must be valid.
    if (start < 1 or stop >= n or idx[start - 1] < 0 or idx[stop] < 0
            or np.any(idx[start:stop] != -1)):
        return False
    lo, hi = min(start - 1, idx[start - 1]), max(stop, idx[stop])
    i = event["source_row"]
    if not lo < i <= hi or np.count_nonzero(~good[lo:hi]) != 1:
        return False
    if any(plan.late[lo:hi + 1].any() for plan in pairing.get("repeats", {}).values()):
        # The independent raw-clock test below requires an unambiguous local timeline.
        return False
    for name in timing["cameras"]:
        for field in ("frame_ids", "indices", "devices"):
            values = pairing[field].get(name)
            if values is None:
                return False
            steps = np.diff(values[lo:hi + 1])
            if field == "devices":
                if np.any(abs(steps * 1000 - timing["median_interval_ms"]) > timing["max_skew_ms"]):
                    return False
            elif not np.all(steps == 1):
                return False
    # Only one host observation may disagree with the reference locally.
    # Check the raw times, including rows masked by the continuity barrier.
    offset = timing["cameras"][camera]["applied_offset_rows"]
    ref = pairing["system"][timing["reference_camera"]]
    src = pairing["system"][camera]
    skew = 1000 * (src[start + offset:stop + offset] - ref[start:stop])
    outliers = np.flatnonzero(np.abs(skew) > timing["max_skew_ms"]) + start + offset
    if len(outliers) != 1 or outliers[0] not in (i - 1, i):
        return False
    event["outlier_source_row"] = int(outliers[0])
    return True


def _audit_host_clock(report, pairing, idx, good):
    """Annotate the output timeline after spatial QC, without changing the pairing."""
    timing = report["time_alignment"]
    n = timing["rows"]
    events = []
    affected = np.zeros(n, dtype=bool)
    ref_ids = pairing["frame_ids"].get(timing["reference_camera"])
    incomplete = len(pairing["system"]) != len(timing["cameras"])
    for camera in pairing["host_issues"]:
        host = pairing["system"][camera]
        offset = timing["cameras"][camera]["applied_offset_rows"]
        abnormal = np.diff(host) <= 0
        if camera in pairing["repeats"]:
            abnormal &= ~pairing["repeats"][camera].repeated[1:]
        for row in np.flatnonzero(abnormal) + 1:
            i = int(row)
            # Project the two source rows i-1 and i onto the reference
            # timeline, including any pairing that crosses this clock break.
            start = max(0, min(i, i - 1 - offset))
            stop = min(n, max(i, i + 1 - offset))
            event = dict(camera=camera, source_row=i, step_ms=float(1000 * (host[i] - host[i - 1])),
                         output_start=start, output_stop=stop)
            if camera in pairing["frame_ids"]:
                event["source_frame_id"] = int(pairing["frame_ids"][camera][i])
            if camera in pairing["devices"]:
                device = pairing["devices"][camera]
                event["device_step_ms"] = float(1000 * (device[i] - device[i - 1]))
            if ref_ids is not None:
                event.update(first_frame_id=int(ref_ids[start]), last_frame_id=int(ref_ids[stop - 1]))
            event["isolated"] = _isolated_reversal(event, pairing, timing, idx, good)
            affected[start:stop] = True
            events.append(event)

    status = "unavailable" if incomplete else "clean"
    if events:
        status = "review"
        # A different camera, a duplicate, a failed motion/registration check,
        # or even one uncontained event leaves the original strict failure intact.
        issue = pairing["host_issues"].get(timing.get("camera"))
        if (not incomplete and issue is not None and len(pairing["host_issues"]) == 1
                and report["issues"] == [issue] and all(e["isolated"] for e in events)):
            report["issues"].remove(issue)
            status = "isolated_reversal"
            LOG.warning("Isolated host clock reversal on %s. Excluded this view on %d rows. "
                        "See time_alignment.host_clock and host_clock_affected.",
                        timing["camera"], affected.sum())
    timing["host_clock"] = dict(
        schema=1, status=status, event_count=len(events), affected_rows=int(affected.sum()),
        flag_dataset="host_clock_affected", events=events,
    )
    return affected


def _stage_pairing(source, folder, stage, views, maps):
    """Supply an isolated set of merge inputs. The original caches stay in AVI order."""
    original = source / "_proc" / folder
    target = stage.resolve() / "paired"
    target.mkdir()
    for cam in views:
        shutil.copyfile(original / (cam + ".toml"), target / (cam + ".toml"))
        filename = cam + ".pkl.gz"
        idx = maps[cam]
        if not np.array_equal(idx, np.arange(len(idx))):
            # Shift the complete (x, y, local height, score) observation for every node.
            paired = repeats.remap(views[cam], idx)
            joblib.dump(paired, target / filename)
            views[cam] = paired
        else:
            shutil.copyfile(original / filename, target / filename)
    # The Markovids loader joins kpoints_save_dir to the session's _proc directory.
    # An absolute path redirects just the observations, preserving the original clock.
    return str(target)


def _transforms(metadata, cameras, reference, issues):
    """Require the actual camera set from the merge, including the identity."""
    order = metadata["cameras"]
    if sorted(order) != sorted(cameras) or metadata["reference_camera"] != reference:
        raise ValueError("Merged camera set or reference differs from the requested inputs")
    result = {}
    for key, pair in metadata["transforms"].items():
        names = ast.literal_eval(key)
        if not isinstance(names, tuple) or len(names) != 2:
            raise ValueError(f"Expected a (camera, reference) tuple for {key}")
        source, target = names
        if target != reference or source not in cameras or source in result:
            raise ValueError(f"Unexpected or duplicate transform {key}")
        # Markovids reads numeric arrays directly. A numeric-looking string
        # must not pass this check and then fail inside matrix multiplication.
        rotation, shift = map(np.asarray, pair)
        if rotation.dtype.kind not in "iuf" or shift.dtype.kind not in "iuf":
            raise ValueError(f"Expected numeric rotation and translation for {source}")
        rotation = rotation.astype(float, copy=False)
        shift = shift.astype(float, copy=False)
        if (
            rotation.shape != (3, 3)
            or shift.shape != (3,)
            or not np.isfinite(rotation).all()
            or not np.isfinite(shift).all()
            or np.linalg.det(rotation) <= 0
        ):
            raise ValueError(f"Invalid rotation or translation for {source}")
        if source == reference and not (
            np.allclose(rotation, np.eye(3), atol=1e-5) and np.allclose(shift, 0, atol=1e-5)
        ):
            raise ValueError("Reference transform must be identity")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
            issues.append(f"{source} transform is not a rigid rotation")
        result[source] = rotation, shift
    if set(result) != set(cameras):
        raise ValueError("Missing camera transform")
    return result


def _load_views(source, folder, cameras, nodes, nrows):
    """Read only the same versioned per-camera files consumed by registration."""
    views = {}
    order = None
    if not nodes or not isinstance(nodes, list) or len(set(nodes)) != len(nodes):
        raise ValueError("Check the list of keypoints for registration")
    for name in cameras:
        path = source / "_proc" / folder / name
        meta = toml.load(str(path) + ".toml")
        labels = meta["node_names"]
        if (
            meta.get("camera", name) != name
            or meta.get("undistorted", True) is not True
            or len(set(labels)) != len(labels)
            or (order is not None and order != labels)
            or not set(nodes) <= set(labels)
        ):
            raise ValueError(f"{name} camera or ordered keypoint labels do not match")
        order = labels
        data = joblib.load(str(path) + ".pkl.gz")
        if data.shape != (nrows, len(labels), 4):
            raise ValueError(
                f"{name} has shape {data.shape}. Expected {nrows} timestamp rows, "
                f"{len(labels)} keypoints and 4 values per observation"
            )
        if not (source / "_bground" / (name + ".tiff")).is_file():
            raise ValueError(f"Missing registration background for {name}")
        if not np.issubdtype(data.dtype, np.floating):
            raise ValueError(f"{name} observations require floating point coordinates and scores")
        views[name] = data
    return views, order


def _project(view, path, intrinsic, distortion, transform):
    """Use the same undistorted quarter-mm backgrounds and optical axes as Markovids."""
    raw = tifffile.imread(path)
    matrix = np.asarray(intrinsic, dtype=float)
    coefficients = np.asarray(distortion, dtype=float)
    if (
        raw.ndim != 2
        or matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or matrix[0, 0] <= 0
        or matrix[1, 1] <= 0
        or not np.allclose(matrix[2], [0, 0, 1])
        or np.linalg.det(matrix) <= 0
        or coefficients.size not in (4, 5, 8, 12, 14)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError(f"Invalid background or intrinsics for {path.stem}")
    bg = cv2.undistort(raw.astype(float), matrix, coefficients.reshape(-1))
    if np.issubdtype(raw.dtype, np.integer):
        bg = np.rint(bg)
    x, y, height, score = np.moveaxis(view, -1, 0)
    keep = (
        np.isfinite(view).all(2)
        & (score >= 0.4)
        & (x >= 0)
        & (x < bg.shape[1])
        & (y >= 0)
        & (y < bg.shape[0])
    )
    xyz = np.full((*x.shape, 3), np.nan)
    z = bg[y[keep].astype(int), x[keep].astype(int)] / 4.0 - height[keep]
    rays = np.column_stack((x[keep], y[keep], np.ones(len(z)))) @ np.linalg.inv(matrix).T
    r, t = transform
    observations = (rays * z[:, None]) @ r.T + t
    observations[z <= 0] = np.nan
    xyz[keep] = observations
    # Keep the sign of transformed depth so QC can distinguish a bad
    # camera pose from missing measurements in the native view.
    return xyz


def _fit_support(views, source, intrinsics, distortion, report):
    """Require simultaneous, noncollinear correspondences for a new three-view fit."""
    if len(views) != 3:
        raise ValueError("A new rigid fit needs three cameras. Supply transforms for this rig.")
    points = {}
    for name, view in views.items():
        p = _project(
            view,
            source / "_bground" / (name + ".tiff"),
            intrinsics[name],
            distortion[name],
            (np.eye(3), np.zeros(3)),
        )
        p[view[..., 3] <= 0.65] = np.nan
        points[name] = p
    common = np.logical_and.reduce([np.isfinite(p).all(2) for p in points.values()])
    n = int(common.sum())
    rows = int(common.any(1).sum())
    report["fit_support"] = dict(points=n, rows=rows)
    if n < 3:
        raise ValueError(f"Only {n} common high-confidence points. Cannot estimate a rigid fit.")
    for name, p in points.items():
        cloud = p[common]
        # Work on differences directly. Rounding in a covariance matrix can
        # give a frozen camera with two repeated positions a spurious axis.
        cloud -= cloud[0].copy()
        if np.linalg.matrix_rank(cloud) < 2:
            raise ValueError(f"{name} needs noncollinear points to estimate a rigid fit")
    if n < 30 or rows < 10:
        report["issues"].append(f"Only {n} shared points across {rows} rows support the new fit")


def static_offset(p, base, valid, labels):
    """Estimate a shared translation in reference axes before per-frame corrections.

    Each well-supported landmark gets one vote. A large spread or a change
    between halves suggests a single translation is a poor explanation.
    """
    centers = []
    names = []
    for j, label in enumerate(labels):
        use = valid[:, j]
        if use.sum() >= 10:
            centers.append(np.median(p[use, j] - base[use, j], axis=0))
            names.append(label)
    if not centers or valid.sum() < 30:
        return None
    offset = np.median(centers, axis=0)
    residual = p[valid] - base[valid]
    result = dict(
        nodes=names,
        pairs=int(len(residual)),
        rows=int(valid.any(axis=1).sum()),
        median_xyz_mm=offset.tolist(),
        magnitude_mm=float(np.linalg.norm(offset)),
        median_node_scatter_mm=float(np.median(np.linalg.norm(centers - offset, axis=1))),
        median_error_mm=float(np.median(np.linalg.norm(residual, axis=1))),
        median_error_if_subtracted_mm=float(np.median(np.linalg.norm(residual - offset, axis=1))),
    )
    early = int(valid[: len(valid) // 2].sum())
    if min(early, len(residual) - early) >= 30:
        change = np.median(residual[:early], axis=0) - np.median(residual[early:], axis=0)
        result["half_change_mm"] = float(np.linalg.norm(change))
    return result


def check_registration(
    views, source, metadata, intrinsics, distortion, good, report, *, labels=None
):
    """Check the spatial fit before frame corrections and return reasons to refit.

    A timing discrepancy or insufficient shared tracking alone cannot be
    remedied by estimating a different rigid transform. Keep those warnings
    in the overall QC decision even when the spatial fit passes.
    """
    ref = report["reference"]
    issues = report["issues"]
    limits = report["limits"]
    spatial = []
    transforms = _transforms(metadata, views, ref, spatial)
    results = report["registration"] = {}
    columns = [labels.index(k) for k in report["nodes"]] if labels is not None else slice(None)
    base = tracks = None
    for name in [ref] + sorted(set(views) - {ref}):
        p = _project(
            views[name],
            source / "_bground" / (name + ".tiff"),
            intrinsics[name],
            distortion[name],
            transforms[name],
        )
        xy = _image_tracks(
            views[name][:, columns], intrinsics[name], transforms[name][0], intrinsics[ref]
        )
        if name == ref:
            base = p
            tracks = xy
            continue
        complete = report.get("time_alignment", {}).get("repeated_frames", {}).get("event_count", 0)
        motion = check_motion(tracks, xy, good, all_pairs=bool(complete))
        record = results[name] = {"motion": motion}
        if motion is not None:
            lag = motion["shift_rows"]
            if (
                abs(lag) >= 2
                and motion["best_correlation"] >= 0.5
                and motion["best_correlation"] - motion["zero_correlation"] >= 0.03
            ):
                issues.append(f"{name} movement best matches {ref} at offset {lag:+d} rows")
        common = (
            np.isfinite(p).all(2)
            & np.isfinite(base).all(2)
            & (views[name][..., 3] > 0.65)
            & (views[ref][..., 3] > 0.65)
        )
        valid = common & (p[..., 2] > 0)
        if labels is not None:
            offset = static_offset(p, base, valid, labels)
            if offset is not None:
                record["static_offset"] = offset
                if offset["magnitude_mm"] > limits["max_median_3d_mm"]:
                    spatial.append(
                        f"{name} estimated global offset from {ref} is {offset['magnitude_mm']:.1f} mm "
                        f"across {len(offset['nodes'])} keypoints"
                    )
        valid = valid[:, columns]
        n = int(valid.sum())
        count = int(valid.any(1).sum())
        record.update(pairs=n, rows=count)
        if n < 30 or count < 10:
            native = common[:, columns]
            if native.sum() >= 30 and native.any(1).sum() >= 10:
                spatial.append(f"{name} transform places too many points behind {ref}")
            else:
                issues.append(f"{name} has too few common high-confidence points to check registration")
            continue
        xyz = p[:, columns][valid]
        delta = xyz - base[:, columns][valid]
        uvw = xyz @ np.asarray(intrinsics[ref]).T
        uv = uvw[:, :2] / uvw[:, 2:]
        target = views[ref][:, columns, :2][valid]
        error = np.linalg.norm(delta, axis=1)
        pixels = np.linalg.norm(uv - target, axis=1)
        record.update(
            median_3d_mm=float(np.median(error)),
            p90_3d_mm=float(np.percentile(error, 90)),
            median_abs_z_mm=float(np.median(np.abs(delta[:, 2]))),
            median_reprojection_px=float(np.median(pixels)),
            p90_reprojection_px=float(np.percentile(pixels, 90)),
        )
        if (
            record["median_3d_mm"] > limits["max_median_3d_mm"]
            or record["median_reprojection_px"] > limits["max_median_reprojection_px"]
        ):
            spatial.append(
                f"{name} registration to {ref} has median error "
                f"{record['median_reprojection_px']:.1f} px, {record['median_3d_mm']:.1f} mm"
            )
    issues.extend(spatial)
    return spatial


def _screen_supplied(path, views, source, intrinsics, distortion, good, report, labels):
    """Evaluate the supplied rig on the paired observations before doing the merge.

    Registration QC only needs the camera measurements and transforms.
    Rejecting a saved fit here avoids running the full postprocessor twice.
    Only errors reading the transform file itself qualify for this recovery.
    """
    report["supplied_file"] = Path(path).name
    ref = report["reference"]
    candidate = dict(report, issues=[])
    reasons = []
    try:
        meta = dict(cameras=list(views), reference_camera=ref, transforms=toml.load(path))
        matrices = _transforms(meta, views, ref, reasons)
    except (OSError, ValueError, SyntaxError, TypeError, KeyError, IndexError, OverflowError) as exc:
        # Keep local directory names out of the merged metadata.
        message = exc.strerror if isinstance(exc, OSError) else str(exc)
        reasons.append(f"Invalid supplied transform ({type(exc).__name__}): {message}")
    if not reasons:
        reasons = check_registration(
            views, source, meta, intrinsics, distortion, good, candidate, labels=labels
        )
        if not reasons:
            report["registration"] = candidate["registration"]
            report["issues"].extend(candidate["issues"])
            return matrices
        report["supplied_registration"] = candidate["registration"]

    # A rejected candidate remains in the audit trail, not in the final issues.
    report.update(supplied_issues=reasons, refit_attempted=True, transform_source="session_fit")
    LOG.warning("Refitting after supplied registration failed QC: %s", " ".join(reasons))
    return None


def _ranges(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def _trigger_flags(timing, cameras, frame_ids, rows, mode):
    """Flag counter resets and disagreement without inventing any hardware trigger."""
    n = timing["rows"]
    # Camera counters may have different origins. Compare changes since row zero.
    relative = {c: ids - ids[0] for c, ids in frame_ids.items()}
    flags = np.zeros(n, dtype=bool)
    # A late counter does not get to outvote a camera that stayed on time.
    late = {c: np.zeros(n, bool) for c in cameras}
    for event in timing["repeated_frames"]["events"]:
        late[event["camera"]][event["source_row"]:event["missing_slot"] + 1] = True
    trusted = sum(~late[c] for c in relative)
    for name, mapping in zip(cameras, rows, strict=True):
        info = timing["cameras"][name]
        if name not in frame_ids:
            bad = np.ones(n, dtype=bool)
        else:
            matches = sum(~late[c] & (relative[name] == values) for c, values in relative.items())
            bad = late[name] | (matches * 2 <= trusted)
            bad[1:] |= np.diff(frame_ids[name]) <= 0
        info["frame_id_issue_source_ranges"] = _ranges(bad)
        # Mark the original label and any output receiving that source observation.
        flags |= bad
        used = mapping >= 0
        flags[used] |= bad[mapping[used]]
    status = "clean" if not flags.any() else "unreliable"
    if len(frame_ids) != len(cameras):
        status = "missing"
    timing["frame_id_qc"] = dict(
        schema=1, mode=mode, status=status, affected_rows=int(flags.sum()),
        affected_output_ranges=_ranges(flags), flag_dataset="frame_id_affected",
        row_dataset="reference_row",
    )
    return flags


def _write_triggers(path, cameras, timing, frame_ids, maps, host_affected, frame_id_qc,
                    repeat_affected):
    """Retain the acquisition trigger of each output row and each contributing view.

    The trigger is neither the video row nor a rounded timestamp. Do not
    renumber it at skipped triggers, acquisition breaks or shifted edges.
    """
    ref = timing["reference_camera"]
    n = timing["rows"]
    rows = np.stack([maps[name] for name in cameras])
    ids = np.full_like(rows, -1)
    for v, camera in enumerate(cameras):
        info = timing["cameras"][camera]
        info["frame_id_available"] = camera in frame_ids
        if camera not in frame_ids:
            continue
        ok = rows[v] >= 0
        ids[v, ok] = frame_ids[camera][rows[v, ok]]
        if ref in frame_ids:
            info["different_trigger_rows"] = int((ids[v, ok] != frame_ids[ref][ok]).sum())
    timing.update(
        frame_id_preserved=ref in frame_ids,
        source_cameras=list(cameras),
        source_row_dataset="source_row",
        source_frame_id_dataset="source_frame_id",
        missing_source=-1,
    )
    id_mask = _trigger_flags(timing, cameras, frame_ids, rows, frame_id_qc)
    with h5py.File(path, "r+") as h:
        repeats.write(h, timing, rows, cameras, repeat_affected)
        h["reference_row"] = np.arange(n, dtype=np.int64)
        h["reference_row"].attrs["camera"] = ref
        id_flags = h.create_dataset("frame_id_affected", data=id_mask, compression="lzf")
        for key in ("mode", "status", "affected_rows"):
            id_flags.attrs[key] = timing["frame_id_qc"][key]
        id_flags.attrs["reference_camera"] = ref
        clock = timing["host_clock"]
        mask = h.create_dataset(clock["flag_dataset"], data=host_affected, compression="lzf")
        for key in ("status", "event_count", "affected_rows"):
            mask.attrs[key] = clock[key]
        mask.attrs["reference_camera"] = ref
        if ref in frame_ids:
            timing["reference_frame_id_dataset"] = "frame_id"
            h["frame_id"] = frame_ids[ref]
            h["frame_id"].attrs["camera"] = ref
        for key, data in (("source_row", rows), ("source_frame_id", ids)):
            ds = h.create_dataset(key, data=data, compression="lzf", shuffle=True)
            ds.attrs["cameras"] = list(cameras)
            ds.attrs["missing"] = -1
    return rows


def _record_alignment(path, meta, report):
    """Keep merge-specific provenance beside the original Markovids metadata."""
    extra = dict(
        time_alignment=report["time_alignment"],
        registration_qc=dict(
            status="review" if report["issues"] else "pass",
            transform_source=report["transform_source"],
            refit_attempted=report["refit_attempted"],
            offset_definition="camera minus reference in reference XYZ, before frame corrections",
            static_offset_subtracted=False,
            cameras={
                name: r["static_offset"]
                for name, r in report["registration"].items()
                if "static_offset" in r
            },
        ),
    )
    for key in ("supplied_file", "supplied_issues"):
        if key in report:
            extra["registration_qc"][key] = report[key]
    if "conservative_cable" in report:
        extra["conservative_cable"] = report["conservative_cable"]
    if meta.keys() & extra.keys():
        raise ValueError("Session metadata already contains reserved alignment tables")
    # Preserve every original TOML value and verify the appended tables round trip.
    with path.open("a", encoding="utf-8") as dst:
        dst.write("\n" + toml.dumps(extra))
    parsed = toml.load(path)
    if any(parsed.get(k) != v for k, v in extra.items()):
        raise ValueError("Could not verify the merged alignment metadata")


def _publish_pair(stage, directory):
    """If HDF5 replacement fails, restore the original small metadata file."""
    metadata = directory / (MERGED + ".toml")
    previous = stage / "previous.toml"
    if metadata.is_file():
        shutil.copy2(metadata, previous)
    os.replace(stage / metadata.name, metadata)
    try:
        os.replace(stage / (MERGED + ".h5"), directory / (MERGED + ".h5"))
    except OSError:
        if previous.is_file():
            os.replace(previous, metadata)
        else:
            metadata.unlink()
        raise


def _publish_report(directory, report):
    path = directory / REPORT
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False, encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


def _stage_trimmed_clock(source, stage, videos):
    """Give QC and both Markovids merges the same clock without editing the session."""
    proc = stage / "_proc"
    proc.mkdir()
    for name in ("metadata.toml", "_bground"):
        (stage / name).symlink_to((source / name).resolve())
    for video in videos:
        (proc / Path(video).name).symlink_to(Path(video).resolve())
    with (
        (source / "_proc/timestamps.txt").open(newline="") as src,
        (proc / "timestamps.txt").open("w", newline="") as dst,
    ):
        reader = csv.reader(src)
        writer = csv.writer(dst)
        previous = next(reader)
        for row in reader:
            writer.writerow(previous)
            previous = row


def checked_registration(
    register, config_path, session, videos, mode, *, correct_camera_timing=False,
    conservative_cable=False, frame_id_qc="strict", timestamp_trims=None, **kwargs
):
    """Check a supplied registration first, refitting once on supported three-view rigs."""
    if mode not in ("warn", "strict", "off"):
        raise ValueError("alignment_check must be warn, strict or off")
    if frame_id_qc not in ("strict", "relaxed") or (
        frame_id_qc == "relaxed" and (mode == "off" or len(videos) < 2)
    ):
        raise ValueError("frame_id_qc must be strict or relaxed with checked multiview registration")
    if type(correct_camera_timing) is not bool or (
        correct_camera_timing and (mode == "off" or len(videos) < 2)
    ):
        raise ValueError(
            "correct_camera_timing requires a boolean and checked multiview registration"
        )
    if type(conservative_cable) is not bool or (
        conservative_cable and (
            mode == "off" or len(videos) != 3
            or kwargs["kpoints_save_dir"] != "_kpoints_v1_3d"
        )
    ):
        raise ValueError("Conservative cable processing requires a checked three-camera v1 merge")
    directory = Path(kwargs["alt_save_dir"])
    if len(videos) < 2 or mode == "off":
        result = register(config_path, session, **kwargs)
        if (directory / REPORT).is_file():
            # Never associate an earlier quality verdict with an unchecked rerun.
            _publish_report(directory, dict(schema=1, policy=mode, status="skipped"))
        return result

    directory.mkdir(exist_ok=True, parents=True)
    source = Path(session)
    report = dict(schema=1, policy=mode, frame_id_qc=frame_id_qc, published=False, status="failed", issues=[])
    try:
        config = toml.load(config_path)
        cameras = [Path(v).stem for v in videos]
        ref = config["reference_camera"]
        if (
            ref not in cameras
            or len(set(cameras)) != len(cameras)
            or not set(cameras) <= set(kwargs["intrinsics_matrix"])
            or not set(cameras) <= set(kwargs["distortion_coefficients"])
        ):
            raise ValueError("Expected distinct videos, reference and intrinsics for every camera")
        path = kwargs["transforms_path"] or None
        report.update(
            reference=ref,
            limits=_limits(config),
            nodes=config["incl_kpoints_fit_transform"],
            cameras=cameras,
            transform_source="supplied" if path else "session_fit",
            refit_attempted=False,
        )
        with tempfile.TemporaryDirectory(dir=directory) as work:
            kwargs["alt_save_dir"] = work
            stage = Path(work)
            trim = frame_id_qc == "relaxed" and any(timestamp_trims or ())
            if trim:
                if timestamp_trims != [1] * len(videos):
                    raise ValueError("Camera frame counts disagree. Cannot trim a shared clock.")
                LOG.warning("Omitting the final timestamp row missing from all camera videos")
                _stage_trimmed_clock(source, stage, videos)
                folder = source / "_proc" / kwargs["kpoints_save_dir"]
                kwargs["kpoints_save_dir"] = str(folder.resolve())
                source = stage
                session = str(stage)
            pairing = {}
            t, good = check_clock(
                source / "_proc/timestamps.txt", cameras, ref, report, pairing=pairing,
                frame_id_qc=frame_id_qc, camera_files=dict(zip(cameras, videos, strict=True)),
                correct_camera_timing=correct_camera_timing,
            )
            views, order = _load_views(
                source,
                kwargs["kpoints_save_dir"],
                cameras,
                config["incl_kpoints_fit_transform"],
                len(t),
            )
            if conservative_cable:
                from . import cable

                cable.validate(config, order, cameras, t, pairing["frame_ids"],
                               relaxed=frame_id_qc == "relaxed")
            cols = [order.index(k) for k in report["nodes"]]
            fit_views = {c: v[:, cols] for c, v in views.items()}
            for name, plan in pairing["repeats"].items():
                fit_views[name] = plan.take(fit_views[name])
            idx = plan_pairing(
                fit_views,
                kwargs["intrinsics_matrix"],
                good,
                report,
                pairing,
                requested=correct_camera_timing,
            )
            timing = report["time_alignment"]
            timing["timestamp_rows_trimmed"] = int(trim)
            if pairing["repeats"] and timing["status"] == "declined":
                raise ValueError("Alignment check requires review. " + timing["reason"])
            maps, repeat_affected = repeats.finish(timing, pairing, idx)
            report["issues"].extend(
                msg for c, msg in pairing["alerts"].items() if c != timing.get("camera")
            )
            if idx is not None or pairing["repeats"]:
                kwargs["kpoints_save_dir"] = _stage_pairing(
                    source, kwargs["kpoints_save_dir"], stage, views, maps
                )
                fit_views = {c: v[:, cols] for c, v in views.items()}
            checked = None
            if path and len(views) == 3:
                checked = _screen_supplied(
                    path, views, source, kwargs["intrinsics_matrix"],
                    kwargs["distortion_coefficients"], good, report, order,
                )
                if checked is None:
                    path = None
            kwargs["transforms_path"] = path
            if path is None:
                _fit_support(
                    fit_views,
                    source,
                    kwargs["intrinsics_matrix"],
                    kwargs["distortion_coefficients"],
                    report,
                )
            del fit_views
            register(config_path, session, **kwargs)
            if any(not (stage / (MERGED + ext)).is_file() for ext in (".h5", ".toml")):
                raise ValueError(
                    "Registration produced no complete merge. Check the session metadata."
                )
            with h5py.File(stage / (MERGED + ".h5")) as h:
                if (
                    h["merged_keypoints_raw"].shape != (len(t), len(order), 3)
                    or h["merged_keypoints_smooth"].shape != (len(t), len(order), 3)
                    or h["device_timestamp_ref"].shape != t.shape
                    or not np.allclose(h["device_timestamp_ref"][:], t, atol=1e-6, rtol=0)
                ):
                    raise ValueError("Merged trajectory and reference clock do not agree")
            meta = toml.load(stage / (MERGED + ".toml"))
            if "kpoints" in meta and meta["kpoints"]["node_names"] != order:
                raise ValueError("Merged labels differ from the input keypoints")
            if checked is None:
                check_registration(
                    views, source, meta, kwargs["intrinsics_matrix"],
                    kwargs["distortion_coefficients"], good, report, labels=order,
                )
            else:
                # Verify the merger used the exact rotations and translations we checked.
                actual = _transforms(meta, views, ref, report["issues"])
                if any(
                    not np.array_equal(a, b)
                    for c in checked
                    for a, b in zip(checked[c], actual[c], strict=True)
                ):
                    raise ValueError("Merged transforms differ from the supplied registration checked")
            LOG.info("Registration source: %s", report["transform_source"])
            host_affected = _audit_host_clock(report, pairing, idx, good)
            if report["issues"]:
                message = " ".join(report["issues"]) + f" See {directory / REPORT}"
                if mode == "strict" or (frame_id_qc == "relaxed" and pairing["unreliable_ids"]):
                    raise ValueError("Alignment check requires review. " + message)
                warnings.warn(message, UserWarning, stacklevel=2)
            rows = _write_triggers(
                stage / (MERGED + ".h5"), meta["cameras"], timing, pairing["frame_ids"], maps,
                host_affected, frame_id_qc, repeat_affected,
            )
            if conservative_cable:
                report["conservative_cable"] = cable.add_trajectory(
                    register, config_path, source, stage, kwargs, views, order,
                    meta, t, pairing["frame_ids"], rows,
                    valid_intervals=good if frame_id_qc == "relaxed" and pairing["unreliable_ids"] else None,
                )
            if pairing["repeats"]:
                with h5py.File(stage / (MERGED + ".h5"), "r+") as h:
                    repeats.mask_empty(h, rows)
            _record_alignment(stage / (MERGED + ".toml"), meta, report)
            _publish_pair(stage, directory)
        report.update(status="review" if report["issues"] else "pass", published=True)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        _publish_report(directory, report)
