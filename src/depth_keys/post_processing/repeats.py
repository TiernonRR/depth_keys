"""Exclude verified copies of frames before clock, registration and cable processing.

There are three distinct indices. A source row identifies an actual AVI image.
A slot indexes the synchronized clock before a possible whole-camera timing
correction. An output row indexes the original recording timeline. A repeated
source can cause a one-slot delay that persists until a camera catches up.
"""

import logging
from dataclasses import dataclass

import av
import numpy as np

LOG = logging.getLogger(__name__)


@dataclass
class RepeatPlan:
    source: np.ndarray  # clock slot -> original source row, -1 if absent
    repeated: np.ndarray  # original AVI row is a verified duplicate
    late: np.ndarray  # raw source belongs to the preceding clock slot
    events: list
    drift_ms: float  # largest elapsed-time divergence within a continuous run

    def take(self, values):
        """Project a clock or observations into slots without filling missing samples."""
        return remap(values, self.source)


def remap(values, rows):
    result = np.full_like(values, np.nan)
    use = rows >= 0
    result[use] = values[rows[use]]
    return result


def _check_images(path, n, repeats):
    """Decode only the suspected pairs, checking the two AVI presentation indices."""
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1:
            raise ValueError("Expected one depth stream to verify repeated frames")
        stream = movie.streams.video[0]
        if (
            stream.frames != n
            or stream.average_rate is None
            or stream.time_base * stream.average_rate != 1
        ):
            raise ValueError("Cannot verify repeated frames against the AVI timeline")
        for row in repeats:
            row = int(row)
            movie.seek(row - 1, stream=stream)
            frames = (f for f in movie.decode(stream) if f.pts is not None and f.pts >= row - 1)
            before, current = next(frames, None), next(frames, None)
            if (
                before is None
                or current is None
                or before.pts != row - 1
                or current.pts != row
                or not np.array_equal(before.to_ndarray(), current.to_ndarray())
            ):
                raise ValueError(
                    f"Repeated frame indices disagree with AVI pixels or time at row {row}"
                )


def verify(name, video, indices, ids, device, host, t, tolerance_ms, *, correct):
    """Only handle a complete freeze followed by recovery or a one-slot delay.

    The independent row clock must keep advancing. The signed change in
    elapsed device time detects a lost or regained slot. It is never inferred
    from frame IDs alone. The caller also checks actual inter-camera host
    times on the proposed mapping, and performs the usual motion and fit QC.
    """
    n = len(t)
    repeated = np.r_[False, np.diff(indices) == 0]
    starts = np.flatnonzero(repeated)
    if (
        device is None
        or host is None
        or np.any(indices < 0)
        or np.any(np.diff(indices) < 0)
        or not np.array_equal(np.diff(device) == 0, repeated[1:])
        or not np.array_equal(np.diff(host) == 0, repeated[1:])
        or np.any(np.diff(device) < 0)
        or (ids is not None and np.any(ids[starts] != ids[starts - 1]))
    ):
        raise ValueError(f"{name} repeated frame indices lack matching clock and trigger evidence")

    dt = np.diff(t)
    period = np.median(dt)
    device_dt = np.diff(device)
    difference = device_dt - dt
    change = np.rint(difference / period)
    lag = np.r_[0, np.cumsum(change)]
    late = lag == -1
    window = late[:-1] | late[1:]
    threshold = min(tolerance_ms / 1000, period / 4)
    # A delayed image just after a shared two-period step belongs to the
    # missing clock slot. Require ordinary delayed steps on both sides.
    regular = (abs(dt - period) <= threshold) & (change == 0)
    gap = np.zeros_like(window)
    if ids is not None:
        gap[1:-1] = regular[:-2] & regular[2:]
        gap &= late[:-1] & late[1:] & (abs(dt - 2 * period) <= threshold)
        gap &= (abs(device_dt - dt) <= threshold) & (abs(np.diff(host) - dt) <= threshold)
        gap &= (np.diff(indices) == 2) & (np.diff(ids) == 2)
    problems = {
        "camera is neither on time nor one frame behind": (lag[1:] != 0) & ~late[1:],
        "clock step disagrees with frame repetition": (change < 0) != repeated[1:],
        "irregular reference interval during delay": window & (abs(dt - period) > threshold) & ~gap,
        "clock difference is not a whole frame": abs(difference - change * period) > threshold,
    }
    bad = np.flatnonzero(np.logical_or.reduce(list(problems.values())))
    if len(bad):
        i = bad[0]
        reason = ", ".join(label for label, mask in problems.items() if mask[i])
        raise ValueError(
            f"{name} repeated frame indices have ambiguous device timing at AVI row {i + 1} "
            f"(zero-based, first repeat at row {starts[0]}) because {reason}. "
            f"Device step {device_dt[i] * 1000:.3f} ms, reference step {dt[i] * 1000:.3f} ms, "
            f"period {period * 1000:.3f} ms, tolerance {threshold * 1000:.3f} ms, "
            f"cumulative device shift {lag[i + 1]:+.0f} frames."
        )
    if np.any(late & ~repeated) and not correct:
        raise ValueError("Reassigning observations after a repeat requires --correct-camera-timing")

    # Shift fresh observations into the preceding slot without crossing a gap.
    source = np.arange(n, dtype=np.int64)
    events = []
    ends = np.flatnonzero(late & ~np.r_[late[1:], False])
    elapsed = (device - device[0]) - (t - t[0])
    error = np.max(abs(elapsed[~late]))
    for start, end in zip(starts, ends, strict=True):
        source[start:end] += 1
        source[end] = -1
        if start < end:
            # Measure drift relative to the last intact observation in the run.
            # A restart of the host clock is not an acceptable explanation.
            steps = 1 + gap[start:end]
            if np.any(np.diff(indices[start : end + 1]) != steps):
                raise ValueError(f"{name} delayed sequence contains a source index gap")
            expected = t[start:end] - t[start - 1]
            intervals = device[start + 1 : end + 1] - device[start - 1]
            error = max(error, np.max(abs(intervals - expected)[~gap[start:end]]))
            if ids is not None and np.any(np.diff(ids[start : end + 1]) != steps):
                raise ValueError(f"{name} delayed frames have conflicting trigger steps")
        event = dict(
            camera=name,
            source_row=int(start),
            duplicate_of=int(start - 1),
            frame_index=int(indices[start]),
            missing_slot=int(end),
            pixels_verified=True,
        )
        if ids is not None:
            event["frame_id"] = int(ids[start])
        missing = start + np.flatnonzero(gap[start:end])
        if len(missing):
            source[missing] = -1
            event["gap_source_rows"] = (missing + 1).tolist()
            event["gap_missing_slots"] = missing.tolist()
        events.append(event)
    if 1000 * error > tolerance_ms:
        raise ValueError(f"{name} elapsed device time diverges outside the verified repeats")
    _check_images(video, n, starts)
    LOG.warning("Excluding %d verified repeated images from %s", len(starts), name)
    return RepeatPlan(source, repeated, late, events, float(1000 * error))


def finish(timing, pairing, idx):
    """Compose source maps. Check fresh observations against simultaneous peers."""
    plans = pairing["repeats"]
    n = timing["rows"]
    rows = np.arange(n, dtype=np.int64)
    selected = timing.get("camera")
    maps = {}
    affected = np.zeros(n, bool)
    events = []
    moved = {}
    for name, info in timing["cameras"].items():
        slots = idx if name == selected else rows
        source = slots.copy()
        if name in plans:
            plan = plans[name]
            inside = slots >= 0
            source[inside] = plan.source[slots[inside]]
            for item in plan.events:
                start = item["source_row"]
                end = item["missing_slot"]
                offset = info["applied_offset_rows"]
                lo, hi = np.clip([start - offset, end + 1 - offset], 0, n)
                events.append(dict(item, output_start=int(lo), output_stop=int(hi)))
                affected[start] = True
                affected[lo:hi] = True
            if np.any(plan.repeated[source[source >= 0]]):
                raise ValueError("A repeated camera sample would be reused")
        if np.any(np.diff(source[source >= 0]) <= 0):
            raise ValueError("Camera mapping reuses a source observation")
        maps[name] = source
        moved[name] = (source >= 0) & (source != slots)
        if plans:
            missing = source < 0
            info.update(
                withheld_rows=int(missing.sum()),
                matched_rows=int((~missing).sum()),
                reassigned_rows=int(moved[name].sum()),
                withheld_output_ranges=np.flatnonzero(np.diff(np.r_[False, missing, False]))
                .reshape(-1, 2)
                .tolist(),
            )

    worst_skew = 0.0
    if plans:
        timing["mapping"] = (
            "Apply the camera offset to select a clock slot, then use source_row. "
            "A repeated source is never selected. -1 means unavailable."
        )
        clocks = {name: remap(pairing["system"][name], src) for name, src in maps.items()}
        limit = timing["max_skew_ms"]
        for name, realigned in moved.items():
            # A delayed image must have an independent peer agreeing in system time.
            # A disagreement cannot be excused just because device clock steps agree.
            confirmed = np.zeros(n, bool)
            for other in clocks:
                if other == name:
                    continue
                skew = 1000 * abs(clocks[name] - clocks[other])
                if np.any(affected & (skew > limit)):
                    raise ValueError("Camera times disagree after excluding repeated frames")
                worst_skew = max(
                    worst_skew, float(np.max(skew[affected & np.isfinite(skew)], initial=0))
                )
                confirmed |= (skew <= limit) & ~moved[other]
            if (realigned & ~confirmed).any():
                raise ValueError("A reassigned camera sample has no independent clock match")
    count = np.sum([m >= 0 for m in maps.values()], axis=0)
    timing["repeated_frames"] = dict(
        schema=1,
        status="excluded" if events else "clean",
        event_count=len(events),
        affected_rows=int(affected.sum()),
        reassigned_observations=sum(int(x.sum()) for x in moved.values()),
        no_aligned_view_rows=int((count == 0).sum()),
        events=events,
        source_mask_dataset="source_frame_repeated",
        flag_dataset="repeated_frame_affected",
        count_dataset="aligned_camera_count",
    )
    if plans:
        timing["repeated_frames"].update(
            max_pairwise_skew_ms=worst_skew,
            evidence="Same source index, device time, host time, pixels and trigger if available",
            detection_axis="source_row is the zero-based original AVI row, before clock correction",
            action="Exclude the repeated image. Match fresh delayed images only with independent timing support.",
            ranges="Half-open output rows. missing_slot precedes any nominal camera offset.",
            source_definition="source_row and source_frame_id describe the actual measurement. frame_id is unchanged.",
        )
        LOG.warning(
            "Excluded %d copies, reassigned %d fresh observations, %d rows without views. "
            "See time_alignment.repeated_frames.",
            len(events),
            timing["repeated_frames"]["reassigned_observations"],
            int((count == 0).sum()),
        )
    return maps, affected


def write(h, timing, rows, cameras, affected):
    """Keep pre-alignment repeat evidence distinct from post-alignment availability."""
    qc = timing["repeated_frames"]
    mask = np.zeros(rows.shape, bool)
    for event in qc["events"]:
        mask[cameras.index(event["camera"]), event["source_row"]] = True
    raw = h.create_dataset(qc["source_mask_dataset"], data=mask, compression="lzf")
    raw.attrs["cameras"] = list(cameras)
    raw.attrs["axis"] = "camera, original AVI row"
    raw.attrs["reference_camera"] = timing["reference_camera"]
    flags = h.create_dataset(qc["flag_dataset"], data=affected, compression="lzf")
    for key in (
        "status",
        "event_count",
        "affected_rows",
        "reassigned_observations",
        "no_aligned_view_rows",
    ):
        flags.attrs[key] = qc[key]
    count = np.sum(rows >= 0, axis=0, dtype=np.int32)
    ds = h.create_dataset(qc["count_dataset"], data=count, compression="lzf")
    ds.attrs["definition"] = (
        "Number of time-aligned camera images before per-keypoint confidence checks"
    )


def mask_empty(h, rows):
    """Do not let an interpolator report a pose at a time with no available camera."""
    empty = (rows < 0).all(axis=0)
    for start, stop in np.flatnonzero(np.diff(np.r_[False, empty, False])).reshape(-1, 2):
        for key in (
            "merged_keypoints_raw",
            "merged_keypoints_smooth",
            "merged_keypoints_conservative",
            "merged_keypoints_confidence",
            "post_processing_confidence",
        ):
            if key in h:
                h[key][start:stop] = np.nan
        if "proj_point_conf" in h:
            h["proj_point_conf"][:, start:stop] = np.nan
