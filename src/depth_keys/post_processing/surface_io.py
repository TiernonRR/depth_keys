"""Read a synchronized session without executing caches or changing its files."""

import csv
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import sleap_io as sio

IMAGE_SHAPE = (480, 640)


def _number(value):
    # Some sync_metadata.toml files contain strings such as np.float64(525.9).
    if (
        isinstance(value, str)
        and value.startswith(("np.float64(", "np.float32("))
        and value.endswith(")")
    ):
        value = value.split("(", 1)[1][:-1]
    return float(value)


def read_rig(session, sync, transforms):
    try:
        from markovids.pcl.surface import SurfaceRig
    except ModuleNotFoundError as exc:
        if exc.name not in ("markovids", "markovids.pcl.surface"):
            raise
        raise RuntimeError(
            "Install the companion markovids surface registration patch first"
        ) from exc

    if sync.get("undistort") is not True:
        raise ValueError("Expected already undistorted AVI and SLEAP coordinates")
    cameras = sync["vid_camera_order"]
    intrinsics, distortion, backgrounds = {}, {}, {}
    numbers = np.vectorize(_number, otypes=[float])
    for name in cameras:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("Expected camera basenames")
        intrinsics[name] = numbers(sync["intrinsics_matrix"][name])
        distortion[name] = numbers(sync["distortion_coeffs"][name])
        path = session / "_bground" / f"{name}.tiff"
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.shape != IMAGE_SHAPE:
            raise ValueError(f"Missing or wrong sized background at {path}")
        backgrounds[name] = raw
    return SurfaceRig(cameras, intrinsics, distortion, backgrounds, transforms)


def read_clock(path, cameras):
    """Use acquisition IDs by name. Source frame_index is not an AVI row number."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        fields = ["device_timestamp_ref", *(str((c, "frame_id")) for c in cameras)]
        if any(header.count(name) != 1 for name in fields):
            raise ValueError("Missing or duplicate timestamp / frame ID columns")
        time_col, *id_cols = map(header.index, fields)
        time_s, ids = [], []
        for row in rows:
            if len(row) != len(header):
                raise ValueError("Truncated timestamps row")
            time_s.append(float(row[time_col]))
            ids.append([int(row[i]) for i in id_cols])
    times = np.asarray(time_s)
    ids = np.asarray(ids, dtype=np.int64).T
    if (
        len(times) < 5
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not 0.009 < np.median(np.diff(times)) < 0.011
    ):
        raise ValueError(
            "Expected increasing reference times in seconds at about 100 Hz"
        )
    if (np.diff(ids, axis=1) <= 0).any() or np.any(
        np.diff(ids, axis=1) != np.diff(ids[0])
    ):
        raise ValueError("Camera frame IDs do not advance together")
    return times, ids


def read_tracks(path, n, requested=None):
    """Index the single animal by frame_idx, leaving absent predictions as NaN."""
    labels = sio.load_slp(str(path), open_videos=False)
    if (
        len(labels.videos) != 1
        or len(labels.skeletons) != 1
        or Path(labels.videos[0].filename).name != path.with_suffix(".avi").name
    ):
        raise ValueError(f"Expected one matching video and one skeleton in {path}")
    available = list(labels.skeletons[0].node_names)
    names = available if requested is None else list(requested)
    if (
        not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(available)) != len(available)
        or len(set(names)) != len(names)
        or not set(names).issubset(available)
    ):
        raise ValueError(f"Missing or duplicate node name in {path}")
    index = [available.index(name) for name in names]
    result = np.full((n, len(available), 3), np.nan, np.float32)
    seen = np.zeros(n, bool)
    for frame in labels.labeled_frames:
        i = frame.frame_idx
        if not 0 <= i < n or seen[i] or len(frame.instances) > 1:
            raise ValueError(f"Invalid, duplicate or multi-animal frame {i} in {path}")
        seen[i] = True
        if not frame.instances:
            continue
        points = frame.instances[0].points
        if len(points) != len(available) or "score" not in points.dtype.names:
            raise ValueError(f"Need scored predictions at frame {i} in {path}")
        result[i, :, :2] = points["xy"]
        result[i, :, 2] = points["score"]
        result[i, ~points["visible"]] = np.nan
    return result[:, index], names


def read_implant(path, cameras, names, n):
    """CSV intervals refer to original zero-based AVI rows, stop exclusive."""
    if path is None:
        return None
    mask = np.zeros((len(cameras), n, len(names)), bool)
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["camera", "node", "start", "stop"]:
            raise ValueError("Expected CSV header camera,node,start,stop")
        for camera, node, start, stop in reader:
            i = slice(None) if camera == "*" else cameras.index(camera)
            lo, hi = int(start), int(stop)
            if not 0 <= lo < hi <= n:
                raise ValueError("Invalid implant interval")
            mask[i, lo:hi, names.index(node)] = True
    return mask


def decode(reader, n, start, stop, threads=2):
    """FFV1 PTS in these synchronized AVIs are zero-based frame numbers."""
    if len(reader.streams.video) != 1:
        raise ValueError("Expected one video stream per camera")
    stream = reader.streams.video[0]
    codec = stream.codec_context
    if (
        codec.name != "ffv1"
        or codec.pix_fmt != "gray"
        or (codec.height, codec.width) != IMAGE_SHAPE
        or stream.frames != n
        or stream.time_base != Fraction(1, 100)
    ):
        raise ValueError(
            "Expected 640 x 480 gray FFV1 at 100 Hz, one frame per timestamp"
        )
    codec.thread_count = threads
    codec.thread_type = "FRAME"
    if start:
        reader.seek(start, stream=stream)
    expected = start
    for frame in reader.decode(video=0):
        if frame.pts is not None and frame.pts < start:
            continue
        if frame.pts != expected:
            raise ValueError(f"Expected AVI frame {expected}, got PTS {frame.pts}")
        yield frame.to_ndarray()
        expected += 1
        if expected == stop:
            return
    raise ValueError(f"Early end of AVI at frame {expected}")
