"""Read-only alternative to the cached 3-D stage for synchronized depth sessions."""

import tomllib
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import av
import h5py
import numpy as np
from tqdm import tqdm

from .surface_io import decode, read_clock, read_implant, read_rig, read_tracks
from .surface_z import FLAG_KEY, recover_heights


def _write_chunks(out, rig, names, data, flags, suspect, registration):
    """Bound the temporary memory for back-projection and multi-view fusion."""
    n = data.shape[1]
    view_keys = {"camera_xyz_mm", "frame_offset_mm", "offset_support", "weight"}
    for start in range(0, n, 2048):
        rows = slice(start, min(n, start + 2048))
        view_rows = np.s_[:, rows]
        result = rig.register(
            data[view_rows], flags[view_rows], suspect[view_rows], names, registration
        )
        for key, values in result.items():
            if start == 0:
                shape = list(values.shape)
                time_axis = 1 if key in view_keys else 0
                shape[time_axis] = n
                out.create_dataset(
                    key,
                    shape=shape,
                    dtype=values.dtype,
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                )
            out[key][view_rows if key in view_keys else rows] = values


def recover_session(
    session,
    transform_path,
    output,
    *,
    registration="static",
    method="quadratic",
    node_path=None,
    implant_mask=None,
    start=0,
    count=None,
    version_num=1,
    decode_threads=2,
):
    """Create one new HDF5 sidecar. All frame ranges are zero-based, stop exclusive."""
    session = Path(session).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(session) or output.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError("Choose a new HDF5 file outside the session")
    if output.exists():
        raise FileExistsError(f"Output already exists at {output}")
    if registration not in ("static", "planar", "bounded"):
        raise ValueError("Invalid registration mode")
    if decode_threads < 1:
        raise ValueError("Choose at least one decoder thread per camera")
    proc = session / "_proc"
    sync = (proc / "sync_metadata.toml").read_bytes()
    transforms = Path(transform_path).read_bytes()
    rig = read_rig(
        session, tomllib.loads(sync.decode()), tomllib.loads(transforms.decode())
    )
    cameras = rig.cameras
    time_s, ids = read_clock(proc / "timestamps.txt", cameras)
    n = len(time_s)
    stop = n if count is None else start + count
    if not 0 <= start <= stop - 5 or stop > n:
        raise ValueError(f"Select at least five rows within the {n} recorded frames")
    rows = slice(start, stop)
    names = (
        None
        if node_path is None
        else tomllib.loads(Path(node_path).read_text())["nodes"]
    )
    tracks = []
    for camera in cameras:
        path = proc / f"_kpoints_v{version_num}_2d" / f"{camera}.slp"
        array, names = read_tracks(path, n, names)
        tracks.append(array[rows].copy())
    tracks = np.stack(tracks)
    mask_path = Path(implant_mask) if implant_mask is not None else None
    mask_digest = sha256(mask_path.read_bytes()).hexdigest() if mask_path else ""
    mask = read_implant(mask_path, cameras, names, n)
    if mask is not None:
        mask = mask[:, rows]
    with ExitStack() as stack:
        readers = [
            stack.enter_context(av.open(str(proc / f"{c}.avi"))) for c in cameras
        ]
        frames = zip(
            *(decode(reader, n, start, stop, decode_threads) for reader in readers),
            strict=True,
        )
        progress = stack.enter_context(
            tqdm(
                frames,
                total=stop - start,
                unit="frame",
                desc="Surface height",
                disable=None,
            )
        )
        height, suspect, flags = recover_heights(
            progress,
            tracks,
            time_s[rows],
            ids[:, rows],
            names,
            method=method,
            implant=mask,
        )
    data = np.empty((*height.shape, 4), np.float32)
    data[..., :2], data[..., 2], data[..., 3] = tracks[..., :2], height, tracks[..., 2]
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a second worker racing this one.
    # Consumers should reject an interrupted write (complete != True).
    with h5py.File(output, "x") as out:
        out.attrs.update(
            schema="depth_keys.surface.v1",
            complete=False,
            session=session.name,
            version_num=version_num,
            method=method,
            registration=registration,
            reference_camera=cameras[rig.ref],
            transform_sha256=sha256(transforms).hexdigest(),
            sync_sha256=sha256(sync).hexdigest(),
            implant_mask_sha256=mask_digest,
            review_flags=FLAG_KEY,
            status_key="0 missing, 1-3 contributing views, 4 disagreement over 15 mm",
            axes="V camera, T AVI row, K node. XY pixels, XYZ and height mm, time seconds.",
            floor_axes="X right, Y up, Z toward camera. Zero at the fitted reference floor.",
        )
        out["node_names"] = np.asarray(names, h5py.string_dtype())
        out["cameras"] = np.asarray(cameras, h5py.string_dtype())
        out["frame"] = np.arange(start, stop)
        out["frame_id"] = ids[:, rows]
        out["time_s"] = time_s[rows]
        out["R"] = rig.rotations
        out["translation_mm"] = rig.translations
        out["reference_basis"] = rig.basis
        out["plane_distance_mm"] = rig.distance
        for key, array in [
            ("xy_height_score", data),
            ("suspect", suspect),
            ("review_bits", flags),
        ]:
            out.create_dataset(
                key, data=array, compression="gzip", compression_opts=1, shuffle=True
            )
        _write_chunks(out, rig, names, data, flags, suspect, registration)
        # Same coordinates as the raw registration output. Never invent smoothed data.
        out["merged_keypoints_raw"] = out["common_xyz_mm"]
        out["device_timestamp_ref"] = out["time_s"]
        out.flush()
        out.attrs["complete"] = True
    return output
