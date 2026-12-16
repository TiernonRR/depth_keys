"""Exercise the installed command on tiny lossless videos with real SLEAP files."""

import csv
import json
import sys
from fractions import Fraction
from types import SimpleNamespace

import av
import cv2
import h5py
import numpy as np
import pytest
import sleap_io as sio
import toml
from click.testing import CliRunner
from numpy.testing import assert_allclose, assert_array_equal

from depth_keys.cli import cli
from depth_keys.post_processing import recovery
from depth_keys.post_processing import surface_io as io
from depth_keys.post_processing.surface_z import BAD_XY, GAP, IMPLANT


def make_camera(proc, camera, names, count):
    path = proc / f"{camera}.avi"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=100)
        stream.width, stream.height, stream.pix_fmt = 640, 480, "gray"
        for i in range(count):
            pixels = np.full((480, 640), 30, np.uint8)
            if camera == "a" and i == 5:
                pixels[:, 318:323] = 128
            frame = av.VideoFrame.from_ndarray(pixels, format="gray")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    video = sio.Video(filename=str(path), open_backend=False)
    skeleton = sio.Skeleton(nodes=list(names))
    labeled = []
    for i in range(count):
        if i == 1 and camera == "a":
            continue
        points = [[320 if name == "back_top" else 360, 240] for name in names]
        instance = sio.PredictedInstance.from_numpy(
            np.array(points, float),
            skeleton=skeleton,
            point_scores=np.full(len(names), 0.8),
        )
        labeled.append(sio.LabeledFrame(video=video, frame_idx=i, instances=[instance]))
    sio.save_slp(
        sio.Labels(labeled_frames=labeled),
        str(proc / "_kpoints_v1_2d" / f"{camera}.slp"),
    )


def make_clock(path, n=12, bad=False):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["device_timestamp_ref", str(("a", "frame_id")), str(("b", "frame_id"))]
        )
        for i in range(n):
            writer.writerow([i / 100, i + 10, i + 20 + (bad and i > 3)])


@pytest.fixture
def session(tmp_path):
    root = tmp_path / "session"
    proc = root / "_proc"
    (proc / "_kpoints_v1_2d").mkdir(parents=True)
    (root / "_bground").mkdir()
    make_clock(proc / "timestamps.txt")
    calibration = tmp_path / "rig.toml"
    nodes = tmp_path / "nodes.toml"
    nodes.write_text('nodes = ["back_top", "left_ear"]')
    cameras = ["b", "a"]
    k = [[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]]
    meta = dict(
        undistort=True,
        vid_camera_order=cameras,
        intrinsics_matrix={c: k for c in cameras},
        distortion_coeffs={c: ["np.float64(0)"] * 5 for c in cameras},
    )
    (proc / "sync_metadata.toml").write_text(toml.dumps(meta))
    with calibration.open("w") as stream:
        for c in cameras:
            key = json.dumps(str((c, "a")))
            print(
                f"{key} = {json.dumps([np.eye(3).tolist(), [0.0, 0.0, 0.0]])}",
                file=stream,
            )
            assert cv2.imwrite(
                str(root / "_bground" / f"{c}.tiff"),
                np.full((480, 640), 1600, np.uint16),
            )
            names = ["snout", "left_ear", "back_top"]
            make_camera(proc, c, names if c == "a" else names[::-1], 12)
    mask = tmp_path / "mask.csv"
    mask.write_text("camera,node,start,stop\n*,left_ear,6,7\nb,back_top,7,8\n")
    return root, calibration, nodes, mask


def test_sleap_rows_and_names_are_not_assumed_positional(session):
    root, _, _, _ = session
    proc = root / "_proc"
    path = proc / "_kpoints_v1_2d/a.slp"
    q, names = io.read_tracks(path, 12)
    assert names == ["snout", "left_ear", "back_top"]
    assert np.isnan(q[1]).all()
    assert_allclose(q[2, -1], [320, 240, 0.8])
    with pytest.raises(ValueError, match="duplicate node"):
        io.read_tracks(path, 12, ["unknown"])
    with pytest.raises(ValueError, match="Invalid"):
        io.read_tracks(path, 10)
    with av.open(str(proc / "a.avi")) as reader:
        result = list(io.decode(reader, 12, 5, 7))
    assert len(result) == 2 and result[0][240, 320] == 128
    with (
        av.open(str(proc / "b.avi")) as reader,
        pytest.raises(ValueError, match="FFV1"),
    ):
        next(io.decode(reader, 11, 0, 4))


def test_command_registers_without_mutating_the_session(session, tmp_path):
    pytest.importorskip(
        "markovids.pcl.surface", reason="requires companion registration patch"
    )
    root, tr, nodes, mask = session
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    output = tmp_path / "out" / "recovered.h5"
    args = [
        "recover-z",
        str(root),
        "--transform-path",
        str(tr),
        "--output",
        str(output),
        "--node-path",
        str(nodes),
        "--implant-mask",
        str(mask),
        "--start",
        "1",
        "--count",
        "10",
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output or result.exception
    assert {p: p.stat().st_mtime_ns for p in root.rglob("*")} == before
    with h5py.File(output) as h:
        assert h.attrs["complete"] and h.attrs["registration"] == "static"
        assert h.attrs["reference_camera"] == "a"
        assert list(h["cameras"].asstr()) == ["b", "a"]
        assert list(h["node_names"].asstr()) == ["back_top", "left_ear"]
        assert_array_equal(h["frame_id"][:, 0], [21, 11])
        assert_array_equal(h["frame"], np.arange(1, 11))
        assert_array_equal(h["review_bits"][:, :2], GAP)
        assert h["review_bits"][1, 2, 0] & BAD_XY
        assert h["suspect"][1, 4, 0]
        assert h["status"][4, 0] == 2
        assert_allclose(h["weight"][:, 4, 0], 0.5)
        assert_allclose(h["floor_xyz_mm"][4, 0], [0, 0, 30], atol=0.0001)
        assert_allclose(h["merged_keypoints_raw"][4, 0], [0, 0, 370], atol=0.0001)
        assert h["merged_keypoints_raw"].id == h["common_xyz_mm"].id
        assert (h["review_bits"][:, 5, 1] & IMPLANT).all()
        assert h["status"][5, 1] == 0
        assert np.isnan(h["floor_xyz_mm"][5, 1]).all()
        assert h["status"][6, 0] == 1
        assert "merged_keypoints_smooth" not in h
    result = CliRunner().invoke(cli, args)
    assert result.exit_code and "already exists" in result.output
    with pytest.raises(ValueError, match="five rows"):
        recovery.recover_session(root, tr, tmp_path / "other.h5", count=13)


def test_readers_fail_closed(tmp_path, monkeypatch):
    clock = tmp_path / "timestamps.txt"
    make_clock(clock, bad=True)
    with pytest.raises(ValueError, match="together"):
        io.read_clock(clock, ["a", "b"])
    with pytest.raises(ValueError, match="columns"):
        io.read_clock(clock, ["c"])
    make_clock(clock, n=4)
    with pytest.raises(ValueError, match="increasing"):
        io.read_clock(clock, ["b"])
    clock.write_text(clock.read_text() + "1,2\n")
    with pytest.raises(ValueError, match="Truncated"):
        io.read_clock(clock, ["a"])
    with pytest.raises(ValueError, match="header"):
        io.read_implant(clock, ["a"], ["node"], 5)
    clock.write_text("camera,node,start,stop\na,node,4,2\n")
    with pytest.raises(ValueError, match="interval"):
        io.read_implant(clock, ["a"], ["node"], 5)
    with pytest.raises(ValueError, match="outside"):
        recovery.recover_session(tmp_path, "absent", tmp_path / "bad.h5")
    with pytest.raises(ValueError, match="registration mode"):
        recovery.recover_session(
            tmp_path, "absent", tmp_path.parent / "bad.h5", registration="foo"
        )
    monkeypatch.setitem(sys.modules, "markovids.pcl.surface", None)
    with pytest.raises(RuntimeError, match="companion"):
        io.read_rig(tmp_path, {}, {})


def test_bad_pts_and_truncated_stream():
    codec = SimpleNamespace(name="ffv1", pix_fmt="gray", width=640, height=480)
    stream = SimpleNamespace(codec_context=codec, frames=10, time_base=Fraction(1, 100))
    reader = SimpleNamespace(
        streams=SimpleNamespace(video=[stream]), decode=lambda video: []
    )
    with pytest.raises(ValueError, match="Early"):
        next(io.decode(reader, 10, 0, 10))
    reader.decode = lambda video: [SimpleNamespace(pts=2)]
    with pytest.raises(ValueError, match="PTS"):
        next(io.decode(reader, 10, 0, 10))


def test_chunked_writer_preserves_time_axis_for_all_outputs(tmp_path):
    class RecordingRig:
        def register(self, data, flags, suspect, names, mode):
            assert data.shape[:-1] == flags.shape == suspect.shape
            assert mode == "planar" and names == ["a", "b"]
            row = data[..., 2]
            return {
                "camera_xyz_mm": data[..., :3],
                "frame_offset_mm": data[:, :, 0, :3],
                "offset_support": flags[:, :, 0],
                "weight": row,
                "status": row[0],
                "floor_xyz_mm": data[0, ..., :3],
            }

    tracks = np.zeros((3, 2052, 2, 4), np.float32)
    tracks[..., 2] = np.arange(2052)[None, :, None]
    flags = np.zeros(tracks.shape[:-1], np.uint8)
    flags[1, 2048] = 2
    with h5py.File(tmp_path / "chunks.h5", "x") as out:
        recovery._write_chunks(
            out, RecordingRig(), ["a", "b"], tracks, flags, flags > 0, "planar"
        )
        assert_array_equal(out["camera_xyz_mm"][:], tracks[..., :3])
        assert_array_equal(out["frame_offset_mm"][:], tracks[:, :, 0, :3])
        assert_array_equal(out["weight"][:], tracks[..., 2])
        assert_array_equal(out["floor_xyz_mm"][:], tracks[0, ..., :3])
        assert_array_equal(out["status"][:], tracks[0, ..., 2])
        assert out["offset_support"][1, 2048] == 2


def test_metadata_rejects_distorted_images_or_missing_background(monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules,
        "markovids.pcl.surface",
        SimpleNamespace(SurfaceRig=lambda *args: args),
    )
    meta = {
        "undistort": False,
        "vid_camera_order": ["a"],
        "intrinsics_matrix": {"a": np.eye(3)},
        "distortion_coeffs": {"a": ["np.float64(0.1)"] * 5},
    }
    with pytest.raises(ValueError, match="undistorted"):
        io.read_rig(tmp_path, meta, {})
    with pytest.raises(ValueError, match="basenames"):
        io.read_rig(
            tmp_path, dict(meta, undistort=True, vid_camera_order=["foo/bar"]), {}
        )
    meta["undistort"] = True
    with pytest.raises(ValueError, match="background"):
        io.read_rig(tmp_path, meta, {})
    (tmp_path / "_bground").mkdir()
    image = np.full((480, 640), 1480, np.uint16)
    assert cv2.imwrite(str(tmp_path / "_bground/a.tiff"), image)
    cameras, k, dist, raw, _ = io.read_rig(tmp_path, meta, {})
    assert cameras == ["a"]
    assert_array_equal(raw["a"], image)
    assert_allclose(k["a"], np.eye(3))
    assert_allclose(dist["a"], 0.1)
    assert io.read_implant(None, cameras, ["back_top"], 8) is None


def test_cli_explains_when_companion_package_is_missing(monkeypatch, tmp_path):
    root = tmp_path / "run"
    (root / "_proc").mkdir(parents=True)
    meta = root / "_proc/sync_metadata.toml"
    meta.write_text("undistort = true")
    monkeypatch.setitem(sys.modules, "markovids.pcl.surface", None)
    result = CliRunner().invoke(
        cli,
        [
            "recover-z",
            str(root),
            "--transform-path",
            str(meta),
            "--output",
            str(tmp_path / "out.h5"),
        ],
    )
    assert result.exit_code != 0 and "companion markovids" in result.output
    assert not (tmp_path / "out.h5").exists()


def test_recover_and_apply_complete_sleap_session(session, tmp_path):
    pytest.importorskip(
        "markovids.pcl.surface", reason="requires companion registration patch"
    )
    root, transforms, nodes, _ = session
    legacy = root / "_proc" / "_kpoints_v1_3d" / "merged_keypoints.h5"
    legacy.parent.mkdir()
    legacy.with_suffix(".toml").write_text(
        'cameras = ["a","b"]\nreference_camera = "a"\n[kpoints]\n'
        'node_names = ["left_ear","snout","back_top"]\n'
    )
    with h5py.File(legacy, "w") as f:
        f["device_timestamp_ref"] = np.arange(12) / 100
        for key, bad in [("raw", 260), ("smooth", 300)]:
            data = np.full((12, 3, 3), 370, np.float32)
            data[..., :2] = 0
            data[5, 2, 2] = bad
            f["merged_keypoints_" + key] = data
    side = tmp_path / "surface.h5"
    recovery.recover_session(root, transforms, side, node_path=nodes)
    export = tmp_path / "candidate"
    args = [
        "apply-z", str(root), "--surface", str(side), "--output-dir", str(export)
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output or result.exception
    assert (export / "a.tiff").read_bytes() == (root / "_bground" / "a.tiff").read_bytes()
    assert not (export / "b.tiff").exists()
    with h5py.File(export / legacy.name) as f:
        assert_array_equal(f["z_original"][5, 2], [260, 300])
        assert np.isfinite(f["z_original"][:]).sum() == 2
        assert f["merged_keypoints_raw"][5, 2, 2] == 370
        assert 300 < f["merged_keypoints_smooth"][5, 2, 2] <= 370
