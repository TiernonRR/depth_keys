"""Exercise the actual depth windows, staged camera edits and optimizer on a known surface."""

from pathlib import Path

import av
import h5py
import joblib
import numpy as np
import pytest
import tifffile
import toml
from depth_keys.post_processing import alignment, cable_fit
from depth_keys.post_processing import cable_surface as surf

CONFIG = Path(__file__).resolve().parents[1] / "example_configs/default_cable"


def test_narrow_return_plateau_empty_and_border():
    patches = np.full((5, 29, 29), 28, np.uint8)
    patches[1, :, 13:16] = 100
    patches[2] = 80
    patches[3, 13:16, 13:16] = 0
    patches[4] = 0
    height, suspect, flags, *_ = surf._spatial(patches)
    np.testing.assert_equal(suspect, [False, True, False, True, True])
    np.testing.assert_allclose(height, [28, 28, 80, 28, np.nan])
    np.testing.assert_equal(flags, [0, 0, 0, 0, surf.SPARSE | surf.UNSEEN])
    image = np.full((32, 32), 17, np.uint8)
    result = surf._crop(image, np.array([[0.0, 0.0], [14.0, 14.0], [np.nan, 3.0]]))
    assert result.shape == (3, 29, 29)
    assert np.count_nonzero(result[0]) == 15**2
    assert (result[1] == 17).all() and not result[2].any()


def test_neighborhood_checks_and_batches(monkeypatch):
    n = 26
    rows = np.arange(n)
    image = np.full((n, 100, 100), 27, np.uint8)
    image[8, 38:63, 49:52] = 90
    image[15:20, 38:63, 49:52] = 90
    image[22:] = 51
    tracks = np.tile([50.0, 50.0, 0.9], (n, 3, 1))
    tracks[7, 2, 2] = 0.1
    labels = ["back_top", "right_ear", "left_hip"]
    good = np.ones(n - 1, bool)
    good[11] = False

    def frames(path, mapping):
        np.testing.assert_equal(mapping, rows)
        yield from image

    monkeypatch.setattr(surf, "_aligned_frames", frames)
    out = []
    for batch in (3, 64):
        monkeypatch.setattr(surf, "BATCH", batch)
        out.append(surf.recover(None, rows, tracks, good, labels))
    for small, large in zip(*out, strict=True):
        np.testing.assert_equal(small, large)
    z, suspect, bits = out[0]
    assert z[8, 0] == 27 and suspect[8, 0] and bits[8, 0] == 0
    assert bits[8, 1] & surf.THIN and bits[8, 2] & surf.BAD_XY
    assert bits[17, 0] & surf.UNSEEN
    assert z[22, 0] == 51 and not suspect[22, 0]
    gap = [0, 1, 10, 11, 12, 13, n - 2, n - 1]
    assert np.isnan(z[gap]).all() and not suspect[gap].any()
    assert (bits[gap] == surf.GAP).all()
    with pytest.raises(ValueError, match="matching keypoints"):
        surf.recover(None, rows, tracks, good[:-1], labels)


def test_bone_and_finish_compiled_match_reference_loops():
    rng = np.random.default_rng(71)
    xyz = rng.normal(0, 0.1, (70, 4, 3))
    xyz[:, 1:, 0] += np.array([10, 20, 30])
    xyz[15, 1, 0] += 4
    xyz[40, 2] = np.nan
    xyz[46:, 0, 2] += 30
    conf = np.full(xyz.shape[:2], 0.9)
    conf[15, 1] = 0.25
    conf[:, 3] = 0
    geometry = cable_fit.targets(xyz, conf, np.array([[0, 1], [1, 2], [2, 3]]))
    np.testing.assert_equal(geometry[0], [[0, 1], [1, 2]])
    fitted, scores = cable_fit.bone_stage(xyz, conf, geometry)
    check, weights = xyz.copy(), conf.copy()
    adjust = getattr(cable_fit._adjust, "py_func", cable_fit._adjust)
    adjust(check, weights, *geometry, 2, 10, 0.75, 1.5)
    np.testing.assert_allclose(fitted, check, atol=1e-9)
    np.testing.assert_allclose(scores, weights, atol=1e-9)
    assert fitted[15, 1, 0] < xyz[15, 1, 0] and scores[15, 1] < conf[15, 1]
    good = np.ones(len(xyz) - 1, bool)
    good[45] = False
    kernel = cable_fit.savgol_coeffs(9, 3)
    smooth = cable_fit.finish(xyz, good)
    final = getattr(cable_fit._final, "py_func", cable_fit._final)
    np.testing.assert_allclose(smooth, final(xyz, good, kernel), atol=1e-9)
    assert smooth[45, 0, 2] < 1 and smooth[46, 0, 2] > 29 and np.isnan(smooth[40, 2]).all()
    assert cable_fit.finish(xyz, good, window=0) is xyz


def test_temporal_holes_and_review_stops():
    good = np.ones(69, bool)
    raw = np.full((70, 1, 3), 350.0)
    raw[2:34] = np.nan
    raw[56] = np.nan
    score = np.full((70, 1), 0.8)
    fit, out = cable_fit.temporal_stage(raw, score, good)
    assert np.isnan(fit[:34]).all()
    np.testing.assert_allclose(fit[34:], 350.0, atol=1e-6)
    assert out[56, 0] == pytest.approx(0.8 * np.exp(-0.1))
    assert np.isnan(cable_fit.temporal_stage(raw, score * 0, good)[0]).all()
    with pytest.raises(ValueError, match="Mismatched"):
        cable_fit.temporal_stage(raw, score[:-1], good)
    with pytest.raises(ValueError, match="positive"):
        cable_fit.temporal_stage(raw, score, good, cable_fit.Temporal(fps=0))
    with pytest.raises(ValueError, match="transition flags"):
        cable_fit.ranges(np.ones(20, bool), good)
    with pytest.raises(ValueError, match="T-1 clock"):
        cable_fit.support_distance(raw, good[1:])
    d = cable_fit.support_distance(raw, good)
    with pytest.raises(ValueError, match="taper width"):
        cable_fit.taper(raw, raw, d, width=0)
    with pytest.raises(ValueError, match="available observations"):
        cable_fit.taper(raw, np.nan_to_num(raw), d)


@pytest.mark.parametrize("trim", [0, 1])
def test_checked_remerge_keeps_original_and_edits_only_the_occluded_view(tmp_path, trim):
    """Use real gray FFV1 and a transparent mean in place of external registration."""
    import csv
    import json

    frames = 72
    contact = 34
    ids = np.arange(frames, dtype=np.int64) + 305
    ids[59:] += 2
    t = (ids - ids[0]) / 100.0
    proc = tmp_path / "_proc"
    folder = proc / "_kpoints_v1_3d"
    background = tmp_path / "_bground"
    folder.mkdir(parents=True)
    background.mkdir()
    cams = ["A", "B", "C"]
    reference = cams[1]
    config = toml.load(CONFIG / "config_cable.toml")
    config["reference_camera"] = reference
    path = tmp_path / "config.toml"
    path.write_text(toml.dumps(config))
    names = toml.load(CONFIG / "nodes.toml")["nodes"]
    node = names.index("back_bottom")
    columns = {"device_timestamp_ref": t}
    original = {}
    K = np.array([[520.0, 0, 320.0], [0, 520.0, 240.0], [0, 0, 1.0]])
    transforms = {}
    for c in cams:
        for key, values in (
            ("frame_id", ids),
            ("frame_index", np.arange(frames)),
            ("device_timestamp", t),
            ("system_timestamp", t),
        ):
            columns[str((c, key))] = values
        transforms[str((c, reference))] = [np.eye(3).tolist(), [0.0, 0.0, 0.0]]
        tifffile.imwrite(background / (c + ".tiff"), np.full((480, 640), 1600, "u2"))
        tracks = np.zeros((frames, len(names), 4), np.float32)
        tracks[:, :, 0] = 220 + np.arange(len(names)) * 12
        tracks[:, :, 1] = 240
        tracks[:, :, 2:] = [25, 0.9]
        if c == "C":
            tracks[contact, node, 2] = 97.0
        original[c] = tracks
        joblib.dump(tracks, folder / (c + ".pkl.gz"))
        (folder / (c + ".toml")).write_text(toml.dumps(dict(node_names=names, camera=c)))
        with av.open(str(proc / (c + ".avi")), "w", format="avi") as movie:
            stream = movie.add_stream("ffv1", rate=100)
            stream.width, stream.height, stream.pix_fmt = 640, 480, "gray"
            for r in range(frames):
                image = np.full((480, 640), 25, np.uint8)
                if c == "C" and r == contact:
                    x = int(tracks[r, node, 0])
                    image[:, x - 1 : x + 2] = 97
                movie.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="gray")))
            movie.mux(stream.encode())
    with (proc / "timestamps.txt").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))
        if trim:
            writer.writerow([values[-1] for values in columns.values()])
    clock = (proc / "timestamps.txt").read_bytes()
    rig = tmp_path / "fixed.toml"
    rig.write_text(toml.dumps(transforms))
    meta = dict(
        reference_camera=reference,
        cameras=cams[::-1],
        transforms=transforms,
        kpoints=dict(node_names=names),
    )
    calls = []
    fault = None

    def merge(config_path, source, *, kpoints_save_dir, alt_save_dir, transforms_path, **options):
        assert Path(config_path) == path
        with (Path(source) / "_proc/timestamps.txt").open() as stream:
            np.testing.assert_equal([float(row["device_timestamp_ref"]) for row in csv.DictReader(stream)], t)
        assert toml.load(transforms_path) == transforms
        out = Path(alt_save_dir)
        out.mkdir(exist_ok=True)
        incoming = {c: joblib.load(proc / kpoints_save_dir / (c + ".pkl.gz")) for c in cams}
        second = Path(kpoints_save_dir).name == "repaired"
        calls.append(second)
        for c in cams:
            expected = original[c].copy()
            if c == "C" and second:
                expected[contact, node, 2] = 25.0
            np.testing.assert_equal(incoming[c], expected)
        xyz = np.mean([incoming[c][:, :, :3] for c in cams], axis=0)
        xyz[:, :, 2] = 400 - xyz[:, :, 2]
        with h5py.File(out / "merged_keypoints.h5", "w") as f:
            f["device_timestamp_ref"] = t + (0.01 if second and fault == "time" else 0.0)
            f["merged_keypoints_raw"] = xyz
            if second and fault == "support":
                xyz[contact, node] = np.nan
            f["merged_keypoints_smooth"] = xyz
            f["merged_keypoints_confidence"] = np.full((*xyz.shape[:2], 3), 0.9, np.float32)
        saved = dict(meta)
        if second and fault == "order":
            saved["cameras"] = cams
        (out / "merged_keypoints.toml").write_text(toml.dumps(saved))

    def run():
        alignment.checked_registration(
            merge,
            str(path),
            str(tmp_path),
            [str(proc / (c + ".avi")) for c in cams],
            "warn",
            frame_id_qc="relaxed" if trim else "strict",
            timestamp_trims=[trim] * len(cams),
            conservative_cable=True,
            transforms_path=str(rig),
            kpoints_save_dir=folder.name,
            alt_save_dir=str(folder),
            intrinsics_matrix={c: K for c in cams},
            distortion_coefficients={c: np.zeros(5) for c in cams},
        )

    run()
    assert calls == [False, True]
    result = folder / "merged_keypoints.h5"
    paired = toml.load(result.with_suffix(".toml"))
    assert paired["time_alignment"]["timestamp_rows_trimmed"] == trim
    assert (proc / "timestamps.txt").read_bytes() == clock
    info = paired["conservative_cable"]
    assert info["repaired_observations"] == 1 and info["suspect_points"] == 1
    assert info["recipe"] == "guard_tapered" and info["cameras"] == cams[::-1]
    assert paired["time_alignment"]["frame_id_preserved"]
    with h5py.File(result) as f:
        np.testing.assert_equal(f["frame_id"][:], ids)
        np.testing.assert_equal(f["device_timestamp_ref"][:], t)
        before = f["merged_keypoints_smooth"][:]
        after = f["merged_keypoints_conservative"][:]
        np.testing.assert_equal(before[:, :3], after[:, :3])
        assert before[contact, node, 2] == 351.0
        assert after[contact, node, 2] == pytest.approx(375, abs=0.001)
        np.testing.assert_equal(f["cable_repaired_height_mm"].attrs["cameras"], cams[::-1])
        assert f["cable_repaired_height_mm"][0, contact, 0] == 25.0
        np.testing.assert_equal(f["cable_taper"][58:60], np.zeros((2, 10)))
    published = [result, result.with_suffix(".toml")]
    saved = [q.read_bytes() for q in published]
    for fault, message in [
        ("time", "reference clock"),
        ("order", "camera order"),
        ("support", "available observations"),
    ]:
        with pytest.raises(ValueError, match=message):
            run()
        assert [q.read_bytes() for q in published] == saved
        assert not json.loads((folder / alignment.REPORT).read_text())["published"]
    for c in cams:
        np.testing.assert_equal(joblib.load(folder / (c + ".pkl.gz")), original[c])
