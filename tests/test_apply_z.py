"""The legacy HDF5 contract, including independent backups for raw and smooth."""

import csv
import hashlib

import h5py
import numpy as np
import pytest
import toml
from click.testing import CliRunner
from numpy.testing import assert_array_equal

from depth_keys.cli import cli
from depth_keys.post_processing import apply_z as az
from depth_keys.post_processing.surface_z import BAD_XY, GAP, IMPLANT, UNSEEN


@pytest.fixture
def pair(tmp_path):
    session = tmp_path / "recording"
    proc = session / "_proc"
    merged = proc / "_kpoints_v1_3d" / "merged_keypoints.h5"
    merged.parent.mkdir(parents=True)
    side = tmp_path / "recovered.h5"
    (proc / "sync_metadata.toml").write_bytes(b"undistort = true\n")
    frames = np.arange(30)
    t = frames / 100
    with (proc / "timestamps.txt").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["device_timestamp_ref", "('a', 'frame_id')", "('b', 'frame_id')"]
        )
        for i in frames:
            writer.writerow([t[i], i + 20, i + 40])
    meta = {
        "cameras": ["a", "b"],
        "reference_camera": "b",
        "kpoints": {"node_names": ["left_ear", "back_top", "snout"]},
    }
    merged.with_suffix(".toml").write_text(toml.dumps(meta))
    with h5py.File(merged, "w") as f:
        f.attrs["project"] = "keep"
        for key, z in zip(az.FIELDS, [251.25, 280.125]):
            xyz = np.full((30, 3, 3), z, "f4")
            xyz[..., 0] = frames[:, None]
            xyz[..., 1] = [11, 44, 58]
            xyz[:, 1, 2] = 370
            xyz[[5, 7, 8, 11, 16, 22], 1, 2] = z
            xyz[6, 1] = np.nan
            xyz[9, 1, 2] = 355  # Exactly 15 mm short of the candidate.
            xyz[10, 1, 2] = 399
            f.create_dataset(key, data=xyz, compression="gzip").attrs["units"] = "mm"
        f[az.FIELDS[1]][[9, 11], 1, 2] = 370
        f["device_timestamp_ref"] = t + 1e-13
        f["merged_keypoints_confidence"] = np.ones((30, 3, 2), "f4")
        f["post_processing_confidence"] = np.ones((30, 3), "f4")
        f["proj_point_conf"] = np.ones((2, 30, 3), "f4")
        f["roi"] = np.ones((4, 5), "u1")
        f["roi_merged"] = np.zeros((20, 3))
        f["future_field"] = np.arange(4)
    with h5py.File(side, "w") as g:
        g.attrs.update(
            schema="depth_keys.surface.v1",
            complete=True,
            session=session.name,
            sync_sha256=az._sha256(proc / "sync_metadata.toml"),
            version_num=1,
            reference_camera="b",
            method="quadratic",
            registration="static",
            transform_sha256="c" * 64,
        )
        g["frame"] = frames
        g["frame_id"] = [frames + 40, frames + 20]
        g["time_s"] = t
        g["cameras"] = ["b", "a"]
        g["node_names"] = ["back_top", "left_ear"]
        g["xy_height_score"] = np.broadcast_to([12.0, 15.0, 30.0, 0.85], (2, 30, 2, 4))
        g["common_xyz_mm"] = np.broadcast_to(
            [[14.0, 33.0, 370.0], [1.0, 7.0, 355.0]], (30, 2, 3)
        )
        g["floor_xyz_mm"] = np.full((30, 2, 3), 30.0)
        g["review_bits"] = np.zeros((2, 30, 2), np.uint8)
        g["suspect"] = np.zeros((2, 30, 2), bool)
        g["suspect"][0, 5:23, 0] = True
        g["status"] = np.full((30, 2), 2, np.uint8)
        g["weight"] = np.full((2, 30, 2), 0.5)
        for i in [0, 1, 28, 29]:
            g["common_xyz_mm"][i] = np.nan
            g["review_bits"][:, i] = GAP
            g["weight"][:, i] = 0
            g["status"][i] = 0
        for i, code in [(7, 4), (8, 0)]:
            g["common_xyz_mm"][i, 0] = np.nan
            g["weight"][:, i, 0] = 0
            g["status"][i, 0] = code
        for i, reason in [(16, UNSEEN), (22, IMPLANT)]:
            g["review_bits"][0, i, 0] = reason
            g["weight"][:, i, 0] = [0, 1]
            g["status"][i, 0] = 1
    return session, merged, side


def test_export_preserves_old_readers_and_undo(pair, tmp_path):
    session, source, surface = pair
    snapshot = source.read_bytes()
    export = tmp_path / "candidate"
    args = [
        "apply-z",
        str(session),
        "--surface",
        str(surface),
        "--output-dir",
        str(export),
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output or result.exception
    assert "3 raw and 2 smoothed" in result.output
    assert source.read_bytes() == snapshot
    assert (export / "merged_keypoints.toml").read_bytes() == source.with_suffix(
        ".toml"
    ).read_bytes()
    with h5py.File(source) as before, h5py.File(export / source.name) as after:
        assert set(after) == set(before) | {"z_original"}
        assert after.attrs["project"] == before.attrs["project"]
        audit = after["z_original"]
        assert audit.shape == (30, 3, 2) and audit.compression == "gzip"
        assert audit.attrs["input_sha256"] == hashlib.sha256(snapshot).hexdigest()
        for key in set(before) - set(az.FIELDS):
            assert_array_equal(before[key][:], after[key][:])
        for i, key in enumerate(az.FIELDS):
            orig, updated = before[key][:], after[key][:]
            assert orig.dtype == updated.dtype
            assert (
                after[key].compression == "gzip" and after[key].attrs["units"] == "mm"
            )
            assert_array_equal(orig[..., :2], updated[..., :2])
            assert_array_equal(np.isnan(orig), np.isnan(updated))
            restore = audit[..., i]
            where = np.zeros((30, 3), bool)
            where[[5, 11, 16] if i == 0 else [5, 16], 1] = True
            assert_array_equal(np.isfinite(restore), where)
            assert np.isnan(restore[~where]).all()
            if i == 0:
                assert_array_equal(updated[..., 2][where], 370)
            else:
                assert (updated[..., 2][where] > 280).all()
                assert (updated[..., 2][where] <= 370).all()
            updated[..., 2][where] = restore[where]
            assert_array_equal(updated, orig)
    assert CliRunner().invoke(cli, args).exit_code != 0


@pytest.mark.parametrize("adjacent", [False, True])
def test_stage_only_the_reference_tiff_in_merge_search_order(pair, tmp_path, adjacent):
    session, source, surface = pair
    background = session / "_bground"
    background.mkdir()
    (background / "a.tiff").write_bytes(b"other")
    (background / "b.tiff").write_bytes(b"session floor")
    if adjacent:
        (source.parent / "b.tiff").write_bytes(b"adjacent floor")
    export = tmp_path / "candidate"
    az.apply_z(session, surface, output_dir=export)
    expected = b"adjacent floor" if adjacent else b"session floor"
    assert (export / "b.tiff").read_bytes() == expected
    assert not (export / "a.tiff").exists()
    assert (background / "b.tiff").read_bytes() == b"session floor"


def test_missing_background_warns_but_keeps_the_hdf5_export(pair, tmp_path, caplog):
    session, _, surface = pair
    path, counts = az.apply_z(session, surface, output_dir=tmp_path / "candidate")
    assert path.is_file() and path.with_suffix(".toml").is_file()
    assert counts == (3, 2)
    assert "b.tiff" in caplog.text and "markolab-segment-merge-kpms" in caplog.text


def test_stage_rejects_external_background_and_nonlocal_names(pair, tmp_path):
    session, source, surface = pair
    outside = tmp_path / "other.tiff"
    outside.write_bytes(b"unrelated")
    (source.parent / "b.tiff").symlink_to(outside)
    with pytest.raises(ValueError, match="within the session"):
        az.apply_z(session, surface, output_dir=tmp_path / "candidate")
    assert not (tmp_path / "candidate").exists()
    with pytest.raises(ValueError, match="basename"):
        az._stage_background(session, source, "../other", tmp_path)
    assert outside.read_bytes() == b"unrelated"


def test_failed_background_check_does_not_publish_a_merge(pair, tmp_path, monkeypatch):
    session, source, surface = pair
    path = source.parent / "b.tiff"
    path.write_bytes(b"original")
    copyfile = az.shutil.copyfile

    def copy_with_corruption(src, dst):
        copyfile(src, dst)
        if src == path:
            dst.write_bytes(b"damaged")

    monkeypatch.setattr(az.shutil, "copyfile", copy_with_corruption)
    with pytest.raises(ValueError, match="TIFF changed"):
        az.apply_z(session, surface, output_dir=tmp_path / "candidate")
    assert path.read_bytes() == b"original"
    assert not (tmp_path / "candidate").exists()


def test_install_requires_backup_and_cannot_be_reapplied(pair, tmp_path):
    session, source, surface = pair
    backup = tmp_path / "external" / "merge.bak"
    original = source.read_bytes()
    out, counts = az.apply_z(
        session, surface, in_place=True, backup=backup, min_views=2
    )
    assert out == source and counts == (2, 1)
    assert backup.read_bytes() == original
    assert list(source.parent.glob("*.h5")) == [source]
    installed = source.read_bytes()
    with pytest.raises(ValueError, match="already contains"):
        az.apply_z(session, surface, in_place=True, backup=tmp_path / "another")
    assert source.read_bytes() == installed
    assert not (tmp_path / "another").exists()


def test_reject_unavailable_outputs(pair, tmp_path):
    session, source, surface = pair
    original = source.read_bytes()
    for options in [
        {"in_place": True},
        {"in_place": True, "backup": session / "old.bak"},
        {"output_dir": session / "output"},
        {"backup": tmp_path / "old.bak"},
        {"in_place": True, "backup": surface},
        {
            "in_place": True,
            "backup": tmp_path / "backup",
            "output_dir": tmp_path / "out",
        },
        {"policy": "mistake"},
        {"min_views": 3, "output_dir": tmp_path / "three"},
    ]:
        with pytest.raises(ValueError):
            az.apply_z(session, surface, **options)
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    "problem",
    [
        "session",
        "reference_camera",
        "version_num",
        "sync_sha256",
        "schema",
        "complete",
        "frame",
        "frame_id",
        "time_s",
        "node_names",
        "cameras",
        "weight",
        "status",
        "common_xyz_mm",
        "review_bits",
        "xy_height_score",
        "device_timestamp_ref",
        "aliased",
        "linked",
        "wrong_shape",
    ],
)
def test_refuse_misaligned_or_unsafe_inputs(pair, tmp_path, problem):
    session, source, surface = pair
    with h5py.File(surface, "r+") as g, h5py.File(source, "r+") as h:
        if problem in g.attrs:
            g.attrs[problem] = False if problem == "complete" else "wrong"
        elif problem in ("time_s", "frame"):
            g[problem][8] += 1
        elif problem == "frame_id":
            g[problem][0, 5] += 1
        elif problem == "node_names":
            g[problem][0] = "unknown"
        elif problem == "cameras":
            g[problem][1] = "b"
        elif problem == "weight":
            g["weight"][0, 5, 0] = 0
        elif problem == "review_bits":
            g["review_bits"][0, 5, 0] = IMPLANT
        elif problem == "status":
            g["status"][5, 0] = 9
        elif problem == "xy_height_score":
            g["xy_height_score"][0, 5, 0, 3] = np.nan
        elif problem == "common_xyz_mm":
            g["common_xyz_mm"][5, 0, 2] = -2.0
        elif problem == "device_timestamp_ref":
            h[problem][5] += 0.001
        else:
            del h[az.FIELDS[0]]
            if problem == "linked":
                h[az.FIELDS[0]] = h5py.ExternalLink(str(surface), "/common_xyz_mm")
            elif problem == "aliased":
                h[az.FIELDS[0]] = h[az.FIELDS[1]]
            else:
                h[az.FIELDS[0]] = np.zeros((10, 2, 2))
    snapshot = source.read_bytes()
    backup = tmp_path / "old.bak"
    with pytest.raises(ValueError):
        az.apply_z(session, surface, in_place=True, backup=backup)
    assert source.read_bytes() == snapshot and not backup.exists()


@pytest.mark.parametrize("reason", [BAD_XY, IMPLANT, GAP])
def test_unreliable_view_cannot_trigger_an_edit(pair, tmp_path, reason):
    session, _, surface = pair
    with h5py.File(surface, "r+") as g:
        g["review_bits"][0, 16, 0] = reason
    out, counts = az.apply_z(session, surface, output_dir=tmp_path / "test")
    assert counts == (2, 1)
    with h5py.File(out) as h:
        assert np.isnan(h["z_original"][16, 1]).all()


def test_smooth_only_uses_contiguous_supported_runs(pair, tmp_path):
    session, _, surface = pair
    with h5py.File(surface, "r+") as g:
        g["common_xyz_mm"][16, 1, 2] = 385
        g["status"][20, 1] = 0
        g["common_xyz_mm"][20, 1] = np.nan
        g["weight"][:, 20, 1] = 0
        g["common_xyz_mm"][21:, 1, 2] = 200
    out, _ = az.apply_z(
        session, surface, policy="supported", output_dir=tmp_path / "test"
    )
    with h5py.File(out) as f:
        raw, smooth = (f[k][:] for k in az.FIELDS)
        assert raw[16, 0, 2] == 385
        assert 355 < smooth[16, 0, 2] < 385
        assert smooth[19, 0, 2] > 350 and smooth[21, 0, 2] == 200
        assert np.isnan(f["z_original"][20, 0]).all()
        assert np.isnan(f["z_original"][:, 2]).all()


def test_failed_backup_never_installs_partial_file(pair, tmp_path, monkeypatch):
    session, source, surface = pair
    snapshot = source.read_bytes()
    monkeypatch.setattr(
        az.shutil, "copyfileobj", lambda src, dest: dest.write(b"short")
    )
    with pytest.raises(ValueError, match="verification failed"):
        az.apply_z(session, surface, in_place=True, backup=tmp_path / "old.bak")
    assert source.read_bytes() == snapshot
    assert not list(source.parent.glob(".apply-z-*"))


def test_raw_rejections_propagate_and_keep_real_candidates():
    # Two adjacent proposed edits leave a discontinuity against an unsupported point.
    z = np.array([370.0, 260.0, 260.0, 260.0, 370.0, 250.0, 370.0])[:, None]
    new = np.full_like(z, 370)
    new[3] = np.nan
    take = np.ones_like(z, bool)
    expected = z.copy()
    expected[5] = 370
    assert_array_equal(az._repair_raw(z, new, take), expected)
    assert_array_equal(az._repair_raw(z[::-1], new[::-1], take)[::-1], expected)
    assert_array_equal(az._repair_raw(z, new, ~take), z)


def test_taper_cannot_cross_an_unavailable_row_or_move_other_nodes():
    prior = np.full((18, 2), 320.0)
    est = prior + 50
    delta = np.zeros_like(est)
    delta[6, 0] = 99.0
    est[7, 0] = np.nan
    y = az._repair_smooth(prior, est, delta)
    assert_array_equal(y[7:], prior[7:])
    assert_array_equal(y[:4], prior[:4])
    assert_array_equal(y[:, 1], prior[:, 1])
    assert_array_equal(y[4:7, 0], [324.0, 328.0, 324.0])
    assert np.max(np.abs(np.diff(y, axis=0))) <= 4


def test_step_limits_reversal_and_bounds_on_random_tracks():
    rng = np.random.default_rng(237)
    for n in (5, 15, 256):
        shape = n, 9
        z = rng.uniform(200, 410, size=shape).astype("f4")
        z[rng.random(shape) < 0.1] = np.nan
        est = rng.uniform(260, 390, size=shape).astype("f4")
        est[rng.random(shape) < 0.1] = np.nan
        hit = rng.random(shape) < 0.75
        raw = az._repair_raw(z, est, hit)
        assert_array_equal(np.isnan(raw), np.isnan(z))
        assert_array_equal(az._repair_raw(z[::-1], est[::-1], hit[::-1])[::-1], raw)
        assert_array_equal(raw[raw > z], est[raw > z])
        smooth = az._repair_smooth(z, est, raw - z)
        assert_array_equal(np.isnan(smooth), np.isnan(z))
        for result, lim in [(raw, 15), (smooth, 4)]:
            assert not (result < z).any()
            assert not (result > np.maximum(z, est) + 0.0001).any()
            assert not (
                np.abs(np.diff(result, axis=0))
                > np.maximum(lim, np.abs(np.diff(z, axis=0))) + 0.0001
            ).any()


def test_a_node_without_postprocessing_still_has_matching_tracks(pair, tmp_path):
    session, source, surface = pair
    with h5py.File(source, "r+") as f:
        f[az.FIELDS[1]][:, 1] = f[az.FIELDS[0]][:, 1]
    dest, counts = az.apply_z(session, surface, output_dir=tmp_path / "plain")
    assert counts == (3, 3)
    with h5py.File(dest) as f:
        assert_array_equal(f[az.FIELDS[0]][:, 1], f[az.FIELDS[1]][:, 1])
        assert_array_equal(f["z_original"][:, 1, 0], f["z_original"][:, 1, 1])


def test_backup_survives_failed_atomic_install(pair, tmp_path, monkeypatch):
    session, source, surface = pair
    snapshot = source.read_bytes()
    backup = tmp_path / "old.bak"

    def fail(*args):
        raise OSError("injected failure")

    monkeypatch.setattr(az.os, "replace", fail)
    with pytest.raises(OSError, match="injected failure"):
        az.apply_z(session, surface, in_place=True, backup=backup)
    assert backup.read_bytes() == source.read_bytes() == snapshot
    assert not list(source.parent.glob(".apply-z-*"))


def test_concurrent_application_cannot_replace_a_merge(pair, tmp_path):
    session, source, surface = pair
    lock = source.with_suffix(".apply-z.lock")
    lock.write_text("another job")
    orig = source.read_bytes()
    backup = tmp_path / "new.bak"
    with pytest.raises(FileExistsError):
        az.apply_z(session, surface, in_place=True, backup=backup)
    assert lock.read_text() == "another job"
    assert not backup.exists() and source.read_bytes() == orig


def test_supported_policy_keeps_legacy_point_order_when_legacy_is_a_subset(
    pair, tmp_path
):
    session, source, surface = pair
    # A 2-node surface can update a smaller merge by name in either order.
    meta = toml.load(source.with_suffix(".toml"))
    meta["kpoints"]["node_names"] = ["left_ear"]
    source.with_suffix(".toml").write_text(toml.dumps(meta))
    with h5py.File(source, "r+") as f:
        for name in az.FIELDS:
            subset = f[name][:, :1]
            del f[name]
            f[name] = subset
    out, counts = az.apply_z(
        session, surface, output_dir=tmp_path / "subset", policy="supported"
    )
    assert counts == (26, 26)
    with h5py.File(out) as f:
        assert_array_equal(f[az.FIELDS[0]][2:-2, 0, 2], 355)
        assert np.isnan(f["z_original"][:2]).all()
