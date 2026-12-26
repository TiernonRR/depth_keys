"""Exercises the multiview checks with small camera streams and staged merges."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import joblib
import numpy as np
import pytest
import tifffile
import toml
from click.testing import CliRunner
from depth_keys.cli import cli
from depth_keys.post_processing import alignment as qc
from depth_keys.post_processing.conversion_computations import _prediction_rows

CAMS = ("left, one", "ref", "far")
REF = "ref"


def write_clock(path, t, *, offset=0, skip=None, drop=None, reverse=False):
    columns = {"device_timestamp_ref": t}
    for j, c in enumerate(reversed(CAMS)):
        ids = np.arange(len(t)) + 90 * j
        if c == CAMS[0]:
            if skip is not None:
                ids[skip:] += 1
            if reverse:
                ids[7] = ids[6]
        columns[str((c, "frame_id"))] = ids
        columns[str((c, "frame_index"))] = np.arange(len(t)) + 10 * j
        columns[str((c, "device_timestamp"))] = t + 12.0 * j
        columns[str((c, "system_timestamp"))] = t + (offset if c == CAMS[0] else 0)
    if drop is not None:
        columns.pop(str((CAMS[0], drop)))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(zip(*columns.values(), strict=True))


def report():
    return {"limits": dict(qc.DEFAULTS), "issues": [], "reference": REF}


def test_clock_compares_steps_and_system_offsets_by_name(tmp_path):
    path = tmp_path / "timestamps.txt"
    t = np.arange(300) / 100.0 - 2.0
    write_clock(path, t, offset=-0.0412, skip=114)
    r = report()
    times, good = qc.check_clock(path, CAMS, REF, r)
    np.testing.assert_equal(times, t)
    np.testing.assert_equal(np.where(~good)[0], [113])
    bad = r["timing"][CAMS[0]]
    assert bad["first_unequal_row"] == 114
    assert bad["unequal_steps"] == 1 and bad["suggested_offset_rows"] == 4
    assert bad["median_skew_ms"] == pytest.approx(-41.2)
    assert r["timing"]["far"]["unequal_steps"] == 0
    assert len(r["issues"]) == 2


@pytest.mark.parametrize("missing", ["frame_id", "system_timestamp"])
def test_incomplete_evidence_is_explicit(tmp_path, missing):
    p = tmp_path / "timestamps.txt"
    write_clock(p, np.arange(30) * 0.01, drop=missing)
    r = report()
    qc.check_clock(p, CAMS, REF, r)
    assert missing in r["issues"][0]


def test_shared_acquisition_break_is_never_used_for_motion(tmp_path):
    path = tmp_path / "timestamps.txt"
    t = np.arange(120) * 0.01
    t[60:] += 0.06
    write_clock(path, t)
    r = report()
    _, good = qc.check_clock(path, CAMS, REF, r)
    assert not good[59] and r["clock_breaks"] == 1
    assert r["discontinuous_intervals"] == 1
    assert qc.check_motion(np.zeros((120, 1, 2)), np.zeros((120, 1, 2)), good) is None


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        ("different\n0\n", "unique clock"),
        ("device_timestamp_ref,device_timestamp_ref\n0,0\n", "unique clock"),
        ("device_timestamp_ref,b\n1\n", "Incomplete"),
        ("device_timestamp_ref\n0\nbad\n", "numeric"),
        ("device_timestamp_ref\n0\ninf\n", "finite"),
        ("device_timestamp_ref\n1\n1\n", "strictly increasing"),
    ],
)
def test_invalid_clock_is_never_processed(tmp_path, contents, error):
    p = tmp_path / "timestamps.txt"
    p.write_text(contents)
    with pytest.raises(ValueError, match=error):
        qc.check_clock(p, CAMS, REF, report())


def test_reversed_frame_id(tmp_path):
    p = tmp_path / "timestamps.txt"
    write_clock(p, np.arange(100) * 0.01, reverse=True)
    r = report()
    with pytest.raises(ValueError, match="frame IDs starting at AVI row 7"):
        qc.check_clock(p, CAMS, REF, r)
    assert r["first_invalid_row"] == 7
    assert r["timing"][CAMS[0]]["invalid_id_steps"] == 1
    assert r["timing"][CAMS[0]]["first_invalid_id_row"] == 7


def test_motion_offset_direction_is_independent_of_clock():
    rng = np.random.default_rng(96)
    a = np.cumsum(rng.normal(size=(500, 3, 2)), axis=0)
    b = np.roll(a, 5, axis=0)
    b[:5] = np.nan
    good = np.ones(499, bool)
    good[122] = False
    m = qc.check_motion(a, b, good)
    assert m["shift_rows"] == 5
    assert m["best_correlation"] == pytest.approx(1)
    assert m["zero_correlation"] < 0.3
    assert qc.check_motion(b, a, good)["shift_rows"] == -5
    assert qc.check_motion(a, a * 0, good) is None
    assert qc.check_motion(a, b, good & False) is None
    assert qc.check_motion(a[:10], b[:10], good[:9]) is None


def fixture(root, *, offset=0.0, delay=0, translated=0.0, n=160, confidence=0.95):
    proc = root / "_proc"
    folder = proc / "_kpoints_v1_3d"
    sky = root / "_bground"
    folder.mkdir(parents=True)
    sky.mkdir()
    config = root / "config.toml"
    config.write_text('reference_camera="ref"\nincl_kpoints_fit_transform=["back","hip"]\n')
    names = ["back", "hip"]
    t = np.arange(n) * 0.01
    write_clock(proc / "timestamps.txt", t, offset=offset)
    rng = np.random.default_rng(801)
    points = np.zeros((n, 2, 4), dtype="f4")
    points[:, :, :2] = rng.uniform(20, 50, (n, 2, 2))
    points[:, :, 2] = 24
    points[:, :, 3] = confidence
    meta = dict(cameras=list(reversed(CAMS)), reference_camera=REF, transforms={})
    for c in CAMS:
        tifffile.imwrite(sky / (c + ".tiff"), np.full((72, 72), 1440, dtype="u2"))
        joblib.dump(
            np.roll(points, delay, axis=0) if c == CAMS[0] else points, folder / (c + ".pkl.gz")
        )
        (folder / (c + ".toml")).write_text(toml.dumps(dict(node_names=names, camera=c)))
        tx = translated if c == CAMS[0] else 0.0
        meta["transforms"][str((c, REF))] = [np.eye(3).tolist(), [float(tx), 0.0, 0.0]]
    k = np.array([[520.0, 0, 36.0], [0, 520.0, 36.0], [0, 0, 1.0]])
    options = dict(
        kpoints_save_dir=folder.name,
        alt_save_dir=str(folder),
        intrinsics_matrix={c: k for c in CAMS},
        distortion_coefficients={c: np.zeros(5) for c in CAMS},
        transforms_path=None,
        bundle_adjust=False,
    )

    def fake(path, session, **kwargs):
        assert str(path) == str(config) and session == str(root)
        stage = Path(kwargs["alt_save_dir"])
        with h5py.File(stage / "merged_keypoints.h5", "w") as h:
            h["device_timestamp_ref"] = t
            h["merged_keypoints_raw"] = points[:, :, :3]
            h["merged_keypoints_smooth"] = points[:, :, :3]
        (stage / "merged_keypoints.toml").write_text(toml.dumps(meta))

    return SimpleNamespace(
        config=config,
        run=fake,
        options=options,
        meta=meta,
        folder=folder,
        root=root,
        videos=[str(proc / (c + ".avi")) for c in CAMS],
        t=t,
    )


def call(f, mode="warn", register=None):
    qc.checked_registration(
        register or f.run, str(f.config), str(f.root), f.videos, mode, **f.options
    )
    return json.loads((f.folder / qc.REPORT).read_text())


def supply(f):
    """Use an actual transform file for the pre-merge camera checks."""
    path = f.root / "saved rig.toml"
    path.write_text(toml.dumps(f.meta["transforms"]))
    f.options["transforms_path"] = str(path)
    return path


def test_good_alignment_passes_and_preserves_input(tmp_path):
    f = fixture(tmp_path)
    original = (f.folder / "ref.pkl.gz").read_bytes()
    r = call(f, "strict")
    assert r["published"] and r["status"] == "pass" and not r["issues"]
    assert r["transform_source"] == "session_fit"
    assert not merge_metadata(f)["registration_qc"]["refit_attempted"]
    assert (f.folder / "merged_keypoints.h5").is_file() and (
        f.folder / "merged_keypoints.toml"
    ).is_file()
    assert r["registration"][CAMS[0]]["median_reprojection_px"] < 1e-6
    assert r["registration"]["far"]["motion"]["shift_rows"] == 0
    assert (f.folder / "ref.pkl.gz").read_bytes() == original


@pytest.mark.parametrize("mode, trims", [("strict", [1, 1, 1]), ("relaxed", [1, 0, 1])])
def test_shared_clock_requires_relaxed_qc_and_agreement(tmp_path, mode, trims):
    f = fixture(tmp_path)
    clock = tmp_path / "_proc/timestamps.txt"
    write_clock(clock, np.arange(len(f.t) + 1) * 0.01)
    original = clock.read_bytes()
    f.options.update(frame_id_qc=mode, timestamp_trims=trims)
    with pytest.raises(ValueError, match="timestamp rows|frame counts disagree"):
        call(f)
    assert clock.read_bytes() == original
    assert not json.loads((f.folder / qc.REPORT).read_text())["published"]


def test_errors_and_offsets_are_reported_separately(tmp_path):
    f = fixture(tmp_path, offset=-0.051, delay=5, translated=15.0)
    supply(f)
    with pytest.warns(UserWarning, match="offset"):
        r = call(f)
    assert r["published"] and r["status"] == "review" and r["refit_attempted"]
    assert r["transform_source"] == "session_fit"
    assert r["registration"] == r["supplied_registration"]  # fake returned the same bad fit
    rec = r["registration"][CAMS[0]]
    assert rec["motion"]["shift_rows"] == 5
    assert rec["median_reprojection_px"] > 8 and rec["median_3d_mm"] > 10
    assert rec["median_abs_z_mm"] == 0
    assert r["registration"]["far"]["median_3d_mm"] == 0
    assert r["timing"][CAMS[0]]["suggested_offset_rows"] == 5


def test_strict_stages_both_outputs_before_replacing_prior_merge(tmp_path):
    f = fixture(tmp_path, translated=20.0)
    paths = [f.folder / ("merged_keypoints" + s) for s in (".toml", ".h5")]
    for p in paths:
        p.write_bytes(b"previous")
    with pytest.raises(ValueError, match="requires review"):
        call(f, "strict")
    r = json.loads((f.folder / qc.REPORT).read_text())
    assert not r["published"] and r["status"] == "failed"
    assert all(p.read_bytes() == b"previous" for p in paths)
    assert not list(f.folder.glob("tmp*"))


@pytest.mark.parametrize(
    "problem",
    ["count", "metadata", "background", "intrinsics", "camera", "video", "output", "missing_ref"],
)
def test_incompatible_inputs_never_publish(tmp_path, problem):
    f = fixture(tmp_path)
    if problem == "count":
        joblib.dump(np.zeros((99, 2, 4)), f.folder / "far.pkl.gz")
    elif problem == "metadata":
        (f.folder / "far.toml").write_text('camera="far"\nnode_names=["hip","back"]\n')
    elif problem == "background":
        (tmp_path / "_bground/far.tiff").unlink()
    elif problem == "intrinsics":
        f.options["intrinsics_matrix"]["far"] = np.zeros((3, 3))
    elif problem == "camera":
        f.meta["cameras"] = ["ref", "far"]
    elif problem == "video":
        f.videos.append(f.videos[0])
    elif problem == "output":
        f.t[23] += 0.01
    else:
        f.meta["reference_camera"] = "far"
    with pytest.raises(ValueError):
        call(f)
    assert not (f.folder / "merged_keypoints.h5").exists()
    assert not json.loads((f.folder / qc.REPORT).read_text())["published"]


def test_missing_support_reported(tmp_path):
    f = fixture(tmp_path, confidence=0.2)
    supply(f)
    with pytest.warns(UserWarning, match="too few"):
        result = call(f)
    assert not result["refit_attempted"] and result["transform_source"] == "supplied"
    assert result["registration"]["far"] == {"motion": None, "pairs": 0, "rows": 0}


def test_transforms_must_match_cameras_and_reference(tmp_path):
    f = fixture(tmp_path)
    transforms = f.meta["transforms"]
    issue = []
    first = transforms[str(("far", REF))]
    first[0][0][0] = 0.96
    qc._transforms(f.meta, CAMS, REF, issue)
    assert issue and "rigid" in issue[0]
    first[0][0][0] = -1
    with pytest.raises(ValueError, match="rotation"):
        qc._transforms(f.meta, CAMS, REF, [])
    first[0][0][0] = 1
    transforms[str((REF, REF))][1][0] = 0.5
    with pytest.raises(ValueError, match="identity"):
        qc._transforms(f.meta, CAMS, REF, [])
    transforms.pop(str((REF, REF)))
    with pytest.raises(ValueError, match="Missing"):
        qc._transforms(f.meta, CAMS, REF, [])
    transforms[str(("other", REF))] = first
    with pytest.raises(ValueError, match="Unexpected"):
        qc._transforms(f.meta, CAMS, REF, [])


def test_custom_limits_and_invalid_policy(tmp_path):
    f = fixture(tmp_path, translated=7.0)
    with pytest.warns(UserWarning, match="registration"):
        assert call(f)["status"] == "review"
    with f.config.open("a") as g:
        g.write("[alignment_checks]\nmax_median_reprojection_px=13.0\n")
    assert call(f)["status"] == "pass"
    supply(f)
    assert not call(f, "strict")["refit_attempted"]
    with pytest.raises(ValueError, match="alignment_check"):
        call(f, "force")
    for k, v in (("max_skew_ms", 0), ("max_skew_ms", "bad"), ("typo", 2)):
        with pytest.raises(ValueError):
            qc._limits({"alignment_checks": {k: v}})


def test_legacy_and_single_camera_registration_keep_output_path(tmp_path):
    f = fixture(tmp_path)
    f.options["transforms_path"] = "unreadable.toml"
    calls = []

    def direct(*args, **kwargs):
        calls.append(kwargs)

    qc.checked_registration(direct, f.config, str(tmp_path), f.videos, "off", **f.options)
    qc.checked_registration(direct, f.config, str(tmp_path), f.videos[:1], "warn", **f.options)
    assert calls == [f.options, f.options]


def test_two_views_do_not_attempt_three_camera_fit(tmp_path):
    f = fixture(tmp_path, translated=30.0)
    f.videos.pop()
    f.meta["cameras"].remove("far")
    del f.meta["transforms"][str(("far", REF))]
    supply(f)
    with pytest.raises(ValueError, match="requires review"):
        call(f, "strict")
    report = json.loads((f.folder / qc.REPORT).read_text())
    assert not report["published"] and not report["refit_attempted"]
    assert report["transform_source"] == "supplied" and "fit_support" not in report


def test_rows_follow_sleap_frame_indices_and_gaps(tmp_path):
    def frames(*ids):
        return [SimpleNamespace(frame_idx=i) for i in ids]

    assert _prediction_rows(frames(2, 0, 1), tmp_path) == (3, [2, 0, 1])
    write_clock(tmp_path / "timestamps.txt", np.arange(20) / 100.0)
    assert _prediction_rows(frames(8, 0, 16), tmp_path) == (20, [8, 0, 16])
    for indices in [(3, 3), (-1,), (20,)]:
        with pytest.raises(ValueError):
            _prediction_rows(frames(*indices), tmp_path)


def test_alignment_policy_is_available_in_cli_and_batch(tmp_path, monkeypatch):
    monkeypatch.delenv("DEPTHKEYS_TRANSFORM", raising=False)
    monkeypatch.delenv("DEPTHKEYS_TRANSFORM_PATH", raising=False)
    nodes = tmp_path / "nodes.toml"
    nodes.write_text('nodes=["hip"]\n')
    calls = []
    monkeypatch.setattr("depth_keys.proc.process_directory", lambda **kw: calls.append(kw))
    runner = CliRunner()
    actual = runner.invoke(
        cli,
        [
            "compute-keypoints",
            str(tmp_path),
            "--node-path",
            str(nodes),
            "--compute-3d",
            "--alignment-check",
            "strict",
        ],
    )
    assert actual.exit_code == 0 and calls[0]["alignment_check"] == "strict"
    proc = tmp_path / "sample/_proc"
    proc.mkdir(parents=True)
    (proc / "cam.avi").touch()
    monkeypatch.setattr(
        "depth_keys.proc.check_directory",
        lambda *a, **kw: {"2d": True, "3d": False, "render": False},
    )
    batch = runner.invoke(
        cli,
        [
            "create-kpoint-batch",
            "--chk_dir",
            str(tmp_path),
            "--compute-3d",
            "--alignment-check",
            "strict",
        ],
    )
    assert batch.exit_code == 0 and "--alignment-check strict" in batch.output
    assert "--transform-path" not in batch.output
    monkeypatch.setenv("DEPTHKEYS_TRANSFORM", "rig.toml")
    batch = runner.invoke(cli, ["create-kpoint-batch", "--chk_dir", str(tmp_path), "--compute-3d"])
    assert batch.exit_code == 0 and "--transform-path rig.toml" in batch.output


def change_column(path, camera, field, modify):
    with path.open(newline="") as f:
        header, *rows = csv.reader(f)
    col = header.index(str((camera, field)))
    values = np.array([r[col] for r in rows], float)
    modify(values)
    for r, u in zip(rows, values, strict=True):
        r[col] = str(int(u)) if field in {"frame_id", "frame_index"} else str(u)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_brief_displacement_and_reference_clock_glitch(tmp_path):
    p = tmp_path / "timestamps.txt"
    t = np.arange(2000) / 100.0
    write_clock(p, t)
    change_column(
        p, "far", "system_timestamp", lambda a: a.__setitem__(slice(12, 20), a[12:20] + 0.008)
    )
    change_column(p, REF, "system_timestamp", lambda a: a.__setitem__(102, a[101]))
    r = report()
    _, good = qc.check_clock(p, CAMS, REF, r)
    assert not good[101]
    assert r["timing"][REF]["nonincreasing_system_steps"] == 1
    assert r["timing"]["far"]["longest_skew_run"] == 8
    assert r["timing"]["far"]["p95_abs_skew_ms"] == 0
    assert "ref system timestamps do not advance" in r["issues"]
    assert any("far system time differs" in u for u in r["issues"])


def test_only_compare_elapsed_device_times(tmp_path):
    p = tmp_path / "timestamps.txt"
    t = np.arange(1000) / 100.0
    write_clock(p, t)
    change_column(
        p, REF, "device_timestamp", lambda a: a.__setitem__(slice(55, None), a[55:] + 0.02)
    )
    r = report()
    _, good = qc.check_clock(p, CAMS, REF, r)
    assert not good[54] and good.sum() == len(t) - 2
    assert r["timing"][REF]["max_abs_drift_ms"] == pytest.approx(20)
    assert r["timing"][REF]["device_interval_mismatches"] == 1
    assert r["timing"]["far"]["max_abs_drift_ms"] < 1e-9
    assert len(r["issues"]) == 1 and "elapsed" in r["issues"][0]


def test_shift_uses_only_images_even_when_depth_is_missing(tmp_path):
    f = fixture(tmp_path, delay=4)
    supply(f)
    file = f.folder / (CAMS[0] + ".pkl.gz")
    a = joblib.load(file)
    a[..., 2] = np.nan
    joblib.dump(a, file)
    with pytest.warns(UserWarning, match="movement"):
        r = call(f)
    assert r["registration"][CAMS[0]]["motion"]["shift_rows"] == 4
    assert r["registration"][CAMS[0]]["pairs"] == 0


def test_trial_uses_multiview_check_and_can_reject_bad_clock(tmp_path, monkeypatch):
    from depth_keys.experiment import trial
    from markovids.pcl import pipeline
    from markovids.vid import io

    f = fixture(tmp_path, offset=-0.042)
    (tmp_path / "intrinsics.toml").write_text("value=1\n")
    data = (f.options["intrinsics_matrix"], f.options["distortion_coefficients"])
    monkeypatch.setattr(io, "format_intrinsics", lambda _: data)
    monkeypatch.setattr(pipeline, "registration_pipeline", f.run)
    monkeypatch.setattr(trial, "convert_2d_to_3d", lambda *a, **kw: None)
    t = trial.Trial(
        str(f.root),
        f.videos,
        base_dir=str(f.root.parent),
        version_num=1,
        intrinsics_file=str(tmp_path / "intrinsics.toml"),
        keypoints3d_output_path=str(f.folder),
    )
    with pytest.raises(ValueError, match="requires review"):
        t.compute_3d_keypoints(str(f.config), alignment_check="strict")
    assert not (f.folder / "merged_keypoints.h5").exists()
    with pytest.warns(UserWarning, match="system time differs"):
        t.compute_3d_keypoints(str(f.config))
    assert json.loads((f.folder / qc.REPORT).read_text())["published"]


def test_index_reversal_or_repeated_device_timestamp(tmp_path):
    p = tmp_path / "timestamps.txt"
    write_clock(p, np.arange(100) * 0.01)
    change_column(p, REF, "device_timestamp", lambda a: a.__setitem__(3, a[2]))
    r = report()
    _, good = qc.check_clock(p, CAMS, REF, r)
    assert not good[2] and not good[3]
    assert any("do not advance" in u for u in r["issues"])
    change_column(p, "far", "frame_index", lambda a: a.__setitem__(31, a[30]))
    with pytest.raises(ValueError, match="source frame indices"):
        qc.check_clock(p, CAMS, REF, report())


@pytest.mark.parametrize("problem", ["names", "fit", "empty", "output", "two", "distortion"])
def test_registration_metadata_must_match_the_input(tmp_path, problem):
    f = fixture(tmp_path)
    if problem == "names":
        f.meta["kpoints"] = {"node_names": ["hip", "back"]}
    elif problem == "fit":
        f.config.write_text('reference_camera="ref"\nincl_kpoints_fit_transform=["hip","hip"]\n')
    elif problem == "empty":
        f.run = lambda *args, **kwargs: None
    elif problem == "output":
        f.config.write_text('reference_camera="ref"\nincl_kpoints_fit_transform=[]\n')
    elif problem == "two":
        f.videos.pop()
    else:
        f.options["distortion_coefficients"][REF][2] = np.nan
    with pytest.raises(ValueError):
        call(f)
    assert not (f.folder / "merged_keypoints.h5").exists()
    assert json.loads((f.folder / qc.REPORT).read_text())["status"] == "failed"


def test_bypass_does_not_reuse_a_previous_pass(tmp_path):
    f = fixture(tmp_path)
    assert call(f, "warn")["status"] == "pass"
    assert call(f, "off")["status"] == "skipped"


def test_missing_device_columns_and_floating_point_background(tmp_path):
    f = fixture(tmp_path)
    write_clock(f.root / "_proc/timestamps.txt", f.t, drop="device_timestamp")
    tifffile.imwrite(tmp_path / "_bground/far.tiff", np.full((72, 72), 1440.0, dtype="float32"))
    assert call(f, "strict")["status"] == "pass"


@pytest.mark.parametrize("degenerate", [False, True])
def test_new_fit_needs_simultaneous_points_with_spatial_spread(tmp_path, degenerate):
    f = fixture(tmp_path)
    for j, c in enumerate(CAMS):
        path = f.folder / (c + ".pkl.gz")
        values = joblib.load(path)
        if degenerate:
            values[..., :2] = 20
        else:
            # Every pair overlaps, but there is no shared three-camera observation.
            values[j::3, :, 3] = 0.5
        joblib.dump(values, path)
    with pytest.raises(ValueError, match="noncollinear" if degenerate else "Only 0 common"):
        call(f, register=lambda *a, **kw: pytest.fail("should not attempt a new fit"))
    r = json.loads((f.folder / qc.REPORT).read_text())
    assert not r["published"] and r["fit_support"]["points"] == (320 if degenerate else 0)


def test_small_fit_support_requires_review(tmp_path):
    f = fixture(tmp_path, n=14)
    with pytest.warns(UserWarning, match="28 shared points"):
        r = call(f)
    assert r["fit_support"] == {"points": 28, "rows": 14}


def merge_metadata(f):
    return toml.load(f.folder / "merged_keypoints.toml")


@pytest.mark.parametrize("mode", ["warn", "strict"])
@pytest.mark.parametrize("tx,refit", [(1.0, False), (7.0, True), (30.0, True)])
def test_select_one_rig_after_pairing_and_preserve_its_provenance(tmp_path, mode, tx, refit):
    f = fixture(tmp_path, offset=-0.04, delay=4, translated=tx)
    path = supply(f)
    saved = path.read_bytes()
    f.options["correct_camera_timing"] = True
    calls = []

    def merge(config, session, **kwargs):
        calls.append(kwargs["transforms_path"])
        # Both supplied QC and the actual fit must use the paired camera rows.
        assert Path(kwargs["kpoints_save_dir"]).is_absolute()
        if kwargs["transforms_path"] is None:
            f.meta["transforms"][str((CAMS[0], REF))][1][0] = 0.0
        f.run(config, session, **kwargs)

    result = call(f, mode, merge)
    assert calls == [None if refit else str(path)]  # no wasted first merge
    assert path.read_bytes() == saved
    assert result["published"] and not result["issues"] and result["status"] == "pass"
    meta = merge_metadata(f)
    reg = meta["registration_qc"]
    assert reg["status"] == "pass"
    assert reg["refit_attempted"] is result["refit_attempted"] is refit
    assert reg["supplied_file"] == result["supplied_file"] == path.name
    source = "session_fit" if refit else "supplied"
    assert reg["transform_source"] == result["transform_source"] == source
    assert meta["transforms"] == f.meta["transforms"]
    assert meta["time_alignment"]["cameras"][CAMS[0]]["applied_offset_rows"] == 4
    assert result["registration"][CAMS[0]]["median_3d_mm"] == pytest.approx(0 if refit else tx)
    if refit:
        assert result["fit_support"]["rows"] == len(f.t) - 4
        assert result["supplied_registration"][CAMS[0]]["median_3d_mm"] == pytest.approx(tx)
        assert reg["supplied_issues"] == result["supplied_issues"]
        assert any("median error" in issue for issue in reg["supplied_issues"])
    else:
        assert "fit_support" not in result and "supplied_issues" not in reg
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        np.testing.assert_array_equal(h["frame_id"], np.arange(len(f.t)) + 90)


@pytest.mark.parametrize(
    "problem",
    ["absent", "parse", "camera", "nonrigid", "reflection", "behind", "strings", "list_key"],
)
def test_invalid_supplied_file_uses_checked_refit(tmp_path, problem):
    f = fixture(tmp_path)
    path = supply(f)
    matrices = toml.load(path)
    key = str(("far", REF))
    if problem == "absent":
        path.unlink()
    elif problem == "parse":
        path.write_text("bad = [invalid")
    else:
        if problem == "camera":
            del matrices[key]
        elif problem == "behind":
            matrices[key][1][2] = -1000.0
        elif problem == "strings":
            matrices[key][1] = ["0", "0", "0"]
        elif problem == "list_key":
            matrices[str(["far", REF])] = matrices.pop(key)
        else:
            matrices[key][0][0][0] = 0.99 if problem == "nonrigid" else -1.0
        path.write_text(toml.dumps(matrices))
    result = call(f, "strict")
    assert result["refit_attempted"] and result["transform_source"] == "session_fit"
    assert result["status"] == "pass" and result["fit_support"]["rows"] == len(f.t)
    reg = merge_metadata(f)["registration_qc"]
    assert reg["supplied_issues"] == result["supplied_issues"]
    if problem == "behind":
        assert "behind" in reg["supplied_issues"][0]
    assert str(tmp_path) not in str(reg)


def test_clock_warning_does_not_refit_or_disappear(tmp_path):
    f = fixture(tmp_path, offset=-0.04)
    supply(f)
    f.options["correct_camera_timing"] = True
    with pytest.warns(UserWarning, match="No camera timing correction applied"):
        r = call(f)
    assert not r["refit_attempted"] and r["transform_source"] == "supplied"
    assert r["time_alignment"]["status"] == "declined"
    timing_issues = r["issues"]
    # Even a successful spatial fallback may not clear the unrelated timing issue.
    f.meta["transforms"][str(("far", REF))][1][0] = 25.0
    supply(f)
    f.meta["transforms"][str(("far", REF))][1][0] = 0.0
    with pytest.raises(ValueError, match="No camera timing correction applied"):
        call(f, "strict")
    r = json.loads((f.folder / qc.REPORT).read_text())
    assert not r["published"] and r["refit_attempted"] and r["issues"] == timing_issues


@pytest.mark.parametrize("frozen", [True, False])
def test_bad_or_impossible_refit_preserves_previous_merge(tmp_path, frozen):
    f = fixture(tmp_path, translated=30)
    supply(f)
    if frozen:
        path = f.folder / (CAMS[0] + ".pkl.gz")
        data = joblib.load(path)
        data[:] = data[0]
        joblib.dump(data, path)
    prior = [f.folder / ("merged_keypoints" + suffix) for suffix in (".toml", ".h5")]
    for path in prior:
        path.write_bytes(b"old merge")
    with pytest.raises(ValueError, match="noncollinear" if frozen else "requires review"):
        call(f, "strict")
    result = json.loads((f.folder / qc.REPORT).read_text())
    assert not result["published"] and result["status"] == "failed"
    assert result["supplied_issues"] and result["refit_attempted"]
    assert all(path.read_bytes() == b"old merge" for path in prior)


def test_unrelated_failures_are_never_retried_as_a_calibration_problem(tmp_path):
    f = fixture(tmp_path)
    path = supply(f)
    calls = []

    def failing(*a, **kw):
        calls.append(kw["transforms_path"])
        raise OSError("Disk full")

    with pytest.raises(OSError, match="Disk full"):
        call(f, "strict", failing)
    assert calls == [str(path)]
    f.meta["transforms"][str(("far", REF))][1][0] = 1.0
    with pytest.raises(ValueError, match="Merged transforms differ"):
        call(f, "strict")
    assert not (f.folder / "merged_keypoints.h5").exists()


@pytest.mark.parametrize("shift", [4, -5, 8, 9, -10, 25, -25, 120, -120])
def test_only_requested_view_changes_at_merge_and_pairing_is_reversible(tmp_path, shift):
    f = fixture(tmp_path, offset=-shift / 100, delay=shift, n=max(300, 25 * abs(shift)))
    # The second landmark isn't used for registration. Its data and confidence
    # still need to move with the rest of the view.
    f.config.write_text('reference_camera="ref"\nincl_kpoints_fit_transform=["back"]\n')
    supply(f)
    clock = tmp_path / "_proc/timestamps.txt"
    t = f.t.copy()
    t[133:] += 0.08
    f.t[:] = t
    write_clock(clock, t, offset=-shift / 100)
    missing = np.where(np.arange(len(t)) >= 133, 8, 0)
    for c in CAMS:
        change_column(clock, c, "frame_id", lambda ids: ids.__iadd__(missing))
    originals = {}
    for c in CAMS:
        path = f.folder / (c + ".pkl.gz")
        data = joblib.load(path)
        data[:, 1, 2] += np.arange(len(t)) % 5
        data[:, 1, 3] = 0.8 + (np.arange(len(t)) % 20) * 0.01
        joblib.dump(data, path)
        originals[c] = data
    # A missing observation follows its source row. The gap and both outer edges
    # must never cause a wrap, a duplicated sample or a shortened timeline.
    originals[CAMS[0]][40] = np.nan
    joblib.dump(originals[CAMS[0]], f.folder / (CAMS[0] + ".pkl.gz"))
    paths = [clock, *f.folder.glob("*")]
    saved = [p.read_bytes() for p in paths]
    r = np.arange(len(t))
    expected = r + shift
    admitted = (expected >= 0) & (expected < len(t)) & ((r < 133) == (expected < 133))
    expected[~admitted] = -1

    def capture(config, session, **kwargs):
        source = Path(session) / "_proc" / kwargs["kpoints_save_dir"]
        assert source.is_absolute() and source != f.folder
        for c in CAMS:
            actual = joblib.load(source / (c + ".pkl.gz"))
            check = originals[c].copy()
            if c == CAMS[0]:
                check[:] = np.nan
                check[admitted] = originals[c][expected[admitted]]
            np.testing.assert_array_equal(actual, check, strict=True)
        f.run(config, session, **kwargs)

    with pytest.warns(UserWarning, match="system time differs"):
        call(f)
    before = merge_metadata(f)["time_alignment"]
    assert not before["requested"] and not before["applied"]
    assert before["reference_shift_ms"] == 0 and before["max_skew_ms"] == 6
    assert before["cameras"][CAMS[0]]["suggested_offset_rows"] == shift
    assert all(m["applied_offset_rows"] == 0 for m in before["cameras"].values())

    f.options["correct_camera_timing"] = True
    for _ in range(2):  # rerunning must never compound the adjustment
        result = call(f, "strict", capture)
        assert result["status"] == "pass" and result["published"]
        log = merge_metadata(f)["time_alignment"]
        assert log == result["time_alignment"]
        assert log["applied"] and log["camera"] == CAMS[0]
        assert log["reference_camera"] == REF and log["reference_clock_unchanged"]
        assert log["motion_before"]["shift_rows"] == shift
        windows = [[-9, 9]]
        if abs(shift) >= 9:
            windows.append([shift - 9, shift + 9])
        assert log["motion_before"]["search_ranges_inclusive"] == windows
        assert result["registration"][CAMS[0]]["motion"]["shift_rows"] == 0
        q = log["cameras"][CAMS[0]]
        assert q["applied_offset_rows"] == shift
        assert q["nominal_offset_ms"] == pytest.approx(shift * 10)
        assert q["observation_shift_rows"] == -shift
        assert q["observation_shift_ms"] == pytest.approx(-shift * 10)
        assert q["withheld_rows"] == 2 * abs(shift)
        assert q["max_abs_skew_after_ms"] < 1e-9
        for c in CAMS[1:]:
            assert log["cameras"][c]["applied_offset_rows"] == 0
            assert log["cameras"][c]["nominal_offset_ms"] == 0
            assert log["cameras"][c]["observation_shift_ms"] == 0
        reconstructed = np.arange(log["rows"]) + q["applied_offset_rows"]
        for start, stop in q["withheld_output_ranges"]:
            reconstructed[start:stop] = -1
        np.testing.assert_array_equal(reconstructed, expected)
        assert [p.read_bytes() for p in paths] == saved
        with h5py.File(f.folder / "merged_keypoints.h5") as h:
            np.testing.assert_array_equal(h["device_timestamp_ref"][:], t)
            np.testing.assert_array_equal(h["frame_id"][:], r + missing + 90)
            assert h["frame_id"].attrs["camera"] == REF
            assert h["frame_id"].dtype == np.dtype("int64")
            assert list(h["source_row"].attrs["cameras"]) == f.meta["cameras"]
            # The merge order differs from the input order, and shifts never
            # change the reference trigger even when one view is withheld.
            for v, cam in enumerate(f.meta["cameras"]):
                source = expected if cam == CAMS[0] else r
                np.testing.assert_array_equal(h["source_row"][v], source)
                np.testing.assert_array_equal(
                    h["source_frame_id"][v],
                    np.where(source < 0, -1, source + missing[source] + 90 * v),
                )
        assert log["frame_id_preserved"] and log["source_cameras"] == f.meta["cameras"]
        assert log["cameras"][REF]["different_trigger_rows"] == 0
        assert q["different_trigger_rows"] == admitted.sum()
        assert not list(f.folder.glob("tmp*"))


@pytest.mark.parametrize("delay", [0, 29, -25])
def test_large_clock_proposal_needs_independent_movement_confirmation(tmp_path, delay):
    f = fixture(tmp_path, delay=delay, offset=-0.25, n=500)
    supply(f)
    f.options.update(correct_camera_timing=True)
    with pytest.warns(UserWarning, match="No camera timing correction applied"):
        result = call(f)
    log = merge_metadata(f)["time_alignment"]
    assert log == result["time_alignment"]
    assert not log["applied"] and log["status"] == "declined" and "Movement" in log["reason"]
    assert all(c["observation_shift_ms"] == 0 for c in log["cameras"].values())
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        np.testing.assert_array_equal(h["frame_id"][:], np.arange(len(f.t)) + 90)
        for rows in h["source_row"][:]:
            np.testing.assert_array_equal(rows, np.arange(len(f.t)))


def test_offset_is_across_all_landmarks_and_diagnostic_only(tmp_path):
    f = fixture(tmp_path, translated=-14.0)
    f.config.write_text('reference_camera="ref"\nincl_kpoints_fit_transform=["hip"]\n')
    supply(f)
    f.options.update(correct_camera_timing=True)
    with pytest.warns(UserWarning, match="global offset"):
        q = call(f)
    meta = merge_metadata(f)
    assert meta["transforms"] == f.meta["transforms"]
    assert meta["time_alignment"]["status"] == "within_tolerance"
    reg = meta["registration_qc"]
    assert reg["transform_source"] == "session_fit" and not reg["static_offset_subtracted"]
    assert reg["refit_attempted"] and "global offset" in reg["supplied_issues"][0]
    info = reg["cameras"][CAMS[0]]
    assert info == q["registration"][CAMS[0]]["static_offset"]
    assert info["nodes"] == ["back", "hip"] and info["pairs"] == len(f.t) * 2
    np.testing.assert_allclose(info["median_xyz_mm"], [-14, 0, 0], atol=1e-6)
    assert info["median_error_if_subtracted_mm"] < 1e-6
    assert info["half_change_mm"] < 1e-6


@pytest.mark.parametrize(
    "reason",
    [
        "ambiguous",
        "unstable",
        "clock_only",
        "static",
        "too_large",
        "skipped",
        "missing_id",
        "missing_stamp",
        "two_cameras",
        "outlier_only",
    ],
)
def test_uncertain_time_never_changes_any_view(tmp_path, reason):
    shift = 17 if reason == "too_large" else 4
    f = fixture(tmp_path, offset=-shift / 100, delay=0 if reason == "clock_only" else shift)
    clock = tmp_path / "_proc/timestamps.txt"
    f.options.update(correct_camera_timing=True)
    if reason == "ambiguous":
        change_column(clock, "far", "system_timestamp", lambda a: a.__isub__(0.04))
    elif reason == "unstable":
        change_column(
            clock,
            CAMS[0],
            "system_timestamp",
            lambda a: a.__setitem__(slice(100, None), a[100:] + 0.01),
        )
    elif reason == "skipped":
        write_clock(clock, f.t, offset=-0.04, skip=81)
    elif reason == "outlier_only":
        write_clock(clock, f.t)
        change_column(
            clock,
            CAMS[0],
            "system_timestamp",
            lambda a: a.__setitem__(slice(15, 25), a[15:25] + 0.008),
        )
    elif reason.startswith("missing"):
        write_clock(
            clock,
            f.t,
            offset=-0.04,
            drop="frame_id" if reason == "missing_id" else "system_timestamp",
        )
    elif reason == "static":
        # No movement in any view. A frozen camera against moving peers also
        # creates a real spatial mismatch and is tested separately.
        x = joblib.load(f.folder / (REF + ".pkl.gz"))
        x[:] = x[0]
        for camera in CAMS:
            joblib.dump(x, f.folder / (camera + ".pkl.gz"))
    elif reason == "two_cameras":
        f.videos.pop()
        f.meta["cameras"].remove("far")
        f.meta["transforms"].pop(str(("far", REF)))
    supply(f)

    def unchanged(config, session, **kwargs):
        assert kwargs["kpoints_save_dir"] == f.folder.name
        f.run(config, session, **kwargs)

    with pytest.warns(UserWarning, match="No camera timing correction applied"):
        result = call(f, "warn", unchanged)
    assert result["time_alignment"]["status"] == "declined"
    assert not merge_metadata(f)["time_alignment"]["applied"]
    with pytest.raises(ValueError, match="requires review"):
        call(f, "strict", unchanged)


def test_an_isolated_bad_timestamp_is_withheld_and_not_a_new_offset(tmp_path):
    f = fixture(tmp_path, n=360, offset=-0.04, delay=4)
    f.options["correct_camera_timing"] = True
    clock = tmp_path / "_proc/timestamps.txt"
    change_column(clock, CAMS[0], "system_timestamp", lambda a: a.__setitem__(114, a[114] + 0.008))
    report = call(f, "strict")
    log = report["time_alignment"]["cameras"][CAMS[0]]
    assert log["withheld_output_ranges"] == [[110, 111], [356, 360]]
    assert report["fit_support"]["rows"] == 355
    assert log["applied_offset_rows"] == 4
    assert report["time_alignment"]["host_clock"]["affected_rows"] == 0


@pytest.mark.parametrize("shift", [4, -4])
def test_isolated_host_reversals_are_visible_and_do_not_drop_reference_rows(tmp_path, shift):
    f = fixture(tmp_path, n=400, offset=-shift / 100, delay=shift)
    f.options["correct_camera_timing"] = True
    clock = tmp_path / "_proc/timestamps.txt"
    # An unusually late observation followed by recovery, or its reverse for a lead.
    for row in (114, 251):
        index = row - 1 if shift > 0 else row
        change_column(clock, CAMS[0], "system_timestamp",
                      lambda a: a.__setitem__(index, a[index] + np.sign(shift) * 0.031))
    expected = np.zeros(len(f.t), bool)
    for row in (114, 251):
        expected[row-5:row] = shift > 0
        expected[row:row+5] = shift < 0
    data = clock.read_bytes()
    r = call(f, "strict")
    assert r["published"] and r["status"] == "pass" and not r["issues"]
    assert r["timing"][CAMS[0]]["nonincreasing_system_steps"] == 2
    assert merge_metadata(f)["time_alignment"] == r["time_alignment"]
    host = r["time_alignment"]["host_clock"]
    assert host["status"] == "isolated_reversal"
    assert host["event_count"] == 2 and host["affected_rows"] == 10
    for event, row in zip(host["events"], (114, 251), strict=True):
        assert event["camera"] == CAMS[0] and event["source_row"] == row
        assert event["outlier_source_row"] == (row - 1 if shift > 0 else row)
        assert event["step_ms"] == pytest.approx(-21)
        assert event["device_step_ms"] == pytest.approx(10)
        assert event["first_frame_id"] == event["output_start"] + 90
        assert event["last_frame_id"] == event["output_stop"] + 89
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        flags = h[host["flag_dataset"]]
        assert flags.attrs["status"] == host["status"] and flags.attrs["event_count"] == 2
        np.testing.assert_array_equal(flags[:], expected)
        np.testing.assert_array_equal(h["frame_id"][:], np.arange(len(f.t)) + 90)
        np.testing.assert_array_equal(h["device_timestamp_ref"][:], f.t)
        for cam, source in zip(h["source_row"].attrs["cameras"], h["source_row"][:], strict=True):
            if cam == CAMS[0]:
                assert (source[expected] == -1).all()
                assert (source < 0).sum() == expected.sum() + abs(shift)
            else:
                np.testing.assert_array_equal(source, np.arange(len(f.t)))
    assert clock.read_bytes() == data


@pytest.mark.parametrize("problem", [
    "unrequested", "unshifted", "reference", "equal", "device", "cluster",
    "ambiguous", "missing_index", "edge", "bad_registration",
])
def test_clock_exception_cannot_override_other_failures(tmp_path, problem):
    f = fixture(tmp_path, n=400, offset=-0.04, delay=4)
    f.options["correct_camera_timing"] = problem != "unrequested"
    path = tmp_path / "_proc/timestamps.txt"
    cam = {"unshifted": CAMS[2], "reference": REF}.get(problem, CAMS[0])
    if problem == "missing_index":
        write_clock(path, f.t, offset=-0.04, drop="frame_index")
    if problem == "equal":
        change_column(path, cam, "system_timestamp", lambda a: a.__setitem__(113, a[114]))
    else:
        i = 3 if problem == "edge" else 113
        change_column(path, cam, "system_timestamp", lambda a: a.__setitem__(i, a[i] + 0.031))
    if problem == "device":
        change_column(path, cam, "device_timestamp", lambda a: a.__setitem__(113, a[114]))
    if problem == "cluster":
        change_column(path, cam, "system_timestamp", lambda a: a.__setitem__(116, a[116] + 0.02))
    if problem == "ambiguous":
        change_column(path, cam, "system_timestamp", lambda a: a.__setitem__(114, a[114] + 0.008))
    if problem == "bad_registration":
        f.meta["transforms"][str((CAMS[0], REF))][1][0] = 15.0
    old = f.folder / "merged_keypoints.h5"
    old.write_bytes(b"previous")
    with pytest.raises(ValueError, match="system timestamps do not advance"):
        call(f, "strict")
    assert old.read_bytes() == b"previous"
    r = json.loads((f.folder / qc.REPORT).read_text())
    assert not r["published"] and r["time_alignment"]["host_clock"]["status"] == "review"


def test_clean_clock_marks_no_rows_even_at_shifted_edges(tmp_path):
    f = fixture(tmp_path, n=400, offset=-0.04, delay=4)
    f.options["correct_camera_timing"] = True
    r = call(f, "strict")
    assert r["time_alignment"]["host_clock"]["status"] == "clean"
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        assert not h["host_clock_affected"][:].any()
        assert (h["source_row"][:] < 0).sum() == 4


@pytest.mark.parametrize("camera", CAMS)
def test_trigger_only_glitch_keeps_real_trigger_and_unchanged_reference_rows(tmp_path, camera):
    from depth_keys.visualization.utils import reference_labels

    f = fixture(tmp_path, offset=-0.04, delay=4, n=360)
    path = tmp_path / "_proc/timestamps.txt"
    change_column(path, camera, "frame_id", lambda a: a.__setitem__(110, a[109]))
    original = path.read_bytes()
    f.options["correct_camera_timing"] = True
    with pytest.raises(ValueError, match="repeated or reversed frame IDs"):
        call(f, "strict")
    f.options["frame_id_qc"] = "relaxed"
    result = call(f, "strict")
    alignment = result["time_alignment"]
    assert result["published"] and result["status"] == "pass" and not result["issues"]
    assert alignment["host_clock"]["status"] == "clean"
    assert alignment["frame_id_qc"]["mode"] == "relaxed"
    assert alignment["frame_id_qc"]["status"] == "unreliable"
    assert alignment["cameras"][camera]["frame_id_issue_source_ranges"] == [[110, 111]]
    assert merge_metadata(f)["time_alignment"] == alignment
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        expected = np.arange(360) + 90
        if camera == REF:
            expected[110] = expected[109]
        np.testing.assert_array_equal(h["frame_id"][:], expected)
        np.testing.assert_array_equal(h["reference_row"][:], np.arange(360))
        np.testing.assert_array_equal(h["device_timestamp_ref"][:], f.t)
        flag = h["frame_id_affected"]
        assert flag.attrs["mode"] == "relaxed" and flag.attrs["status"] == "unreliable"
        rows = [106, 110] if camera == CAMS[0] else [110]
        assert np.flatnonzero(flag[:]).tolist() == rows
        assert reference_labels(h)[110].endswith("row 110")
        assert not h["host_clock_affected"][:].any()
        assert alignment["cameras"][CAMS[0]]["withheld_rows"] == 4
    assert path.read_bytes() == original


@pytest.mark.parametrize("include_repeat", [False, True])
def test_relaxed_missing_trigger_columns_do_not_invent_ids(tmp_path, include_repeat):
    from depth_keys.proc import check_directory
    from depth_keys.visualization.utils import reference_labels

    f = fixture(tmp_path, offset=-0.04, delay=4, n=360)
    if include_repeat:
        _repeat(f, REF, 70, 73)
    path = tmp_path / "_proc/timestamps.txt"
    with path.open() as src:
        records = list(csv.reader(src))
    keep = [j for j, key in enumerate(records[0]) if "frame_id" not in key]
    with path.open("w", newline="") as dst:
        csv.writer(dst).writerows([[row[j] for j in keep] for row in records])
    f.options.update(correct_camera_timing=True, frame_id_qc="relaxed")
    timing = call(f, "strict")["time_alignment"]
    assert not timing["frame_id_preserved"] and timing["frame_id_qc"]["status"] == "missing"
    for video in f.videos:
        Path(video).touch()
    assert check_directory(
        f.root / "_proc", alignment_check="strict", frame_id_qc="relaxed", correct_camera_timing=True,
    )["3d"]
    assert timing["cameras"][CAMS[0]]["applied_offset_rows"] == 4
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        assert "frame_id" not in h and h["frame_id_affected"][:].all()
        assert (h["source_frame_id"][:] == -1).all()
        assert reference_labels(h)[0] == "unavailable | row 0"
        if include_repeat:
            assert timing["repeated_frames"]["reassigned_observations"] == 3
            assert "frame_id" not in timing["repeated_frames"]["events"][0]
            i = list(h["source_row"].attrs["cameras"]).index(REF)
            np.testing.assert_array_equal(h["source_row"][i, 70:74], [71, 72, 73, -1])


@pytest.mark.parametrize("problem", ["index", "clock", "device", "evidence", "spatial", "motion"])
def test_relaxed_trigger_qc_cannot_hide_alignment_failures(tmp_path, problem):
    f = fixture(tmp_path, offset=-0.04, delay=0 if problem == "motion" else 4, n=360)
    path = tmp_path / "_proc/timestamps.txt"
    if problem == "evidence":
        write_clock(path, f.t, offset=-0.04, drop="frame_index")
    change_column(path, REF, "frame_id", lambda a: a.__setitem__(110, a[109]))
    if problem in ("index", "device", "clock"):
        field = dict(index="frame_index", device="device_timestamp", clock="system_timestamp")[problem]
        change_column(path, REF, field, lambda a: a.__setitem__(110, a[109]))
    if problem == "spatial":
        f.meta["transforms"][str((CAMS[0], REF))][1][0] = 15.0
    f.options.update(correct_camera_timing=True, frame_id_qc="relaxed")
    previous = f.folder / "merged_keypoints.h5"
    previous.write_bytes(b"previous")
    with pytest.raises(ValueError, match="frame indices|requires review"):
        call(f, "strict")
    assert previous.read_bytes() == b"previous"
    assert not json.loads((f.folder / qc.REPORT).read_text())["published"]


def _batch_session(tmp_path, **kwargs):
    f = fixture(tmp_path / "test session", **kwargs)
    two = f.root / "_proc/_kpoints_v1_2d"
    two.mkdir()
    for video in f.videos:
        Path(video).touch()
        (two / (Path(video).stem + ".slp")).touch()
    return f


def test_cable_batch_resumes_only_missing_stages(tmp_path, monkeypatch):
    from depth_keys.post_processing import cable

    def paired_fit(register, config, source, stage, *args, **kwargs):
        with h5py.File(stage / "merged_keypoints.h5", "r+") as h:
            h[cable.OUTPUT] = h["merged_keypoints_smooth"][:]
            h[cable.OUTPUT].attrs["recipe"] = "guard_tapered"
        return {"recipe": "guard_tapered", "output_dataset": cable.OUTPUT}

    # Exercise the real QC writer and batch scanner, without fitting a cable to fake movies.
    monkeypatch.setattr(cable, "validate", lambda *a, **kw: None)
    monkeypatch.setattr(cable, "add_trajectory", paired_fit)
    f = _batch_session(tmp_path, offset=-0.04, delay=4, n=360)
    f.options.update(correct_camera_timing=True, frame_id_qc="relaxed")
    renders = f.root / "_proc/renders"
    renders.mkdir()
    movies = [renders / f"{name}{suffix}.mp4"
              for name in ("keypoints_overlay_v1", "matplotlib_render")
              for suffix in ("", "_conservative")]
    for movie in movies:
        movie.write_bytes(b"existing")

    def batch(*extra):
        result = CliRunner().invoke(cli, [
            "create-kpoint-batch", "--chk_dir", str(tmp_path), "--alignment-check", "strict",
            "--correct-camera-timing", "--frame-id-qc", "relaxed", "--conservative-cable",
            "--compute-3d", "--render", "--account", "lab", *extra,
        ])
        assert result.exit_code == 0, result.output
        return result.output

    # An original-only merge needs one upgrade even when old movies exist.
    call(f, "strict")
    assert "--compute-3d" in batch()
    f.options["conservative_cable"] = True
    assert call(f, "strict")["time_alignment"]["status"] == "applied"
    assert batch() == ""
    forced = batch("--force")
    for flag in ("--compute-3d", "--correct-camera-timing", "--frame-id-qc relaxed",
                 "--alignment-check strict", "--conservative-cable", "--render", "--force"):
        assert flag in forced
    assert "--compute-2d" not in forced
    movies[-1].write_bytes(b"")
    render = batch()
    assert "--render" in render and "--compute-3d" not in render
    movies[-1].write_bytes(b"existing")
    for movie in movies:
        movie.unlink()
        render = batch()
        assert "--render" in render and "--conservative-cable" in render
        for flag in ("--compute-3d", "--correct-camera-timing", "--frame-id-qc", "--alignment-check"):
            assert flag not in render
        movie.write_bytes(b"existing")
    assert batch() == ""
    with h5py.File(f.folder / "merged_keypoints.h5", "r+") as h:
        del h[cable.OUTPUT]
    assert "--compute-3d" in batch()


def test_batch_warn_accepts_published_review_but_strict_retries(tmp_path):
    f = _batch_session(tmp_path, offset=-0.04)
    f.options.update(correct_camera_timing=True)
    with pytest.warns(UserWarning, match="No camera timing correction applied"):
        assert call(f)["status"] == "review"
    args = ["create-kpoint-batch", "--chk_dir", str(tmp_path), "--compute-3d",
            "--correct-camera-timing", "--alignment-check"]
    warn = CliRunner().invoke(cli, [*args, "warn"])
    strict = CliRunner().invoke(cli, [*args, "strict"])
    assert warn.exit_code == 0 and not warn.output
    assert strict.exit_code == 0 and "--compute-3d" in strict.output


@pytest.mark.parametrize("damage", ["failed", "missing_toml", "bad_json", "bad_h5", "missing_id", "wrong_mode"])
def test_batch_retries_incomplete_checked_merge(tmp_path, damage):
    f = _batch_session(tmp_path)
    f.options.update(correct_camera_timing=True)
    report = call(f, "strict")
    path = f.folder / qc.REPORT
    if damage == "bad_h5":
        (f.folder / "merged_keypoints.h5").write_bytes(b"truncated")
    elif damage == "missing_toml":
        (f.folder / "merged_keypoints.toml").unlink()
    elif damage == "bad_json":
        path.write_text("{")
    elif damage in ("missing_id", "wrong_mode"):
        with h5py.File(f.folder / "merged_keypoints.h5", "r+") as h:
            if damage == "missing_id":
                del h["frame_id"]
            else:
                h["frame_id_affected"].attrs["mode"] = "relaxed"
    else:
        report.update(status=damage, published=False)
        path.write_text(json.dumps(report))
    batch = CliRunner().invoke(cli, [
        "create-kpoint-batch", "--chk_dir", str(tmp_path), "--compute-3d",
        "--correct-camera-timing", "--alignment-check", "strict",
    ])
    assert batch.exit_code == 0 and "--compute-3d" in batch.output
    assert "--correct-camera-timing" in batch.output and "--force" not in batch.output


def test_frame_id_choice_reaches_cli_and_batch(tmp_path, monkeypatch):
    nodes = tmp_path / "nodes.toml"
    nodes.write_text('nodes=["hip"]\n')
    calls = []
    monkeypatch.setattr("depth_keys.proc.process_directory", lambda **kw: calls.append(kw))
    runner = CliRunner()
    option = ["--frame-id-qc", "relaxed"]
    base = ["compute-keypoints", str(tmp_path), "--node-path", str(nodes)]
    assert runner.invoke(cli, [*base, *option]).exit_code == 2
    assert runner.invoke(cli, [*base, *option, "--compute-3d", "--alignment-check", "off"]).exit_code == 2
    monkeypatch.setenv("DEPTHKEYS_FRAME_ID_QC", "relaxed")
    assert runner.invoke(cli, [*base, "--compute-3d"]).exit_code == 0
    assert calls.pop()["frame_id_qc"] == "strict"
    assert runner.invoke(cli, [*base, *option, "--compute-3d"]).exit_code == 0
    assert calls.pop()["frame_id_qc"] == "relaxed"
    session = _batch_session(tmp_path)
    call(session)
    args = ["create-kpoint-batch", "--chk_dir", str(tmp_path), "--compute-3d", *option]
    batch = runner.invoke(cli, args)
    assert batch.exit_code == 0 and "--frame-id-qc relaxed" in batch.output
    assert "--compute-2d" not in batch.output and "--force" not in batch.output
    session.options.update(frame_id_qc="relaxed")
    call(session)
    again = runner.invoke(cli, args)
    assert again.exit_code == 0 and not again.output
    f = fixture(tmp_path)
    f.options["frame_id_qc"] = "relaxed"
    with pytest.raises(ValueError, match="frame_id_qc"):
        call(f, "off")


def test_timing_request_upgrades_an_unchecked_merge_only_once(tmp_path, monkeypatch):
    nodes = tmp_path / "nodes.toml"
    nodes.write_text('nodes=["hip"]\n')
    calls = []
    monkeypatch.setattr("depth_keys.proc.process_directory", lambda **kw: calls.append(kw))
    runner = CliRunner()
    flag = "--correct-camera-timing"
    args = ["compute-keypoints", str(tmp_path), flag, "--node-path", str(nodes)]
    assert runner.invoke(cli, args).exit_code == 2
    assert runner.invoke(cli, [*args, "--compute-3d", "--alignment-check", "off"]).exit_code == 2
    result = runner.invoke(cli, [*args, "--compute-3d"])
    assert result.exit_code == 0 and calls[0]["correct_camera_timing"]
    session = _batch_session(tmp_path)
    call(session)
    args = ["create-kpoint-batch", "--chk_dir", str(tmp_path), "--compute-3d", flag]
    batch = runner.invoke(cli, args)
    assert batch.exit_code == 0 and flag in batch.output
    assert "--compute-2d" not in batch.output and "--force" not in batch.output
    session.options.update(correct_camera_timing=True)
    assert call(session)["time_alignment"]["status"] == "within_tolerance"
    again = runner.invoke(cli, args)
    assert again.exit_code == 0 and not again.output
    f = fixture(tmp_path)
    f.options["correct_camera_timing"] = True
    with pytest.raises(ValueError, match="correct_camera_timing"):
        call(f, "off")


@pytest.mark.parametrize("prior", [True, False])
def test_failed_hdf5_publish_does_not_leave_incorrect_adjustment_metadata(
    tmp_path, monkeypatch, prior
):
    f = fixture(tmp_path, offset=-0.04, delay=4)
    f.options["correct_camera_timing"] = True
    dest = f.folder / "merged_keypoints.h5"
    metadata = dest.with_suffix(".toml")
    if prior:
        dest.write_bytes(b"older")
        metadata.write_text('version="previous"')
    original = qc.os.replace

    def fail_new_hdf5(src, dst):
        if Path(dst) == dest:
            raise PermissionError("locked")
        original(src, dst)

    monkeypatch.setattr(qc.os, "replace", fail_new_hdf5)
    with pytest.raises(PermissionError, match="locked"):
        call(f, "strict")
    assert not json.loads((f.folder / qc.REPORT).read_text())["published"]
    assert metadata.exists() == prior and dest.exists() == prior
    if prior:
        assert dest.read_bytes() == b"older" and toml.load(metadata) == {"version": "previous"}


def test_alignment_metadata_cannot_replace_user_fields(tmp_path):
    f = fixture(tmp_path)
    f.meta["time_alignment"] = {"custom": True}
    with pytest.raises(ValueError, match="reserved alignment"):
        call(f)
    assert not (f.folder / "merged_keypoints.h5").exists()


def test_original_triggers_survive_gaps_and_nonzero_start(tmp_path):
    f = fixture(tmp_path)
    clock = tmp_path / "_proc/timestamps.txt"
    ids = np.arange(len(f.t), dtype=np.int64) + 2**53 + 55
    ids[63:] += 31
    with clock.open(newline="") as src:
        header, *data = csv.reader(src)
    for cam in CAMS:
        i = header.index(str((cam, "frame_id")))
        for row, trigger in zip(data, ids, strict=True):
            row[i] = str(trigger)
    with clock.open("w", newline="") as dst:
        csv.writer(dst).writerows([header, *data])
    report = call(f, "strict")
    assert report["time_alignment"]["frame_id_preserved"]
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        np.testing.assert_array_equal(h["frame_id"][:], ids)
        np.testing.assert_array_equal(h["source_frame_id"][:], np.tile(ids, (3, 1)))
        np.testing.assert_array_equal(h["source_row"][:], np.tile(np.arange(len(ids)), (3, 1)))


@pytest.mark.parametrize("missing", [REF, CAMS[0]])
def test_missing_trigger_is_never_synthesized(tmp_path, missing):
    f = fixture(tmp_path)
    clock = tmp_path / "_proc/timestamps.txt"
    with clock.open(newline="") as src:
        header, *data = csv.reader(src)
    col = header.index(str((missing, "frame_id")))
    with clock.open("w", newline="") as dst:
        writer = csv.writer(dst)
        for row in [header, *data]:
            writer.writerow(row[:col] + row[col + 1 :])
    with pytest.warns(UserWarning, match="no frame_id"):
        log = call(f)["time_alignment"]
    assert log["frame_id_preserved"] == (missing != REF)
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        assert ("frame_id" in h) == (missing != REF)
        assert (h["source_frame_id"][f.meta["cameras"].index(missing)] == -1).all()
    with pytest.raises(ValueError, match="requires review"):
        call(f, "strict")


def _repeat(f, camera, start, last=None, *, bad_pixels=False):
    """Construct an actual lossless repeated frame and a delayed sequence, if requested."""
    import av

    last = start if last is None else last
    proc = f.root / "_proc"
    idx = np.arange(len(f.t))
    idx[start:last + 1] -= 1
    for field in ("frame_id", "frame_index", "device_timestamp", "system_timestamp"):
        change_column(proc / "timestamps.txt", camera, field, lambda a: a.__setitem__(slice(None), a[idx]))
    path = f.folder / (camera + ".pkl.gz")
    points = joblib.load(path)
    joblib.dump(points[idx], path)
    with av.open(str(proc / f"{camera}.avi"), "w", format="avi") as out:
        codec = out.add_stream("ffv1", rate=100)
        codec.width = codec.height = 32
        codec.pix_fmt = "gray"
        for j, src in enumerate(idx):
            value = j if bad_pixels else src
            frame = av.VideoFrame.from_ndarray(np.full((32, 32), value % 255, "u1"), format="gray")
            for packet in codec.encode(frame):
                out.mux(packet)
        for packet in codec.encode():
            out.mux(packet)
    return points


@pytest.mark.parametrize("camera", CAMS)
@pytest.mark.parametrize("delay", [0, 5, 249])
def test_verified_repeats_remove_only_the_duplicate_and_keep_timeline(tmp_path, camera, delay):
    f = fixture(tmp_path, offset=-0.04, delay=4, n=360)
    start, last = 110, 110 + delay
    clean = _repeat(f, camera, start, last)
    paths = [tmp_path / "_proc" / (camera + ".avi"), tmp_path / "_proc/timestamps.txt",
             f.folder / (camera + ".pkl.gz")]
    before = [p.read_bytes() for p in paths]
    f.options.update(correct_camera_timing=True)
    with pytest.raises(ValueError, match="repeated or reversed"):
        call(f, "strict")
    f.options["frame_id_qc"] = "relaxed"
    ref_ids = np.arange(360) + 90
    if camera == REF:
        ref_ids[start:last + 1] -= 1
    offset = 4 if camera == CAMS[0] else 0
    missing = last - offset
    moved = np.arange(start - offset, missing)
    rows = np.arange(360) + offset
    rows[rows >= 360] = -1
    rows[moved] += 1
    rows[missing] = -1

    def capture(config, session, **options):
        actual = joblib.load(Path(options["kpoints_save_dir"]) / (camera + ".pkl.gz"))
        expected = np.full_like(clean, np.nan)
        ok = rows >= 0
        expected[ok] = clean[np.arange(360)[ok] + offset]
        np.testing.assert_array_equal(actual, expected)
        f.run(config, session, **options)

    out = call(f, "strict", capture)
    timing = out["time_alignment"]
    assert timing == merge_metadata(f)["time_alignment"]
    assert timing["host_clock"]["status"] == "clean" and out["status"] == "pass"
    qc_log = timing["repeated_frames"]
    event, = qc_log["events"]
    assert event["camera"] == camera and event["source_row"] == start
    assert event["missing_slot"] == last and event["duplicate_of"] == start - 1
    assert event["pixels_verified"] and qc_log["reassigned_observations"] == delay
    assert qc_log["event_count"] == 1 and qc_log["no_aligned_view_rows"] == 0
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        np.testing.assert_array_equal(h["frame_id"][:], ref_ids)
        np.testing.assert_array_equal(h["device_timestamp_ref"][:], f.t)
        i = list(h["source_row"].attrs["cameras"]).index(camera)
        np.testing.assert_array_equal(h["source_row"][i], rows)
        assert h["source_frame_id"][i, missing] == -1 and start not in h["source_row"][i]
        assert np.flatnonzero(h["source_frame_repeated"][i]).tolist() == [start]
        expected = np.zeros(360, bool)
        expected[start] = expected[missing] = expected[moved] = True
        np.testing.assert_array_equal(h["repeated_frame_affected"][:], expected)
        np.testing.assert_array_equal(h["aligned_camera_count"][:], (h["source_row"][:] >= 0).sum(0))
    assert [p.read_bytes() for p in paths] == before


@pytest.mark.parametrize("fault", [
    None, "frame_id", "frame_index", "system_timestamp", "device_timestamp", "long",
])
def test_shared_gap_during_a_delay_withholds_only_the_unmatched_image(tmp_path, fault):
    f = fixture(tmp_path)
    _repeat(f, REF, 70, 130)
    f.options.update(frame_id_qc="relaxed", correct_camera_timing=True)
    clock = tmp_path / "_proc/timestamps.txt"
    with clock.open(newline="") as stream:
        header, *rows = csv.reader(stream)
    # At row 100 all cameras skip a trigger while REF remains one frame late.
    skip = 2 if fault == "long" else 1
    f.t[100:] += skip * .01
    for row in rows[100:]:
        row[0] = float(row[0]) + skip * .01
        for camera in CAMS:
            for field in ("frame_id", "frame_index", "device_timestamp", "system_timestamp"):
                if camera == REF and field == fault:
                    continue
                col = header.index(str((camera, field)))
                if field.startswith("frame_"):
                    row[col] = int(row[col]) + skip
                else:
                    row[col] = float(row[col]) + skip * .01
    with clock.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])
    if fault:
        with pytest.raises(ValueError, match="irregular reference interval during delay"):
            call(f)
        return

    report = call(f, "strict")
    timing = report["time_alignment"]
    assert timing == merge_metadata(f)["time_alignment"]
    event, = timing["repeated_frames"]["events"]
    assert event["gap_source_rows"] == [100] and event["gap_missing_slots"] == [99]
    assert timing["repeated_frames"]["reassigned_observations"] == 59
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        ref = list(h["source_row"].attrs["cameras"]).index(REF)
        expected = np.arange(len(f.t))
        expected[70:130] += 1
        expected[[99, 130]] = -1
        np.testing.assert_array_equal(h["source_row"][ref], expected)
        np.testing.assert_array_equal(h["device_timestamp_ref"][:], f.t)
        np.testing.assert_array_equal(np.flatnonzero(h["aligned_camera_count"][:] < 3), [99, 130])


def test_repeats_do_not_require_retiming_to_mask_a_single_copy(tmp_path):
    f = fixture(tmp_path)
    _repeat(f, REF, 72)
    f.options["frame_id_qc"] = "relaxed"
    r = call(f, "strict")
    assert r["time_alignment"]["status"] == "not_requested"
    assert r["time_alignment"]["repeated_frames"]["affected_rows"] == 1


@pytest.mark.parametrize("overlap", [False, True])
def test_host_exception_and_repeated_frame_have_independent_evidence(tmp_path, overlap):
    f = fixture(tmp_path, n=400, offset=-0.04, delay=4)
    f.options.update(correct_camera_timing=True, frame_id_qc="relaxed")
    _repeat(f, REF, 90, 140 if overlap else 95)
    change_column(tmp_path / "_proc/timestamps.txt", CAMS[0], "system_timestamp",
                  lambda a: a.__setitem__(113, a[113] + .031))
    if overlap:
        with pytest.raises(ValueError, match="system timestamps do not advance"):
            call(f, "strict")
        return
    timing = call(f, "strict")["time_alignment"]
    assert timing["host_clock"]["status"] == "isolated_reversal"
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        np.testing.assert_array_equal(np.flatnonzero(h["host_clock_affected"][:]), np.arange(109, 114))
        np.testing.assert_array_equal(np.flatnonzero(h["repeated_frame_affected"][:]), np.arange(90, 96))


def test_partial_camera_copy_alone_does_not_mask_fresh_images(tmp_path):
    f = fixture(tmp_path)
    f.options["frame_id_qc"] = "relaxed"
    change_column(tmp_path / "_proc/timestamps.txt", REF, "frame_id",
                  lambda a: a.__setitem__(72, a[71]))
    timing = call(f, "strict")["time_alignment"]
    assert timing["repeated_frames"]["status"] == "clean"
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        assert h["frame_id_affected"][72] and not h["repeated_frame_affected"][72]
        assert h["aligned_camera_count"][72] == 3
        np.testing.assert_array_equal(h["source_row"][:, 72], [72] * 3)


@pytest.mark.parametrize("fault", [
    "wrong_pixels", "unrequested_move", "index_reversal", "device", "skew",
    "no_peer", "registration", "motion", "drift", "break", "double", "trigger", "gap",
])
def test_repeat_proof_cannot_bypass_other_qc(tmp_path, fault):
    f = fixture(tmp_path, offset=-0.04, delay=0 if fault == "motion" else 4, n=360)
    clock = tmp_path / "_proc/timestamps.txt"
    _repeat(f, REF, 100, 104, bad_pixels=fault == "wrong_pixels")
    f.options.update(correct_camera_timing=fault != "unrequested_move", frame_id_qc="relaxed")
    if fault == "index_reversal":
        change_column(clock, REF, "frame_index", lambda a: a.__setitem__(190, a[189] - 1))
    if fault == "device":
        change_column(clock, REF, "device_timestamp", lambda a: a.__setitem__(100, a[99] + .001))
    if fault == "trigger":
        change_column(clock, REF, "frame_id", lambda a: a.__setitem__(101, a[100] + 2))
    if fault == "gap":
        change_column(clock, REF, "frame_index", lambda a: a.__setitem__(slice(102, None), a[102:] + 1))
    if fault == "skew":
        change_column(clock, REF, "system_timestamp", lambda a: a.__setitem__(102, a[102] + .008))
    if fault == "double":
        for k in ("frame_id", "frame_index", "device_timestamp", "system_timestamp"):
            change_column(clock, REF, k, lambda a: a.__setitem__(101, a[100]))
    if fault == "no_peer":
        _repeat(f, CAMS[2], 100, 104)
        _repeat(f, CAMS[0], 104, 108)
    if fault == "drift":
        change_column(clock, REF, "device_timestamp", lambda a: a.__iadd__(np.arange(len(a)) * .00004))
    if fault == "break":
        change_column(clock, REF, "device_timestamp", lambda a: a.__setitem__(200, a[200] + .008))
    if fault == "registration":
        f.meta["transforms"][str((CAMS[2], REF))][1][0] = 30.0
    old = f.folder / "merged_keypoints.h5"
    old.write_bytes(b"prior")
    with pytest.raises(ValueError) as exc:
        call(f, "warn")
    assert old.read_bytes() == b"prior"
    report = json.loads((f.folder / qc.REPORT).read_text())
    assert not report["published"]
    if fault in ("double", "break"):
        assert report["error"] == str(exc.value)
        assert "first repeat at row 100" in report["error"]
        if fault == "double":
            assert "AVI row 101" in report["error"]
            assert "cumulative device shift -2 frames" in report["error"]
        else:
            assert "AVI row 200" in report["error"]
            assert "Device step 18.000 ms, reference step 10.000 ms" in report["error"]


def test_repeated_tail_has_no_pose_when_all_cameras_unavailable(tmp_path):
    f = fixture(tmp_path, offset=-.04, delay=4, n=360)
    f.options.update(correct_camera_timing=True, frame_id_qc="relaxed")
    _repeat(f, REF, 359)
    _repeat(f, CAMS[2], 359)
    r = call(f, "strict")
    assert r["time_alignment"]["repeated_frames"]["no_aligned_view_rows"] == 1
    with h5py.File(f.folder / "merged_keypoints.h5") as h:
        assert h["aligned_camera_count"][-1] == 0 and (h["source_row"][:, -1] == -1).all()
        for k in ("merged_keypoints_raw", "merged_keypoints_smooth"):
            assert np.isnan(h[k][-1]).all() and np.isfinite(h[k][-2]).all()
