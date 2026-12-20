"""Contract for the optional cable result and both render paths."""

from pathlib import Path
from types import SimpleNamespace

import av
import h5py
import numpy as np
import pytest
import toml
from click.testing import CliRunner
from depth_keys.cli import cli
from depth_keys.experiment.trial import Trial
from depth_keys.post_processing import alignment, cable, cable_fit, cable_surface
from depth_keys.visualization import overlay_processor, viz

CONFIG = Path(__file__).resolve().parents[1] / "example_configs/default_cable"
CAMS = ("side", "middle", "top")


def test_flags_and_batch_with_missing_paired_renders(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("depth_keys.proc.process_directory", lambda **kw: calls.append(kw))
    runner = CliRunner()
    cmd = ["compute-keypoints", str(tmp_path), "--node-path", str(CONFIG / "nodes.toml")]
    flag = "--conservative-cable"
    assert runner.invoke(cli, [*cmd, flag]).exit_code == 2
    assert (
        runner.invoke(cli, [*cmd, flag, "--compute-3d", "--alignment-check", "off"]).exit_code == 2
    )
    for args in (
        ["--compute-3d"],
        ["--render"],
        ["--compute-3d", "--render", "--correct-camera-timing"],
    ):
        result = runner.invoke(cli, [*cmd, flag, *args])
        assert result.exit_code == 0, result.output
        assert calls[-1]["conservative_cable"]
        assert calls[-1]["render"] == ("--render" in args)
        assert calls[-1]["correct_camera_timing"] == ("--correct-camera-timing" in args)
    proc = tmp_path / "test session" / "_proc"
    proc.mkdir(parents=True)
    (proc / "ref.avi").touch()
    two = proc / "_kpoints_v1_2d"
    two.mkdir()
    (two / "ref.slp").touch()
    three = proc / "_kpoints_v1_3d"
    three.mkdir()
    (three / "ref.pkl.gz").touch()
    (three / "merged_keypoints.toml").write_text('reference_camera="ref"\n')
    with h5py.File(three / "merged_keypoints.h5", "w") as h:
        h["merged_keypoints_smooth"] = np.zeros((10, 1, 3))
        h["merged_keypoints_conservative"] = np.zeros((10, 1, 3))
        h["frame_id"] = np.arange(10)
    # The dual merge supports render-only, but has no record of checked registration.
    for args in (["--render"], ["--compute-3d", "--render"]):
        batch = runner.invoke(cli, ["create-kpoint-batch", "--chk_dir", str(tmp_path), flag, *args])
        assert batch.exit_code == 0, batch.output
        assert batch.output.count(flag) == 1 and "--render" in batch.output
        assert ("--compute-3d" in batch.output) == ("--compute-3d" in args)


def test_requires_checked_v1_rig(tmp_path):
    for mode, paths, folder in (
        ("off", CAMS, "_kpoints_v1_3d"),
        ("warn", CAMS[:2], "_kpoints_v1_3d"),
        ("strict", CAMS, "_kpoints_v0_3d"),
    ):
        with pytest.raises(ValueError, match="v1"):
            alignment.checked_registration(
                None,
                None,
                tmp_path,
                paths,
                mode,
                conservative_cable=True,
                kpoints_save_dir=folder,
                alt_save_dir=tmp_path,
            )
    trial = Trial("session", [], version_num=0)
    with pytest.raises(ValueError, match="v1"):
        trial.compute_3d_keypoints(None, conservative_cable=True)


def test_unsupported_clock_and_preset_fail_early():
    cfg = toml.load(CONFIG / "config_cable.toml")
    cfg["reference_camera"] = CAMS[1]
    t = np.arange(40) / 100
    ids = {c: np.arange(40) + 91 for c in CAMS}
    with pytest.raises(ValueError, match="100 Hz"):
        cable.validate(cfg, cable.CORE, CAMS, 2 * t, ids)
    with pytest.raises(ValueError, match="frame_id"):
        cable.validate(cfg, cable.CORE, CAMS, t, {})
    with pytest.raises(ValueError, match="Missing"):
        cable.validate(cfg, cable.CORE[:-1], CAMS, t, ids)
    cfg["post_processing"]["temporal_regularization"]["lambda_jerk"] = 1
    with pytest.raises(ValueError, match="default_cable"):
        cable.validate(cfg, cable.CORE, CAMS, t, ids)


def test_surface_conflict_and_one_sided_height_repair():
    geom = (np.full((60, 60), 400.0), np.eye(3), np.eye(3), np.zeros(3))
    tracks = np.zeros((3, 4, 1, 3))
    tracks[..., 2] = 0.7
    heights = np.full((3, 4, 1), 25.0)
    heights[0, 0] = 45.0
    flags = np.zeros(heights.shape, "u1")
    flags[0, 1] = 1
    common = cable._common(tracks, heights, flags, [geom] * 3)
    assert np.isnan(common[0]).all()
    np.testing.assert_allclose(common[1:, 0, 2], 375.0)
    old = np.zeros((4, 1, 4))
    old[..., 3] = 0.9
    old[:, 0, 2] = [100, 100, 10, 39]
    new = cable._repair(old, np.ones((4, 1), bool), common, geom)
    np.testing.assert_allclose(new[:, 0], [np.nan, 25, np.nan, np.nan])
    assert old[1, 0, 2] == 100


def test_temporal_guard_preserves_holes_and_cannot_jump_a_break():
    n = 240
    good = np.ones(n - 1, bool)
    good[115] = False
    raw = np.full((n, 10, 3), 350, dtype="f4")
    raw[:, :, 0] = np.arange(10)[None] * 8
    raw[55, 0, 2] -= 40
    raw[60, 0, 2] += 40
    raw[205, 1] = np.nan
    suspect = np.zeros((n, 10), bool)
    suspect[[55, 60, 115], 0] = True
    base = raw.copy()
    out, mask, delta, alpha = cable_fit.guard_tapered(
        raw,
        base,
        np.ones((n, 10)),
        suspect,
        good,
        cable_fit.edges_for(toml.load(CONFIG / "config_cable.toml")),
    )
    assert mask[55, 0] and not mask[60, 0]
    assert np.isnan(delta[116:, 0]).all()
    assert not mask[:, 1:].any()
    assert (alpha[[0, 115, 116, -1]] == 0).all()
    assert alpha[86, 0] == pytest.approx(29 / 30)
    assert alpha[205, 1] == 0 and np.isnan(out[205, 1]).all()
    np.testing.assert_array_equal(np.isfinite(out), np.isfinite(base))
    np.testing.assert_equal(raw, base)


def test_actual_grayscale_rows_are_paired_both_directions(tmp_path):
    path = tmp_path / "camera.avi"
    n = 12
    with av.open(str(path), "w", format="avi") as movie:
        stream = movie.add_stream("ffv1", rate=100)
        stream.width, stream.height, stream.pix_fmt = 640, 480, "gray"
        for i in range(n):
            image = np.full((480, 640), 20 + i, np.uint8)
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="gray")))
        movie.mux(stream.encode())
    for offset in (2, -2):
        rows = np.arange(n) + offset
        rows[(rows < 0) | (rows >= n)] = -1
        rows[5] = -1
        received = [frame[0, 0] for frame in cable_surface._aligned_frames(path, rows)]
        np.testing.assert_equal(received, np.where(rows >= 0, 20 + rows, 0))
    with pytest.raises(ValueError, match="mapping"):
        list(cable_surface._aligned_frames(path, np.zeros(n, dtype=int)))
    with pytest.raises(ValueError, match="one frame per timestamp"):
        list(cable_surface._aligned_frames(path, np.arange(n + 1)))


def test_paired_render_passes_two_actual_arrays_shared_axes_and_labels(tmp_path, monkeypatch):
    root = tmp_path / "_proc/_kpoints_v1_3d"
    root.mkdir(parents=True)
    path = root / "merged_keypoints.h5"
    meta = {
        "kpoints": {"node_names": ["tail_tip", "tail_middle"]},
        "reference_camera": "ref",
        "cameras": ["ref"],
    }
    path.with_suffix(".toml").write_text(toml.dumps(meta))
    xyz = np.arange(36, dtype=float).reshape(6, 2, 3) + 35
    triggers = np.array([27, 28, 29, 34, 35, 36])
    trial = Trial(str(tmp_path), [], keypoints3d_output_path=str(root), base_dir=str(tmp_path))
    with h5py.File(path, "w") as h:
        h["merged_keypoints_smooth"] = xyz
    with pytest.raises(ValueError, match="--conservative-cable"):
        trial.visualize(conservative_cable=True)
    with h5py.File(path, "r+") as h:
        h["merged_keypoints_conservative"] = xyz + 10
        h["frame_id"] = triggers
    calls, overlays = [], []

    def render(poses, output, **kwargs):
        calls.append((poses, Path(output).name, kwargs))

    monkeypatch.setattr(viz.pcl, "viz", SimpleNamespace(visualize_xyz_trajectories_to_mp4=render))
    monkeypatch.setattr(viz, "create_overlay_video", lambda **kwargs: overlays.append(kwargs))
    trial.visualize(conservative_cable=True, skeleton_json_path=CONFIG / "skeleton.json")
    assert [c[1] for c in calls] == ["matplotlib_render.mp4", "matplotlib_render_conservative.mp4"]
    assert [o["render_save_name"] for o in overlays] == [
        "keypoints_overlay_v1",
        "keypoints_overlay_v1_conservative",
    ]
    for axis in ("xlim", "ylim", "zlim"):
        assert calls[0][2][axis] == calls[1][2][axis]
    assert overlays[0]["shared_z_range"] == overlays[1]["shared_z_range"]
    for i, (key, label) in enumerate(
        [("merged_keypoints_smooth", "Original"), ("merged_keypoints_conservative", "Conservative")]
    ):
        np.testing.assert_equal(calls[i][0], (xyz + 10 * i) * [1, 1, -1])
        assert calls[i][2]["frame_ids"] == [f"ID {t}   |   {label}" for t in triggers]
        assert overlays[i]["trajectory_key"] == key
        assert Path(overlays[i]["keypoint_file"]) == path
    monkeypatch.setattr(overlay_processor, "format_intrinsics", lambda x: ({"ref": np.eye(3)}, {}))
    for i, opts in enumerate(overlays):
        opts["intrinsics_file"] = str(path.with_suffix(".toml"))
        p = overlay_processor.KeypointVideoProcessor(**opts)
        np.testing.assert_equal(p.load_keypoints()[..., 2], xyz[..., 2] + i * 10)
        np.testing.assert_equal(p.triggers, triggers)
        # Actual reference frames stay intact below the trigger label.
        image = np.full((480, 640, 3), 75, dtype=np.uint8)
        first = p._paired_panel(image, 2, 35., 80.)
        second = p._paired_panel(image, 3, 35., 80.)
        np.testing.assert_equal(first[48:, :640], image)
        np.testing.assert_equal(first[48:], second[48:])
        assert not np.array_equal(first[:48], second[:48])
        reader = SimpleNamespace(nframes=6, frame_size=(640, 480),
                                 get_frames=lambda rows: image[..., 0])
        last, size = p.load_video_batch(reader, 5, 6)
        assert size == (480, 640) and last.shape == (1, 480, 640)
        with pytest.raises(ValueError, match="Incomplete reference frames"):
            p.load_video_batch(reader, 4, 6)
    viz.render_3d_matplotlib(
        xyz, [], str(tmp_path), "two", burn_in=2, max_frames=4, triggers=triggers, title="Test"
    )
    np.testing.assert_equal(calls[-1][0], xyz[2:4] * [1, 1, -1])
    assert calls[-1][2]["frame_ids"] == ["ID 29   |   Test", "ID 34   |   Test"]
