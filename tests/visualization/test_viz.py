from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from depth_keys.visualization import viz


def test_create_overlay_video_constructs_processor_and_processes(monkeypatch, tmp_path):
    calls = []

    class Processor:
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))
        def process(self):
            calls.append(("process",))

    monkeypatch.setattr(viz, "KeypointVideoProcessor", Processor)
    viz.create_overlay_video(
        "session", "2", "cam0", "intrinsics.toml", "env", str(tmp_path / "out"),
        keypoint_file="keys.h5", n_frames=4, raw=True,
    )

    assert calls[0] == ("init", {
        "session_dir": "session", "version_num": "2", "reference_camera": "cam0",
        "output_path": str(tmp_path / "out"), "intrinsics_file": "intrinsics.toml",
        "conda_env_name": "env", "keypoint_file": "keys.h5", "n_frames": 4, "raw": True,
    })
    assert calls[1] == ("process",)


def test_render_3d_matplotlib_inverts_z_does_not_mutate_and_forwards_limits(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        viz.pcl,
        "viz",
        SimpleNamespace(visualize_xyz_trajectories_to_mp4=lambda *args, **kwargs: calls.append((args, kwargs))),
        raising=False,
    )
    merged = np.array([
        [[-1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[0.0, 0.0, 1.0], [2.0, 3.0, 4.0]],
        [[5.0, -2.0, 2.0], [1.0, 1.0, 8.0]],
    ])
    original = merged.copy()

    viz.render_3d_matplotlib(merged, [(0, 1)], str(tmp_path), "render", fps=24, burn_in=1, max_frames=2)

    args, kwargs = calls[0]
    np.testing.assert_array_equal(args[0], original[1:2] * [1, 1, -1])
    np.testing.assert_array_equal(merged, original)
    assert args[1] == str(tmp_path / "render.mp4")
    assert kwargs["fps"] == 24
    assert list(kwargs["frame_ids"]) == [1]
    assert kwargs["skeleton_edges"] == [(0, 1)]
    assert kwargs["trail_length"] == 5
    assert kwargs["xlim"] == (-6, 10)
    assert kwargs["ylim"] == (-7, 10)
    assert kwargs["zlim"] == (-13, 4)
    assert (tmp_path).is_dir()


def test_render_3d_defaults_to_all_frames_after_burn_in(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(
        viz.pcl,
        "viz",
        SimpleNamespace(visualize_xyz_trajectories_to_mp4=lambda xyz, *a, **kw: seen.update(kw, xyz=xyz)),
        raising=False,
    )
    data = np.arange(12, dtype=float).reshape(4, 1, 3)
    viz.render_3d_matplotlib(data, [], str(tmp_path), "movie", burn_in=2)
    assert list(seen["frame_ids"]) == [2, 3]
    np.testing.assert_array_equal(seen["xyz"], data[2:] * [1, 1, -1])


def test_render_missing_landmark_preserves_trigger_titles(monkeypatch, tmp_path):
    """Draw through Markovids and Matplotlib, replacing only the video encoder."""
    import matplotlib.pyplot as plt

    titles = []

    class CanvasWriter:
        @contextmanager
        def saving(self, fig, output_path, dpi):
            self.fig = fig
            try:
                yield
            finally:
                plt.close(fig)

        def grab_frame(self):
            self.fig.canvas.draw()
            titles.append(self.fig.axes[0].get_title())

    monkeypatch.setattr(viz.pcl.viz, "CustomFFMpegWriter", lambda fps: CanvasWriter())
    data = np.arange(18, dtype=float).reshape(3, 2, 3)
    data[1, 0] = np.nan
    viz.render_3d_matplotlib(
        data, [(0, 1)], str(tmp_path), "movie", burn_in=0,
        triggers=[103, 104, 106], title="Original",
    )
    assert titles == [f"Frame ID {i}   |   Original" for i in (103, 104, 106)]


@pytest.mark.xfail(strict=True, reason="render_3d_matplotlib currently calls nanmin/nanmax on empty data")
def test_render_3d_empty_data_has_defined_behavior(monkeypatch, tmp_path):
    monkeypatch.setattr(viz.pcl, "viz", SimpleNamespace(visualize_xyz_trajectories_to_mp4=lambda *a, **kw: None), raising=False)
    viz.render_3d_matplotlib(np.empty((0, 1, 3)), [], str(tmp_path), "empty")


def test_render_3d_all_nan_data_has_defined_behavior(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        viz.pcl,
        "viz",
        SimpleNamespace(visualize_xyz_trajectories_to_mp4=lambda *a, **kw: calls.append((a, kw))),
        raising=False,
    )

    with pytest.warns(RuntimeWarning, match="All-NaN slice encountered") as caught:
        viz.render_3d_matplotlib(
            np.full((2, 1, 3), np.nan), [], str(tmp_path), "nan", burn_in=0
        )
    assert len(caught) == 6

    args, kwargs = calls[0]
    assert args[1] == str(tmp_path / "nan.mp4")
    assert list(kwargs["frame_ids"]) == [0, 1]
    for limit in (kwargs["xlim"], kwargs["ylim"], kwargs["zlim"]):
        assert all(np.isnan(value) for value in limit)
