import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from depth_keys.post_processing import surface_z as z


def inputs(n=9, names=("back_top",)):
    frames = np.full((n, 2, 69, 69), 32, np.uint8)
    tracks = np.tile([34.0, 34.0, 0.9], (2, n, len(names), 1))
    time = np.arange(n) / 100
    ids = np.arange(n)[None] + np.array([[100], [300]])
    return frames, tracks, time, ids, names


@pytest.mark.parametrize("method", ["quadratic", "median"])
@pytest.mark.parametrize("snout", [False, True])
def test_narrow_cable_correction_follows_names_and_keeps_clear_peaks(method, snout):
    names = ["left_hip", "left_ear", "tail_tip", "right_shoulder"]
    if snout:
        names.insert(0, "snout")
    args = inputs(names=names)
    frames = args[0]
    frames[4, 0, :, 31:38] = 147
    frames[4, 1] = 49
    height, suspect, bits = z.recover_heights(*args, method=method)
    assert_allclose(height[0, 4], 32, atol=1e-4)
    assert_allclose(height[1, 4], 49)
    assert_array_equal(suspect[:, 4, 0], [True, False])
    assert_array_equal(bits[0, 4], [z.THIN if n in z.THIN_NODES else 0 for n in names])
    assert_array_equal(bits[1, 4], 0)
    assert_array_equal(bits[:, [0, 1, 7, 8]], z.GAP)
    assert np.isnan(height[:, [0, 1, 7, 8]]).all()


def test_curved_back_and_a_moving_cable_recovered_from_visible_flanks():
    args = inputs()
    y, x = np.indices((69, 69)) - 34
    args[0][:] = np.rint(43 - 0.025 * x * x - 0.04 * y * y).clip(0).astype(np.uint8)
    for i in (3, 4, 5):
        args[0][i, 0][abs(x - y / 3 + i - 4) <= 4] = 124
    height, suspect, flags = z.recover_heights(*args)
    assert suspect[0, 4, 0]
    assert abs(height[0, 4, 0] - 43) < 1
    assert flags[0, 4, 0] == 0
    assert not suspect[1].any()


def test_plateau_is_preserved_with_uncertainty_and_occlusion_is_flagged():
    args = inputs()
    args[0][4, 0] = 72
    args[0][:, 1, :, 30:38] = 177
    height, suspect, flags = z.recover_heights(*args)
    assert height[0, 4, 0] == 72 and not suspect[0, 4, 0]
    assert flags[0, 4, 0] == z.AMBIGUOUS | z.DISAGREE
    assert flags[1, 4, 0] & z.UNSEEN
    args[0][:, 1] = 0
    args[0][4, 1, 33, 33] = 160
    height, _, flags = z.recover_heights(*args)
    assert flags[1, 4, 0] & z.SPARSE
    assert np.isnan(height[1, 4, 0])


def test_mask_blocks_both_publication_and_borrowing_from_implant():
    args = inputs()
    args[0][2:4] = 20
    args[0][5:7] = 53
    args[0][4, :, :, 30:38] = 145
    mask = np.zeros(args[1].shape[:-1], bool)
    mask[0, 2:4] = True
    mask[1, 4] = True
    height, _, bits = z.recover_heights(*args, implant=mask)
    assert np.isnan(height[mask]).all() and (bits[mask] & z.IMPLANT).all()
    assert height[0, 4, 0] == 53
    assert bits[0, 4, 0] & z.DISAGREE


def test_tracking_support_and_missing_acquisition_across_batch_boundary(monkeypatch):
    args = inputs(n=19)
    _, tracks, time, ids, _ = args
    tracks[0, 3, 0, 2] = 0.1
    tracks[1, 3, 0, 0] += 19
    tracks[1, 15, 0, 0] = np.nan
    ids[0, 8:] += 1
    time[13:] += 0.01
    expected = z.recover_heights(*args)
    monkeypatch.setattr(z, "BATCH", 3)
    height, suspect, bits = z.recover_heights(*args)
    for actual, reference in zip((height, suspect, bits), expected):
        assert_array_equal(actual, reference)
    assert_array_equal(bits[:, 2:6], z.BAD_XY)
    assert_array_equal(bits[:, 6:10], z.GAP)
    assert_array_equal(bits[:, 11:15], z.GAP)
    assert_array_equal(bits[:, 10], 0)
    assert bits[1, 15, 0] & z.BAD_XY
    assert np.isnan(height[bits != 0]).all()


def test_invalid_input_is_not_silently_truncated():
    frames, tracks, t, ids, names = inputs()
    for bad in (
        frames[:-1],
        frames[:, :1],
        frames.astype(float),
        np.concatenate([frames, frames[:1]]),
    ):
        with pytest.raises(ValueError):
            z.recover_heights(bad, tracks, t, ids, names)
    with pytest.raises(ValueError, match="aligned"):
        z.recover_heights(frames, tracks, t, ids, names, implant=np.zeros((2, 9, 1)))
    with pytest.raises(ValueError, match="quadratic"):
        z.recover_heights(frames, tracks, t, ids, names, method="unknown")
