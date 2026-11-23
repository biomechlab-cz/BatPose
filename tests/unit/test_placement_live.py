"""PlacementTracker end to end on rendered ChArUco views (real detection, no Qt)."""

from __future__ import annotations

import numpy as np
import pytest

from app.calib import placement as pl
from app.calib.placement_live import PlacementTracker, draw_side
from tests.unit._board_render import D, H, K, W, view

ORIGIN = {
    "type": "charuco",
    "squares_x": 7,
    "squares_y": 5,
    "square_size": 0.08,
    "marker_size": 0.06,
    "dictionary": "DICT_4X4_50",
}
REF = {
    "type": "charuco",
    "squares_x": 5,
    "squares_y": 4,
    "square_size": 0.07,
    "marker_size": 0.05,
    "dictionary": "DICT_5X5_100",
}
REF_SAME = dict(REF, dictionary="DICT_4X4_50")  # same dictionary as ORIGIN
_view = view


CAM_L = pl.look_at_pose(-115, 40, 1.6)
CAM_R = pl.look_at_pose(-65, 40, 1.6)
# origin board flat on the floor, printed face up (ChArUco face = board -Z), long side on X
ORIGIN_W = pl.make_T(np.diag([1.0, -1.0, -1.0]), np.zeros(3))
# reference board standing upright behind the origin, facing the cameras (-Y side)
REF_W = pl.make_T(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), [0.0, 0.35, 0.35])


def _calib():
    T_c2_c1 = pl.inv_T(CAM_R) @ CAM_L
    return {
        "K1": K,
        "D1": D,
        "K2": K,
        "D2": D,
        "R": T_c2_c1[:3, :3],
        "T": T_c2_c1[:3, 3],
        "lens_model": "standard",
        "world_frame": {"R": CAM_L[:3, :3].tolist(), "t": CAM_L[:3, 3].tolist()},
    }


@pytest.fixture
def tracker():
    tr = PlacementTracker(_calib(), ORIGIN, REF, alpha=1.0)
    t1, t2 = pl.targets_from_calibration(_calib())
    tr.set_targets(t1, t2)
    return tr


def test_in_place_from_origin_board(tracker):
    boards = [(ORIGIN, ORIGIN_W)]
    fr = tracker.update(_view(CAM_L, boards), _view(CAM_R, boards))
    for side, cam in (("left", CAM_L), ("right", CAM_R)):
        st = fr.side(side)
        assert st.source == "origin", side
        assert np.linalg.norm(st.T_world_cam[:3, 3] - cam[:3, 3]) < 0.01
        assert st.delta.ok(0.01, 0.5), (side, st.delta)
        assert any(dashed for *_x, dashed in st.lines)  # ghost drawn
    assert fr.stereo is not None and fr.stereo.ok(0.01, 0.5)
    out = draw_side(_view(CAM_L, boards), fr.left, "L", 0.01, 0.5, True)
    assert out.shape == (H, W, 3)


def test_moved_camera_gets_guidance(tracker):
    boards = [(ORIGIN, ORIGIN_W)]
    moved = CAM_L @ pl.make_T(np.eye(3), [-0.06, 0.0, 0.0])  # 6 cm to the left
    fr = tracker.update(_view(moved, boards), _view(CAM_R, boards))
    d = fr.left.delta
    assert d.right_m == pytest.approx(0.06, abs=0.01)
    assert not d.ok(0.01, 0.5) and "right" in d.guidance()
    assert fr.right.delta.ok(0.01, 0.5)


def test_reference_anchor_then_origin_hidden(tracker):
    both = [(ORIGIN, ORIGIN_W), (REF, REF_W)]
    tracker.start_anchor(4)
    done = ""
    for _ in range(4):
        fr = tracker.update(_view(CAM_L, both), _view(CAM_R, both))
        done = done or fr.anchor_done
    assert tracker.T_world_ref is not None and "anchored" in done
    assert np.linalg.norm(tracker.T_world_ref[:3, 3] - REF_W[:3, 3]) < 0.01
    # origin board removed: the reference board alone still places both cameras
    ref_only = [(REF, REF_W)]
    fr = tracker.update(_view(CAM_L, ref_only), _view(CAM_R, ref_only))
    assert fr.left.source == "reference" and fr.left.delta.ok(0.015, 0.6)
    assert fr.stereo_board == "reference" and fr.stereo.ok(0.01, 0.5)


def test_relative_check_without_anchor():
    tr = PlacementTracker(_calib(), ORIGIN, REF, alpha=1.0)
    T_c2_c1 = pl.inv_T(CAM_R) @ CAM_L
    tr.set_targets(None, None, T_c2_c1)
    ref_only = [(REF, REF_W)]
    moved_r = CAM_R @ pl.make_T(np.eye(3), [0.0, 0.0, 0.05])  # 5 cm too far forward
    fr = tr.update(_view(CAM_L, ref_only), _view(moved_r, ref_only))
    assert fr.left.T_world_cam is None  # not anchored, no origin
    assert fr.stereo is not None and fr.stereo.forward_m == pytest.approx(-0.05, abs=0.01)
    assert any(dashed for *_x, dashed in fr.right.lines)  # relative ghost on the right


def test_capture_averages(tracker):
    boards = [(ORIGIN, ORIGIN_W)]
    tracker.start_capture(2)
    got = None
    for _ in range(3):
        fr = tracker.update(_view(CAM_L, boards), _view(CAM_R, boards))
        got = got or fr.captured
    assert got is not None and not tracker.capturing
    assert np.linalg.norm(got["left"][:3, 3] - CAM_L[:3, 3]) < 0.01
    assert np.linalg.norm(got["right"][:3, 3] - CAM_R[:3, 3]) < 0.01


def test_nothing_visible():
    tr = PlacementTracker(_calib(), ORIGIN)
    blank = np.full((H, W, 3), 110, np.uint8)
    fr = tr.update(blank, blank)
    assert fr.left.T_world_cam is None and fr.stereo is None
    out = draw_side(blank, fr.left, "L", 0.01, 0.5, True)
    assert out.shape == blank.shape


def test_same_dictionary_reference_board():
    """The user's case: both boards DICT_4X4_50 (different square counts)."""
    calib = _calib()
    tr = PlacementTracker(calib, ORIGIN, REF_SAME, alpha=1.0)
    assert tr.conflict == "same_dictionary"
    tr.set_targets(*pl.targets_from_calibration(calib))
    both = [(ORIGIN, ORIGIN_W), (REF_SAME, REF_W)]
    tr.start_anchor(3)
    for _ in range(3):
        fr = tr.update(_view(CAM_L, both), _view(CAM_R, both))
    assert tr.T_world_ref is not None
    assert np.linalg.norm(tr.T_world_ref[:3, 3] - REF_W[:3, 3]) < 0.01
    assert fr.left.ro_origin is not None and fr.left.ro_ref is not None
    assert fr.left.ro_origin["distance_m"] == pytest.approx(1.6, abs=0.02)
    ref_only = [(REF_SAME, REF_W)]
    fr = tr.update(_view(CAM_L, ref_only), _view(CAM_R, ref_only))
    assert fr.left.source == "reference" and fr.left.delta.ok(0.015, 0.6)
    assert fr.left.ro_origin is None and fr.left.ro_ref is not None
    d_ref = np.linalg.norm(CAM_L[:3, 3] - REF_W[:3, 3])
    assert fr.left.ro_ref["distance_m"] == pytest.approx(d_ref, abs=0.02)


def test_identical_boards_refused():
    with pytest.raises(ValueError):
        PlacementTracker(_calib(), ORIGIN, dict(ORIGIN, square_size=0.05, marker_size=0.04))
