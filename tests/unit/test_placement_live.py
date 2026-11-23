"""PlacementTracker end to end on rendered ChArUco views (real detection, no Qt)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.calib import placement as pl
from app.calib.placement_live import PlacementTracker, draw_side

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
W, H = 1280, 800
K = np.array([[1000.0, 0, W / 2], [0, 1000.0, H / 2], [0, 0, 1]])
D = np.zeros(5)
PPM = 2000  # board image pixels per metre


def _board_image(cfg):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    board = cv2.aruco.CharucoBoard(
        (cfg["squares_x"], cfg["squares_y"]), cfg["square_size"], cfg["marker_size"], d
    )
    size = (
        int(cfg["squares_x"] * cfg["square_size"] * PPM),
        int(cfg["squares_y"] * cfg["square_size"] * PPM),
    )
    return board.generateImage(size, marginSize=0)


def _render(img, boards):
    """Warp each (cfg, T_cam_board) board into the view (pinhole, no distortion)."""
    for cfg, T in boards:
        if T[2, 3] <= 0:
            continue
        src = _board_image(cfg)
        c = pl.board_centre(cfg)
        A = np.array([[1 / PPM, 0, -c[0]], [0, 1 / PPM, -c[1]], [0, 0, 1.0]])
        Hm = K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]]) @ A
        mask = cv2.warpPerspective(np.full(src.shape, 255, np.uint8), Hm, (W, H))
        warped = cv2.warpPerspective(src, Hm, (W, H))
        img[mask > 0] = warped[mask > 0]
    return img


def _view(T_world_cam, boards_world):
    img = np.full((H, W), 110, np.uint8)
    T_cam_world = pl.inv_T(T_world_cam)
    img = _render(img, [(cfg, T_cam_world @ T_wb) for cfg, T_wb in boards_world])
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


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
