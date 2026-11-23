"""Camera placement guide maths (app/calib/placement.py) on synthetic boards."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.calib import placement as pl
from app.calib.board import DetectionResult
from app.recon3d.triangulate import project_points

CHARUCO = {
    "type": "charuco",
    "squares_x": 7,
    "squares_y": 5,
    "square_size": 0.08,
    "marker_size": 0.06,
    "dictionary": "DICT_4X4_50",
}
CHESS = {"type": "checkerboard", "cols": 6, "rows": 4, "square_size": 0.08}
K = np.array([[1100.0, 0, 960], [0, 1100.0, 600], [0, 0, 1]])
D_PIN = np.array([-0.05, 0.01, 0.0, 0.0, 0.0])
D_FISH = np.array([0.02, -0.01, 0.003, 0.0])


def _raw_objpts(cfg: dict) -> np.ndarray:
    if cfg["type"] == "charuco":
        ss = cfg["square_size"]
        return np.array(
            [
                (i * ss, j * ss, 0.0)
                for j in range(1, cfg["squares_y"])
                for i in range(1, cfg["squares_x"])
            ]
        )
    ss = cfg["square_size"]
    return np.array([(i * ss, j * ss, 0.0) for j in range(cfg["rows"]) for i in range(cfg["cols"])])


def _detect(cfg, T_cam_board, D, fisheye=False, noise=0.0, rng=None) -> DetectionResult:
    raw = _raw_objpts(cfg)
    centred = raw - pl.board_centre(cfg)
    px = project_points(
        centred, K, D, T_cam_board[:3, :3].copy(), T_cam_board[:3, 3].copy(), fisheye
    )
    if noise:
        px = px + (rng or np.random.default_rng(0)).normal(0, noise, px.shape)
    return DetectionResult(
        obj_pts=raw.astype(np.float32),
        img_pts=px.astype(np.float32),
        ids=np.arange(len(raw), dtype=np.int32),
    )


def _close(A, B, mm=1.0, deg=0.05):
    assert np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000 < mm
    assert pl.rotation_angle_deg(A[:3, :3].T @ B[:3, :3]) < deg


T_W_CAM = pl.look_at_pose(azimuth_deg=-120, elevation_deg=35, distance_m=2.5, aim_height_m=0.0)


@pytest.mark.parametrize("fisheye", [False, True])
def test_board_pose_recovers_pose(fisheye):
    D = D_FISH if fisheye else D_PIN
    T_cam_board = pl.inv_T(T_W_CAM)  # origin board = world frame
    det = _detect(CHARUCO, T_cam_board, D, fisheye)
    bp = pl.board_pose(det, CHARUCO, K, D, fisheye)
    assert bp is not None and bp.rms_px < 0.05
    _close(bp.T_cam_board, T_cam_board, mm=0.5, deg=0.02)


def test_partial_or_small_detection_ignored():
    det = _detect(CHARUCO, pl.inv_T(T_W_CAM), D_PIN)
    det.partial = True
    assert pl.board_pose(det, CHARUCO, K, D_PIN) is None
    few = DetectionResult(det.obj_pts[:4], det.img_pts[:4])
    assert pl.board_pose(few, CHARUCO, K, D_PIN) is None


@pytest.mark.parametrize("flip", [False, True])
def test_camera_in_world_from_origin_board(flip):
    # The board's own Z may point up or down: the world frame always has Z up.
    T_world_board = pl.make_T(np.diag([1.0, -1.0, -1.0]), np.zeros(3)) if flip else np.eye(4)
    T_cam_board = pl.inv_T(T_W_CAM) @ T_world_board
    det = _detect(CHARUCO, T_cam_board, D_PIN)
    bp = pl.board_pose(det, CHARUCO, K, D_PIN)
    T = pl.T_world_cam_from_origin(bp.T_cam_board, CHARUCO)
    _close(T, T_W_CAM)
    r = pl.camera_readouts(T)
    assert r["tilt_deg"] == pytest.approx(35, abs=0.05)
    assert r["roll_deg"] == pytest.approx(0, abs=0.05)
    assert r["distance_m"] == pytest.approx(2.5, abs=1e-3)
    assert r["aim_off_deg"] == pytest.approx(0, abs=0.05)
    assert r["height_m"] == pytest.approx(2.5 * math.sin(math.radians(35)), abs=1e-3)


def test_chessboard_flip_follows_prefer():
    T_cam_board = pl.inv_T(T_W_CAM)
    det = _detect(CHESS, T_cam_board, D_PIN)
    # reversed corner order (what findChessboardCorners may return)
    det_rev = DetectionResult(det.obj_pts, det.img_pts[::-1].copy(), det.ids)
    bp = pl.board_pose(det_rev, CHESS, K, D_PIN, prefer=T_cam_board)
    _close(bp.T_cam_board, T_cam_board)


def test_look_at_pose_axes():
    T = pl.look_at_pose(30, 40, 3.0, aim_height_m=1.0)
    z = T[:3, 2]
    to_aim = np.array([0, 0, 1.0]) - T[:3, 3]
    assert np.allclose(z, to_aim / np.linalg.norm(to_aim))
    assert abs(T[2, 0]) < 1e-12  # camera x horizontal: level horizon
    assert T[2, 1] < 0  # image "down" points down
    p = pl.look_at_params(T, aim_height_m=1.0)
    assert p["azimuth_deg"] == pytest.approx(30)
    assert p["elevation_deg"] == pytest.approx(40)
    assert p["distance_m"] == pytest.approx(3.0)


def test_pose_delta_signs_and_guidance():
    tgt = T_W_CAM
    # current camera: 5 cm to the LEFT of the target (camera axes) → "move right"
    cur = tgt @ pl.make_T(np.eye(3), [-0.05, 0, 0])
    d = pl.pose_delta(cur, tgt)
    assert d.right_m == pytest.approx(0.05) and abs(d.down_m) < 1e-9
    assert "5.0 cm right" in d.guidance()
    # current camera looks 2° higher than the target → "tilt down"
    a = math.radians(2)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    cur = tgt @ pl.make_T(Rx, np.zeros(3))  # view axis (0, -sin a, cos a): up in the image
    d = pl.pose_delta(cur, tgt)
    assert d.tilt_deg == pytest.approx(-2, abs=1e-6)
    assert "tilt down 2.0°" in d.guidance()
    # pan: current turned left by 3° → "pan right"
    b = math.radians(-3)
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    d = pl.pose_delta(tgt @ pl.make_T(Ry, np.zeros(3)), tgt)
    assert d.pan_deg == pytest.approx(3, abs=1e-6)
    assert pl.pose_delta(tgt, tgt).guidance() == "in place"
    assert pl.pose_delta(tgt, tgt).ok(0.01, 0.5)


def test_reference_anchor_round_trip():
    # reference board standing upright 1.5 m in front of the origin
    T_world_ref = pl.make_T(np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]), [0.3, 1.5, 0.8])
    T_cam_ref = pl.inv_T(T_W_CAM) @ T_world_ref
    anchor, spread = pl.anchor_reference([(T_W_CAM, T_cam_ref)] * 3)
    _close(anchor, T_world_ref, mm=1e-6, deg=1e-6)
    assert spread < 1e-9
    _close(pl.T_world_cam_from_reference(anchor, T_cam_ref), T_W_CAM, mm=1e-6, deg=1e-6)


def test_targets_from_calibration_and_relative():
    from tests.e2e.test_pipeline_smoke import _make_synthetic_calibration

    calib = _make_synthetic_calibration()
    T_w_c1 = pl.look_at_pose(-100, 30, 3.0)
    T_c1_w = pl.inv_T(T_w_c1)
    calib = dict(calib)
    calib["world_frame"] = {"R": T_w_c1[:3, :3].tolist(), "t": T_w_c1[:3, 3].tolist()}
    t1, t2 = pl.targets_from_calibration(calib)
    _close(t1, T_w_c1, mm=1e-6, deg=1e-6)
    T_c2_c1 = pl.stereo_from_calibration(calib)
    _close(pl.inv_T(t2) @ t1, T_c2_c1, mm=1e-6, deg=1e-6)
    # relative check: the calibration's own geometry → zero delta
    T_c1_b = T_c1_w
    T_c2_b = T_c2_c1 @ T_c1_b
    rel = pl.relative_target(T_c2_b @ pl.inv_T(T_c1_b), T_c2_c1)
    assert pl.delta_from_T(rel).ok(1e-6, 1e-6)
    with pytest.raises(ValueError):
        pl.targets_from_calibration({"R": np.eye(3), "T": np.zeros(3)})


def test_average_poses_and_blend():
    Ts = [T_W_CAM @ pl.make_T(np.eye(3), [d, 0, 0]) for d in (-0.01, 0.0, 0.01)]
    _close(pl.average_poses(Ts), T_W_CAM, mm=1e-6, deg=1e-6)
    _close(pl.blend_T(None, T_W_CAM, 0.3), T_W_CAM, mm=1e-9, deg=1e-9)
    mid = pl.blend_T(Ts[0], Ts[2], 0.5)
    _close(mid, T_W_CAM, mm=1e-6, deg=1e-6)


def test_project_outline_and_world_outline():
    pts, segs = pl.world_board_outline(CHARUCO)
    assert pts[:4, 0].max() == pytest.approx(7 * 0.08 / 2)  # long side on X
    px = pl.project_outline(pts, pl.inv_T(T_W_CAM), K, D_PIN)
    assert px is not None and px.shape == (len(pts), 2)
    assert all(0 <= i < len(pts) and 0 <= j < len(pts) for i, j in segs)
    behind = pl.make_T(np.eye(3), [0, 0, -1.0])
    assert pl.project_outline(pts, behind, K, D_PIN) is None
    tall = dict(CHARUCO, squares_x=5, squares_y=7)
    pts2, _ = pl.world_board_outline(tall)
    assert pts2[:4, 0].max() == pytest.approx(7 * 0.08 / 2)


def test_board_conflict():
    assert pl.board_conflict(CHARUCO, dict(CHARUCO)) == "identical"
    assert pl.board_conflict(CHARUCO, dict(CHARUCO, squares_x=5, squares_y=4)) == "same_dictionary"
    assert pl.board_conflict(CHARUCO, dict(CHARUCO, dictionary="DICT_5X5_100")) == ""
    assert pl.board_conflict(CHARUCO, CHESS) == ""
    assert pl.board_conflict(CHARUCO, None) == ""


def test_board_readouts_match_world_for_floor_board():
    T_cam_board = pl.inv_T(T_W_CAM)
    r = pl.board_readouts(T_cam_board, CHARUCO)
    w = pl.camera_readouts(T_W_CAM)
    for key in ("height_m", "tilt_deg", "distance_m", "azimuth_deg", "aim_off_deg"):
        assert r[key] == pytest.approx(w[key], abs=1e-6), key


def test_placement_file_round_trip(tmp_path):
    t2 = pl.look_at_pose(-60, 30, 3.0)
    p = pl.save_placement(
        tmp_path / "placement.yml",
        T_W_CAM,
        t2,
        origin_board_cfg=CHARUCO,
        camera_serials=["111", "222"],
        source="calibration.yml",
    )
    data = pl.load_placement(p)
    _close(data["T_world_cam1"], T_W_CAM, mm=1e-6, deg=1e-6)
    _close(data["T_cam2_cam1"], pl.inv_T(t2) @ T_W_CAM, mm=1e-6, deg=1e-6)
    assert data["T_world_ref"] is None and data["camera_serials"] == ["111", "222"]
    assert data["origin_board_cfg"]["squares_x"] == 7
    bad = tmp_path / "bad.yml"
    bad.write_text("kind: other\n")
    with pytest.raises(ValueError):
        pl.load_placement(bad)
