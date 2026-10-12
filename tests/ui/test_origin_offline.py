"""Offline 'Set origin from video' (Calibration tab) on a synthetic floor board."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.calib.stereo import load_calibration, save_calibration
from app.gui.calib_tab import CalibTab
from app.gui.workers import OriginWorker

W, H = 960, 720
K = np.array([[800.0, 0, W / 2], [0, 800.0, H / 2], [0, 0, 1]])
D = np.zeros((1, 5))
R = cv2.Rodrigues(np.array([0.0, -0.1, 0.0]))[0]
T = np.array([[-0.25], [0.0], [0.0]])
COLS, ROWS, SQ = 7, 5, 0.06  # inner corners → 8×6 squares
CENTRE = np.array([0.0, 0.9, 2.2])  # board centre in camera-1 coords (floor below cam)


def _render(Kc, rvec, tvec):
    """White image with the floor chessboard (lying in the camera-1 Y=0.9 plane)."""
    img = np.full((H, W), 255, np.uint8)
    nx, ny = COLS + 1, ROWS + 1
    for r in range(ny):
        for c in range(nx):
            if (r + c) % 2:
                continue
            x0 = (c - nx / 2) * SQ
            z0 = (r - ny / 2) * SQ
            quad = (
                np.array([[x0, 0, z0], [x0 + SQ, 0, z0], [x0 + SQ, 0, z0 + SQ], [x0, 0, z0 + SQ]])
                + CENTRE
            )
            px, _ = cv2.projectPoints(quad, rvec, tvec, Kc, D)
            cv2.fillConvexPoly(img, np.round(px.reshape(-1, 2)).astype(np.int32), 0)
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def _write(path, frame, n=6):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (W, H))
    for _ in range(n):
        vw.write(frame)
    vw.release()
    return str(path)


@pytest.fixture
def scene(tmp_path):
    left = _render(K, np.zeros(3), np.zeros(3))
    right = _render(K, cv2.Rodrigues(R)[0], T)
    calib_path = str(tmp_path / "calibration.yml")
    calib = {
        "image_size": [W, H],
        "K1": K,
        "D1": D,
        "K2": K,
        "D2": D,
        "R": R,
        "T": T,
        "E": np.zeros((3, 3)),
        "F": np.zeros((3, 3)),
        "rms": 0.2,
        "n_frames": 30,
    }
    board = {"type": "checkerboard", "cols": COLS, "rows": ROWS, "square_size": SQ}
    save_calibration(calib, board, calib_path)
    return {
        "calib": calib_path,
        "left": _write(tmp_path / "floor_left.avi", left),
        "right": _write(tmp_path / "floor_right.avi", right),
        "board": board,
    }


def test_origin_worker_writes_world_frame(scene):
    worker = OriginWorker(scene["left"], scene["right"], scene["calib"], n_frames=3)
    res = worker._run()
    assert res["wf"] is not None, res
    # Monocular PnP on a ~140 px board: ~1 % depth error is expected.
    np.testing.assert_allclose(res["wf"]["origin"], CENTRE, rtol=0.03, atol=0.01)
    # Z points up: towards the camera, i.e. along −Y in camera coordinates.
    assert res["wf"]["z_axis"][1] < -0.95
    saved = load_calibration(scene["calib"])["world_frame"]
    np.testing.assert_allclose(saved["origin"], res["wf"]["origin"])
    assert saved["board_cfg"] == scene["board"]
    assert res["preview"][0].shape == (H, W, 3)


def test_origin_worker_reports_no_detection(scene):
    other = {"type": "checkerboard", "cols": 9, "rows": 6, "square_size": 0.03}
    res = OriginWorker(scene["left"], scene["right"], scene["calib"], board_cfg=other)._run()
    assert res["wf"] is None and res["nodetect"]
    assert load_calibration(scene["calib"])["world_frame"] is None


def test_calib_tab_origin_button_needs_calibration(qtbot, scene, tmp_path):
    tab = CalibTab()
    qtbot.addWidget(tab)
    tab._left_edit.setText(scene["left"])
    tab._right_edit.setText(scene["right"])
    tab._out_edit.setText(str(tmp_path / "missing.yml"))
    assert not tab._origin_btn.isEnabled()
    tab._out_edit.setText(scene["calib"])
    assert tab._origin_btn.isEnabled()

    tab._origin_other_videos.setChecked(True)  # other videos, none chosen yet
    assert not tab._origin_btn.isEnabled()
