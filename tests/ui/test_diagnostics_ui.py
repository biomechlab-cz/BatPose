"""Self-explaining 3D view, live-pose diagnostics and stale detection rectangles."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from app.capture.preprocess import (
    CameraPreprocess,
    PreprocessSettings,
    preprocess_needs_review,
    save_preprocess,
)
from app.gui.capture_tab import CaptureTab
from app.gui.recon_tab import ReconTab
from app.gui.viewer3d import SkeletonViewer3D


def _seq(T=50, first=20):
    j = np.zeros((T, 1, 17, 3), np.float32)
    j[first:, 0, :, 2] = 4.0  # 4 m in front of the camera
    c = np.zeros((T, 1, 17), np.float32)
    c[first:] = 0.9
    return j, c


def test_viewer_opens_on_first_reconstructed_frame(qtbot):
    v = SkeletonViewer3D()
    qtbot.addWidget(v)
    v.set_data(*_seq())
    assert v.first_valid_frame() == 20
    s = v.data_summary()
    assert s["frames_with_joints"] == 30 and s["joints"] == 30 * 17 and s["first_frame"] == 20
    if v._gl is not None:  # frame note needs the GL widget
        v.show_frame(0)
        assert "No 3D joints" in v._frame_note.text() and "60%" in v._frame_note.text()
        v.show_frame(25)
        assert v._frame_note.text() == ""


def test_recon_logs_what_reached_the_view(qtbot):
    tab = ReconTab()
    qtbot.addWidget(tab)
    tab._viewer.set_data(*_seq())
    tab._log_view_summary({"coordinate_frame": "opencv"})
    log = tab._log.toPlainText()
    assert "510 joints in 30/50 frames" in log and "first at frame 20" in log
    tab._viewer.set_data(np.zeros((5, 1, 17, 3)), np.zeros((5, 1, 17)))
    tab._log_view_summary({})
    assert "no reconstructed joints" in tab._log.toPlainText()


def test_live_failure_status_names_calibration_offsets_and_confidence(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    tab._pose_calib_path = "C:/rig/calibration.yml"
    tab._pose_submitted_offsets = ((416, 8), (400, 0))
    text = tab._pose_diagnostics(np.full((1, 17), 0.8), np.full((1, 17), 0.3))
    assert "calibration.yml" in text and "(416, 8)" in text and "0.80" in text


def test_live_pose_flags_calibration_for_another_sensor(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    tab._pose_calib = {"image_size": (1280, 1024)}
    tab._source = SimpleNamespace(sensor_size=(1920, 1200), sensor_roi={})
    assert "1280×1024" in tab._pose_size_problem()
    tab._source = SimpleNamespace(sensor_size=(1280, 1024), sensor_roi={})
    assert tab._pose_size_problem() is None


def test_mediapipe_roi_outside_crop_is_flagged(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    # ROI drawn in crop pixels by an older version: lies above the crop in sensor px
    tab._preprocess = PreprocessSettings(
        left=CameraPreprocess(sensor_roi=(0, 600, 1920, 600), roi=(100, 50, 400, 400))
    )
    assert "L MediaPipe ROI" in (tab._stale_detection_rects() or "")
    tab._preprocess = PreprocessSettings(
        left=CameraPreprocess(sensor_roi=(0, 600, 1920, 600), roi=(100, 650, 400, 400))
    )
    assert tab._stale_detection_rects() is None


def test_old_preprocess_file_needs_review(tmp_path):
    (tmp_path / "preprocess.json").write_text(
        json.dumps({"left": {"masks": [[0, 0, 10, 10]], "roi": None}})
    )
    assert preprocess_needs_review(tmp_path)
    save_preprocess(tmp_path, PreprocessSettings(left=CameraPreprocess(masks=((0, 0, 10, 10),))))
    assert not preprocess_needs_review(tmp_path)  # re-saved in sensor pixels


def test_intrinsics_widget_pool_mode(qtbot):
    from app.calib.intrinsics import save_frame_pool
    from app.gui.intrinsics_widget import IntrinsicsSourceWidget
    from tests.unit.test_frame_pool import _dets
    from tests.unit.test_intrinsics import IMG

    dets = _dets()
    save_frame_pool("111", dets, ["s1"] * len(dets), IMG, "standard")
    pair = {"serials": ("111", "222")}
    w = IntrinsicsSourceWidget(serial_provider=lambda: pair["serials"])
    qtbot.addWidget(w)
    w.set_pool_mode()
    assert w.is_ready() and w.pool_serials() == {"left": "111", "right": "222"}
    assert w.intrinsics_path() is None  # intrinsics are calibrated (with the pool)
    assert "15 frames" in w._info.text() and "222 — empty" in w._info.text()
    pair["serials"] = (None, None)
    assert not w.is_ready()
