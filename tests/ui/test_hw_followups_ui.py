"""UI follow-ups from the first hardware test: fps↔exposure limits, crop-only live
editor, same-row sync, cropped recordings in the Preprocessing tab, intrinsics library,
and the recon pre-flight safety net."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.capture.preprocess import PreprocessSettings
from app.gui.capture_tab import CaptureTab
from app.gui.frame_setup_dialog import FrameSetupDialog
from app.gui.preprocess_tab import _CameraPanel


@pytest.fixture
def capture(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    return tab


# ── frame rate ↔ exposure ──────────────────────────────────────────────────


def test_fps_and_exposure_limit_each_other(capture):
    capture._fps_spin.setValue(50.0)
    assert capture._exposure_spin.maximum() == pytest.approx(19_000)  # 95 % of 20 ms
    capture._exposure_spin.setValue(19_000)
    capture._fps_spin.setValue(80.0)  # cannot exceed what the exposure allows
    assert capture._fps_spin.value() == pytest.approx(50.0, abs=0.1)
    assert "exposure" in capture._fps_spin.toolTip()
    capture._exposure_spin.setValue(5_000)
    assert capture._fps_spin.maximum() > 150


def test_camera_limit_caps_fps_and_is_adopted(capture):
    capture._source = SimpleNamespace(
        max_fps=72.0, link_max_fps=None, fps=72.0, sensor_size=(1920, 1200), sensor_roi={}
    )
    capture._exposure_spin.setValue(5_000)
    capture._fps_spin.setValue(72.0)
    capture._on_source_limits_known()
    assert capture._fps_spin.maximum() == pytest.approx(72.0)
    assert "camera maximum" in capture._fps_spin.toolTip()
    # the measured limit is remembered for the next start (before cameras report)
    capture._source = None
    capture._update_timing_limits()
    assert capture._fps_spin.maximum() == pytest.approx(72.0)


def test_status_line_shows_data_rate(capture):
    capture._fps_spin.setValue(40.0)
    text = capture._frame_setup_label.text()
    assert "MB/s" in text and "max" in text


# ── live crop editor ───────────────────────────────────────────────────────


def _frame():
    return np.zeros((1200, 1920, 3), np.uint8)


def test_crop_only_dialog_hides_masks_and_mediapipe_roi(qtbot):
    dlg = FrameSetupDialog(PreprocessSettings(), _frame(), _frame(), crop_only=True)
    qtbot.addWidget(dlg)
    assert dlg._left._mask_group.isHidden() and dlg._left._roi_group.isHidden()
    assert not dlg._left._set_sensor_btn.isHidden()


def test_same_rows_syncs_immediately_and_both_ways(qtbot):
    dlg = FrameSetupDialog(PreprocessSettings(), _frame(), _frame(), hardware_sync=True)
    qtbot.addWidget(dlg)
    dlg._left.set_sensor_roi((0, 200, 1920, 600), emit=True)
    dlg._same_height.setChecked(True)  # ticking syncs right away
    assert dlg._right.config.sensor_roi[3] == 600
    dlg._right.set_sensor_roi((0, 100, 1920, 400), emit=True)  # and right → left
    assert dlg._left.config.sensor_roi[3] == 400


def test_crop_editor_enforces_mediapipe_minimum():
    snapped = _CameraPanel._snap_sensor((0, 0, 100, 40), 1920, 1200)
    assert snapped[2] >= 256 and snapped[3] >= 256


# ── Preprocessing tab: cropped recordings on a full-sensor canvas ──────────


def test_cropped_recording_drawn_at_sensor_position(qtbot, tmp_path):
    left = str(tmp_path / "rec_left.avi")
    vw = cv2.VideoWriter(left, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (320, 256))
    for _ in range(3):
        vw.write(np.full((256, 320, 3), 200, np.uint8))
    vw.release()
    (tmp_path / "rec_sync.json").write_text(
        json.dumps({"sensor_size": [960, 600], "sensor_roi_left": [100, 50, 320, 256]})
    )
    panel = _CameraPanel("left")
    qtbot.addWidget(panel)
    assert panel.load_video(left)
    assert panel._frame.shape == (600, 960, 3)  # full-sensor canvas
    assert panel._frame[60, 110, 0] > 150 and panel._frame[10, 10, 0] < 50
    assert "camera crop" in panel._path_label.text()


# ── intrinsics library in the shared widget ────────────────────────────────


def test_intrinsics_widget_library_mode(qtbot, tmp_path):
    from app.calib.intrinsics import save_camera_intrinsics
    from app.gui.intrinsics_widget import IntrinsicsSourceWidget

    calib = {
        "lens_model": "fisheye",
        "image_size": (1920, 1200),
        "K1": np.eye(3),
        "D1": np.zeros((4, 1)),
        "K2": np.eye(3),
        "D2": np.zeros((4, 1)),
    }
    save_camera_intrinsics(calib, {"left": "111", "right": "222"})  # isolated library dir
    serials = {"pair": ("222", "111")}
    w = IntrinsicsSourceWidget(serial_provider=lambda: serials["pair"])
    qtbot.addWidget(w)
    locks: list = []
    w.lens_locked.connect(locks.append)
    w.set_library_mode()
    assert w.is_ready() and w.intrinsics_path() == ("library", "222", "111")
    assert locks[-1] == 2  # fisheye
    serials["pair"] = ("222", "999")
    w.refresh_library()
    assert not w.is_ready() and "999" in w._info.text()


def test_live_calibration_records_serials(tmp_path):
    from app.calib.stereo import load_calibration
    from app.gui.workers import LiveCalibWorker
    from tests.unit.test_intrinsics import D1, D2, IMG, K1, K2, _selections

    out = str(tmp_path / "calibration.yml")
    LiveCalibWorker(
        selections=_selections(K1, D1, K2, D2, n=20),
        img_size=IMG,
        board_cfg={"type": "checkerboard", "cols": 7, "rows": 5, "square_size": 0.05},
        output_path=out,
        lens_model=0,
        camera_serials={"left": "111", "right": "222"},
    )._run()
    assert load_calibration(out)["camera_serials"] == {"left": "111", "right": "222"}


# ── recon pre-flight safety net ────────────────────────────────────────────


def test_preflight_flags_cropped_video_without_crop_info(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from app.gui.recon_tab import ReconTab
    from tests.ui.test_calibration_features import _full_calibration

    tab = ReconTab()
    qtbot.addWidget(tab)
    calib = _full_calibration(tmp_path)  # 1280×960 calibration
    tab._left_meta_cache = {"width": 640, "height": 480}
    tab._right_meta_cache = {"width": 640, "height": 480}
    asked: list = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.No
    )
    assert tab._confirm_uncropped_sizes(calib) is False
    assert asked and "crop" in tab._log.toPlainText().lower()
    tab._left_meta_cache = tab._right_meta_cache = {"width": 1280, "height": 960}
    assert tab._confirm_uncropped_sizes(calib) is True
