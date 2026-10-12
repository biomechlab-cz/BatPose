"""Live camera crop / masks: automatic full-frame bypass and the frame-setup dialog."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.capture.preprocess import CameraPreprocess, PreprocessSettings
from app.gui.capture_tab import CaptureTab
from app.gui.frame_setup_dialog import FrameSetupDialog

CROP = (0, 300, 1920, 600)
SETTINGS = PreprocessSettings(
    left=CameraPreprocess(sensor_roi=CROP, masks=((0, 0, 100, 100),)),
    right=CameraPreprocess(sensor_roi=CROP),
)


@pytest.fixture
def tab(qtbot, monkeypatch):
    w = CaptureTab()
    qtbot.addWidget(w)
    restarts: list = []

    def fake_restart(fps):
        w._build_source()  # records the crops the new source would use
        restarts.append(w._built_rois)
        return True

    monkeypatch.setattr(w, "_restart_stream_at_fps", fake_restart)
    w._worker = SimpleNamespace()  # "streaming"
    w._restarts = restarts
    return w


def test_new_crop_restarts_stream_with_it(tab):
    tab.set_preprocess(SETTINGS)
    assert tab._restarts[-1] == (CROP, CROP)
    tab.set_preprocess(SETTINGS)  # unchanged → no restart
    assert len(tab._restarts) == 1


def test_manual_full_frame_toggle(tab):
    tab.set_preprocess(SETTINGS)
    tab._bypass_check.setChecked(True)
    assert tab._restarts[-1] == (None, None)
    assert tab._live_pose_config("left") is None  # masks off too
    tab._bypass_check.setChecked(False)
    assert tab._restarts[-1] == (CROP, CROP)


def test_calibration_mode_bypasses_and_restores(tab, monkeypatch):
    tab.set_preprocess(SETTINGS)
    monkeypatch.setattr(tab, "_apply_calib_open", lambda: None)
    tab._on_calib_mode_clicked(True)
    assert "calibration" in tab._bypass_reasons and tab._restarts[-1] == (None, None)
    tab._restore_fps_after_calib()  # runs on every calibration exit path
    assert not tab._bypass_reasons and tab._restarts[-1] == (CROP, CROP)


def test_origin_job_bypass_released_when_done(tab):
    tab.set_preprocess(SETTINGS)
    tab._set_auto_bypass("origin", True)
    assert tab._restarts[-1] == (None, None)
    tab._on_coordsys_done({"wf": None, "error": None})
    assert "origin" not in tab._bypass_reasons and tab._restarts[-1] == (CROP, CROP)


def test_recording_defers_crop_change(tab):
    tab._is_recording = True
    tab.set_preprocess(SETTINGS)
    assert tab._restarts == []
    assert "recording" in tab._status_label.text()


def test_live_pose_masks_shift_into_cropped_frame(tab):
    tab.set_preprocess(
        PreprocessSettings(left=CameraPreprocess(sensor_roi=CROP, masks=((10, 350, 50, 50),)))
    )
    cfg = tab._live_pose_config("left")
    assert cfg.masks == ((10, 50, 50, 50),)


def test_preview_dims_masks_in_cropped_coordinates(tab):
    tab.set_preprocess(
        PreprocessSettings(left=CameraPreprocess(sensor_roi=CROP, masks=((0, 300, 20, 10),)))
    )
    tab._last_frame = SimpleNamespace(roi_offset_left=(0, 300), roi_offset_right=(0, 0))
    img = np.full((600, 1920, 3), 200, np.uint8)
    left, right = tab._dim_masked(img, img)
    assert left[5, 5, 0] < 100 and left[50, 50, 0] == 200
    assert img[5, 5, 0] == 200  # original untouched (masks are detection-only)


def test_dialog_same_height_mirrors_rows(qtbot):
    frame = np.zeros((1200, 1920, 3), np.uint8)
    dlg = FrameSetupDialog(PreprocessSettings(), frame, frame, hardware_sync=True)
    qtbot.addWidget(dlg)
    dlg._left.set_sensor_roi((0, 200, 1920, 600), emit=True)
    assert "different heights" in dlg._warning.text()  # off by default → warning
    dlg._same_height.setChecked(True)
    dlg._left.set_sensor_roi((0, 200, 1920, 400), emit=True)
    assert dlg._right.config.sensor_roi == (0, 200, 1920, 400)
    assert dlg._warning.text() == ""
    assert dlg.result_settings().left.sensor_roi == (0, 200, 1920, 400)


def test_edit_flow_snapshots_full_frame_then_applies(tab, qtbot, monkeypatch):
    import app.gui.frame_setup_dialog as fsd

    tab.set_preprocess(SETTINGS)
    new = PreprocessSettings(left=CameraPreprocess(sensor_roi=(0, 0, 1920, 400)))
    seen: dict = {}

    class _FakeDialog:
        def __init__(self, settings, fl, fr, hardware_sync=False, parent=None):
            seen["shape"] = fl.shape

        def exec(self):
            return 1

        def result_settings(self):
            return new

    monkeypatch.setattr(fsd, "FrameSetupDialog", _FakeDialog)
    edited: list = []
    tab.preprocess_edited.connect(edited.append)

    tab._on_edit_frame_setup()
    assert "setup" in tab._bypass_reasons and tab._restarts[-1] == (None, None)
    full = np.zeros((1200, 1920, 3), np.uint8)
    tab._maybe_open_frame_setup(SimpleNamespace(frame_left=full, frame_right=full))
    qtbot.waitUntil(lambda: bool(edited))
    assert seen["shape"] == (1200, 1920, 3)  # editor got a full-sensor snapshot
    assert edited[0] is new and "setup" not in tab._bypass_reasons
