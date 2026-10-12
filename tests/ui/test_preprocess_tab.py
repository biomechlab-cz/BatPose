"""Preprocessing tab: masks + square MediaPipe ROI, persisted per project and
passed to the calibration and pose2d workers."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from app.capture.preprocess import CameraPreprocess, PreprocessSettings, load_preprocess
from app.gui.calib_tab import CalibTab
from app.gui.preprocess_tab import PreprocessTab
from app.gui.recon_tab import ReconTab


def _write_video(path, n_frames=5, size=(320, 240)):
    cv2 = pytest.importorskip("cv2")
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(n_frames):
        vw.write(np.full((h, w, 3), 40 + i * 10, np.uint8))
    vw.release()
    return str(path)


class _FakeWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)
    frame_ready = Signal(object)
    captured: dict = {}

    def __init__(self, **kwargs):
        super().__init__()
        type(self).captured = kwargs

    def start(self):
        pass


@pytest.fixture
def tab(qtbot):
    w = PreprocessTab()
    qtbot.addWidget(w)
    return w


def test_add_masks_and_roi_saves_to_project(tab, tmp_path):
    tab.set_project_dir(str(tmp_path))
    video = _write_video(tmp_path / "left.avi")
    assert tab._left.load_video(video)

    tab._left._on_add_mask()
    tab._left._on_add_mask()
    tab._left._on_set_roi()

    cfg = tab.settings().left
    assert len(cfg.masks) == 2
    assert cfg.roi == (40, 0, 240, 240)  # centred square, side = short edge

    saved = load_preprocess(tmp_path)
    assert saved.left == cfg
    assert saved.right.is_noop

    tab._left._mask_list.setCurrentRow(0)
    tab._left._on_delete_mask()
    assert len(load_preprocess(tmp_path).left.masks) == 1

    tab._left._on_clear_roi()
    assert load_preprocess(tmp_path).left.roi is None


def test_dragged_roi_snaps_to_in_frame_square(tab, tmp_path):
    tab._left.load_video(_write_video(tmp_path / "left.avi"))
    tab._left._on_set_roi()
    item = tab._left._roi_item
    # Simulate a drag that pushes the square past the right / bottom edge.
    item.setSize((200, 200), update=False, finish=False)
    item.setPos((250, 150), update=True, finish=False)
    tab._left._on_roi_changed()
    x, y, w, h = tab.settings().left.roi
    assert w == h == 200
    assert x + w <= 320 and y + h <= 240


def test_project_load_restores_and_emits(tab, tmp_path, qtbot):
    from app.capture.preprocess import save_preprocess

    s = PreprocessSettings(
        left=CameraPreprocess(masks=((1, 2, 3, 4),), roi=(10, 10, 100, 100)),
        roi_for_pose=False,
    )
    save_preprocess(tmp_path, s)
    with qtbot.waitSignal(tab.settings_changed) as blocker:
        tab.set_project_dir(str(tmp_path))
    assert blocker.args[0] == s
    assert tab.settings() == s
    assert not tab._roi_pose_check.isChecked()


def test_invalid_project_file_falls_back_to_defaults(tab, tmp_path):
    (tmp_path / "preprocess.json").write_text('{"left": {"roi": [0, 0, 10, 20]}}')
    tab.set_project_dir(str(tmp_path))
    assert tab.settings() == PreprocessSettings()
    assert "invalid" in tab._status.text().lower()


def test_load_videos_from_other_tab(tab, tmp_path):
    left = _write_video(tmp_path / "a_left.avi")
    right = _write_video(tmp_path / "a_right.avi")
    tab.set_video_providers(recon=lambda: (left, right), calib=lambda: ("", ""))
    tab._use_recon_btn.click()
    assert tab._left.video_path == left and tab._right.video_path == right


def test_calibration_worker_receives_masks(qtbot, monkeypatch):
    calib = CalibTab()
    qtbot.addWidget(calib)
    monkeypatch.setattr("app.gui.calib_tab.CalibWorker", _FakeWorker)
    calib.set_preprocess(
        PreprocessSettings(left=CameraPreprocess(masks=((1, 2, 3, 4),), roi=(0, 0, 50, 50)))
    )
    calib._left_edit.setText("left.mp4")
    calib._right_edit.setText("right.mp4")
    calib._on_run()
    assert _FakeWorker.captured["masks_left"] == ((1, 2, 3, 4),)
    assert _FakeWorker.captured["masks_right"] == ()

    calib.set_preprocess(
        PreprocessSettings(
            left=CameraPreprocess(masks=((1, 2, 3, 4),)), masks_for_calibration=False
        )
    )
    calib._on_run()
    assert _FakeWorker.captured["masks_left"] == ()


def test_pose2d_worker_receives_roi(qtbot, monkeypatch):
    recon = ReconTab()
    qtbot.addWidget(recon)
    monkeypatch.setattr("app.gui.recon_tab.Pose2DWorker", _FakeWorker)
    monkeypatch.setattr(recon, "_preflight_check", lambda *a: True)
    left_cfg = CameraPreprocess(masks=((5, 5, 10, 10),), roi=(20, 30, 100, 100))
    recon.set_preprocess(PreprocessSettings(left=left_cfg, masks_for_pose=False))
    recon._left_edit.setText("left.mp4")
    recon._right_edit.setText("right.mp4")
    recon._calib_edit.setText("calibration.yml")
    recon._on_run()
    assert _FakeWorker.captured["preprocess_left"] == CameraPreprocess(roi=(20, 30, 100, 100))
    assert _FakeWorker.captured["preprocess_right"].is_noop
