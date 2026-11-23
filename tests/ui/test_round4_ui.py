"""Round-4 GUI feedback: project paths, preprocess pairing, subject, sensor options,
scrollable calibration layout, live crop view, Analysis "Load sensor data…"."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from app.gui.analysis_tab import AnalysisTab
from app.gui.capture_tab import CaptureTab
from app.gui.movesense_panel import MovesensePanel
from app.gui.movesense_worker import SyncRunner
from app.gui.preprocess_tab import PreprocessTab
from app.gui.recon_tab import ReconTab
from app.movesense import simulator as sim
from app.movesense.device import MovesenseDevice
from app.movesense.session import State
from tests.ui.test_preprocess_tab import _write_video


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


def _connect(serial: str) -> MovesenseDevice:
    return MovesenseDevice(sim.SimulatedTransport(serial), timeout=2.0)


@pytest.fixture
def capture(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    yield tab


# ── project paths ───────────────────────────────────────────────────────────


def test_capture_paths_follow_project(capture, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "calibration.yml").write_text("x")
    capture.set_project_dir(str(a))
    assert capture._out_edit.text() == str(a / "capture")
    assert capture._calib_out_edit.text() == str(a / "calibration.yml")
    assert capture._pose_calib_edit.text() == str(a / "calibration.yml")
    capture.set_project_dir(str(b))  # nothing from project a may remain
    assert capture._out_edit.text() == str(b / "capture")
    assert capture._calib_out_edit.text() == str(b / "calibration.yml")
    assert capture._pose_calib_edit.text() == ""


def test_session_folder_outside_project_is_ignored(capture, tmp_path):
    capture.set_project_dir(str(tmp_path / "proj"))
    capture.restore_session({"out_folder": str(tmp_path / "elsewhere")})
    assert capture._out_edit.text() == str(tmp_path / "proj" / "capture")
    capture.restore_session({"out_folder": str(tmp_path / "proj" / "takes")})
    assert capture._out_edit.text() == str(tmp_path / "proj" / "takes")


def test_recon_paths_follow_project(qtbot, tmp_path):
    tab = ReconTab()
    qtbot.addWidget(tab)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "calibration.yml").write_text("x")
    tab.set_project_dir(str(a))
    assert tab._calib_edit.text() == str(a / "calibration.yml")
    tab.set_project_dir(str(b))
    assert tab._calib_edit.text() == ""


def test_analysis_exports_go_to_project(qtbot, tmp_path, monkeypatch):
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.set_project_dir(str(tmp_path))
    seen = []

    def fake_save(_parent, _title, start, _filter):
        seen.append(start)
        return "", ""

    monkeypatch.setattr("app.gui.analysis_tab.QFileDialog.getSaveFileName", fake_save)
    tab._angles = np.zeros((3, 1, 9))
    tab._on_export_full_csv()
    assert seen == [str(tmp_path / "exports" / "pose3d_angles.csv")]


# ── preprocess: last recording + matching pair ─────────────────────────────


def test_preprocess_load_last_and_pair(qtbot, tmp_path, monkeypatch):
    cap = tmp_path / "capture"
    cap.mkdir()
    left, right = cap / "20260101_120000_S1_left.avi", cap / "20260101_120000_S1_right.avi"
    _write_video(left)
    _write_video(right)
    tab = PreprocessTab()
    qtbot.addWidget(tab)
    tab.set_project_dir(str(tmp_path))
    tab.refresh_last_recording()
    assert tab._load_last_btn.isEnabled()
    tab._on_load_last_recording()
    assert tab.video_paths() == (str(left), str(right))

    tab2 = PreprocessTab()
    qtbot.addWidget(tab2)
    monkeypatch.setattr(
        "app.gui.recording_pair.QMessageBox.question",
        lambda *a, **k: QMessageBox.StandardButton.Yes,
    )
    tab2._left.load_video(str(left))
    tab2._left.video_browsed.emit(str(left))  # what Load video… does
    assert tab2.video_paths() == (str(left), str(right))


# ── subject ─────────────────────────────────────────────────────────────────


def test_subject_id_in_prefix_name_only_in_metadata(capture, tmp_path):
    capture.set_project_dir(str(tmp_path))
    capture._subject_name.setText("Dana Cohen")
    capture._subject_id.setText("S012")
    capture._save_subject()
    assert json.loads((tmp_path / "subject.json").read_text())["name"] == "Dana Cohen"
    prefix = capture.auto_prefix()
    assert prefix.endswith("_S012") and "Dana" not in prefix
    assert len(prefix.split("_")[0]) == 8  # YYYYMMDD first
    capture._prefix_edit.setText("custom")
    assert capture.auto_prefix() == "custom"
    capture._prefix_edit.setText("")
    capture._worker = MagicMock()
    capture._movesense = MagicMock()
    capture._movesense.wait_for_sensor.return_value = False
    capture._on_record_toggle(True)
    args, kwargs = capture._worker.begin_recording.call_args
    assert args[0].endswith("_S012_left.avi")
    assert kwargs["subject"] == {"name": "Dana Cohen", "id": "S012"}
    # a new project starts with its own subject
    capture.set_project_dir(str(tmp_path / "other"))
    assert capture._subject_name.text() == ""


# ── Movesense panel options ─────────────────────────────────────────────────


@pytest.fixture
def panel(qtbot):
    p = MovesensePanel(runner=SyncRunner(), connect=_connect)
    qtbot.addWidget(p)
    p._serial_edit.setText("SIM42")
    yield p
    p.shutdown()


def test_stop_sensor_with_video(panel, tmp_path):
    panel._stop_with_video_check.setChecked(True)
    panel.start_for_recording(str(tmp_path), "take")
    assert panel.session.state == State.LOGGING
    panel.video_stopped()
    assert panel.session.state == State.STOPPED  # stopped with the video
    assert panel._download_btn.isEnabled() and panel._download_btn.text() == "Download…"


def test_sensor_keeps_logging_without_option(panel, tmp_path):
    panel._stop_with_video_check.setChecked(False)
    panel.start_for_recording(str(tmp_path), "take")
    panel.video_stopped()
    assert panel.session.state == State.LOGGING


def test_subject_goes_to_sidecar_and_sensor_only_prefix(panel, tmp_path):
    panel.subject_provider = lambda: {"name": "Dana", "id": "S7"}
    panel.folder_provider = lambda: str(tmp_path)
    panel.start_sensor_only()
    s = panel.session
    assert s.record.prefix.startswith("ms_") and s.record.prefix.endswith("_S7")
    assert "Dana" not in s.record.prefix
    side = json.loads(open(s.sidecar, encoding="utf-8").read())
    assert side["subject"] == {"name": "Dana", "id": "S7"}
    panel._on_stop()


def test_warning_depends_on_mode(panel):
    panel._rate_combos["ecg"].setCurrentText("250")
    assert "may drop samples" in panel._warn_label.text()
    panel._stream_radio.setChecked(True)
    assert "may drop samples" not in panel._warn_label.text()


def test_unsaved_stream_offered_at_close(qtbot, tmp_path):
    p = MovesensePanel(runner=SyncRunner(), connect=_connect)
    qtbot.addWidget(p)
    p._serial_edit.setText("SIM42")
    p.folder_provider = lambda: str(tmp_path)
    p.start_live_stream()
    p.stop_live_stream()
    assert p.has_unsaved_stream()
    p._ask_download_prefix = lambda default: str(tmp_path / "kept")
    with patch(
        "app.gui.movesense_panel.QMessageBox.question",
        return_value=QMessageBox.StandardButton.Yes,
    ):
        p.shutdown()
    assert (tmp_path / "kept_movesense.npz").exists()


def test_live_pose_chart_uses_legends(capture):
    view = capture._pose_sensor_view
    for key in view.plot_keys():
        plot = view._plots[key]
        assert plot.legend is not None
        assert not plot.getAxis("left").labelText  # no crowded axis title
    names = [item[1].text for item in view._plots["acc"].legend.items]
    assert names == ["x", "y", "z", "|acc| m/s²"]


# ── Analysis: Load sensor data… ─────────────────────────────────────────────


def test_analysis_load_sensor_data(qtbot, tmp_path, monkeypatch):
    from tests.ui.test_biomech_scenarios import _make_standing_pose3d
    from tests.unit.test_movesense_data import recorded_session, write_recording_sidecars

    prefix = str(tmp_path / "rec")
    write_recording_sidecars(prefix, n=30, fps=50.0)
    recorded_session(prefix, 0.5)
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.show()
    tab._ask_sensor_file = lambda: f"{prefix}_movesense.json"
    tab._on_browse_sensor()  # no pose: shown on its own
    assert tab.sensor_plots.sensor_only and tab.sensor_plots.isVisible()
    tab.load_pose3d(_make_standing_pose3d(tmp_path, T=30, fps=50.0))
    tab._on_browse_sensor()  # with a pose: attached to it
    assert not tab.sensor_plots.sensor_only and tab.sensor_plots.isVisible()
    assert tab._plot_widget.isVisible()


# ── Capture tab: scrollable page, drag grip ─────────────────────────────────


def test_grip_pushes_panel_down_and_page_scrolls(capture):
    capture.resize(1400, 800)
    capture.show()
    capture._calib_panel.setVisible(True)
    capture._update_page_layout()
    assert capture._grip.isVisibleTo(capture)
    capture._set_top_height(1500)  # taller than the window
    capture._save_top_height()
    capture._content.adjustSize()
    assert capture._main_split.minimumHeight() == 1500
    assert capture._content.minimumSizeHint().height() > capture._page_scroll.viewport().height()
    assert capture._settings().value("capture/top_height") in (1500, "1500")
    capture._calib_panel.setVisible(False)
    capture._update_page_layout()
    assert capture._main_split.minimumHeight() == 0 and not capture._grip.isVisibleTo(capture)


# ── live crop view ──────────────────────────────────────────────────────────


def test_crop_dialog_live_frames_keep_crop(qtbot):
    from app.capture.preprocess import PreprocessSettings
    from app.gui.frame_setup_dialog import FrameSetupDialog

    f0 = np.zeros((600, 800, 3), np.uint8)
    dlg = FrameSetupDialog(PreprocessSettings(), f0, f0, crop_only=True)
    qtbot.addWidget(dlg)
    dlg._left.set_sensor_roi((100, 100, 400, 300))
    f1 = np.full((600, 800, 3), 200, np.uint8)
    dlg._last_update = 0.0
    assert dlg.update_frames(f1, f1)
    assert dlg._left._frame is f1
    assert dlg._left.config.sensor_roi == (100, 100, 400, 300)
    assert not dlg.update_frames(f0, f0)  # throttled
    dlg._live_check.setChecked(False)
    dlg._last_update = 0.0
    assert not dlg.update_frames(f0, f0)  # frozen
    assert dlg._left._frame is f1


def test_capture_forwards_frames_to_crop_dialog(capture):
    dlg = MagicMock()
    capture._setup_dlg = dlg
    frame = MagicMock()
    frame.dropped_frames = 0
    frame.hw_delta_us = None
    try:
        capture._on_frame_ready(frame)
    except Exception:
        pass  # the rest of the preview handling needs real frames
    dlg.update_frames.assert_called_once_with(frame.frame_left, frame.frame_right)
    capture._setup_dlg = None


def test_no_persons_option_in_live_pose(capture):
    assert not hasattr(capture, "_pose_num_spin")
