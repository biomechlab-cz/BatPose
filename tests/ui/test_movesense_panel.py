"""Capture-tab Movesense panel driven against the simulated sensor (no BLE)."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QMessageBox

import app.movesense.session as session_mod
from app.gui.capture_tab import CaptureTab
from app.gui.movesense_panel import MovesensePanel
from app.gui.movesense_worker import SyncRunner
from app.movesense import gsp
from app.movesense import simulator as sim
from app.movesense.device import MovesenseDevice
from app.movesense.session import State


@pytest.fixture(autouse=True)
def _fast_sim(monkeypatch):
    sim.SENSORS.clear()
    monkeypatch.setattr(session_mod, "REBOOT_WAIT_S", 0.0)
    yield
    sim.SENSORS.clear()


def _connect(serial: str) -> MovesenseDevice:
    return MovesenseDevice(sim.SimulatedTransport(serial), timeout=2.0)


@pytest.fixture
def panel(qtbot):
    p = MovesensePanel(runner=SyncRunner(), connect=_connect)
    qtbot.addWidget(p)
    p._serial_edit.setText("SIM42")
    yield p
    p.shutdown()


def test_defaults(panel):
    assert panel.config().paths() == ["/Meas/ECG/250/mV", "/Meas/IMU6/52", "/Meas/HR"]
    assert "200" in panel._warn_label.text()  # 250 Hz ECG carries the vendor warning


def test_rates_are_editable(panel):
    panel._rate_combos["gyro"].setCurrentText("104")
    assert panel.config().paths()[1:3] == ["/Meas/Acc/52", "/Meas/Gyro/104"]
    panel._rate_combos["ecg"].setCurrentText("300")
    assert "not a supported" in panel._warn_label.text()
    panel._chan_checks["ecg"].setChecked(False)
    assert not panel._rate_combos["ecg"].isEnabled()
    assert panel.config().ecg_hz is None


def test_connect_then_record_cycle(panel, tmp_path):
    panel._on_connect_clicked()
    assert "SIM42" in panel._info_label.text() and panel._held() is not None

    panel.start_for_recording(str(tmp_path), "rec1")
    assert panel.session.state == State.LOGGING
    assert sim.get_sensor("SIM42").dl_state == gsp.DLState.LOGGING
    assert not panel._stop_btn.isEnabled()  # video still running

    panel.video_stopped()
    assert panel._stop_btn.isEnabled()
    assert "still logging" in panel._status_label.text()

    got = []
    panel.downloaded.connect(got.append)
    panel._on_stop_download()
    assert panel.session.state == State.DOWNLOADED, panel._status_label.text()
    assert (tmp_path / "rec1_movesense_log1.json").exists()
    assert got == [str(tmp_path / "rec1_movesense.json")]
    rec = json.loads((tmp_path / "rec1_movesense.json").read_text())
    assert rec["paths"] == ["/Meas/ECG/250/mV", "/Meas/IMU6/52", "/Meas/HR", "/Time/Detailed"]


def test_out_of_range_then_download(panel, tmp_path):
    panel.start_for_recording(str(tmp_path), "rec2")  # no held connection
    panel.video_stopped()
    sensor = sim.get_sensor("SIM42")
    sensor.in_range = False
    panel._on_stop_download()
    assert "retry" in panel._status_label.text()
    assert sensor.dl_state == gsp.DLState.LOGGING
    sensor.in_range = True
    panel._on_stop_download()
    assert panel.session.state == State.DOWNLOADED


def test_start_failure_does_not_raise(panel, tmp_path):
    sim.get_sensor("SIM42").in_range = False
    panel.start_for_recording(str(tmp_path), "rec3")
    assert panel.session is None
    assert "NOT started" in panel._status_label.text()


def test_disabled_when_unchecked(panel, tmp_path):
    panel._with_video_check.setChecked(False)
    panel.start_for_recording(str(tmp_path), "rec4")
    assert panel.session is None


def test_pending_log_is_picked_up(qtbot, panel, tmp_path):
    panel.start_for_recording(str(tmp_path), "rec5")
    panel.video_stopped()
    # A fresh panel (e.g. after restarting BatPose) finds the undownloaded log.
    p2 = MovesensePanel(runner=SyncRunner(), connect=_connect)
    qtbot.addWidget(p2)
    p2.set_folder(str(tmp_path))
    assert p2.session is not None and p2.session.state == State.LOGGING
    assert p2._stop_btn.isEnabled()
    p2._on_stop_download()
    assert p2.session.state == State.DOWNLOADED
    p2.shutdown()


def test_erase_asks_first(panel):
    sensor = sim.get_sensor("SIM42")
    sensor.start()
    sensor.stop()
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        panel._on_erase()
    assert sensor.logs
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        panel._on_erase()
    assert not sensor.logs


def test_capture_tab_record_toggle_drives_panel(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    tab._movesense = MagicMock()
    tab._worker = MagicMock()
    tab._out_edit.setText(str(tmp_path))
    tab._prefix_edit.setText("take1")
    tab._on_record_toggle(True)
    tab._movesense.start_for_recording.assert_called_once_with(str(tmp_path), "take1")
    tab._on_record_toggle(False)
    tab._movesense.video_stopped.assert_called_once()
