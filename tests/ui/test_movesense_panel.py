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


def test_sensor_only_cycle(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path / "cap")
    assert panel._sensor_only_btn.isEnabled()
    panel.start_sensor_only()
    s = panel.session
    assert s is not None and s.state == State.LOGGING and s.record.sensor_only
    assert s.record.prefix.startswith("ms_")
    assert "Sensor-only" in panel._status_label.text()
    assert panel._stop_btn.isEnabled() and not panel._sensor_only_btn.isEnabled()
    got = []
    panel.downloaded.connect(got.append)
    panel._on_stop_download()
    assert s.state == State.DOWNLOADED
    assert got == [s.sidecar] and s.folder == str(tmp_path / "cap")
    assert (tmp_path / "cap" / f"{s.record.prefix}_movesense.npz").exists()


def test_sensor_only_disabled_while_video_runs(panel, tmp_path):
    panel._with_video_check.setChecked(False)
    panel.start_for_recording(str(tmp_path), "vid")
    assert not panel._sensor_only_btn.isEnabled()
    panel.start_sensor_only()
    assert panel.session is None


def test_files_dialog_lists_downloads_and_erases(panel, tmp_path):
    from app.gui import movesense_files_dialog as fd

    sensor = sim.get_sensor("SIM42")
    sensor.config = ["/Meas/ECG/250/mV"]
    for _ in range(2):
        sensor.start()
        sensor.stop()
    panel._on_files()
    dlg = panel._files_dialog
    assert dlg._table.rowCount() == 2
    assert dlg._table.item(0, 0).text() == "1"
    assert "kB" in dlg._table.item(0, 2).text()
    got = []
    panel.downloaded.connect(got.append)
    dlg._table.selectRow(1)
    with patch.object(fd.QFileDialog, "getExistingDirectory", return_value=str(tmp_path)):
        dlg._on_download()
    saved = list(tmp_path.glob("ms_log2_*_movesense.json"))
    assert len(saved) == 1 and got == [str(saved[0])]
    rec = json.loads(saved[0].read_text())
    assert rec["state"] == "downloaded" and rec["sensor_only"] and rec["log_ids"] == [2]
    assert sensor.logs  # downloading does not erase
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        dlg._on_erase()
    assert not sensor.logs and dlg._table.rowCount() == 0
    dlg.close()


def _pump_ble(panel, seconds: float) -> None:
    import asyncio

    panel._runner.run_blocking(asyncio.sleep(seconds))


def test_stream_mode_enabled_and_needs_connection(panel, tmp_path):
    assert panel._stream_radio.isEnabled()
    panel._stream_radio.setChecked(True)
    assert panel._live_btn.isVisibleTo(panel)
    assert not panel._sensor_only_btn.isEnabled()  # stream needs Connect first
    panel.start_for_recording(str(tmp_path), "vid")
    assert panel.session is None and "Connect" in panel._status_label.text()


def test_live_view_check_only(panel):
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    assert panel._live_btn.isEnabled()
    panel._on_live_clicked()
    assert panel._live_rec is not None and panel._live_view.isVisibleTo(panel)
    _pump_ble(panel, 0.6)
    panel._live_view.refresh()
    assert "ecg" in panel._live_view.stats_text() and "Hz" in panel._live_view.stats_text()
    panel._on_live_clicked()
    assert panel._live_rec is None and not panel._live_view.isVisibleTo(panel)


def test_sensor_only_stream_is_saved(panel, tmp_path):
    from app.movesense.data import load_for_prefix

    sim.get_sensor("SIM42").stream_drop = 0.2
    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    panel.start_sensor_only()
    s = panel.session
    assert s is not None and s.record.mode == "stream" and s.state == State.LOGGING
    assert "Stop stream" in panel._stop_btn.text() and panel._stop_btn.isEnabled()
    _pump_ble(panel, 0.8)
    got = []
    panel.downloaded.connect(got.append)
    panel._on_stop_download()
    assert s.state == State.DOWNLOADED and got == [s.sidecar]
    assert "Stream saved" in panel._status_label.text()
    data, _ = load_for_prefix(f"{s.folder}/{s.record.prefix}")
    assert data.streams["ecg"].gaps > 0 and data.aligned
    assert (tmp_path / f"{s.record.prefix}_movesense_stream_raw.bin").exists()


def test_stream_with_video_stops_with_video(panel, tmp_path):
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    panel.start_for_recording(str(tmp_path), "take")
    assert panel.session.record.mode == "stream" and not panel.session.record.sensor_only
    _pump_ble(panel, 0.4)
    panel.video_stopped()
    assert panel.session.state == State.DOWNLOADED
    assert (tmp_path / "take_movesense.npz").exists()


def test_stream_link_loss_keeps_received_data(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    panel.start_sensor_only()
    _pump_ble(panel, 0.4)
    panel._dev.transport.drop_link()
    _pump_ble(panel, 0.05)
    assert panel.session.state == State.DOWNLOADED
    assert "link lost" in panel._status_label.text()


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
