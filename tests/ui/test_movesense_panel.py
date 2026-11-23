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
    assert not panel._main_btn.isEnabled()  # video still running

    panel.video_stopped()
    assert panel._main_btn.isEnabled() and panel._main_btn.text() == "Stop sensor log"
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
    assert p2._main_btn.isEnabled()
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
    assert panel._main_btn.isEnabled() and panel._main_btn.text() == "Start sensor log"
    panel._main_btn.click()
    s = panel.session
    assert s is not None and s.state == State.LOGGING and s.record.sensor_only
    assert s.record.prefix.startswith("ms_")
    assert "Sensor-only" in panel._status_label.text()
    assert panel._main_btn.isEnabled() and panel._main_btn.text() == "Stop sensor log"
    assert not panel._download_btn.isEnabled()  # nothing stopped yet
    panel._main_btn.click()  # stop only: the log stays on the sensor
    assert s.state == State.STOPPED
    assert panel._main_btn.text() == "Start sensor log"
    assert panel._download_btn.isEnabled() and "Download" in panel._status_label.text()
    got = []
    panel.downloaded.connect(got.append)
    panel._ask_download_prefix = lambda default: default
    panel._download_btn.click()
    assert s.state == State.DOWNLOADED
    assert got == [s.sidecar] and s.folder == str(tmp_path / "cap")
    assert str(tmp_path / "cap") in panel._saved_label.text()
    assert "Open folder" in panel._saved_label.text()
    assert (tmp_path / "cap" / f"{s.record.prefix}_movesense.npz").exists()


def test_sensor_only_disabled_while_video_runs(panel, tmp_path):
    panel._with_video_check.setChecked(False)
    panel.start_for_recording(str(tmp_path), "vid")
    assert not panel._main_btn.isEnabled()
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


def test_stream_start_connects_by_itself(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path)
    assert panel._stream_radio.isEnabled()
    panel._stream_radio.setChecked(True)
    assert panel._main_btn.isEnabled() and panel._main_btn.text() == "Start sensor stream"
    assert panel._held() is None
    panel._main_btn.click()
    assert panel.session.record.mode == "stream" and panel.session.state == State.LOGGING
    assert panel._held() is not None
    assert panel._main_btn.text() == "Stop stream"
    _pump_ble(panel, 0.4)
    assert "ecg" in panel._live_view.stats_text()
    panel._main_btn.click()
    s = panel.session
    assert s.state == State.STOPPED and s.unsaved_stream  # sensor-only: not saved yet
    assert not list(tmp_path.glob("*movesense*"))  # nothing written
    assert panel._main_btn.text() == "Start sensor stream"
    assert panel._download_btn.text() == "Save stream…" and panel._download_btn.isEnabled()
    assert panel.sensor_state()[1] == "stream stopped — not saved"
    panel._ask_download_prefix = lambda default: str(tmp_path / "kept")
    panel._download_btn.click()
    assert s.state == State.DOWNLOADED
    assert (tmp_path / "kept_movesense.npz").exists()
    assert (tmp_path / "kept_movesense.json").exists()
    assert (tmp_path / "kept_movesense_stream_raw.bin").stat().st_size > 100


def test_stream_stop_does_not_hang_without_unsubscribe_reply(panel, tmp_path):
    """Default Firmware 1.0.1 never answers UNSUBSCRIBE: stopping must still be quick."""
    import time

    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel._main_btn.click()
    sensor = sim.get_sensor("SIM42")
    sensor.answer_unsubscribe = False
    t0 = time.monotonic()
    panel._main_btn.click()
    assert panel.session.state == State.STOPPED
    assert time.monotonic() - t0 < 3.0  # 3 channels × 0.5 s wait, not 3 × timeout


def test_sensor_only_stream_is_saved(panel, tmp_path):
    from app.movesense.data import load_for_prefix

    sim.get_sensor("SIM42").stream_drop = 0.2
    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    panel.start_sensor_only()
    s = panel.session
    assert s is not None and s.record.mode == "stream" and s.state == State.LOGGING
    assert panel._main_btn.text() == "Stop stream" and panel._main_btn.isEnabled()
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
    assert panel.session.unsaved_stream  # received data kept, offered for saving
    assert "link lost" in panel._status_label.text()
    assert panel.save_stream(str(tmp_path / "lost")) is not None
    assert (tmp_path / "lost_movesense.npz").exists()


def test_capture_tab_record_toggle_drives_panel(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    tab._movesense = MagicMock()
    tab._movesense.wait_for_sensor.return_value = False
    tab._worker = MagicMock()
    tab._out_edit.setText(str(tmp_path))
    tab._prefix_edit.setText("take1")
    tab._on_record_toggle(True)
    tab._movesense.start_for_recording.assert_called_once_with(str(tmp_path), "take1")
    tab._on_record_toggle(False)
    tab._movesense.video_stopped.assert_called_once()


# ── scan ────────────────────────────────────────────────────────────────────


def test_scan_with_simulator_lists_sensors(panel):
    panel._serial_edit.setText("SIM")
    assert panel._scan_btn.isEnabled()
    panel._on_scan()
    menu = panel._scan_menu
    assert menu is not None and len(menu.actions()) == 2
    assert "SIM000001" in menu.actions()[0].text()  # strongest first
    menu.actions()[1].trigger()
    assert panel.serial() == "SIM000002"


def test_scan_single_result_fills_serial(qtbot):
    async def one(_sim):
        return [("Movesense 233830000123", "AA:BB", -60)]

    p = MovesensePanel(runner=SyncRunner(), connect=_connect, scan=one)
    qtbot.addWidget(p)
    p._serial_edit.setText("SIM")
    p._on_scan()
    assert p.serial() == "233830000123" and p._scan_menu is None
    p.shutdown()


def test_scan_nothing_found_explains(panel):
    panel.show_scan_results([])
    assert "No Movesense sensor found" in panel._status_label.text()


def test_scan_disabled_while_connected(panel):
    panel._on_connect_clicked()
    assert not panel._scan_btn.isEnabled()


def test_errors_point_to_the_trace_log(panel):
    panel._fail("Connect failed")(TimeoutError("sensor did not answer 'hello' within 2 s"))
    text = panel._status_label.text()
    assert "'hello'" in text and "movesense.log" in text


# ── live chart window ───────────────────────────────────────────────────────


def test_stream_opens_chart_window(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel.start_sensor_only()
    win = panel._live_window
    assert win is not None and win.isVisible()
    assert win.view.plot_keys() == ["ecg", "acc", "gyro", "hr"]
    _pump_ble(panel, 0.6)
    win.view.refresh()
    x, y = win.view.curve_data("ecg")[0]
    assert len(x) > 20 and x.max() <= 0.0  # last seconds, newest at 0
    acc = win.view.curve_data("acc")
    assert len(acc) == 4 and len(acc[3][0]) > 2  # x, y, z, |acc|
    win.view._window_combo.setCurrentText("30 s")
    assert win.view.window_s == 30.0
    panel._on_stop_download()
    assert not win.isVisible()


def test_stream_recording_keeps_running_when_chart_closed(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path)
    panel._stream_radio.setChecked(True)
    panel._on_connect_clicked()
    panel.start_sensor_only()
    win = panel._live_window
    assert win.isVisible()
    win.close()
    assert panel.session.state == State.LOGGING  # still streaming
    panel._live_view.open_requested.emit()  # "Chart…" reopens it
    assert win.isVisible() and win.view.recorder is not None
    panel._on_stop_download()
    assert panel.session.state == State.DOWNLOADED and not win.isVisible()


# ── stop / download separated, sensor state, wait for the sensor ────────────


def test_no_erase_after_checkbox(panel):
    assert not hasattr(panel, "_erase_after_check")


def test_download_defaults_to_video_name_and_can_be_renamed(panel, tmp_path):
    panel.start_for_recording(str(tmp_path), "take7")
    panel.video_stopped()
    panel._main_btn.click()  # stop
    seen = []

    def ask(default):
        seen.append(default)
        return str(tmp_path / "other" / "renamed")

    panel._ask_download_prefix = ask
    panel._on_download()
    assert seen == [str(tmp_path / "take7")]  # default = the video's folder + name
    s = panel.session
    assert s.state == State.DOWNLOADED and s.record.prefix == "renamed"
    assert (tmp_path / "other" / "renamed_movesense.json").exists()
    assert not (tmp_path / "take7_movesense.json").exists()
    assert (tmp_path / "other" / "renamed_movesense_log1.json").exists()


def test_download_cancel_keeps_log_on_sensor(panel, tmp_path):
    panel.folder_provider = lambda: str(tmp_path)
    panel.start_sensor_only()
    panel._main_btn.click()
    panel._ask_download_prefix = lambda default: None
    panel._on_download()
    assert panel.session.state == State.STOPPED and panel._download_btn.isEnabled()


def test_sensor_state_signal(panel, tmp_path):
    states = []
    panel.sensor_state_changed.connect(lambda st, _label: states.append(st))
    panel.folder_provider = lambda: str(tmp_path)
    panel.start_sensor_only()
    assert "logging" in states and "sensor logging" in panel._state_label.text()
    panel._main_btn.click()
    assert states[-1] == "stopped"


def test_sensor_failure_state(panel, tmp_path):
    sim.get_sensor("SIM42").in_range = False
    panel.folder_provider = lambda: str(tmp_path)
    panel.start_sensor_only()
    assert panel.sensor_state()[0] == "failed"
    assert "NOT" in panel._state_label.text()


def _capture_with_panel(qtbot, tmp_path, wait: bool):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    panel = MovesensePanel(runner=SyncRunner(), connect=_connect)
    panel.sensor_state_changed.connect(tab._on_sensor_state)
    tab._movesense = panel
    panel._serial_edit.setText("SIM42")
    panel._wait_check.setChecked(wait)
    tab._worker = MagicMock()
    tab._out_edit.setText(str(tmp_path))
    tab._prefix_edit.setText("take9")
    return tab, panel


def test_video_waits_for_sensor(qtbot, tmp_path):
    tab, panel = _capture_with_panel(qtbot, tmp_path, wait=True)
    assert panel.wait_for_sensor()
    tab._record_btn.setChecked(True)
    tab._on_record_toggle(True)
    # SyncRunner: the sensor confirmed logging before the video was started
    assert panel.session.state == State.LOGGING
    tab._worker.begin_recording.assert_called_once()
    assert tab._is_recording and tab._record_btn.text() == "Stop Recording"
    assert "sensor logging" in tab._sensor_status.text()
    assert "sensor logging" in tab._ms_section.title()
    tab._on_record_toggle(False)
    panel.shutdown()


def test_video_not_started_when_sensor_fails(qtbot, tmp_path):
    tab, panel = _capture_with_panel(qtbot, tmp_path, wait=True)
    sim.get_sensor("SIM42").in_range = False
    tab._record_btn.setChecked(True)
    tab._on_record_toggle(True)
    tab._worker.begin_recording.assert_not_called()
    assert not tab._is_recording and not tab._record_btn.isChecked()
    assert "Video not started" in tab._rec_status.text()
    assert "NOT" in tab._sensor_status.text()
    panel.shutdown()


def test_video_starts_immediately_without_wait(qtbot, tmp_path):
    tab, panel = _capture_with_panel(qtbot, tmp_path, wait=False)
    sim.get_sensor("SIM42").in_range = False
    tab._on_record_toggle(True)
    tab._worker.begin_recording.assert_called_once()  # regardless of the sensor
    assert tab._is_recording
    panel.shutdown()


# ── live sensor data in the Live Pose panel ─────────────────────────────────


def _capture_live(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    panel = MovesensePanel(runner=SyncRunner(), connect=_connect)
    panel.folder_provider = lambda: str(tmp_path)
    tab._movesense = panel
    tab._wire_movesense_live(panel)
    return tab, panel


def test_live_pose_stream_needs_a_serial(qtbot, tmp_path):
    tab, panel = _capture_live(qtbot, tmp_path)
    panel._serial_edit.setText("")
    assert not tab._pose_sensor_btn.isEnabled()
    assert "serial" in tab._pose_sensor_msg.text()
    panel._serial_edit.setText("SIM42")
    assert tab._pose_sensor_btn.isEnabled()
    panel.shutdown()


def test_live_pose_streams_sensor_inline(qtbot, tmp_path):
    tab, panel = _capture_live(qtbot, tmp_path)
    panel._serial_edit.setText("SIM42")
    assert panel.mode() == "onboard"  # works whatever the Onboard / Stream choice
    tab._pose_panel.setVisible(True)
    tab._pose_sensor_btn.click()
    s = panel.session
    assert s.record.mode == "stream" and s.record.sensor_only and s.state == State.LOGGING
    assert panel.mode() == "onboard"  # the user's choice is not changed
    assert tab._pose_sensor_view.recorder is panel.live_recorder is not None
    assert panel._live_window is None  # shown inline, no chart window
    assert "Stop" in tab._pose_sensor_btn.text()
    _pump_ble(panel, 0.4)
    tab._pose_sensor_view.refresh()
    assert any(len(x) for x, _y in tab._pose_sensor_view.curve_data("acc"))
    tab._pose_sensor_btn.click()
    assert s.state == State.STOPPED and s.unsaved_stream
    assert tab._pose_sensor_view.recorder is None
    assert not list(tmp_path.glob("*_movesense*"))  # not saved unless asked
    assert "Stream" in tab._pose_sensor_btn.text()
    panel.shutdown()


def test_live_check_stream_gives_way_to_recording(qtbot, tmp_path):
    tab, panel = _capture_live(qtbot, tmp_path)
    panel._serial_edit.setText("SIM42")
    tab._pose_panel.setVisible(True)
    tab._pose_sensor_btn.click()
    check = panel.session
    _pump_ble(panel, 0.3)
    panel.start_for_recording(str(tmp_path), "take3")
    assert check.state == State.STOPPED  # the check stream was stopped, not saved
    assert not list(tmp_path.glob("ms_*"))
    rec = panel.session
    assert rec is not check and rec.record.prefix == "take3" and rec.state == State.LOGGING
    assert rec.record.mode == "onboard"  # the recording uses the user's choice
    assert not tab._pose_sensor_btn.isEnabled()  # sensor busy with the onboard log
    panel.video_stopped()
    panel._on_stop()
    panel.shutdown()


def test_stream_opens_window_when_pose_panel_hidden(qtbot, tmp_path):
    tab, panel = _capture_live(qtbot, tmp_path)
    panel._serial_edit.setText("SIM42")
    tab._pose_panel.setVisible(False)
    panel.start_live_stream()
    assert panel._live_window is not None
    panel.stop_live_stream()
    panel.shutdown()
