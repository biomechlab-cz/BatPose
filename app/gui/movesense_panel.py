"""Capture-tab panel: Movesense onboard logging started together with the video.

Onboard flow:

1. Connect (optional; makes the start instant).
2. Start Recording also starts the sensor log ("Wait for the sensor" starts the
   video only once the sensor confirms it is logging).
3. The subject may leave BLE range; the sensor keeps logging.
4. Stop sensor log reconnects and stops it; the log stays on the sensor.
5. Download… saves it (default: next to the videos, same name as the video).

Other modes:

- Sensor-only logs: no video; prefix ``ms_<date>_<time>``.
- Files on sensor…: list, download or erase the sensor's logs.
- Stream mode: live BLE subscription with a live view; recordings save what was
  received.

Serial ``SIM…`` uses the in-process simulator.
"""

from __future__ import annotations

import asyncio
import html
import os
import time
from collections.abc import Callable

from PySide6.QtCore import QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from app.capture.recording_paths import auto_prefix
from app.movesense import gsp
from app.movesense.device import bleak_available
from app.movesense.session import (
    ECG_RATES,
    IMU_RATES,
    SIDECAR_SUFFIX,
    LogConfig,
    MovesenseSession,
    State,
    default_device,
    find_pending,
    serial_from_name,
)
from app.movesense.session import scan as ms_scan

#: appended to error messages: where the GSP trace is
LOG_HINT = "  (details: ~/.config/BatPose/movesense.log)"

_DEFAULTS = {"ecg": 250, "acc": 52, "gyro": 52, "magn": 52}
_ENABLED = {"ecg": True, "acc": True, "gyro": True, "magn": False, "hr": True}


def app_settings() -> QSettings:
    """Patched by tests (tests/conftest.py)."""
    return QSettings("BatPose", "BatPose")


def _rate_combo(rates: tuple[int, ...], value: int) -> QComboBox:
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems([str(r) for r in rates])
    combo.lineEdit().setValidator(QIntValidator(1, 5000))
    combo.setCurrentText(str(value))
    combo.setToolTip("Pick a supported rate or type one (Hz)")
    combo.setFixedWidth(80)
    return combo


class MovesensePanel(QGroupBox):
    #: a log was downloaded; argument is the session sidecar path
    downloaded = Signal(str)
    #: sensor state for indicators: ("idle" | "starting" | "logging" | "streaming" |
    #: "stopped" | "failed", short label)
    sensor_state_changed = Signal(str, str)
    #: a stream's live data started (StreamRecorder) / ended (None)
    live_stream_changed = Signal(object)

    def __init__(self, runner=None, connect=default_device, scan=None, parent=None):
        super().__init__("Movesense sensor", parent)
        #: ``scan(simulated) -> coroutine of [(name, address, rssi)]`` (tests inject one)
        self._scan = scan or (lambda simulated: ms_scan(simulated=simulated))
        self._scanning = False
        self._scan_menu: QMenu | None = None
        self._live_window = None  # SensorLiveWindow, created on first use
        self._starting = False
        self._start_failed = False
        self._sensor_state = ("idle", "")
        if runner is None:
            from app.gui.movesense_worker import MovesenseRunner

            runner = MovesenseRunner(self)
        self._runner = runner
        self._connect = connect
        self._dev = None  # held connection (optional)
        self._session: MovesenseSession | None = None
        self._video_running = False
        self._log_started_at: float | None = None
        self._folder = ""
        #: returns the capture output folder (set by CaptureTab)
        self.folder_provider: Callable[[], str] | None = None
        #: returns True while another widget shows the live data (e.g. the Live
        #: Pose panel); then a stream does not pop up the chart window
        self.inline_chart_shown: Callable[[], bool] | None = None
        #: returns the subject metadata (name / id / notes) for new sessions
        self.subject_provider: Callable[[], dict] | None = None
        self._build()
        self._load_settings()
        self._serial_edit.textChanged.connect(lambda _t: self._refresh())
        self._refresh()

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        v = QVBoxLayout(self)

        row = QHBoxLayout()
        self._serial_edit = QLineEdit()
        self._serial_edit.setPlaceholderText("serial (or last digits); SIM = simulator")
        self._connect_btn = QPushButton("Connect")
        self._connect_btn.setToolTip(
            "Connect now so the log starts instantly with the recording.\n"
            "While a log is running: check that the sensor is still logging."
        )
        self._connect_btn.clicked.connect(self._on_connect_clicked)
        self._scan_btn = QPushButton("Scan")
        self._scan_btn.setToolTip(
            "Look for advertising Movesense sensors (5 s) and pick one.\n"
            "The sensor must be awake and not connected to another app / phone.\n"
            "With serial SIM… the simulator's sensors are listed."
        )
        self._scan_btn.clicked.connect(self._on_scan)
        row.addWidget(self._serial_edit, 1)
        row.addWidget(self._scan_btn)
        row.addWidget(self._connect_btn)
        v.addLayout(row)

        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet("color: #888; font-size: 10px;")
        v.addWidget(self._info_label)

        mode = QHBoxLayout()
        self._onboard_radio = QRadioButton("Onboard log")
        self._onboard_radio.setChecked(True)
        self._onboard_radio.setToolTip(
            "The sensor records to its own memory; the subject may leave Bluetooth range.\n"
            "Stop it afterwards, then Download… it."
        )
        self._stream_radio = QRadioButton("Stream (live)")
        self._stream_radio.setToolTip(
            "Live Bluetooth streaming with a live chart and packet-loss counts; what\n"
            "arrives is saved.  The sensor must stay in range; expect losses at high rates."
        )
        self._stream_radio.toggled.connect(lambda _c: self._refresh())
        self._stream_radio.toggled.connect(lambda _c: self._update_warnings())
        mode.addWidget(self._onboard_radio)
        mode.addWidget(self._stream_radio)
        mode.addStretch()
        v.addLayout(mode)

        grid = QGridLayout()
        self._chan_checks: dict[str, QCheckBox] = {}
        self._rate_combos: dict[str, QComboBox] = {}
        labels = {"ecg": "ECG", "acc": "Accelerometer", "gyro": "Gyroscope", "magn": "Magnetometer"}
        for i, key in enumerate(("ecg", "acc", "gyro", "magn")):
            chk = QCheckBox(labels[key])
            combo = _rate_combo(ECG_RATES if key == "ecg" else IMU_RATES, _DEFAULTS[key])
            chk.toggled.connect(combo.setEnabled)
            chk.toggled.connect(lambda _c: self._update_warnings())
            combo.currentTextChanged.connect(lambda _t: self._update_warnings())
            grid.addWidget(chk, i, 0)
            grid.addWidget(combo, i, 1)
            grid.addWidget(QLabel("Hz"), i, 2)
            self._chan_checks[key] = chk
            self._rate_combos[key] = combo
        self._hr_check = QCheckBox("Heart rate + RR intervals")
        self._hr_check.toggled.connect(lambda _c: self._update_warnings())
        grid.addWidget(self._hr_check, 4, 0, 1, 3)
        grid.setColumnStretch(3, 1)
        v.addLayout(grid)

        self._warn_label = QLabel("")
        self._warn_label.setWordWrap(True)
        self._warn_label.setStyleSheet("color: #e67e22; font-size: 10px;")
        v.addWidget(self._warn_label)

        self._with_video_check = QCheckBox("Start sensor log with video recording")
        self._with_video_check.setChecked(True)
        v.addWidget(self._with_video_check)
        self._wait_check = QCheckBox("Wait for the sensor before starting the video")
        self._wait_check.setToolTip(
            "Checked: Start Recording first starts the sensor and starts the video only\n"
            "once the sensor confirms it is logging (no video if the sensor fails).\n"
            "Unchecked: the video starts immediately, whatever the sensor does."
        )
        self._with_video_check.toggled.connect(self._wait_check.setEnabled)
        v.addWidget(self._wait_check)
        self._stop_with_video_check = QCheckBox("Stop the sensor log when the video stops")
        self._stop_with_video_check.setToolTip(
            "Checked: Stop Recording also stops the onboard sensor log (the sensor must\n"
            "be in range; it reboots, then Download… saves the log).\n"
            "Unchecked: the sensor keeps logging until you press Stop sensor log\n"
            "(e.g. while the subject is still out of range)."
        )
        self._with_video_check.toggled.connect(self._stop_with_video_check.setEnabled)
        v.addWidget(self._stop_with_video_check)

        self._state_label = QLabel("")
        self._state_label.setStyleSheet("font-weight: bold;")
        v.addWidget(self._state_label)
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        v.addWidget(self._status_label)
        self._saved_label = QLabel("")
        self._saved_label.setWordWrap(True)
        self._saved_label.setOpenExternalLinks(True)
        self._saved_label.setTextFormat(Qt.TextFormat.RichText)
        v.addWidget(self._saved_label)

        from app.gui.sensor_live import SensorLiveView

        self._live_view = SensorLiveView(compact=True)
        self._live_view.open_requested.connect(self._show_live_window)
        v.addWidget(self._live_view)

        btns = QHBoxLayout()
        # Start a sensor-only recording / stop the running one (also one that ran
        # with a video).  Download is separate.
        self._main_btn = QPushButton("Start sensor log")
        self._main_btn.setToolTip(
            "Start: record with the sensor alone (no video), named ms_<date>_<time>.\n"
            "Stop: stop the sensor log (it stays on the sensor until you Download it),\n"
            "or stop a stream (saved immediately)."
        )
        self._main_btn.clicked.connect(self._on_main_clicked)
        self._download_btn = QPushButton("Download…")
        self._download_btn.setToolTip(
            "Save the stopped log from the sensor.  The default is the video recording's\n"
            "folder and name, so it is found together with the video."
        )
        self._download_btn.clicked.connect(self._on_download)
        btns.addWidget(self._main_btn, 1)
        btns.addWidget(self._download_btn)
        v.addLayout(btns)

        row2 = QHBoxLayout()
        self._files_btn = QPushButton("Files on sensor…")
        self._files_btn.setToolTip("List, download or erase the logs stored on the sensor.")
        self._files_btn.clicked.connect(self._on_files)
        row2.addWidget(self._files_btn)
        v.addLayout(row2)

        self._erase_btn = QPushButton("Erase sensor memory…")
        self._erase_btn.clicked.connect(self._on_erase)
        v.addWidget(self._erase_btn)

        if not bleak_available():
            self._info_label.setText(
                "Bluetooth support is not installed (uv pip install bleak); "
                "only the SIM simulator works."
            )

    # ── settings ────────────────────────────────────────────────────────────

    def _load_settings(self) -> None:
        s = app_settings()
        self._serial_edit.setText(str(s.value("movesense/serial", "")))
        for key, chk in self._chan_checks.items():
            chk.setChecked(_to_bool(s.value(f"movesense/{key}_on", _ENABLED[key])))
            self._rate_combos[key].setCurrentText(
                str(s.value(f"movesense/{key}_hz", _DEFAULTS[key]))
            )
            self._rate_combos[key].setEnabled(chk.isChecked())
        self._hr_check.setChecked(_to_bool(s.value("movesense/hr_on", True)))
        self._with_video_check.setChecked(_to_bool(s.value("movesense/with_video", True)))
        self._wait_check.setChecked(_to_bool(s.value("movesense/wait_for_sensor", False)))
        self._wait_check.setEnabled(self._with_video_check.isChecked())
        self._stop_with_video_check.setChecked(
            _to_bool(s.value("movesense/stop_with_video", False))
        )
        self._stop_with_video_check.setEnabled(self._with_video_check.isChecked())
        self._stream_radio.setChecked(str(s.value("movesense/mode", "onboard")) == "stream")
        self._update_warnings()

    def _save_settings(self) -> None:
        s = app_settings()
        s.setValue("movesense/serial", self.serial())
        for key, chk in self._chan_checks.items():
            s.setValue(f"movesense/{key}_on", chk.isChecked())
            s.setValue(f"movesense/{key}_hz", self._rate_combos[key].currentText())
        s.setValue("movesense/hr_on", self._hr_check.isChecked())
        s.setValue("movesense/with_video", self._with_video_check.isChecked())
        s.setValue("movesense/wait_for_sensor", self._wait_check.isChecked())
        s.setValue("movesense/stop_with_video", self._stop_with_video_check.isChecked())
        s.setValue("movesense/mode", self.mode())

    # ── state ───────────────────────────────────────────────────────────────

    def serial(self) -> str:
        return self._serial_edit.text().strip()

    def mode(self) -> str:
        return "stream" if self._stream_radio.isChecked() else "onboard"

    def _streaming(self) -> bool:
        """A stream session (recording) is running."""
        return self._logging() and self._session.record.mode == "stream"

    def config(self) -> LogConfig:
        def hz(key: str) -> int | None:
            if not self._chan_checks[key].isChecked():
                return None
            try:
                return int(self._rate_combos[key].currentText())
            except ValueError:
                return None

        return LogConfig(
            ecg_hz=hz("ecg"),
            acc_hz=hz("acc"),
            gyro_hz=hz("gyro"),
            magn_hz=hz("magn"),
            hr=self._hr_check.isChecked(),
        )

    @property
    def session(self) -> MovesenseSession | None:
        return self._session

    def _logging(self) -> bool:
        return self._session is not None and self._session.state == State.LOGGING

    def _update_warnings(self) -> None:
        self._warn_label.setText("\n".join(self.config().warnings(self.mode())))

    def _set_status(self, text: str, color: str = "") -> None:
        self._status_label.setStyleSheet(f"color: {color};" if color else "")
        self._status_label.setText(text)

    def _pending(self) -> bool:
        """A session that still has to be stopped / downloaded."""
        return self._session is not None and self._session.state in (
            State.LOGGING,
            State.STOPPED,
        )

    def _refresh(self) -> None:
        busy = self._runner.busy
        logging = self._logging()
        streaming = self._streaming()
        held = self._held() is not None
        stream_mode = self.mode() == "stream"
        editable = not logging and not busy
        for key, chk in self._chan_checks.items():
            chk.setEnabled(editable)
            self._rate_combos[key].setEnabled(editable and chk.isChecked())
        self._hr_check.setEnabled(editable)
        self._onboard_radio.setEnabled(editable)
        self._stream_radio.setEnabled(editable)
        self._serial_edit.setEnabled(editable and not held)
        self._connect_btn.setEnabled(not busy and bool(self.serial()) and not streaming)
        sim = self.serial().upper().startswith("SIM")
        self._scan_btn.setEnabled(
            not busy and not held and not logging and (sim or bleak_available())
        )
        self._connect_btn.setText(
            "Check sensor" if logging and not streaming else ("Disconnect" if held else "Connect")
        )
        if logging:
            self._main_btn.setText("Stop stream" if streaming else "Stop sensor log")
            self._main_btn.setEnabled(not busy and not self._video_running)
        else:
            self._main_btn.setText("Start sensor stream" if stream_mode else "Start sensor log")
            self._main_btn.setEnabled(not busy and not self._video_running and bool(self.serial()))
        stopped = self._session is not None and self._session.state == State.STOPPED
        unsaved = self.has_unsaved_stream()
        self._download_btn.setVisible(not stream_mode or stopped)
        self._download_btn.setEnabled(not busy and stopped)
        self._download_btn.setText("Save stream…" if unsaved else "Download…")
        self._erase_btn.setEnabled(not busy and not logging and bool(self.serial()))
        self._files_btn.setEnabled(not busy and bool(self.serial()) and not streaming)
        self._update_sensor_state()

    def sensor_state(self) -> tuple[str, str]:
        """(state, label) for indicators; see :attr:`sensor_state_changed`."""
        sess = self._session
        if self._starting:
            return "starting", "sensor starting…"
        if self._streaming():
            return "streaming", "● sensor streaming"
        if self._logging():
            return "logging", "● sensor logging"
        if sess is not None and sess.unsaved_stream:
            return "stopped", "stream stopped — not saved"
        if sess is not None and sess.state == State.STOPPED:
            return "stopped", "sensor stopped — not downloaded"
        if self._start_failed:
            return "failed", "sensor NOT recording"
        return "idle", ""

    def _update_sensor_state(self) -> None:
        state = self.sensor_state()
        color = {
            "starting": "#e67e22",
            "logging": "#27ae60",
            "streaming": "#27ae60",
            "stopped": "#2980b9",
            "failed": "#e74c3c",
        }.get(state[0], "#888")
        self._state_label.setStyleSheet(f"font-weight: bold; color: {color};")
        self._state_label.setText(state[1])
        if state != self._sensor_state:
            self._sensor_state = state
            self.sensor_state_changed.emit(*state)

    def wait_for_sensor(self) -> bool:
        """Start Recording should wait until the sensor confirms it is logging."""
        return (
            self._with_video_check.isChecked()
            and self._wait_check.isChecked()
            and bool(self.serial())
        )

    def _on_main_clicked(self) -> None:
        if self._logging():
            self._on_stop()
        else:
            self.start_sensor_only()

    def _fail(self, what: str):
        def _cb(exc: BaseException) -> None:
            self._set_status(f"{what}: {exc}{LOG_HINT}", "#e74c3c")
            self._refresh()

        return _cb

    # ── scan ────────────────────────────────────────────────────────────────

    def _on_scan(self) -> None:
        if self._scanning:
            return
        self._scanning = True
        sim = self.serial().upper().startswith("SIM")
        self._set_status("Scanning for Movesense sensors (5 s)…")

        def done(found) -> None:
            self._scanning = False
            self.show_scan_results(found)

        def failed(exc: BaseException) -> None:
            self._scanning = False
            self._fail("Scan failed")(exc)

        self._runner.submit(self._scan(sim), done, failed)
        self._refresh()

    def show_scan_results(self, found: list) -> None:
        """One sensor → fill it in; several → a menu to pick from."""
        self._refresh()
        if not found:
            self._set_status(
                "No Movesense sensor found. Wake it (tap / put it on the strap or connector) "
                "and make sure no phone app is connected to it.",
                "#e67e22",
            )
            return
        if len(found) == 1:
            self._pick_sensor(found[0][0])
            return
        menu = QMenu(self)
        for name, address, rssi in found:
            label = f"{name}  ({rssi} dBm)" if rssi is not None else name
            act = menu.addAction(label)
            act.setToolTip(address)
            act.triggered.connect(lambda _c=False, n=name: self._pick_sensor(n))
        self._scan_menu = menu
        self._set_status(f"{len(found)} sensors found — pick one.")
        menu.popup(self._scan_btn.mapToGlobal(self._scan_btn.rect().bottomLeft()))

    def _pick_sensor(self, name: str) -> None:
        serial = serial_from_name(name)
        self._serial_edit.setText(serial)
        self._save_settings()
        self._set_status(f"Selected {name}. Press Connect (optional) or start a recording.")
        self._refresh()

    # ── live chart ──────────────────────────────────────────────────────────

    def _attach_live(self, rec) -> None:
        self._live_view.attach(rec)
        self.live_stream_changed.emit(rec)
        if self.inline_chart_shown is None or not self.inline_chart_shown():
            self._show_live_window()

    @property
    def live_recorder(self):
        """The running stream's recorder (None without a stream)."""
        return self._live_view.recorder

    def _show_live_window(self) -> None:
        rec = self._live_view.recorder
        if rec is None:
            return
        if self._live_window is None:
            from app.gui.sensor_live import SensorLiveWindow

            self._live_window = SensorLiveWindow(self)
            self._live_window.finished.connect(self._on_live_window_closed)
        if self._live_window.view.recorder is not rec:
            self._live_window.attach(rec)
        self._live_window.show()
        self._live_window.raise_()

    def _detach_live(self) -> None:
        had = self._live_view.recorder is not None
        self._live_view.detach()
        if had:
            self.live_stream_changed.emit(None)
        win = self._live_window
        if win is not None:
            win.detach()
            if win.isVisible():
                win.blockSignals(True)
                try:
                    win.close()
                finally:
                    win.blockSignals(False)

    def _on_live_window_closed(self, _result: int = 0) -> None:
        """Closing the chart only hides it; the stream goes on ("Chart…" reopens it)."""
        if self._live_window is not None:
            self._live_window.detach()

    # ── connect / check ─────────────────────────────────────────────────────

    def _on_connect_clicked(self) -> None:
        self._save_settings()
        if self._logging():
            self._check()
        elif self._dev is not None and self._dev.connected:
            dev, self._dev = self._dev, None
            self._runner.submit(dev.disconnect(), lambda _r: self._on_disconnected_ui())
        else:
            self._open()

    def _on_disconnected_ui(self) -> None:
        self._info_label.setText("")
        self._refresh()

    def _open(self) -> None:
        dev = self._connect(self.serial())

        def _lost() -> None:  # BLE thread → GUI thread
            self._runner.call_in_gui(self._on_link_lost)

        dev.on_disconnect = _lost

        async def go():
            await dev.connect()
            info = await dev.hello()
            state = await dev.dl_state()
            energy = await dev.energy()
            entries, more = await dev.list_logs()
            return info, state, energy, len(entries), more

        def done(r) -> None:
            info, state, energy, n_logs, more = r
            self._dev = dev
            batt = f"{energy.level_pct}%" if energy else "?"
            logs = f"{n_logs}{'+' if more else ''}"
            self._info_label.setText(
                f"{dev.name} · fw {info.app_version} · battery {batt} · "
                f"{state.name.lower()} · {logs} log(s) on sensor"
            )
            if state == gsp.DLState.LOGGING:
                self._set_status(
                    "The sensor is already logging (an earlier session?). Open that "
                    "recording's folder to download it, or erase the sensor.",
                    "#e67e22",
                )
            elif more:
                self._set_status(
                    "Many old logs on the sensor: erase its memory before recording.", "#e67e22"
                )
            else:
                self._set_status("Connected — ready.")
            self._refresh()

        self._set_status("Connecting…")
        self._runner.submit(go(), done, self._fail("Connect failed"))
        self._refresh()

    def _on_link_lost(self) -> None:
        self._dev = None
        if self._streaming():
            self._stop_stream_session("Bluetooth link lost. ")
            return
        if self._logging():
            self._set_status(
                "Sensor out of range — it keeps logging. Bring it back, then Stop "
                "sensor log and Download….",
                "#e67e22",
            )
        else:
            self._info_label.setText("Disconnected.")
        self._refresh()

    def _check(self) -> None:
        def done(r: dict) -> None:
            state = "logging" if r["logging"] else "NOT logging"
            batt = f"{r['battery_pct']}%" if r["battery_pct"] is not None else "?"
            self._info_label.setText(
                f"Sensor {state} · battery {batt} · clock drift {r['drift_ppm']:+.0f} ppm"
            )
            self._refresh()

        self._runner.submit(self._session.check(self._held()), done, self._fail("Check failed"))
        self._refresh()

    def _held(self):
        return self._dev if self._dev is not None and self._dev.connected else None

    # ── recording hooks (called by CaptureTab) ──────────────────────────────

    def start_for_recording(
        self,
        out_folder: str,
        prefix: str,
        on_started: Callable[[], None] | None = None,
        on_failed: Callable[[str], None] | None = None,
    ) -> None:
        """Video recording starts (or waits); start the sensor log if enabled.

        *on_started* / *on_failed(reason)* are called (GUI thread) once the sensor
        confirmed logging / failed; used by "Wait for the sensor".
        """
        self._video_running = True
        if not self._with_video_check.isChecked() or not self.serial():
            self._refresh()
            if on_started is not None:
                on_started()
            return

        def start() -> None:
            self._start_session(
                out_folder, prefix, sensor_only=False, on_started=on_started, on_failed=on_failed
            )

        if self._streaming() and self._session.record.sensor_only:
            # A live check stream (e.g. from Live Pose) is running: stop it (not
            # saved) and start the recording's own sensor session after it.
            self._stop_stream_session(
                "Live check stream stopped (not saved); starting the recording's sensor. ",
                start,
                save=False,
            )
            return
        start()

    def _subject(self) -> dict:
        return dict(self.subject_provider() or {}) if self.subject_provider else {}

    def _sensor_only_prefix(self) -> str:
        """``ms_<date>_<time>[_<subject id>]`` (the name never goes in file names)."""
        return "ms_" + auto_prefix(self._subject().get("id", ""))

    def live_stream_blocker(self) -> str:
        """Why :meth:`start_live_stream` cannot run now ("" = it can)."""
        if not self.serial():
            return "Enter or Scan a Movesense serial in the Movesense section first."
        if self._streaming():
            return ""
        if self._logging() or self._starting:
            return "The sensor is busy with an onboard log; stop it first."
        if self._video_running:
            return "Video recording in progress."
        if self._runner.busy:
            return "The sensor is busy."
        return ""

    def start_live_stream(self) -> None:
        """Stream live data now (whatever the Onboard / Stream choice) for a check.

        It is a sensor-only stream (``ms_<date>_<time>_<id>``), kept in memory:
        nothing is written unless the user presses Save stream… after stopping.
        """
        if self._streaming() or self.live_stream_blocker():
            return
        folder = self._out_folder()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            self._set_status(f"Cannot create {folder}: {exc}", "#e74c3c")
            return
        self._start_session(folder, self._sensor_only_prefix(), sensor_only=True, stream=True)

    def stop_live_stream(self) -> None:
        if self._streaming() and self._session.record.sensor_only:
            self._stop_stream_session()

    def start_sensor_only(self) -> None:
        """Start a sensor recording without video (prefix ``ms_<date>_<time>``)."""
        if not self.serial() or self._video_running:
            return
        folder = self._out_folder()
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as exc:
            self._set_status(f"Cannot create {folder}: {exc}", "#e74c3c")
            return
        self._start_session(folder, self._sensor_only_prefix(), sensor_only=True)

    def _out_folder(self) -> str:
        if self.folder_provider is not None:
            folder = self.folder_provider()
            if folder:
                return folder
        return self._folder or "capture"

    def _start_session(
        self,
        out_folder: str,
        prefix: str,
        sensor_only: bool,
        on_started: Callable[[], None] | None = None,
        on_failed: Callable[[str], None] | None = None,
        stream: bool | None = None,
    ) -> None:
        def refuse(msg: str) -> None:
            self._set_status(msg, "#e67e22")
            self._refresh()
            if on_failed is not None:
                on_failed(msg)

        if self._logging():
            refuse(
                "A sensor log is still running from an earlier recording — not starting a new one."
            )
            return
        cfg = self.config()
        if not cfg.paths():
            refuse("No sensor channel selected.")
            return
        self._save_settings()
        self._saved_label.setText("")
        self._start_failed = False
        self._starting = True
        if stream if stream is not None else self.mode() == "stream":
            self._start_stream_session(out_folder, prefix, cfg, sensor_only, on_started, on_failed)
            return
        session = MovesenseSession.new(
            os.path.join(out_folder, prefix),
            self.serial(),
            cfg,
            sensor_only=sensor_only,
            connect=self._connect,
            subject=self._subject(),
        )
        self._session = session
        self._set_status("Starting sensor log…")

        def done(_r) -> None:
            self._starting = False
            self._log_started_at = time.monotonic()
            what = "Sensor-only log" if sensor_only else "Sensor logging"
            self._set_status(
                f"● {what} '{session.record.prefix}' ({', '.join(session.record.paths)})",
                "#27ae60",
            )
            self._refresh()
            if on_started is not None:
                on_started()

        def failed(exc: BaseException) -> None:
            self._starting = False
            self._start_failed = True
            self._session = None
            if on_failed is not None:
                msg = "Sensor log NOT started"
            else:
                msg = "Sensor log NOT started" + ("" if sensor_only else " (video keeps recording)")
            self._fail(msg)(exc)
            if on_failed is not None:
                on_failed(str(exc))

        self._runner.submit(session.start(self._held()), done, failed)
        self._refresh()

    # ── live streaming ──────────────────────────────────────────────────────

    def _start_stream_session(
        self,
        out_folder: str,
        prefix: str,
        cfg: LogConfig,
        sensor_only: bool,
        on_started: Callable[[], None] | None = None,
        on_failed: Callable[[str], None] | None = None,
    ) -> None:
        from app.movesense.stream import StreamRecorder

        held = self._held()
        base = os.path.join(out_folder, prefix)
        session = MovesenseSession.new(
            base,
            self.serial(),
            cfg,
            sensor_only=sensor_only,
            mode="stream",
            connect=self._connect,
            subject=self._subject(),
        )
        # A stream that belongs to a video recording is saved with it (written as
        # it arrives); a sensor-only / check stream stays in memory until saved.
        persist = not sensor_only
        try:
            if persist:
                rec = StreamRecorder(
                    session.record.paths, raw_path=f"{base}_movesense_stream_raw.bin"
                )
            else:
                rec = StreamRecorder(session.record.paths, keep_raw=True)
        except OSError as exc:
            self._starting = False
            self._start_failed = True
            self._set_status(f"Cannot write in {out_folder}: {exc}", "#e74c3c")
            self._refresh()
            if on_failed is not None:
                on_failed(str(exc))
            return
        self._session = session
        self._set_status("Starting stream…" if held else "Connecting and starting stream…")
        dev = held
        if dev is None:  # streaming needs a held link: open one now
            dev = self._connect(self.serial())
            dev.on_disconnect = lambda: self._runner.call_in_gui(self._on_link_lost)

        async def go():
            if not dev.connected:
                await dev.connect()
            await session.start_stream(rec, dev, persist=persist)

        def done(_r) -> None:
            self._starting = False
            self._dev = dev
            self._attach_live(rec)
            self._set_status(
                f"● Streaming '{session.record.prefix}' ({', '.join(session.record.paths)})",
                "#27ae60",
            )
            self._refresh()
            if on_started is not None:
                on_started()

        def failed(exc: BaseException) -> None:
            rec.close()
            self._starting = False
            self._start_failed = True
            self._session = None
            if held is None and dev.connected:  # we opened it: close it again
                self._runner.submit(dev.disconnect(), lambda _r: self._refresh())
            keeps = "" if sensor_only or on_failed is not None else " (video keeps recording)"
            self._fail("Stream NOT started" + keeps)(exc)
            if on_failed is not None:
                on_failed(str(exc))

        self._runner.submit(go(), done, failed)
        self._refresh()

    def _stop_stream_session(
        self,
        why: str = "",
        then: Callable[[], None] | None = None,
        save: bool | None = None,
    ) -> None:
        """Stop the stream; *then* runs afterwards (GUI thread).

        *save* defaults to: a video recording's stream is saved, a sensor-only
        stream is kept in memory for Save stream….
        """
        session = self._session
        if session is None or not self._streaming():
            return
        if save is None:
            save = not session.record.sensor_only
        self._set_status("Stopping stream…")

        def done(data) -> None:
            self._detach_live()
            if save:
                self._set_status(f"{why}Stream saved. {data.summary()}", "#27ae60")
                self._show_saved(session)
            else:
                self._set_status(
                    f"{why}Stream stopped — not saved. {data.summary()}  "
                    "Press Save stream… to keep it.",
                    "#2980b9",
                )
            self._refresh()
            if save:
                self.downloaded.emit(session.sidecar)
            if then is not None:
                then()

        def failed(exc: BaseException) -> None:
            self._detach_live()
            self._fail("Saving the stream failed")(exc)
            if then is not None:
                then()

        self._runner.submit(session.stop_stream(save=save), done, failed)
        self._refresh()

    def video_stopped(self) -> None:
        self._video_running = False
        if self._streaming() and not self._session.record.sensor_only:
            self._stop_stream_session("Video stopped. ")
            return
        if self._logging():
            if self._stop_with_video_check.isChecked() and not self._session.record.sensor_only:
                self._on_stop(auto=True)
                return
            self._set_status(
                "Video stopped — the sensor is still logging. When the subject is back "
                "in range: Stop sensor log, then Download….",
                "#2980b9",
            )
        self._refresh()

    # ── stop / download / erase ─────────────────────────────────────────────

    def _on_stop(self, auto: bool = False) -> None:
        """Stop the sensor log (it stays on the sensor) or a stream.

        *auto*: stopped because the video stopped (friendlier failure message).
        """
        session = self._session
        if session is None:
            return
        if self._streaming():
            self._stop_stream_session()
            return
        if session.state != State.LOGGING:
            return

        def done(_r) -> None:
            self._dev = None  # the sensor rebooted
            self._set_status(
                "Sensor log stopped — it is still on the sensor. Press Download… to save it.",
                "#2980b9",
            )
            self._refresh()

        def failed(exc: BaseException) -> None:
            self._dev = None
            if auto:
                self._fail(
                    "Could not reach the sensor to stop it — it keeps logging; press "
                    "Stop sensor log when it is back"
                )(exc)
            else:
                self._fail("Stop failed (press again to retry)")(exc)

        self._set_status(
            "Video stopped — stopping the sensor log…" if auto else "Stopping sensor log…"
        )
        self._runner.submit(session.stop(dev=self._held()), done, failed)
        self._refresh()

    def _ask_download_prefix(self, default_prefix: str) -> str | None:
        """Where to save the log (folder + recording name); None = cancelled."""
        path, _f = QFileDialog.getSaveFileName(
            self,
            "Save sensor recording as",
            default_prefix + SIDECAR_SUFFIX,
            f"Movesense recording (*{SIDECAR_SUFFIX})",
        )
        if not path:
            return None
        for suffix in (SIDECAR_SUFFIX, ".json"):
            if path.lower().endswith(suffix):
                path = path[: -len(suffix)]
                break
        return path

    def has_unsaved_stream(self) -> bool:
        return self._session is not None and self._session.unsaved_stream

    def save_stream(self, prefix: str | None = None) -> str | None:
        """Save a stopped, unsaved stream (asks where unless *prefix*); returns the npz."""
        session = self._session
        if session is None or not session.unsaved_stream:
            return None
        if prefix is None:
            prefix = self._ask_download_prefix(os.path.join(session.folder, session.record.prefix))
            if not prefix:
                return None
        try:
            path = session.save_stream(prefix)
        except OSError as exc:
            self._set_status(f"Cannot save to {prefix}: {exc}", "#e74c3c")
            return None
        self._set_status(f"Stream saved: {os.path.basename(path)}", "#27ae60")
        self._show_saved(session)
        self._refresh()
        self.downloaded.emit(session.sidecar)
        return path

    def _on_download(self) -> None:
        """Download a stopped log, by default next to (and named like) the video."""
        session = self._session
        if session is not None and session.unsaved_stream:
            self.save_stream()
            return
        if session is None or session.state != State.STOPPED:
            return
        default = os.path.join(session.folder, session.record.prefix)
        prefix = self._ask_download_prefix(default)
        if not prefix:
            return
        try:
            session.relocate(prefix)
        except OSError as exc:
            self._set_status(f"Cannot save to {prefix}: {exc}", "#e74c3c")
            return

        def progress(n: int, log_id: int) -> None:
            self._runner.call_in_gui(
                lambda: self._set_status(f"Downloading log {log_id}: {n / 1024:.0f} kB…")
            )

        def done(files: list[str]) -> None:
            self._dev = None
            names = ", ".join(os.path.basename(f) for f in files)
            drift = session.sensor_clock().drift_ppm
            saved = f"Saved {names} (clock drift {drift:+.0f} ppm)"
            self._set_status(f"{saved} — decoding…", "#27ae60")
            self._show_saved(session)
            self._decode(session, saved)

        def failed(exc: BaseException) -> None:
            self._dev = None
            self._fail("Download failed (press again to retry)")(exc)

        self._set_status("Downloading sensor log…")
        self._runner.submit(session.download(progress=progress, dev=self._held()), done, failed)
        self._refresh()

    def _on_stop_download(self) -> None:
        """Stop, then download to the default place (tests / scripted use)."""
        session = self._session
        if session is None:
            return
        if self._streaming():
            self._stop_stream_session(save=True)
            return
        if session.state == State.LOGGING:
            self._on_stop()
        if session.state == State.STOPPED:
            ask, self._ask_download_prefix = self._ask_download_prefix, lambda d: d
            try:
                self._on_download()
            finally:
                self._ask_download_prefix = ask

    def _show_saved(self, session: MovesenseSession) -> None:
        folder = session.folder
        url = QUrl.fromLocalFile(folder).toString()
        self._saved_label.setText(
            f"Saved in <b>{html.escape(folder)}</b> as <b>{html.escape(session.record.prefix)}"
            f"</b>_movesense… &nbsp;<a href='{url}'>Open folder</a>"
        )
        self._saved_label.setToolTip(session.sidecar)

    def _decode(self, session: MovesenseSession, saved: str) -> None:
        """Decode the log into ``<prefix>_movesense.npz`` off the GUI thread."""
        from app.movesense.data import load_for_prefix

        prefix = os.path.join(session.folder, session.record.prefix)

        def done(r) -> None:
            summary = r[0].summary() if r else "no data"
            self._set_status(f"{saved}. {summary}", "#27ae60")
            self._refresh()
            self.downloaded.emit(session.sidecar)

        def failed(exc: BaseException) -> None:
            self._set_status(f"{saved}, but decoding failed: {exc}", "#e67e22")
            self._refresh()
            self.downloaded.emit(session.sidecar)

        self._runner.submit(asyncio.to_thread(load_for_prefix, prefix), done, failed)
        self._refresh()

    def _on_files(self) -> None:
        from app.gui.movesense_files_dialog import SensorFilesDialog

        self._save_settings()
        dlg = SensorFilesDialog(self)
        self._files_dialog = dlg  # tests reach it here
        dlg.refresh()
        dlg.show()

    def _on_erase(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Erase sensor memory",
                f"Permanently delete ALL logs stored on sensor {self.serial()}?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        held = self._held()

        async def go():
            if held is not None:
                await held.erase_logs()
                return
            async with self._connect(self.serial()) as dev:
                await dev.erase_logs()

        def done(_r) -> None:
            self._set_status("Sensor memory erased.")
            self._refresh()

        self._runner.submit(go(), done, self._fail("Erase failed"))
        self._refresh()

    # ── project folder ──────────────────────────────────────────────────────

    def set_folder(self, folder: str) -> None:
        """Pick up a sensor log that was started but not downloaded (e.g. after a restart)."""
        self._folder = folder
        if self._logging() or self._pending() or not folder or not os.path.isdir(folder):
            return
        pending = find_pending(folder)
        if not pending:
            return
        try:
            self._session = MovesenseSession.load(pending[-1], connect=self._connect)
        except (OSError, ValueError, TypeError):
            return
        rec = self._session.record
        if not self.serial():
            self._serial_edit.setText(rec.serial)
        self._set_status(
            f"Sensor log for '{rec.prefix}' (sensor {rec.serial}) was not downloaded yet — "
            "Stop sensor log / Download….",
            "#e67e22",
        )
        self._refresh()

    def shutdown(self) -> None:
        self._save_settings()
        self._detach_live()
        if self._streaming():
            sensor_only = self._session.record.sensor_only
            try:  # a video recording's stream is saved; a check stream is offered
                self._runner.run_blocking(self._session.stop_stream(save=not sensor_only))
            except Exception:
                pass
        if self.has_unsaved_stream():
            ans = QMessageBox.question(
                self,
                "Save the sensor stream?",
                "The last Movesense stream was not saved. Save it before closing?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self.save_stream()
        dev, self._dev = self._dev, None
        if dev is not None and dev.connected:
            try:
                self._runner.run_blocking(dev.disconnect())
            except Exception:
                pass
        self._runner.shutdown()


def _to_bool(v) -> bool:
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes")
    return bool(v)
