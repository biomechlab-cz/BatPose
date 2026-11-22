"""Capture-tab panel: Movesense onboard logging started together with the video.

Flow: Connect (optional, makes the start instant) → Start Recording also starts
the sensor log → the subject may leave BLE range (the sensor keeps logging) →
Stop & download reconnects, stops the log and saves it next to the videos.
Serial ``SIM…`` uses the in-process simulator.
"""

from __future__ import annotations

import asyncio
import os
import time

from PySide6.QtCore import QSettings, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from app.movesense import gsp
from app.movesense.device import bleak_available
from app.movesense.session import (
    ECG_RATES,
    IMU_RATES,
    LogConfig,
    MovesenseSession,
    State,
    default_device,
    find_pending,
)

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

    def __init__(self, runner=None, connect=default_device, parent=None):
        super().__init__("Movesense sensor", parent)
        if runner is None:
            from app.gui.movesense_worker import MovesenseRunner

            runner = MovesenseRunner(self)
        self._runner = runner
        self._connect = connect
        self._dev = None  # held connection (optional)
        self._session: MovesenseSession | None = None
        self._video_running = False
        self._log_started_at: float | None = None
        self._build()
        self._load_settings()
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
        row.addWidget(self._serial_edit, 1)
        row.addWidget(self._connect_btn)
        v.addLayout(row)

        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet("color: #888; font-size: 10px;")
        v.addWidget(self._info_label)

        mode = QHBoxLayout()
        self._onboard_radio = QRadioButton("Onboard log")
        self._onboard_radio.setChecked(True)
        self._stream_radio = QRadioButton("Stream (check)")
        self._stream_radio.setEnabled(False)
        self._stream_radio.setToolTip("Live streaming is not implemented yet.")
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

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        v.addWidget(self._status_label)

        btns = QHBoxLayout()
        self._stop_btn = QPushButton("Stop && download")
        self._stop_btn.setToolTip(
            "Reconnect to the sensor, stop its log and save it next to the videos."
        )
        self._stop_btn.clicked.connect(self._on_stop_download)
        self._erase_after_check = QCheckBox("Erase sensor after")
        self._erase_after_check.setToolTip("Free the sensor memory once the log is saved.")
        btns.addWidget(self._stop_btn)
        btns.addWidget(self._erase_after_check)
        btns.addStretch()
        v.addLayout(btns)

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
        self._update_warnings()

    def _save_settings(self) -> None:
        s = app_settings()
        s.setValue("movesense/serial", self.serial())
        for key, chk in self._chan_checks.items():
            s.setValue(f"movesense/{key}_on", chk.isChecked())
            s.setValue(f"movesense/{key}_hz", self._rate_combos[key].currentText())
        s.setValue("movesense/hr_on", self._hr_check.isChecked())
        s.setValue("movesense/with_video", self._with_video_check.isChecked())

    # ── state ───────────────────────────────────────────────────────────────

    def serial(self) -> str:
        return self._serial_edit.text().strip()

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
        self._warn_label.setText("\n".join(self.config().warnings()))

    def _set_status(self, text: str, color: str = "") -> None:
        self._status_label.setStyleSheet(f"color: {color};" if color else "")
        self._status_label.setText(text)

    def _refresh(self) -> None:
        busy = self._runner.busy
        logging = self._logging()
        held = self._held() is not None
        editable = not logging and not busy
        for key, chk in self._chan_checks.items():
            chk.setEnabled(editable)
            self._rate_combos[key].setEnabled(editable and chk.isChecked())
        self._hr_check.setEnabled(editable)
        self._serial_edit.setEnabled(editable and not held)
        self._connect_btn.setEnabled(not busy and bool(self.serial()))
        self._connect_btn.setText(
            "Check sensor" if logging else ("Disconnect" if held else "Connect")
        )
        pending = self._session is not None and self._session.state in (
            State.LOGGING,
            State.STOPPED,
        )
        self._stop_btn.setEnabled(not busy and pending and not self._video_running)
        self._erase_btn.setEnabled(not busy and not logging and bool(self.serial()))

    def _fail(self, what: str):
        def _cb(exc: BaseException) -> None:
            self._set_status(f"{what}: {exc}", "#e74c3c")
            self._refresh()

        return _cb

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
        if self._logging():
            self._set_status(
                "Sensor out of range — it keeps logging. Bring it back and press "
                "Stop & download when done.",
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

    def start_for_recording(self, out_folder: str, prefix: str) -> None:
        """Video recording just started; start the sensor log if enabled."""
        self._video_running = True
        if not self._with_video_check.isChecked() or not self.serial():
            self._refresh()
            return
        if self._logging():
            self._set_status(
                "A sensor log is still running from an earlier recording — not starting a new one.",
                "#e67e22",
            )
            self._refresh()
            return
        cfg = self.config()
        if not cfg.paths():
            self._set_status("No sensor channel selected.", "#e67e22")
            return
        self._save_settings()
        session = MovesenseSession.new(
            os.path.join(out_folder, prefix), self.serial(), cfg, connect=self._connect
        )
        self._session = session
        self._set_status("Starting sensor log…")

        def done(_r) -> None:
            self._log_started_at = time.monotonic()
            self._set_status(
                f"● Sensor logging ({', '.join(p for p in session.record.paths)})", "#27ae60"
            )
            self._refresh()

        def failed(exc: BaseException) -> None:
            self._session = None
            self._fail("Sensor log NOT started (video keeps recording)")(exc)

        self._runner.submit(session.start(self._held()), done, failed)
        self._refresh()

    def video_stopped(self) -> None:
        self._video_running = False
        if self._logging():
            self._set_status(
                "Video stopped — the sensor is still logging. Press Stop & download "
                "when the subject is back in range.",
                "#2980b9",
            )
        self._refresh()

    # ── stop / download / erase ─────────────────────────────────────────────

    def _on_stop_download(self) -> None:
        session = self._session
        if session is None:
            return
        erase = self._erase_after_check.isChecked()

        def progress(n: int, log_id: int) -> None:
            self._runner.call_in_gui(
                lambda: self._set_status(f"Downloading log {log_id}: {n / 1024:.0f} kB…")
            )

        def done(files: list[str]) -> None:
            self._dev = None  # the sensor rebooted
            names = ", ".join(os.path.basename(f) for f in files)
            drift = session.sensor_clock().drift_ppm
            saved = f"Saved {names} (clock drift {drift:+.0f} ppm)"
            self._set_status(f"{saved} — decoding…", "#27ae60")
            self._decode(session, saved)

        def failed(exc: BaseException) -> None:
            self._dev = None
            self._fail("Stop/download failed (press again to retry)")(exc)

        self._set_status("Stopping sensor log…")
        self._runner.submit(
            session.stop_and_download(erase=erase, progress=progress, dev=self._held()),
            done,
            failed,
        )
        self._refresh()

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
        if self._logging() or not folder or not os.path.isdir(folder):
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
            "press Stop & download.",
            "#e67e22",
        )
        self._refresh()

    def shutdown(self) -> None:
        self._save_settings()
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
