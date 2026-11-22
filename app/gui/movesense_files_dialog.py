"""Dialog listing the logs stored on a Movesense sensor (download / erase)."""

from __future__ import annotations

import os
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.movesense import gsp
from app.movesense.session import MovesenseSession


def _fmt_time(ts: int) -> str:
    if ts > 1_000_000_000:  # plausible unix seconds
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    return str(ts) if ts else "—"


def _fmt_size(n: int) -> str:
    if n <= 0:
        return "—"
    return f"{n / 1024:.0f} kB" if n < 10 * 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


def recording_name(entry: gsp.LogEntry) -> str:
    """Prefix for a downloaded sensor log: ``ms_log<id>[_<date>_<time>]``."""
    if entry.last_modified > 1_000_000_000:
        stamp = datetime.fromtimestamp(entry.last_modified).strftime("%Y%m%d_%H%M%S")
        return f"ms_log{entry.id}_{stamp}"
    return f"ms_log{entry.id}"


class SensorFilesDialog(QDialog):
    """Lists ``/Mem/Logbook/entries``; downloads selected logs as sensor-only recordings."""

    def __init__(self, panel, parent=None):
        super().__init__(parent or panel)
        self._panel = panel
        self._entries: list[gsp.LogEntry] = []
        self._logging = False
        self.setWindowTitle(f"Files on sensor {panel.serial()}")
        self.resize(520, 360)

        v = QVBoxLayout(self)
        self._table = QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Log", "Modified", "Size", "Status"])
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.itemSelectionChanged.connect(self._update_buttons)
        v.addWidget(self._table, 1)

        self._note = QLabel("")
        self._note.setWordWrap(True)
        self._note.setStyleSheet("color: #888; font-size: 10px;")
        v.addWidget(self._note)
        self._status = QLabel("")
        self._status.setWordWrap(True)
        v.addWidget(self._status)

        row = QHBoxLayout()
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.clicked.connect(self.refresh)
        self._download_btn = QPushButton("Download selected…")
        self._download_btn.setToolTip(
            "Save the selected logs as sensor-only recordings (ms_log<id>_<date>). "
            "Their timing comes from the sensor clock only."
        )
        self._download_btn.clicked.connect(self._on_download)
        self._erase_btn = QPushButton("Erase all…")
        self._erase_btn.setToolTip("The sensor can only erase all logs at once.")
        self._erase_btn.clicked.connect(self._on_erase)
        close = QPushButton("Close")
        close.clicked.connect(self.accept)
        for b in (self._refresh_btn, self._download_btn, self._erase_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(close)
        v.addLayout(row)

        self._busy = False
        self._update_buttons()

    # ── helpers ─────────────────────────────────────────────────────────────

    async def _with_dev(self, fn):
        held = self._panel._held()
        if held is not None:
            return await fn(held)
        async with self._panel._connect(self._panel.serial()) as dev:
            return await fn(dev)

    def _run(self, coro, done, what: str) -> None:
        self._busy = True
        self._update_buttons()

        def ok(r) -> None:
            self._busy = False
            done(r)
            self._update_buttons()

        def failed(exc: BaseException) -> None:
            self._busy = False
            self._status.setText(f"{what} failed: {exc}")
            self._status.setStyleSheet("color: #e74c3c;")
            self._update_buttons()

        self._panel._runner.submit(coro, ok, failed)

    def _set_status(self, text: str) -> None:
        self._status.setStyleSheet("")
        self._status.setText(text)

    def _selected(self) -> list[gsp.LogEntry]:
        rows = sorted({i.row() for i in self._table.selectedIndexes()})
        return [self._entries[r] for r in rows if r < len(self._entries)]

    def _update_buttons(self) -> None:
        sel = self._selected()
        self._refresh_btn.setEnabled(not self._busy)
        self._download_btn.setEnabled(not self._busy and any(e.size > 0 for e in sel))
        panel_logging = self._panel._logging()
        self._erase_btn.setEnabled(
            not self._busy and bool(self._entries) and not self._logging and not panel_logging
        )

    # ── actions ─────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        async def go(dev):
            entries, more = await dev.list_logs()
            state = await dev.dl_state()
            return entries, more, state

        def done(r) -> None:
            entries, more, state = r
            self._entries = list(entries)
            self._logging = state == gsp.DLState.LOGGING
            self._table.setRowCount(len(entries))
            for i, e in enumerate(entries):
                active = e.size == 0 and self._logging
                cells = [
                    str(e.id),
                    _fmt_time(e.last_modified),
                    _fmt_size(e.size),
                    "logging…" if active else "",
                ]
                for c, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self._table.setItem(i, c, item)
            notes = [f"{len(entries)} log(s); sensor is {state.name.lower()}."]
            if more:
                notes.append(
                    "The sensor lists only the first few logs - more are stored. "
                    "Download the listed ones and erase to see the rest."
                )
            self._note.setText(" ".join(notes))
            self._set_status("")

        self._set_status("Reading the sensor's log list…")
        self._run(self._with_dev(go), done, "Listing")

    def _on_download(self) -> None:
        entries = [e for e in self._selected() if e.size > 0]
        if not entries:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Save sensor logs to folder", self._panel._out_folder()
        )
        if not folder:
            return
        serial = self._panel.serial()
        panel = self._panel

        def progress(n: int, log_id: int) -> None:
            panel._runner.call_in_gui(
                lambda: self._set_status(f"Downloading log {log_id}: {n / 1024:.0f} kB…")
            )

        async def go(dev):
            sessions = []
            for e in entries:
                prefix = os.path.join(folder, recording_name(e))
                sessions.append(
                    await MovesenseSession.download_existing(
                        prefix, serial, e.id, connect=panel._connect, dev=dev, progress=progress
                    )
                )
            return sessions

        def done(sessions) -> None:
            names = ", ".join(s.record.prefix for s in sessions)
            self._set_status(f"Saved {names} in {folder}.")
            for s in sessions:
                panel._decode(s, f"Saved {s.record.prefix}")

        self._run(self._with_dev(go), done, "Download")

    def _on_erase(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Erase sensor memory",
                f"Permanently delete ALL {len(self._entries)} log(s) on sensor "
                f"{self._panel.serial()}?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return

        async def go(dev):
            await dev.erase_logs()

        def done(_r) -> None:
            self._set_status("Sensor memory erased.")
            self.refresh()

        self._run(self._with_dev(go), done, "Erase")
