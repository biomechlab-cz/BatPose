"""Compact live view of a Movesense stream: last 10 s of ECG / |acc| / HR + loss stats."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from app.movesense.stream import StreamRecorder

WINDOW_S = 10.0
_PLOTS = (("ecg", "ECG mV"), ("acc", "|Acc|"), ("hr", "HR"))


class SensorLiveView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._rec: StreamRecorder | None = None
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        self._stats = QLabel("")
        self._stats.setWordWrap(True)
        self._stats.setStyleSheet("font-size: 10px;")
        v.addWidget(self._stats)
        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#1e1e1e")
        self._glw.setMinimumHeight(180)
        v.addWidget(self._glw)
        self._curves: dict[str, pg.PlotDataItem] = {}
        for row, (key, label) in enumerate(_PLOTS):
            plot = self._glw.addPlot(row=row, col=0)
            plot.setLabel("left", label)
            plot.getAxis("left").setWidth(40)
            plot.setXRange(-WINDOW_S, 0, padding=0)
            plot.setMouseEnabled(x=False, y=False)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.getAxis("bottom").setStyle(showValues=row == len(_PLOTS) - 1)
            pen = pg.mkPen((231, 76, 60) if key == "hr" else (46, 204, 113), width=1)
            self._curves[key] = plot.plot(
                pen=pen, symbol="o" if key == "hr" else None, symbolSize=3
            )
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh)
        self.setVisible(False)

    @property
    def recorder(self) -> StreamRecorder | None:
        return self._rec

    def attach(self, rec: StreamRecorder) -> None:
        self._rec = rec
        self.setVisible(True)
        self._timer.start()
        self.refresh()

    def detach(self) -> None:
        self._timer.stop()
        self._rec = None
        for c in self._curves.values():
            c.setData([], [])
        self.setVisible(False)

    def stats_text(self) -> str:
        if self._rec is None:
            return ""
        parts = []
        for k, s in self._rec.stats().items():
            parts.append(
                f"{k} {s['hz']:.0f} Hz · {s['lost_pct']:.1f}% lost ({s['lost']}/"
                f"{s['packets'] + s['lost']} pkts)"
                if k != "hr"
                else f"hr {s['samples']} beats"
            )
        errors = sum(self._rec.decode_errors.values())
        if errors:
            parts.append(f"{errors} undecodable packet(s): {self._rec.last_error}")
        return " | ".join(parts) or "waiting for data…"

    def refresh(self) -> None:
        if self._rec is None:
            return
        self._stats.setText(self.stats_text())
        snap = self._rec.snapshot(WINDOW_S)
        for key, curve in self._curves.items():
            if key not in snap:
                curve.setData([], [])
                continue
            x, v = snap[key]
            if key == "acc":
                v = np.linalg.norm(v, axis=1)
            elif key == "hr":
                v = v[:, 0]
            curve.setData(x, v)
