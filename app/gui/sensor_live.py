"""Live view of a Movesense stream.

:class:`SensorLiveView` draws the last seconds of a :class:`StreamRecorder`
(ECG, acceleration, gyro, HR) plus rate / packet-loss stats; ``compact=True``
is the one-line + |acc| sparkline version shown inside the Movesense panel.
:class:`SensorLiveWindow` is the resizable chart window opened by "Live view"
and by stream recordings.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.movesense.stream import StreamRecorder

WINDOW_S = 10.0
WINDOWS = {"5 s": 5.0, "10 s": 10.0, "30 s": 30.0}
#: (kind, label) of the full view's plots, top to bottom
_FULL = (("ecg", "ECG (mV)"), ("acc", "Acc (m/s²)"), ("gyro", "|Gyro| (°/s)"), ("hr", "HR (bpm)"))
_COMPACT = (("acc", "|Acc|"),)
#: curve names when the view shows legends instead of axis titles
_LEGEND_NAMES = {
    "ecg": ("ECG mV",),
    "acc": ("x", "y", "z", "|acc| m/s²"),
    "gyro": ("|gyro| °/s",),
    "hr": ("HR bpm",),
}
_XYZ = ((231, 76, 60), (46, 204, 113), (52, 152, 219))
_GREEN = (46, 204, 113)
_RED = (231, 76, 60)
_WHITE = (230, 230, 230)


class SensorLiveView(QWidget):
    """Plots of the last :attr:`window_s` seconds of a stream, refreshed at 10 Hz."""

    #: compact view: the user asked for the chart window
    open_requested = Signal()

    def __init__(
        self,
        compact: bool = False,
        parent=None,
        plots: tuple[str, ...] | None = None,
        min_height: int | None = None,
        legend: bool = False,
    ):
        """*plots* picks a subset of the full view's plots (e.g. ``("acc", "hr")``).

        *legend*: name the curves in a small legend instead of y-axis titles
        (for short plots, where the axis titles don't fit).
        """
        super().__init__(parent)
        self._rec: StreamRecorder | None = None
        self._compact = compact
        self.window_s = WINDOW_S
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)

        head = QHBoxLayout()
        self._stats = QLabel("")
        self._stats.setWordWrap(True)
        self._stats.setStyleSheet("font-size: 10px;")
        head.addWidget(self._stats, 1)
        if compact:
            self._open_btn = QPushButton("Chart…")
            self._open_btn.setToolTip("Open the live chart window")
            self._open_btn.clicked.connect(self.open_requested)
            head.addWidget(self._open_btn)
        else:
            head.addWidget(QLabel("Window:"))
            self._window_combo = QComboBox()
            self._window_combo.addItems(list(WINDOWS))
            self._window_combo.setCurrentText("10 s")
            self._window_combo.currentTextChanged.connect(self._on_window)
            head.addWidget(self._window_combo)
        v.addLayout(head)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#1e1e1e")
        self._glw.setMinimumHeight(min_height or (60 if compact else 320))
        if compact:
            self._glw.setMaximumHeight(70)
        v.addWidget(self._glw, 1)

        if compact:
            plots = _COMPACT
        elif plots:
            plots = tuple(p for p in _FULL if p[0] in plots)
        else:
            plots = _FULL
        self._plots: dict[str, pg.PlotItem] = {}
        self._curves: dict[str, list[pg.PlotDataItem]] = {}
        for row, (key, label) in enumerate(plots):
            plot = self._glw.addPlot(row=row, col=0)
            if legend and not compact:
                leg = plot.addLegend(offset=(4, 2), labelTextSize="7pt", verSpacing=-6)
                leg.setBrush((30, 30, 30, 170))
                leg.setColumnCount(4 if key == "acc" else 1)
            if not compact:
                if not legend:
                    plot.setLabel("left", label)
                plot.showGrid(x=True, y=True, alpha=0.2)
            plot.getAxis("left").setWidth(30 if compact or legend else 48)
            plot.setXRange(-self.window_s, 0, padding=0)
            plot.setMouseEnabled(x=False, y=False)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.getAxis("bottom").setStyle(showValues=row == len(plots) - 1 and not compact)
            if compact:
                plot.hideAxis("bottom")
            self._plots[key] = plot
            names = _LEGEND_NAMES.get(key, (label,)) if legend else (None,) * 4
            if key == "acc" and not compact:
                curves = [
                    plot.plot(pen=pg.mkPen(c, width=1), name=n)
                    for c, n in zip(_XYZ, names[:3], strict=True)
                ]
                curves.append(plot.plot(pen=pg.mkPen(_WHITE, width=1.5), name=names[3]))
            elif key == "hr":
                curves = [
                    plot.plot(
                        pen=pg.mkPen(_RED, width=1.5), symbol="o", symbolSize=4, name=names[0]
                    )
                ]
            else:
                pen = pg.mkPen(_WHITE if key == "acc" else _GREEN, width=1)
                curves = [plot.plot(pen=pen, name=names[0])]
            self._curves[key] = curves
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh)
        self.setVisible(False)

    @property
    def recorder(self) -> StreamRecorder | None:
        return self._rec

    def plot_keys(self) -> list[str]:
        return list(self._plots)

    def curve_data(self, key: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """(x, y) of every curve of plot *key* (tests)."""
        return [c.getData() for c in self._curves.get(key, [])]

    def attach(self, rec: StreamRecorder) -> None:
        self._rec = rec
        self.setVisible(True)
        self._timer.start()
        self.refresh()

    def detach(self) -> None:
        self._timer.stop()
        self._rec = None
        for curves in self._curves.values():
            for c in curves:
                c.setData([], [])
        self.setVisible(False)

    def _on_window(self, text: str) -> None:
        self.window_s = WINDOWS.get(text, WINDOW_S)
        for plot in self._plots.values():
            plot.setXRange(-self.window_s, 0, padding=0)
        self.refresh()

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
        snap = self._rec.snapshot(self.window_s)
        for key, curves in self._curves.items():
            if key not in snap:
                for c in curves:
                    c.setData([], [])
                continue
            x, v = snap[key]
            v = np.asarray(v, np.float64)
            if v.ndim == 2 and v.shape[1] == 3:
                mag = np.linalg.norm(v, axis=1)
                if len(curves) == 4:  # acc: x, y, z, |acc|
                    for i in range(3):
                        curves[i].setData(x, v[:, i])
                    curves[3].setData(x, mag)
                else:
                    curves[0].setData(x, mag)
            elif v.ndim == 2:  # hr: (bpm, rr)
                curves[0].setData(x, v[:, 0])
            else:
                curves[0].setData(x, v)


class SensorLiveWindow(QDialog):
    """Non-modal, resizable live chart of a Movesense stream."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Movesense live")
        self.setModal(False)
        self.setSizeGripEnabled(True)
        self.resize(720, 560)
        v = QVBoxLayout(self)
        self.view = SensorLiveView(compact=False)
        v.addWidget(self.view)

    def attach(self, rec: StreamRecorder) -> None:
        self.view.attach(rec)

    def detach(self) -> None:
        self.view.detach()
