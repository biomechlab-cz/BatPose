"""Movesense ECG / HR / IMU plots on the 3D view's timeline, with manual sync.

x = seconds since the recording's first video frame.  Sensor samples are placed
there through the clock chain in :mod:`app.movesense.timesync`; the user can
shift them with an offset (spinbox, ±10/±100 ms buttons, or "Drag to shift"),
which is saved in ``<prefix>_movesense.json``.  When the clock chain is not
available (older recordings) samples start at x = 0 and only the offset aligns
them.
"""

from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.capture.recording_paths import sync_summary_path, timestamps_path
from app.movesense import data as msdata

_PLOTS = (
    ("ecg", "ECG", "mV"),
    ("hr", "HR", "bpm"),
    ("acc", "Acc", "m/s²"),
    ("gyro", "Gyro", "°/s"),
)
_XYZ = ((231, 76, 60), (46, 204, 113), (52, 152, 219))
_WINDOWS = {"10 s": 10.0, "30 s": 30.0, "2 min": 120.0, "All": 0.0}
#: COCO-17 torso joints (shoulders + hips) used for the pose overlay
_TORSO = (5, 6, 11, 12)


class _ShiftViewBox(pg.ViewBox):
    """In shift mode a left-drag moves the sensor data (offset) instead of panning."""

    def __init__(self, owner: SensorPlotsWidget):
        super().__init__()
        self._owner = owner

    def mouseDragEvent(self, ev, axis=None):
        if self._owner.shift_mode and ev.button() == Qt.MouseButton.LeftButton:
            ev.accept()
            p0 = self.mapSceneToView(ev.lastScenePos()).x()
            p1 = self.mapSceneToView(ev.scenePos()).x()
            self._owner.nudge_offset((p1 - p0) * 1000.0, save=ev.isFinish())
            return
        super().mouseDragEvent(ev, axis)


class SensorPlotsWidget(QWidget):
    seek_frame = Signal(int)
    offset_changed = Signal(float)  # ms

    def __init__(self, parent=None):
        super().__init__(parent)
        self._prefix: str | None = None
        self._data: msdata.MovesenseData | None = None
        self._session = None
        self._frame_x: np.ndarray | None = None  # x of every video frame
        self._t0_unix: int | None = None
        self._fps = 30.0
        self._frame = 0
        self._pose_trace: np.ndarray | None = None
        self._build()
        self.setVisible(False)

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build(self) -> None:
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)

        bar = QHBoxLayout()
        self._title = QLabel("Movesense")
        self._title.setStyleSheet("color: #888; font-size: 10px;")
        bar.addWidget(self._title, 1)

        self._checks: dict[str, QCheckBox] = {}
        for key, label, _u in _PLOTS:
            chk = QCheckBox(label)
            chk.setChecked(True)
            chk.toggled.connect(self._relayout)
            bar.addWidget(chk)
            self._checks[key] = chk
        self._xyz_combo = QComboBox()
        self._xyz_combo.addItems(["|xyz|", "x y z"])
        self._xyz_combo.setToolTip("IMU display: magnitude or the three axes")
        self._xyz_combo.currentIndexChanged.connect(lambda _i: self._redraw())
        bar.addWidget(self._xyz_combo)
        self._window_combo = QComboBox()
        self._window_combo.addItems(list(_WINDOWS))
        self._window_combo.setToolTip("Visible time window around the current frame")
        self._window_combo.currentIndexChanged.connect(lambda _i: self.set_frame(self._frame))
        bar.addWidget(self._window_combo)
        v.addLayout(bar)

        sync = QHBoxLayout()
        sync.addWidget(QLabel("Sensor offset:"))
        self._offset_spin = QDoubleSpinBox()
        self._offset_spin.setRange(-600_000.0, 600_000.0)
        self._offset_spin.setDecimals(0)
        self._offset_spin.setSingleStep(10.0)
        self._offset_spin.setSuffix(" ms")
        self._offset_spin.setToolTip(
            "Shift the Movesense data relative to the video / pose (positive = later)."
        )
        self._offset_spin.valueChanged.connect(self._on_offset_spin)
        self._offset_spin.editingFinished.connect(self._save_offset)
        sync.addWidget(self._offset_spin)
        for step in (-100, -10, 10, 100):
            b = QPushButton(f"{step:+d}")
            b.setFixedWidth(42)
            b.clicked.connect(lambda _c=False, s=step: self.nudge_offset(s, save=True))
            sync.addWidget(b)
        self._shift_check = QCheckBox("Drag to shift")
        self._shift_check.setToolTip("Left-drag on the plots moves the sensor data in time")
        sync.addWidget(self._shift_check)
        self._pose_check = QCheckBox("Pose overlay")
        self._pose_check.setToolTip(
            "Overlay the torso's vertical acceleration from the 3D pose on the Acc plot\n"
            "(a visual aid for lining the two up)."
        )
        self._pose_check.toggled.connect(lambda _c: self._redraw())
        sync.addWidget(self._pose_check)
        sync.addStretch()
        self._import_btn = QPushButton("Import log…")
        self._import_btn.setToolTip(
            "Attach a Movesense log (.sbem/.json) downloaded with another tool"
        )
        self._import_btn.clicked.connect(self._on_import)
        sync.addWidget(self._import_btn)
        self._export_btn = QPushButton("Export CSV")
        self._export_btn.clicked.connect(self._on_export)
        sync.addWidget(self._export_btn)
        v.addLayout(sync)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground("#1e1e1e")
        self._glw.setMinimumHeight(220)
        v.addWidget(self._glw, 1)

        self._plots: dict[str, pg.PlotItem] = {}
        self._cursors: dict[str, pg.InfiniteLine] = {}
        for key, label, unit in _PLOTS:
            plot = pg.PlotItem(viewBox=_ShiftViewBox(self))
            plot.setLabel("left", label, units=None)
            plot.getAxis("left").setWidth(48)
            plot.showGrid(x=True, y=True, alpha=0.25)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            plot.setMenuEnabled(False)
            plot.setToolTip(f"{label} ({unit}) — click to seek")
            cursor = pg.InfiniteLine(
                angle=90, movable=False, pen=pg.mkPen("w", width=1, style=Qt.PenStyle.DashLine)
            )
            plot.addItem(cursor, ignoreBounds=True)
            self._plots[key] = plot
            self._cursors[key] = cursor
        self._glw.scene().sigMouseClicked.connect(self._on_click)

    @property
    def shift_mode(self) -> bool:
        return self._shift_check.isChecked()

    @property
    def offset_ms(self) -> float:
        return self._offset_spin.value()

    @property
    def data(self) -> msdata.MovesenseData | None:
        return self._data

    # ── loading ─────────────────────────────────────────────────────────────

    def clear(self) -> None:
        self._data = self._session = self._prefix = None
        self.setVisible(False)

    def set_recording(
        self, video_left: str, video_right: str, n_frames: int, fps: float
    ) -> str | None:
        """Load the recording's Movesense data.  Returns a status message (or None)."""
        from app.capture.recording_paths import recording_prefix

        self._fps = fps if fps > 0 else 30.0
        if not video_left or not video_right:
            self.clear()
            return None
        self._prefix = recording_prefix(video_left, video_right)
        frame_unix = msdata.video_frame_unix_ns(
            timestamps_path(video_left, video_right), sync_summary_path(video_left, video_right)
        )
        if frame_unix is not None and len(frame_unix):
            self._t0_unix = int(frame_unix[0])
            self._frame_x = (frame_unix - self._t0_unix).astype(np.float64) / 1e9
        else:
            self._t0_unix = None
            self._frame_x = np.arange(max(n_frames, 1), dtype=np.float64) / self._fps
        return self._load()

    def _load(self) -> str | None:
        try:
            loaded = msdata.load_for_prefix(self._prefix)
        except Exception as exc:  # decoding problems must not break the 3D view
            self._data = None
            self.setVisible(bool(self._prefix))
            self._title.setText(f"Movesense log could not be read: {exc}")
            for p in self._plots.values():
                p.clear()
            return f"Movesense: {exc}"
        if loaded is None:
            self._data = self._session = None
            self.setVisible(False)
            return None
        self._data, self._session = loaded
        offset = self._session.record.offset_ms if self._session else 0.0
        self._offset_spin.blockSignals(True)
        self._offset_spin.setValue(offset)
        self._offset_spin.blockSignals(False)
        aligned = self._data.aligned and self._t0_unix is not None
        how = "clock-aligned" if aligned else "NOT clock-aligned (use the offset)"
        self._title.setText(
            f"Movesense {self._data.meta.get('serial', '')} · {how} · {self._data.summary()}"
        )
        self.setVisible(True)
        self._relayout()
        return f"Movesense data loaded ({how}): {self._data.summary()}"

    def set_pose(self, joints3d: np.ndarray | None, world: bool) -> None:
        """Torso vertical acceleration (m/s²) per frame from the 3D pose, person 0."""
        self._pose_trace = None
        if joints3d is None or joints3d.ndim != 4 or joints3d.shape[0] < 5:
            return
        torso = joints3d[:, 0, list(_TORSO), :].astype(np.float64)
        valid = np.all(np.any(torso != 0, axis=-1), axis=-1)
        if valid.sum() < 5:
            return
        up = torso[..., 2] if world else -torso[..., 1]  # world Z-up / OpenCV Y-down
        z = up.mean(axis=1)
        idx = np.arange(len(z))
        z = np.interp(idx, idx[valid], z[valid])
        k = max(1, int(round(self._fps / 10)))  # ~0.1 s smoothing
        z = np.convolve(z, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
        acc = np.gradient(np.gradient(z)) * self._fps**2
        acc[~valid] = np.nan
        self._pose_trace = acc
        if self._pose_check.isChecked():
            self._redraw()

    # ── drawing ─────────────────────────────────────────────────────────────

    def _x_of(self, kind: str) -> np.ndarray:
        s = self._data.streams[kind]
        off = self.offset_ms / 1000.0
        t_unix = self._data.t_unix_ns.get(kind)
        if t_unix is not None and self._t0_unix is not None:
            return (t_unix - self._t0_unix).astype(np.float64) / 1e9 + off
        rel0 = min(st.t_rel_ms[0] for st in self._data.streams.values() if len(st.t_rel_ms))
        return (s.t_rel_ms - rel0) / 1000.0 + off

    def _relayout(self) -> None:
        self._glw.clear()
        if self._data is None:
            return
        shown = [k for k, *_ in _PLOTS if self._checks[k].isChecked() and k in self._data.streams]
        for k, *_ in _PLOTS:
            self._checks[k].setEnabled(k in self._data.streams)
        first = None
        for row, k in enumerate(shown):
            self._glw.addItem(self._plots[k], row=row, col=0)
            if first is None:
                first = self._plots[k]
            else:
                self._plots[k].setXLink(first)
            self._plots[k].getAxis("bottom").setStyle(showValues=row == len(shown) - 1)
        self._redraw()

    def _redraw(self) -> None:
        if self._data is None:
            return
        mag = self._xyz_combo.currentIndex() == 0
        for k, plot in self._plots.items():
            for item in list(plot.listDataItems()):
                plot.removeItem(item)
            if k not in self._data.streams:
                continue
            s = self._data.streams[k]
            x = self._x_of(k)
            v = np.asarray(s.values, dtype=np.float64)
            if k == "hr":
                plot.plot(
                    x,
                    v[:, 0],
                    pen=pg.mkPen((231, 76, 60), width=1.5),
                    symbol="o",
                    symbolSize=3,
                    symbolBrush=(231, 76, 60),
                )
            elif v.ndim == 2 and v.shape[1] == 3:
                if mag:
                    plot.plot(x, np.linalg.norm(v, axis=1), pen=pg.mkPen((220, 220, 220), width=1))
                else:
                    for i, c in enumerate(_XYZ):
                        plot.plot(x, v[:, i], pen=pg.mkPen(c, width=1))
            else:
                plot.plot(x, v, pen=pg.mkPen((46, 204, 113), width=1))
        if (
            self._pose_check.isChecked()
            and self._pose_trace is not None
            and "acc" in self._data.streams
            and self._frame_x is not None
        ):
            n = min(len(self._pose_trace), len(self._frame_x))
            base = 9.81 if mag else 0.0  # |acc| at rest ≈ g
            self._plots["acc"].plot(
                self._frame_x[:n],
                self._pose_trace[:n] + base,
                pen=pg.mkPen((241, 196, 15), width=1.5, style=Qt.PenStyle.DashLine),
            )
        self.set_frame(self._frame)

    def frame_x(self, frame: int) -> float:
        if self._frame_x is None or not len(self._frame_x):
            return frame / self._fps
        if frame < len(self._frame_x):
            return float(self._frame_x[frame])
        return float(self._frame_x[-1] + (frame - len(self._frame_x) + 1) / self._fps)

    def set_frame(self, frame: int) -> None:
        self._frame = frame
        if self._data is None or not self.isVisible():
            return
        x = self.frame_x(frame)
        for c in self._cursors.values():
            c.setValue(x)
        win = _WINDOWS[self._window_combo.currentText()]
        shown = [k for k in self._plots if self._plots[k].scene() is not None]
        if win > 0 and shown:
            self._plots[shown[0]].setXRange(x - win / 2, x + win / 2, padding=0)

    # ── interaction ─────────────────────────────────────────────────────────

    def _on_click(self, ev) -> None:
        if self.shift_mode or self._data is None or ev.button() != Qt.MouseButton.LeftButton:
            return
        for plot in self._plots.values():
            if plot.scene() is not None and plot.sceneBoundingRect().contains(ev.scenePos()):
                x = plot.vb.mapSceneToView(ev.scenePos()).x()
                self.seek_frame.emit(self.frame_at(x))
                return

    def frame_at(self, x: float) -> int:
        if self._frame_x is None or not len(self._frame_x):
            return max(0, int(round(x * self._fps)))
        i = int(np.searchsorted(self._frame_x, x))
        i = min(max(i, 0), len(self._frame_x) - 1)
        if i > 0 and abs(self._frame_x[i - 1] - x) < abs(self._frame_x[i] - x):
            i -= 1
        return i

    def nudge_offset(self, delta_ms: float, save: bool = False) -> None:
        self._offset_spin.setValue(self._offset_spin.value() + delta_ms)
        if save:
            self._save_offset()

    def _on_offset_spin(self, value: float) -> None:
        self._redraw()
        self.offset_changed.emit(value)

    def _save_offset(self) -> None:
        if self._session is not None:
            try:
                msdata.save_offset(self._session, self.offset_ms)
            except OSError:
                pass

    def _on_import(self) -> None:
        if not self._prefix:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Movesense log",
            os.path.dirname(self._prefix),
            "Movesense log (*.sbem *.json)",
        )
        if path:
            msdata.import_log(self._prefix, path)
            self._load()

    def _on_export(self) -> None:
        if self._data is None or not self._prefix:
            return
        files = self._data.export_csv(self._prefix)
        self._title.setText(f"Exported {len(files)} CSV file(s) next to the recording")
