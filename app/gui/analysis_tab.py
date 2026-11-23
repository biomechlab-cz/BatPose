"""
Analysis tab — biomechanical joint-angle inspection, segmentation, and export.

Layout (right panel)
    ┌──────────────────────────────────────────────────────────────┐
    │  Left 2D  │  Right 2D  │  3D viewer (fills the rest)        │  ← top row
    ├──────────────────────────────────────────────────────────────┤
    │                    Angle time-series plot                    │  ← middle (stretch)
    ├──────────────────────────────────────────────────────────────┤
    │   frame label  ←  ‖ play controls ‖  →   speed   fps        │  ← playback (centred)
    └──────────────────────────────────────────────────────────────┘

Left panel
    ├─ Angles checkboxes
    ├─ Stats tabs: Recording | Segment | Asymmetry  (stretch to fill)
    └─ Region of Interest group

Mouse interaction on plot
    • Left drag on background  → define/resize the selection region
    • Ctrl + left drag         → pan the view (classic pyqtgraph behaviour)
    • Scroll wheel             → zoom (unchanged)
    • Hover on region border   → ↔ cursor; hover on region body → ✥ cursor

Research-backed metrics (ADR-008)
    Recording: Min, Max, Mean, SD, CV%, ROM, NaN%
    Segment  : Min, Max, Mean, SD, CV%, ROM, Excursion(°)
    Asymmetry: SI for Mean, ROM, Peak-Velocity (Robinson 1987) per L/R pair
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QElapsedTimer, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.biomech import (
    ANGLE_SETS,
    AngleDef,
    angle_set,
    angles_to_csv,
    compute_extended_stats,
    compute_joint_angles,
    compute_symmetry_index,
)
from app.gui.layout_state import remember_splitter
from app.gui.pose2d_preview import Pose2DPreview, PoseViewsRow, derive_pose2d_paths
from app.gui.project_paths import ProjectPaths
from app.gui.sensor_plots import SensorPlotsWidget
from app.gui.viewer3d import SkeletonViewer3D
from app.movesense.stats import OVERLAY_CHANNELS, OVERLAY_COLUMNS, channel_series, sensor_stats
from app.movesense.stats import ROWS as SENSOR_ROWS


def app_settings() -> QSettings:
    """Settings store (patched in tests)."""
    return QSettings("BatPose", "BatPose")


# ---------------------------------------------------------------------------
# Styling constants
# ---------------------------------------------------------------------------

_CURVE_COLORS: list[tuple[int, int, int]] = [
    (100, 149, 237),  # L Knee Flex   — cornflower blue
    (220, 80, 80),  # R Knee Flex   — coral red
    (64, 196, 255),  # L Hip Flex    — cyan
    (255, 128, 64),  # R Hip Flex    — orange
    (100, 220, 100),  # L Elbow Flex  — green
    (180, 100, 220),  # R Elbow Flex  — purple
    (40, 180, 160),  # L Shoulder    — teal
    (220, 180, 40),  # R Shoulder    — gold
    (200, 200, 200),  # Trunk         — grey
]

#: Per-convention colours, one per angle (anatomical: knees, hips flex, hips
#: abd, elbows, shoulders flex, shoulders abd, trunk flex, trunk lateral).
_SET_COLORS: dict[str, list[tuple[int, int, int]]] = {
    "geometric": _CURVE_COLORS,
    "anatomical": [
        (100, 149, 237),
        (220, 80, 80),
        (64, 196, 255),
        (255, 128, 64),
        (120, 170, 255),
        (255, 170, 120),
        (100, 220, 100),
        (180, 100, 220),
        (40, 180, 160),
        (220, 180, 40),
        (110, 220, 200),
        (240, 210, 110),
        (200, 200, 200),
        (150, 150, 150),
    ],
}


#: Overlay curve colours (sensor channels on the angle chart's right axis).
_OVERLAY_COLORS = {
    "hr": (255, 99, 132),
    "acc": (240, 240, 240),
    "gyro": (255, 205, 86),
    "ecg": (46, 204, 113),
}


def _setting_list(key: str, default: list[str]) -> list[str]:
    """String list from settings; QSettings returns str / None for 0-1 items."""
    raw = app_settings().value(key, None)
    if raw is None:
        return list(default)
    if isinstance(raw, str):
        return [raw] if raw else []
    return [str(x) for x in raw]


def _default_off(names: list[str]) -> list[str]:
    """Angles unchecked until the user changes the selection (abduction)."""
    return [n for n in names if "Abduction" in n]


def _curve_color(convention: str, k: int) -> tuple[int, int, int]:
    colors = _SET_COLORS.get(convention) or _CURVE_COLORS
    if k < len(colors):
        return colors[k]
    c = pg.intColor(k, hues=12)
    return c.red(), c.green(), c.blue()


_PLAYBACK_SPEEDS = [0.25, 0.5, 1.0, 2.0]

# Max frames a single playback tick may advance — caps catch-up surges after a
# transient render lag (e.g. GL warm-up) so playback never visibly sprints.
_MAX_PLAY_STEP = 4

_TABLE_STYLE = (
    "QTableWidget { font-size: 10px; }QHeaderView::section { font-size: 10px; padding: 2px; }"
)

# Tooltip text for each column header — shown on mouse hover.
# Shared across all three stats tables; keys match the header strings exactly.
_HEADER_TOOLTIPS: dict[str, str] = {
    "Min": "Minimum angle (°)\nLowest value recorded in the selected range.",
    "Max": "Maximum angle (°)\nHighest value recorded in the selected range.",
    "Mean": "Mean angle (°)\nAverage over all detected (non-NaN) frames.",
    "SD": "Standard Deviation (°)\n"
    "Spread around the mean.\n"
    "Higher SD = more variable / less consistent movement.",
    "CV%": "Coefficient of Variation (%)\n"
    "= SD / |Mean| × 100\n"
    "Normalises variability so joints with different baseline\n"
    "angles (e.g. 5° trunk vs 90° knee) are comparable.",
    "ROM": "Range of Motion (°)\n= Max − Min\nTotal arc covered during the recording or segment.",
    "NaN%": "Missing data (%)\n"
    "Percentage of frames where one or more flanking joints\n"
    "were not detected. Values > 20 % should be treated\n"
    "with caution.",
    "Exc(°)": "Total Angular Excursion (°)\n"
    "= Σ |θ[t+1] − θ[t]| over all consecutive frame pairs\n"
    "Total path length traveled by the joint angle.\n"
    "Larger than ROM when the joint oscillates back and forth.",
    "Mean SI%": "Symmetry Index for Mean angle  (Robinson 1987)\n"
    "= 100 × (Left − Right) / (0.5 × (|Left| + |Right|))\n"
    "Positive = left-dominant, negative = right-dominant.\n"
    "Clinical threshold: |SI| > 10 % is considered asymmetric.",
    "ROM SI%": "Symmetry Index for Range of Motion\n"
    "Asymmetry in how much each joint moves.\n"
    "Return-to-sport criterion: Limb Symmetry Index ≥ 90 %\n"
    "(equivalent to |SI| ≤ ~11 %).",
    "PkVel SI%": "Symmetry Index for Peak Angular Velocity  (deg/s)\n"
    "Asymmetry in maximum movement speed.\n"
    "Relevant for power-based tasks such as jumping, kicking,\n"
    "or throwing.",
}


# ---------------------------------------------------------------------------
# Custom ViewBox: left-drag = selection; Ctrl+left-drag = pan
# ---------------------------------------------------------------------------


class _SelectionViewBox(pg.ViewBox):
    """ViewBox that replaces left-drag panning with region selection.

    Default: left-drag on empty plot area creates / resizes the attached
    :class:`pg.LinearRegionItem`.

    CTRL + left-drag: pan the view exactly as pyqtgraph's default PanMode.
    Right-drag / scroll-wheel: zoom (unchanged).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._roi: pg.LinearRegionItem | None = None
        self._drag_anchor_x: float | None = None

    def attach_roi(self, roi: pg.LinearRegionItem) -> None:
        self._roi = roi

    def mouseDragEvent(self, ev, axis=None):  # noqa: N802
        ctrl = bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if ctrl or ev.button() != Qt.MouseButton.LeftButton or self._roi is None:
            # Fall back to normal pyqtgraph pan behaviour.
            super().mouseDragEvent(ev, axis=axis)
            return

        ev.accept()
        x = float(self.mapToView(ev.pos()).x())

        if ev.isStart():
            self._drag_anchor_x = x
            self._roi.setRegion([x, x])
            self._roi.setVisible(True)
        else:
            anchor = self._drag_anchor_x if self._drag_anchor_x is not None else x
            lo, hi = sorted([anchor, x])
            if hi > lo:
                self._roi.setRegion([lo, hi])

        if ev.isFinish():
            self._drag_anchor_x = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _opencv_to_zup(joints_cv: np.ndarray) -> np.ndarray:
    return np.stack([joints_cv[..., 0], joints_cv[..., 2], -joints_cv[..., 1]], axis=-1).astype(
        np.float32
    )


def _fmt(value: float | None, decimals: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{decimals}f}"


# ---------------------------------------------------------------------------
# Main widget
# ---------------------------------------------------------------------------


class AnalysisTab(QWidget):
    """
    Biomechanical analysis tab — joint angles, statistics, segmentation, export.

    Public signals
        frame_seek(int): emitted when the user scrubs locally (plot drag or
            slider). MainWindow forwards this to the Reconstruction tab so
            both views stay in sync.

    Public slots
        load_pose3d(path)       — load a pose3d.npz
        set_video_paths(l, r)   — assign source videos for the 2D preview
        seek_to_frame(frame)    — called by the Reconstruction slider; moves
                                  the local slider WITHOUT re-emitting frame_seek
    """

    frame_seek = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        # Data ────────────────────────────────────────────────────────────────
        self._pose3d_path: str | None = None
        self._project_dir: str | None = None
        self._joints_zup: np.ndarray | None = None
        self._conf3d: np.ndarray | None = None
        self._angles: np.ndarray | None = None
        self._joints_view: tuple[np.ndarray, bool] | None = None  # raw joints, world?
        self._fps: float = 30.0
        self._n_frames: int = 0
        self._n_persons: int = 0

        self._video_left: str = ""
        self._video_right: str = ""

        # Playback ────────────────────────────────────────────────────────────
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_timer_tick)
        # Wall-clock playback: fixed timer rate, each tick advances by the
        # number of frames real elapsed time covers (frames dropped when a
        # tick runs long), so a 50 fps clip plays at true speed instead of
        # slowing to the render rate.
        self._play_timer.setInterval(16)
        self._play_clock = QElapsedTimer()
        self._play_frac: float = 0.0
        self._suppress_seek_signal: bool = False

        # Auto-evaluate: fires 150 ms after the ROI region stops changing.
        # Using a single-shot timer so rapid drag events collapse into one
        # computation rather than re-filling the table on every pixel moved.
        self._eval_timer = QTimer(self)
        self._eval_timer.setSingleShot(True)
        self._eval_timer.setInterval(150)
        self._eval_timer.timeout.connect(self._on_evaluate_segment)

        # Previous ROI boundaries — used in _on_roi_region_changed to detect
        # which endpoint moved so the preview can seek to the right frame.
        self._prev_roi_t0: float = 0.0
        self._prev_roi_t1: float = 0.0

        conv = str(app_settings().value("analysis/angle_convention", "geometric"))
        self._convention: str = conv if conv in ANGLE_SETS else "geometric"

        self._setup_ui()

    # ------------------------------------------------------------------
    # Angle convention
    # ------------------------------------------------------------------

    @property
    def convention(self) -> str:
        return self._convention

    def _defs(self) -> list[AngleDef]:
        return angle_set(self._convention).definitions

    def _pairs(self) -> list[tuple[int, int, str]]:
        return angle_set(self._convention).pairs

    def set_convention(self, convention: str) -> None:
        """Switch between "geometric" and "anatomical" angles; rebuilds the views."""
        angle_set(convention)  # validates
        if convention == self._convention:
            return
        self._convention = convention
        app_settings().setValue("analysis/angle_convention", convention)
        i = self._conv_combo.findData(convention)
        if i >= 0 and self._conv_combo.currentIndex() != i:
            self._conv_combo.blockSignals(True)
            self._conv_combo.setCurrentIndex(i)
            self._conv_combo.blockSignals(False)
        self._rebuild_angle_widgets()
        self._recompute_angles()

    def _on_convention_changed(self, _idx: int) -> None:
        self.set_convention(self._conv_combo.currentData())

    def _compute_angles(self) -> np.ndarray:
        return compute_joint_angles(
            self._joints_zup,
            self._conf3d,
            min_conf=self._conf_spin.value(),
            convention=self._convention,
        )

    # =========================================================================
    # Public API
    # =========================================================================

    def load_pose3d(self, path: str) -> None:
        if not path or not Path(path).is_file():
            self._set_status(f"(file not found: {path})")
            return
        try:
            d = np.load(path, allow_pickle=True)
            joints_cv = d["joints3d"]
            conf3d = d["conf3d"]
            meta = d["meta"].item()
        except Exception as exc:
            self._set_status(f"Load failed: {exc}")
            return

        self._pose3d_path = path
        self._fps = float(meta.get("fps", 30.0))
        self._joints_view = (joints_cv, meta.get("coordinate_frame") == "world")
        if self._sensor_plots.sensor_only:
            self._sensor_plots.clear()  # the caller attaches the recording's data
        self._set_pose_views_visible(True)
        # When the pipeline already expressed joints in a Z-up floor world frame
        # ("Set coordinate system"), use them as-is; otherwise apply the
        # OpenCV→Z-up swap (angles are always computed in a Z-up frame).
        if meta.get("coordinate_frame") == "world":
            self._joints_zup = np.asarray(joints_cv, dtype=np.float32)
        else:
            self._joints_zup = _opencv_to_zup(joints_cv)
        self._conf3d = conf3d
        self._n_frames, self._n_persons = self._joints_zup.shape[:2]
        self._angles = self._compute_angles()

        # 3D viewer — world-frame data is already Z-up; the viewer must skip its
        # OpenCV→Z-up swap or the skeleton is rotated a second time.
        self._viewer.set_data(
            joints_cv, conf3d, world_frame=meta.get("coordinate_frame") == "world"
        )

        # Playback slider
        self._slider.blockSignals(True)
        self._slider.setRange(0, max(0, self._n_frames - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self._frame_label.setText(self._frame_label_text(0))
        self._fps_label.setText(f"{self._fps:.1f} fps")
        self._on_speed_changed()

        # 2D preview
        p2d_l, p2d_r = derive_pose2d_paths(path)
        self._refresh_2d_preview(p2d_l, p2d_r)

        self._redraw_curves()
        self._refresh_full_stats()
        self._refresh_asymmetry_tab()
        self._clear_segment_stats()
        self._roi_region.setVisible(False)

        self._set_status(
            f"{Path(path).name} — {self._n_frames} frames, "
            f"{self._n_persons} person(s), {self._fps:.1f} fps"
        )

    def set_video_paths(self, left: str, right: str) -> None:
        self._video_left = left
        self._video_right = right
        if self._pose3d_path:
            p2d_l, p2d_r = derive_pose2d_paths(self._pose3d_path)
            self._refresh_2d_preview(p2d_l, p2d_r)

    # ------------------------------------------------------------------
    # Movesense sensor data
    # ------------------------------------------------------------------

    @property
    def sensor_plots(self) -> SensorPlotsWidget:
        return self._sensor_plots

    def set_sensor_recording(self, left: str, right: str) -> str | None:
        """Show the Movesense data of the video recording *left*/*right* (if any)."""
        self._set_pose_views_visible(True)
        sp = self._sensor_plots
        msg = sp.set_recording(left, right, self._n_frames, self._fps)
        sp.region_select = False
        view = getattr(self, "_joints_view", None)
        if view is not None:
            sp.set_pose(*view)
        if self._roi_region.isVisible():
            sp.set_region(*self._roi_region.getRegion())
        else:
            sp.clear_region()
        sp.set_frame(self._slider.value())
        self._refresh_sensor_stats()
        self._redraw_overlay()
        return msg

    def open_sensor_recording(self, prefix: str) -> str | None:
        """Show a sensor-only recording (no video / pose): plots + Sensor stats."""
        self._clear_pose()
        self._set_pose_views_visible(False)
        sp = self._sensor_plots
        msg = sp.set_sensor_only(prefix)
        sp.region_select = True
        sp.clear_region()
        self._refresh_sensor_stats()
        self._redraw_overlay()
        self._stats_tabs.setCurrentIndex(self._sensor_tab_index)
        self._set_status(
            (msg or f"No Movesense data for {Path(prefix).name}")
            + " — drag on the plots to select a segment."
        )
        return msg

    def _set_pose_views_visible(self, visible: bool) -> None:
        self._pose_row.setVisible(visible)
        self._plot_widget.setVisible(visible)
        self._sensor_plots.link_x(self._plot_widget.getPlotItem() if visible else None)

    def _clear_pose(self) -> None:
        self._pose3d_path = None
        self._joints_zup = self._conf3d = self._angles = None
        self._joints_view = None
        self._n_frames = self._n_persons = 0
        self._viewer.clear()
        self._preview_2d.clear()
        self._slider.blockSignals(True)
        self._slider.setRange(0, 0)
        self._slider.blockSignals(False)
        self._frame_label.setText(self._frame_label_text(0))
        self._on_clear_roi()
        self._redraw_curves()
        self._refresh_full_stats()
        self._refresh_asymmetry_tab()

    def _on_sensor_seek(self, frame: int) -> None:
        if self._n_frames > 0:
            self._slider.setValue(max(0, min(frame, self._n_frames - 1)))

    def _on_sensor_region(self, lo: float, hi: float) -> None:
        if self._sensor_plots.sensor_only:
            self._refresh_sensor_stats()
            self._stats_tabs.setCurrentIndex(self._sensor_tab_index)
            return
        # the region was moved on the sensor plots: mirror it to the angle plot
        self._roi_region.setRegion((lo, hi))
        self._roi_region.setVisible(True)

    def _on_sensor_offset(self, _ms: float = 0.0) -> None:
        self.refresh_sensor_views()

    def refresh_sensor_views(self) -> None:
        """Sensor data or offset changed elsewhere: update stats + overlay."""
        self._refresh_sensor_stats()
        self._redraw_overlay()

    def _refresh_sensor_stats(self) -> None:
        sp = self._sensor_plots
        data = sp.data
        if data is None:
            for r in range(len(SENSOR_ROWS)):
                self._fill_table_row(self._sensor_table, r, ["—", "—"])
            return
        x_of = {k: sp.stream_x(k) for k in data.streams}
        full = sensor_stats(data.streams, x_of)
        if sp.sensor_only:
            region = sp.region
        else:
            region = self._roi_region.getRegion() if self._roi_region.isVisible() else None
        seg = sensor_stats(data.streams, x_of, *region) if region else None
        for r, (label, _unit) in enumerate(SENSOR_ROWS):
            dec = 0 if label in ("ECG samples", "ECG gaps") else 1
            cells = [_fmt(full[label], dec), _fmt(seg[label], dec) if seg else "—"]
            self._fill_table_row(self._sensor_table, r, cells)

    def seek_to_frame(self, frame: int) -> None:
        if self._n_frames == 0:
            return
        frame = max(0, min(int(frame), self._n_frames - 1))
        self._suppress_seek_signal = True
        try:
            self._slider.setValue(frame)
        finally:
            self._suppress_seek_signal = False

    # =========================================================================
    # UI construction
    # =========================================================================

    def _setup_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([370, 1000])
        remember_splitter(splitter, "analysis/main")
        root.addWidget(splitter)
        self._rebuild_angle_widgets()

    # ------------------------------------------------------------------
    # Left panel
    # ------------------------------------------------------------------

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(280)

        outer = QVBoxLayout(panel)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(4)

        # ── Angle convention ──────────────────────────────────────────
        conv_row = QHBoxLayout()
        conv_row.addWidget(QLabel("Convention:"))
        self._conv_combo = QComboBox()
        for key, aset in ANGLE_SETS.items():
            self._conv_combo.addItem(aset.label, key)
        self._conv_combo.setCurrentIndex(max(0, self._conv_combo.findData(self._convention)))
        self._conv_combo.setToolTip(
            "Geometric: unsigned 3-D angle between segments (straight knee = 180°).\n"
            "Anatomical: clinical angles, 0° = upright standing with arms at the sides;\n"
            "flexion / abduction positive (straight knee = 0°).\n"
            "See docs/angle_definitions.md."
        )
        self._conv_combo.currentIndexChanged.connect(self._on_convention_changed)
        conv_row.addWidget(self._conv_combo, 1)
        outer.addLayout(conv_row)

        # ── Angles checkboxes (rebuilt per convention) ────────────────
        sel_group = QGroupBox("Angles")
        sel_v = QVBoxLayout(sel_group)
        sel_v.setSpacing(2)
        head = QHBoxLayout()
        for text, on in (("All", True), ("None", False)):
            b = QPushButton(text)
            b.setFixedWidth(50)
            b.clicked.connect(lambda _c=False, on=on: self._set_all_angles(on))
            head.addWidget(b)
        head.addStretch()
        sel_v.addLayout(head)
        self._angles_layout = QGridLayout()
        self._angles_layout.setSpacing(2)
        sel_v.addLayout(self._angles_layout)
        self._angle_checks: list[QCheckBox] = []
        self._rebuilding = False
        outer.addWidget(sel_group)

        # ── Sensor channels overlaid on the angle chart (right axis) ──
        self._overlay_group = QGroupBox("Sensor overlay (right axis)")
        ov = QHBoxLayout(self._overlay_group)
        ov.setSpacing(6)
        on = set(_setting_list("analysis/sensor_overlay", ["hr", "acc"]))
        self._overlay_checks: dict[str, QCheckBox] = {}
        for kind, label, _unit in OVERLAY_CHANNELS:
            cb = QCheckBox(label)
            cb.setChecked(kind in on)
            r, g, b = _OVERLAY_COLORS[kind]
            cb.setStyleSheet(f"QCheckBox {{ color: rgb({r},{g},{b}); font-size: 11px; }}")
            cb.toggled.connect(self._on_overlay_toggled)
            ov.addWidget(cb)
            self._overlay_checks[kind] = cb
        ov.addStretch()
        self._overlay_group.setToolTip(
            "Movesense channels drawn on the angle chart (right axis).\n"
            "Click a legend entry to hide / show a curve."
        )
        self._overlay_group.setVisible(False)
        outer.addWidget(self._overlay_group)

        # ── Confidence threshold ──────────────────────────────────────
        # Keypoints below this confidence are treated as not-detected, so any
        # angle that relies on one becomes NaN (a gap in the plot).  Lets the
        # user trade coverage for reliability without re-running the pipeline.
        conf_row = QHBoxLayout()
        conf_row.addWidget(QLabel("Min confidence:"))
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.0, 1.0)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(0.0)
        self._conf_spin.setToolTip(
            "Discard keypoints with stored confidence below this value.\n"
            "Angles using a discarded joint become NaN (a gap in the curve)\n"
            "and are excluded from the statistics. 0.00 keeps every detected\n"
            "keypoint."
        )
        self._conf_spin.valueChanged.connect(self._on_conf_threshold_changed)
        conf_row.addWidget(self._conf_spin, 1)
        outer.addLayout(conf_row)

        # ── Statistics tabs (stretch=1 so they fill available height) ─
        self._stats_tabs = QTabWidget()
        self._stats_tabs.setDocumentMode(True)
        self._stats_tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        outer.addWidget(self._stats_tabs, 1)

        # Tab 1: Full recording
        names = [a.name for a in self._defs()]
        self._full_table = self._make_stats_table(
            ["Min", "Max", "Mean", "SD", "CV%", "ROM", "NaN%"], len(names), names
        )
        tab1 = QWidget()
        t1l = QVBoxLayout(tab1)
        t1l.setContentsMargins(0, 0, 0, 0)
        t1l.addWidget(self._full_table)
        self._stats_tabs.addTab(tab1, "Recording")

        # Tab 2: Segment
        self._seg_table = self._make_stats_table(
            ["Min", "Max", "Mean", "SD", "CV%", "ROM", "Exc(°)"], len(names), names
        )
        tab2 = QWidget()
        t2l = QVBoxLayout(tab2)
        t2l.setContentsMargins(0, 0, 0, 0)
        t2l.addWidget(self._seg_table)
        self._stats_tabs.addTab(tab2, "Segment")

        # Tab 3: Asymmetry
        asym_row_names = [name for *_, name in self._pairs()]
        self._asym_table = self._make_stats_table(
            ["Mean SI%", "ROM SI%", "PkVel SI%"],
            len(asym_row_names),
            asym_row_names,
        )
        tab3 = QWidget()
        t3l = QVBoxLayout(tab3)
        t3l.setContentsMargins(0, 0, 0, 0)
        t3l.addWidget(self._asym_table)
        self._stats_tabs.addTab(tab3, "Asymmetry")

        # Tab 4: Movesense sensor (recording / selected segment)
        self._sensor_table = self._make_stats_table(
            ["Recording", "Segment"],
            len(SENSOR_ROWS),
            [f"{label} ({unit})" if unit else label for label, unit in SENSOR_ROWS],
        )
        tab4 = QWidget()
        t4l = QVBoxLayout(tab4)
        t4l.setContentsMargins(0, 0, 0, 0)
        t4l.addWidget(self._sensor_table)
        self._sensor_tab_index = self._stats_tabs.addTab(tab4, "Sensor")

        # ── Region of Interest ────────────────────────────────────────
        roi_group = QGroupBox("Region of Interest")
        roi_layout = QVBoxLayout(roi_group)
        roi_layout.setSpacing(4)

        hint = QLabel("Drag on plot to select · CTRL+drag to pan · drag edge to resize")
        hint.setStyleSheet("color: #888; font-size: 9px;")
        hint.setWordWrap(True)
        roi_layout.addWidget(hint)

        info_row = QHBoxLayout()
        self._roi_start_lbl = QLabel("Start: —")
        self._roi_end_lbl = QLabel("End: —")
        self._roi_dur_lbl = QLabel("Dur: —")
        for lbl in (self._roi_start_lbl, self._roi_end_lbl, self._roi_dur_lbl):
            lbl.setStyleSheet("font-size: 10px;")
        info_row.addWidget(self._roi_start_lbl)
        info_row.addWidget(self._roi_end_lbl)
        info_row.addWidget(self._roi_dur_lbl)
        roi_layout.addLayout(info_row)

        lbl_row = QHBoxLayout()
        lbl_row.addWidget(QLabel("Label:"))
        self._roi_label_edit = QLineEdit()
        self._roi_label_edit.setPlaceholderText("Annotation…")
        lbl_row.addWidget(self._roi_label_edit, 1)
        roi_layout.addLayout(lbl_row)

        roi_btn_row = QHBoxLayout()
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Remove the selection region")
        clear_btn.clicked.connect(self._on_clear_roi)
        save_btn = QPushButton("Save CSV…")
        save_btn.setToolTip("Export cropped angle data for the selected region")
        save_btn.clicked.connect(self._on_save_segment_csv)
        roi_btn_row.addWidget(clear_btn)
        roi_btn_row.addWidget(save_btn)
        roi_layout.addLayout(roi_btn_row)

        outer.addWidget(roi_group)

        # ── I/O buttons + status ──────────────────────────────────────
        io_row = QHBoxLayout()
        load_btn = QPushButton("Load pose3d.npz…")
        load_btn.clicked.connect(self._on_browse_pose3d)
        sensor_btn = QPushButton("Load sensor data…")
        sensor_btn.setToolTip(
            "Open a Movesense recording (<name>_movesense.json).\n"
            "With a pose loaded it is shown under the angle chart, aligned to the video;\n"
            "without one, the sensor recording is shown on its own (Sensor stats tab).\n"
            "A recording's sensor data also loads by itself with its pose3d."
        )
        sensor_btn.clicked.connect(self._on_browse_sensor)
        export_btn = QPushButton("Export CSV…")
        export_btn.setToolTip("Export full angle time series to CSV")
        export_btn.clicked.connect(self._on_export_full_csv)
        io_row.addWidget(load_btn)
        io_row.addWidget(sensor_btn)
        io_row.addWidget(export_btn)
        outer.addLayout(io_row)

        self._status_lbl = QLabel("(no pose3d loaded)")
        self._status_lbl.setStyleSheet("color: #888; font-size: 10px;")
        self._status_lbl.setWordWrap(True)
        outer.addWidget(self._status_lbl)

        return panel

    @staticmethod
    def _make_stats_table(
        col_headers: list[str],
        n_rows: int,
        row_headers: list[str],
    ) -> QTableWidget:
        t = QTableWidget(n_rows, len(col_headers))
        AnalysisTab._style_stats_table(t, col_headers, row_headers)
        return t

    @staticmethod
    def _reset_rows(t: QTableWidget, row_headers: list[str]) -> None:
        t.setRowCount(len(row_headers))
        t.setVerticalHeaderLabels(row_headers)
        for r in range(len(row_headers)):
            for c in range(t.columnCount()):
                item = QTableWidgetItem("—")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, item)

    @staticmethod
    def _style_stats_table(t: QTableWidget, col_headers: list[str], row_headers: list[str]) -> None:
        n_rows = len(row_headers)
        # Set header items individually so we can attach per-column tooltips.
        for c, label in enumerate(col_headers):
            item = QTableWidgetItem(label)
            tip = _HEADER_TOOLTIPS.get(label)
            if tip:
                item.setToolTip(tip)
            t.setHorizontalHeaderItem(c, item)
        t.setVerticalHeaderLabels(row_headers)
        # Distribute all columns equally across the available width.
        # setMinimumSectionSize prevents any column from collapsing below
        # the width of a 5-digit value at the table's font size.
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setMinimumSectionSize(36)
        t.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        t.setStyleSheet(_TABLE_STYLE)
        t.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        for r in range(n_rows):
            for c in range(len(col_headers)):
                item = QTableWidgetItem("—")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                t.setItem(r, c, item)

    def _rebuild_angle_widgets(self) -> None:
        """(Re)create checkboxes, curves and table rows for the active convention."""
        defs = self._defs()
        names = [a.name for a in defs]
        conv = self._convention
        off = set(_setting_list(f"analysis/angles_off/{conv}", _default_off(names)))
        hidden = set(_setting_list(f"analysis/legend_hidden/{conv}", []))
        self._rebuilding = True
        try:
            for cb in self._angle_checks:
                self._angles_layout.removeWidget(cb)
                cb.deleteLater()
            self._angle_checks = []
            for k, adef in enumerate(defs):
                cb = QCheckBox(adef.name)
                cb.setChecked(adef.name not in off)
                cb.toggled.connect(self._on_angle_toggled)
                r, g, b = _curve_color(conv, k)
                cb.setStyleSheet(f"QCheckBox {{ color: rgb({r},{g},{b}); font-size: 11px; }}")
                self._angles_layout.addWidget(cb, k // 2, k % 2)
                self._angle_checks.append(cb)

            for curve in getattr(self, "_curves", []):
                self._plot_widget.removeItem(curve)
            self._curves = []
            for k, adef in enumerate(defs):
                r, g, b = _curve_color(conv, k)
                pen = pg.mkPen(color=QColor(r, g, b), width=1.5)
                curve = self._plot_widget.plot(name=adef.name, pen=pen)
                curve.setVisible(adef.name not in hidden)
                curve.visibleChanged.connect(self._save_legend_state)
                self._curves.append(curve)
        finally:
            self._rebuilding = False
        self._rebuild_legend()
        lo, hi = angle_set(conv).y_range
        self._plot_widget.setYRange(lo, hi)

        names = [a.name for a in defs]
        self._reset_rows(self._full_table, names)
        self._reset_rows(self._seg_table, names)
        self._reset_rows(self._asym_table, [name for *_, name in self._pairs()])

    # ------------------------------------------------------------------
    # Right panel
    # ------------------------------------------------------------------

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # ── Top row: 2D previews side by side, 3D viewer flush to their right.
        # The row's height is set by the splitter below it; the videos scale
        # with it and the 3D view takes the remaining width.
        self._preview_2d = Pose2DPreview(orientation="horizontal")
        self._viewer = SkeletonViewer3D()
        self._pose_row = PoseViewsRow(self._preview_2d, self._viewer)

        # ── Angle plot + Movesense plots ─────────────────────────────
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self._build_plot())
        self._sensor_plots = SensorPlotsWidget()
        self._sensor_plots.link_x(self._plot_widget.getPlotItem())
        self._sensor_plots.seek_frame.connect(self._on_sensor_seek)
        self._sensor_plots.region_changed.connect(self._on_sensor_region)
        self._sensor_plots.offset_changed.connect(self._on_sensor_offset)
        split.addWidget(self._sensor_plots)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        # Drag the border between videos and charts to share the height.
        view_split = QSplitter(Qt.Orientation.Vertical)
        view_split.addWidget(self._pose_row)
        view_split.addWidget(split)
        view_split.setStretchFactor(0, 2)
        view_split.setStretchFactor(1, 3)
        if not remember_splitter(view_split, "analysis/views"):
            view_split.setSizes([400, 600])  # videos get ~40% of the height
        self._view_split = view_split
        layout.addWidget(view_split, 1)

        # ── Playback controls ─────────────────────────────────────────
        layout.addWidget(self._build_playback_group())

        return panel

    def _build_plot(self) -> pg.PlotWidget:
        pg.setConfigOption("background", "#1e1e1e")
        pg.setConfigOption("foreground", "#cccccc")

        vb = _SelectionViewBox()
        pw = pg.PlotWidget(viewBox=vb)
        self._view_box = vb

        pw.setLabel("left", "Angle (°)")
        pw.setLabel("bottom", "Time (s)")
        pw.showGrid(x=True, y=True, alpha=0.3)
        legend = pw.addLegend(offset=(-10, 10), labelTextSize="8pt", verSpacing=-6)
        legend.setBrush((30, 30, 30, 200))
        self._legend = legend
        # Curves (one per angle) are created by _rebuild_angle_widgets().

        # Second view box (right axis) for Movesense channels, X-linked.
        pi = pw.getPlotItem()
        self._overlay_vb = pg.ViewBox()
        self._overlay_vb.setMouseEnabled(x=False, y=False)
        pi.scene().addItem(self._overlay_vb)
        pi.getAxis("right").linkToView(self._overlay_vb)
        self._overlay_vb.setXLink(pi)
        pi.vb.sigResized.connect(self._sync_overlay_geometry)
        self._overlay_curves: dict[str, pg.PlotDataItem] = {}
        self._overlay_labels: dict[str, str] = {}

        # Frame cursor
        self._cursor = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(color="w", width=1, style=Qt.PenStyle.DashLine),
        )
        pw.addItem(self._cursor)

        # Selection region (hidden until the user drags)
        self._roi_region = pg.LinearRegionItem(
            [0, 1],
            brush=pg.mkBrush(255, 255, 100, 40),
            pen=pg.mkPen("y", width=1),
            movable=True,
        )
        self._roi_region.setVisible(False)
        self._roi_region.sigRegionChanged.connect(self._on_roi_region_changed)
        pw.addItem(self._roi_region)

        # Cursor shapes on the region's edge lines (↔) and body (✥)
        self._roi_region.setCursor(QCursor(Qt.CursorShape.OpenHandCursor))
        for line in self._roi_region.lines:
            line.setCursor(QCursor(Qt.CursorShape.SizeHorCursor))

        # Attach region to the ViewBox so left-drag creates/resizes it
        vb.attach_roi(self._roi_region)

        self._plot_widget = pw
        return pw

    def _build_playback_group(self) -> QWidget:
        group = QGroupBox("Playback")
        layout = QVBoxLayout(group)
        layout.setSpacing(2)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self._slider)

        row = QHBoxLayout()
        _si = QApplication.style().standardIcon
        SP = QStyle.StandardPixmap

        # Frame label on the left
        self._frame_label = QLabel("Frame: 0 / 0")
        row.addWidget(self._frame_label)

        # Centred transport controls (stretch on both sides)
        row.addStretch()

        def _btn(icon_enum, tip, callback, w=32) -> QPushButton:
            b = QPushButton()
            b.setIcon(_si(icon_enum))
            b.setToolTip(tip)
            b.setFixedWidth(w)
            b.clicked.connect(callback)
            return b

        row.addWidget(_btn(SP.SP_MediaSeekBackward, "−1 s", self._on_seek_back))
        row.addWidget(_btn(SP.SP_MediaSkipBackward, "Prev frame", self._on_prev_frame))

        self._play_btn = QPushButton()
        self._play_btn.setIcon(_si(SP.SP_MediaPlay))
        self._play_btn.setToolTip("Play / Pause")
        self._play_btn.setFixedWidth(32)
        self._play_btn.setCheckable(True)
        self._play_btn.toggled.connect(self._on_play_toggle)
        row.addWidget(self._play_btn)

        row.addWidget(_btn(SP.SP_MediaSkipForward, "Next frame", self._on_next_frame))
        row.addWidget(_btn(SP.SP_MediaSeekForward, "+1 s", self._on_seek_fwd))

        row.addStretch()

        # Speed + fps on the right
        row.addWidget(QLabel("Speed:"))
        self._speed_combo = QComboBox()
        self._speed_combo.addItems(["0.25×", "0.5×", "1×", "2×"])
        self._speed_combo.setCurrentIndex(2)
        self._speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        row.addWidget(self._speed_combo)

        self._fps_label = QLabel("")
        row.addWidget(self._fps_label)

        layout.addLayout(row)
        return group

    # =========================================================================
    # Playback slots
    # =========================================================================

    def _on_slider_changed(self, value: int) -> None:
        frame = value
        # Render only when this tab is visible (the Reconstruction slider drives
        # this one via seek_to_frame while it plays; the guard stops both tabs
        # decoding video per tick).  showEvent() catches up on tab switch.
        if self.isVisible():
            self._viewer.show_frame(frame)  # cheap GL update — every frame
            # Non-blocking: the preview decodes on a background thread and
            # coalesces to the latest requested frame, so driving it every
            # frame during playback does not stall the 3D view.
            self._preview_2d.show_frame(frame)
        if self._fps > 0:
            self._cursor.setValue(frame / self._fps)
        self._sensor_plots.set_frame(frame)
        self._frame_label.setText(self._frame_label_text(frame))
        if not self._suppress_seek_signal:
            self.frame_seek.emit(frame)

    def showEvent(self, event) -> None:  # noqa: N802
        """Sync the viewer and preview the moment this tab becomes visible."""
        super().showEvent(event)
        if self._n_frames > 0:
            frame = self._slider.value()
            self._viewer.show_frame(frame)
            self._preview_2d.show_frame(frame)

    def _on_play_toggle(self, checked: bool) -> None:
        _si = QApplication.style().standardIcon
        SP = QStyle.StandardPixmap
        if checked:
            self._play_btn.setIcon(_si(SP.SP_MediaPause))
            self._play_frac = 0.0
            self._play_clock.start()  # anchor the wall clock
            self._play_timer.start()
        else:
            self._play_btn.setIcon(_si(SP.SP_MediaPlay))
            self._play_timer.stop()

    def sync_play_state(self, playing: bool) -> None:
        """Mirror the play/pause state from the other tab.

        Updates the button icon without starting this tab's own timer —
        only one tab's timer runs at a time.  Stops this timer when
        *playing* is False so stale timers never survive a tab switch.
        """
        if not playing:
            self._play_timer.stop()
        _si = QApplication.style().standardIcon
        SP = QStyle.StandardPixmap
        self._play_btn.blockSignals(True)
        self._play_btn.setChecked(playing)
        self._play_btn.setIcon(_si(SP.SP_MediaPause) if playing else _si(SP.SP_MediaPlay))
        self._play_btn.blockSignals(False)

    def _on_timer_tick(self) -> None:
        if self._n_frames == 0:
            self._play_timer.stop()
            self._play_btn.setChecked(False)
            return
        self._advance_by_elapsed(self._play_clock.restart())

    def _advance_by_elapsed(self, elapsed_ms: float) -> None:
        """Advance the slider by the whole frames *elapsed_ms* of real time covers.

        Pure of any wall-clock reading (the caller supplies elapsed_ms), so it
        is deterministic and unit-testable.  Fractional frames accumulate in
        ``_play_frac``; when a tick runs long the larger elapsed value advances
        multiple frames, dropping the intermediate ones to hold real-time speed.
        """
        if self._n_frames == 0:
            return
        speed = _PLAYBACK_SPEEDS[self._speed_combo.currentIndex()]
        fps = self._fps if self._fps > 0 else 30.0
        self._play_frac += elapsed_ms / 1000.0 * fps * speed
        step = int(self._play_frac)
        if step <= 0:
            return
        self._play_frac -= step
        # Cap the jump so a transient lag (e.g. GL warm-up on the first frames)
        # doesn't trigger a visible catch-up surge; drop the backlog instead of
        # sprinting through frames.
        if step > _MAX_PLAY_STEP:
            step = _MAX_PLAY_STEP
            self._play_frac = 0.0
        self._slider.setValue((self._slider.value() + step) % self._n_frames)

    def _on_prev_frame(self) -> None:
        self._slider.setValue(max(0, self._slider.value() - 1))

    def _on_next_frame(self) -> None:
        self._slider.setValue(min(self._slider.maximum(), self._slider.value() + 1))

    def _on_seek_back(self) -> None:
        step = max(1, int(self._fps))
        self._slider.setValue(max(0, self._slider.value() - step))

    def _on_seek_fwd(self) -> None:
        step = max(1, int(self._fps))
        self._slider.setValue(min(self._slider.maximum(), self._slider.value() + step))

    def _on_speed_changed(self, _idx: int = 0) -> None:
        """Re-anchor the wall clock so a mid-playback speed change is seamless.

        The timer interval is fixed; speed is applied per-tick from elapsed
        wall-clock time, so changing speed only resets the fractional
        accumulator from the current position.
        """
        self._play_frac = 0.0
        if self._play_timer.isActive():
            self._play_clock.restart()

    def _frame_label_text(self, frame: int) -> str:
        fps = self._fps if self._fps > 0 else 30.0
        t = frame / fps
        m, s = divmod(int(t), 60)
        total = max(0, self._n_frames - 1) / fps
        dm, ds = divmod(int(total), 60)
        return (
            f"Frame: {frame} / {max(0, self._n_frames - 1)}   {m:02d}:{s:02d} / {dm:02d}:{ds:02d}"
        )

    # =========================================================================
    # Angle display slots
    # =========================================================================

    def _on_angle_toggled(self, _checked: bool = False) -> None:
        if self._rebuilding:
            return
        off = [cb.text() for cb in self._angle_checks if not cb.isChecked()]
        app_settings().setValue(f"analysis/angles_off/{self._convention}", off)
        self._redraw_curves()
        self._refresh_full_stats()
        self._rebuild_legend()

    def _rebuild_legend(self) -> None:
        """Legend = checked angles + sensor overlays, in 1-3 columns, small text."""
        legend = self._legend
        legend.clear()
        n = 0
        for cb, curve in zip(self._angle_checks, getattr(self, "_curves", [])):
            if cb.isChecked():
                legend.addItem(curve, cb.text())
                n += 1
        labels = getattr(self, "_overlay_labels", {})
        for kind, curve in getattr(self, "_overlay_curves", {}).items():
            legend.addItem(curve, labels.get(kind, kind))
            n += 1
        legend.setColumnCount(1 if n <= 6 else 2 if n <= 12 else 3)

    @property
    def legend_labels(self) -> list[str]:
        return [label.text for _sample, label in self._legend.items]

    # ------------------------------------------------------------------
    # Sensor overlay on the angle chart
    # ------------------------------------------------------------------

    def _sync_overlay_geometry(self) -> None:
        vb = self._plot_widget.getPlotItem().vb
        self._overlay_vb.setGeometry(vb.sceneBoundingRect())
        self._overlay_vb.linkedViewChanged(vb, self._overlay_vb.XAxis)

    def _on_overlay_toggled(self, _checked: bool = False) -> None:
        on = [k for k, cb in self._overlay_checks.items() if cb.isChecked()]
        app_settings().setValue("analysis/sensor_overlay", on)
        self._redraw_overlay()

    @property
    def overlay_curves(self) -> dict[str, pg.PlotDataItem]:
        return dict(self._overlay_curves)

    def _redraw_overlay(self) -> None:
        """(Re)draw the checked Movesense channels on the right axis."""
        pi = self._plot_widget.getPlotItem()
        for curve in self._overlay_curves.values():
            self._overlay_vb.removeItem(curve)
        self._overlay_curves = {}
        self._overlay_labels = {}
        sp = self._sensor_plots
        data = sp.data
        present = set(data.streams) if data is not None else set()
        for kind, cb in self._overlay_checks.items():
            cb.setEnabled(kind in present)
        self._overlay_group.setVisible(bool(present))
        hidden = set(_setting_list("analysis/legend_hidden/sensor", []))
        units = []
        self._rebuilding = True
        try:
            for kind, label, unit in OVERLAY_CHANNELS:
                if kind not in present or not self._overlay_checks[kind].isChecked():
                    continue
                x = sp.stream_x(kind)
                y = channel_series(data.streams[kind])
                n = min(len(x), len(y))
                hr = kind == "hr"
                curve = pg.PlotDataItem(
                    x[:n],
                    y[:n],
                    pen=pg.mkPen(_OVERLAY_COLORS[kind], width=1.5 if hr else 1),
                    symbol="o" if hr else None,
                    symbolSize=3,
                    symbolBrush=_OVERLAY_COLORS[kind],
                    connect="finite",
                )
                self._overlay_vb.addItem(curve)
                self._overlay_labels[kind] = f"{label} ({unit})"
                curve.setVisible(kind not in hidden)
                curve.visibleChanged.connect(self._save_legend_state)
                self._overlay_curves[kind] = curve
                units.append(f"{label} ({unit})")
        finally:
            self._rebuilding = False
        self._rebuild_legend()
        if units:
            pi.showAxis("right")
            pi.setLabel("right", " / ".join(units))
            self._overlay_vb.enableAutoRange(axis=pg.ViewBox.YAxis)
            self._sync_overlay_geometry()
        else:
            pi.hideAxis("right")

    def _set_all_angles(self, on: bool) -> None:
        for cb in self._angle_checks:
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)
        self._on_angle_toggled()

    def _save_legend_state(self) -> None:
        """A legend click hid / showed a curve: remember it per convention."""
        if self._rebuilding:
            return
        hidden = [a.name for a, c in zip(self._defs(), self._curves) if not c.isVisible()]
        app_settings().setValue(f"analysis/legend_hidden/{self._convention}", hidden)
        hidden_ov = [k for k, c in self._overlay_curves.items() if not c.isVisible()]
        app_settings().setValue("analysis/legend_hidden/sensor", hidden_ov)

    def _on_conf_threshold_changed(self, _value: float) -> None:
        """Recompute angles at the new confidence threshold and refresh all views."""
        self._recompute_angles()

    def _recompute_angles(self) -> None:
        if self._joints_zup is None or self._conf3d is None:
            return
        self._angles = self._compute_angles()
        self._redraw_curves()
        self._refresh_full_stats()
        self._refresh_asymmetry_tab()
        # Re-evaluate the active segment so its stats reflect the new threshold.
        if self._roi_region.isVisible():
            self._on_evaluate_segment()
        else:
            self._clear_segment_stats()

    # =========================================================================
    # ROI / segment slots
    # =========================================================================

    def _on_roi_region_changed(self) -> None:
        t0, t1 = self._roi_region.getRegion()
        if self._fps <= 0:
            return
        f0 = max(0, int(round(t0 * self._fps)))
        f1 = min(self._n_frames - 1, int(round(t1 * self._fps)))
        dur = (f1 - f0) / self._fps
        self._roi_start_lbl.setText(f"Start: {f0}")
        self._roi_end_lbl.setText(f"End: {f1}")
        self._roi_dur_lbl.setText(f"Dur: {dur:.2f}s")

        # Seek the preview to whichever boundary just moved.
        # When both move equally (whole-region drag) we prefer the start.
        if self._n_frames > 0:
            delta0 = abs(t0 - self._prev_roi_t0)
            delta1 = abs(t1 - self._prev_roi_t1)
            seek_t = t0 if delta0 >= delta1 else t1
            seek_frame = max(0, min(int(round(seek_t * self._fps)), self._n_frames - 1))
            self._suppress_seek_signal = True
            try:
                self._slider.setValue(seek_frame)
            finally:
                self._suppress_seek_signal = False
        self._prev_roi_t0 = t0
        self._prev_roi_t1 = t1
        if self._sensor_plots.data is not None:
            self._sensor_plots.set_region(t0, t1)
            self._eval_timer.start(150)

        # Switch to Segment tab immediately and schedule auto-evaluation.
        if self._angles is not None:
            self._stats_tabs.setCurrentIndex(1)
            self._eval_timer.start(150)

    def _on_clear_roi(self) -> None:
        self._eval_timer.stop()
        self._roi_region.setVisible(False)
        self._roi_start_lbl.setText("Start: —")
        self._roi_end_lbl.setText("End: —")
        self._roi_dur_lbl.setText("Dur: —")
        self._clear_segment_stats()
        if not self._sensor_plots.sensor_only:
            self._sensor_plots.clear_region()
        self._refresh_sensor_stats()
        # Return focus to the full-recording statistics.
        self._stats_tabs.setCurrentIndex(0)

    def _roi_frame_range(self) -> tuple[int, int] | None:
        if not self._roi_region.isVisible() or self._n_frames == 0:
            return None
        t0, t1 = self._roi_region.getRegion()
        f0 = max(0, int(round(t0 * self._fps)))
        f1 = min(self._n_frames - 1, int(round(t1 * self._fps)))
        if f1 <= f0:
            return None
        return f0, f1

    def _on_evaluate_segment(self) -> None:
        self._refresh_sensor_stats()
        rng = self._roi_frame_range()
        if rng is None:
            self._set_status("Drag on the plot to define a selection first.")
            return
        if self._angles is None:
            return
        f0, f1 = rng
        seg = self._angles[f0 : f1 + 1]
        p = 0  # single person
        for k in range(len(self._defs())):
            stats = compute_extended_stats(seg, k, p, fps=self._fps)
            if stats is None:
                cells = ["—"] * 7
            else:
                cells = [
                    _fmt(stats.min_deg),
                    _fmt(stats.max_deg),
                    _fmt(stats.mean_deg),
                    _fmt(stats.std_deg),
                    _fmt(stats.cv_pct),
                    _fmt(stats.rom_deg),
                    _fmt(stats.excursion_deg, 0),
                ]
            self._fill_table_row(self._seg_table, k, cells)
        self._stats_tabs.setCurrentIndex(1)
        label = self._roi_label_edit.text().strip() or "segment"
        self._set_status(f"Segment '{label}': frames {f0}–{f1} ({(f1 - f0) / self._fps:.2f} s)")

    def _on_save_segment_csv(self) -> None:
        rng = self._roi_frame_range()
        if rng is None or self._angles is None:
            self._set_status("Drag to define a selection before saving.")
            return
        f0, f1 = rng
        label = self._roi_label_edit.text().strip() or "segment"
        default_name = self._paths().export_path(
            f"{self._export_stem()}_angles_{label}_{f0}-{f1}.csv"
        )
        path, _ = QFileDialog.getSaveFileName(self, "Save segment CSV", default_name, "CSV (*.csv)")
        if not path:
            return
        try:
            self._write_export(path, f0, f1)
        except Exception as exc:
            self._set_status(f"Save failed: {exc}")
            return
        self._set_status(f"Saved segment to {Path(path).name}")

    # =========================================================================
    # File I/O slots
    # =========================================================================

    def set_project_dir(self, path: str) -> None:
        self._project_dir = path

    def _paths(self) -> ProjectPaths:
        return ProjectPaths(self._project_dir)

    def _on_browse_pose3d(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load pose3d.npz", self._paths().start_dir(""), "NumPy (*.npz)"
        )
        if path:
            self.load_pose3d(path)

    def _ask_sensor_file(self) -> str | None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Movesense recording",
            self._paths().start_dir("capture"),
            "Movesense recording (*_movesense.json)",
        )
        return path or None

    def _on_browse_sensor(self) -> None:
        from app.movesense.session import SIDECAR_SUFFIX

        path = self._ask_sensor_file()
        if not path:
            return
        prefix = path[: -len(SIDECAR_SUFFIX)] if path.endswith(SIDECAR_SUFFIX) else path
        self.load_sensor_prefix(prefix)

    def load_sensor_prefix(self, prefix: str) -> str | None:
        """Attach a Movesense recording to the loaded pose, or show it alone."""
        if self._angles is None or not self._n_frames:
            return self.open_sensor_recording(prefix)
        self._set_pose_views_visible(True)
        sp = self._sensor_plots
        msg = sp.set_prefix(prefix, self._n_frames, self._fps)
        sp.region_select = False
        view = getattr(self, "_joints_view", None)
        if view is not None:
            sp.set_pose(*view)
        sp.set_frame(self._slider.value())
        self._refresh_sensor_stats()
        self._redraw_overlay()
        self._set_status(msg or f"No Movesense data for {Path(prefix).name}")
        return msg

    def _export_stem(self) -> str:
        return Path(self._pose3d_path).stem if self._pose3d_path else "pose3d"

    def _on_export_full_csv(self) -> None:
        if self._angles is None:
            self._set_status("No data to export.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export full angles CSV",
            self._paths().export_path(f"{self._export_stem()}_angles.csv"),
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            self._write_export(path, 0, self._angles.shape[0] - 1)
        except Exception as exc:
            self._set_status(f"Export failed: {exc}")
            return
        self._set_status(f"Exported to {Path(path).name}")

    def export_columns(self) -> tuple[list[int], list[str]]:
        """What an export writes: checked angle indices, checked sensor channels."""
        angles = [k for k, cb in enumerate(self._angle_checks) if cb.isChecked()]
        data = self._sensor_plots.data
        present = (
            set(data.streams) if data is not None and not self._sensor_plots.sensor_only else set()
        )
        kinds = [
            kind
            for kind, _label, _unit in OVERLAY_CHANNELS
            if kind in present and self._overlay_checks[kind].isChecked()
        ]
        return angles, kinds

    def _write_export(self, path: str, f0: int, f1: int) -> None:
        """Checked angles + checked sensor channels (sampled at each frame), f0..f1."""
        idx, kinds = self.export_columns()
        if not idx and not kinds:
            raise ValueError("nothing selected: tick at least one angle or sensor channel")
        defs = self._defs()
        n = self._angles.shape[0]
        extra = {}
        for kind in kinds:
            v = self._sensor_plots.values_at_frames(kind, n)
            if v is not None:
                extra[OVERLAY_COLUMNS[kind]] = v[f0 : f1 + 1]
        angles_to_csv(
            path,
            self._angles[f0 : f1 + 1][..., idx],
            fps=self._fps,
            angle_names=[defs[k].name for k in idx],
            extra=extra,
            frame_offset=f0,
        )

    # =========================================================================
    # Rendering helpers
    # =========================================================================

    def _redraw_curves(self) -> None:
        if self._angles is None or self._n_frames == 0:
            for c in self._curves:
                c.setData([], [])
            return
        p = 0  # single person
        t_axis = np.arange(self._n_frames, dtype=np.float32) / self._fps
        for k, curve in enumerate(self._curves):
            if not self._angle_checks[k].isChecked():
                curve.setData([], [])
            else:
                curve.setData(t_axis, self._angles[:, p, k], connect="finite")

    def _refresh_2d_preview(
        self, p2d_left: str | None = None, p2d_right: str | None = None
    ) -> None:
        self._preview_2d.set_data(
            self._video_left or None,
            self._video_right or None,
            p2d_left,
            p2d_right,
        )

    # =========================================================================
    # Statistics table helpers
    # =========================================================================

    def _refresh_full_stats(self) -> None:
        n = len(self._defs())
        if self._angles is None:
            for k in range(n):
                self._fill_table_row(self._full_table, k, ["—"] * 7)
            return
        p = 0  # single person
        for k in range(n):
            stats = compute_extended_stats(self._angles, k, p, fps=self._fps)
            if stats is None:
                cells = ["—"] * 7
            else:
                cells = [
                    _fmt(stats.min_deg),
                    _fmt(stats.max_deg),
                    _fmt(stats.mean_deg),
                    _fmt(stats.std_deg),
                    _fmt(stats.cv_pct),
                    _fmt(stats.rom_deg),
                    _fmt(stats.nan_pct),
                ]
            self._fill_table_row(self._full_table, k, cells)
            self._set_row_enabled(self._full_table, k, self._angle_checks[k].isChecked())

    def _refresh_asymmetry_tab(self) -> None:
        if self._angles is None:
            for r in range(len(self._pairs())):
                self._fill_table_row(self._asym_table, r, ["—"] * 3)
            return
        p = 0  # single person
        for row_idx, (l_idx, r_idx, _name) in enumerate(self._pairs()):
            l_stats = compute_extended_stats(self._angles, l_idx, p, fps=self._fps)
            r_stats = compute_extended_stats(self._angles, r_idx, p, fps=self._fps)
            if l_stats is None or r_stats is None:
                cells = ["—"] * 3
            else:
                si_mean = compute_symmetry_index(l_stats.mean_deg, r_stats.mean_deg)
                si_rom = compute_symmetry_index(l_stats.rom_deg, r_stats.rom_deg)
                si_vel = compute_symmetry_index(l_stats.peak_vel_deg_s, r_stats.peak_vel_deg_s)
                cells = [_fmt(si_mean), _fmt(si_rom), _fmt(si_vel)]
            self._fill_table_row(self._asym_table, row_idx, cells)

    def _clear_segment_stats(self) -> None:
        for k in range(len(self._defs())):
            self._fill_table_row(self._seg_table, k, ["—"] * 7)

    @staticmethod
    def _fill_table_row(table: QTableWidget, row: int, cells: list[str]) -> None:
        for c, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            table.setItem(row, c, item)

    @staticmethod
    def _set_row_enabled(table: QTableWidget, row: int, enabled: bool) -> None:
        colour = QColor(180, 180, 180) if enabled else QColor(90, 90, 90)
        for c in range(table.columnCount()):
            item = table.item(row, c)
            if item is not None:
                item.setForeground(colour)

    def _set_status(self, msg: str) -> None:
        self._status_lbl.setText(msg)
