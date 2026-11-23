"""Camera placement panel (Live Capture tab → "📐 Camera placement").

Guides the user to put each camera back where it was: the live views show the
detected boards (solid) and where the origin / reference board must appear from the
target camera pose (dashed ghost); the panel prints how to move each camera.

Targets: the calibration's own placement (its world frame), another calibration, a
saved ``placement.yml`` or a "look at the origin" pose (azimuth / tilt / distance).
The maths lives in :mod:`app.calib.placement` / :mod:`app.calib.placement_live`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from concurrent.futures import Executor
from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.calib import placement as pl

from . import board_widget
from .board_widget import BoardConfigWidget
from .project_paths import ProjectPaths

TARGET_CALIB = 0  # this calibration's placement
TARGET_OTHER_CALIB = 1
TARGET_PLACEMENT = 2
TARGET_LOOK_AT = 3

_LABEL_QSS = "font-size: 14px; padding: 6px; border-radius: 4px; background:#1a1a1a;"


def _board_text(cfg: dict | None) -> str:
    if not cfg:
        return "—"
    from app.calib.coordinate_system import board_squares

    sx, sy, ss = board_squares(cfg)
    kind = "ChArUco" if cfg.get("type", "charuco") == "charuco" else "chessboard"
    extra = f", {cfg.get('dictionary', '')}" if kind == "ChArUco" else ""
    return f"{kind} {sx}×{sy} squares, {ss * 1000:.0f} mm{extra}"


#: (column title, tooltip) of the readout tables
READOUT_COLUMNS = [
    (
        "Azimuth °",
        "Direction of the camera around the board's normal, seen from the board\n"
        "centre (0° = along the board's long side).",
    ),
    ("Elevation °", "Angle of the camera above the board plane, seen from the board centre."),
    ("Distance m", "Camera to board centre."),
    ("Height m", "Camera's distance from the board plane (height above a floor board)."),
    (
        "Tilt °",
        "How far the view direction points into the board plane (down, for a\nfloor board).",
    ),
    (
        "Roll °",
        "Rotation about the view direction relative to the board plane (0 = image\n"
        "x axis parallel to the board).",
    ),
    (
        "Aim off °",
        "Angle between the view direction and the direction to the board centre\n"
        "(0 = board centre in the middle of the image).",
    ),
]


def readout_cells(r: dict | None) -> list[str]:
    """Cell texts of one table row ("—" when the board is not detected)."""
    if not r:
        return ["—"] * len(READOUT_COLUMNS)
    d = r["distance_m"]
    el = math.degrees(math.asin(max(-1.0, min(1.0, r["height_m"] / d)))) if d > 0 else 0.0
    return [
        f"{r['azimuth_deg']:.1f}",
        f"{el:.1f}",
        f"{d:.3f}",
        f"{r['height_m']:.3f}",
        f"{r['tilt_deg']:.1f}",
        f"{r['roll_deg']:.1f}",
        f"{r['aim_off_deg']:.1f}",
    ]


def _readout_table() -> QTableWidget:
    t = QTableWidget(2, len(READOUT_COLUMNS))
    t.setVerticalHeaderLabels(["Left", "Right"])
    for c, (title, tip) in enumerate(READOUT_COLUMNS):
        item = QTableWidgetItem(title)
        item.setToolTip(tip)
        t.setHorizontalHeaderItem(c, item)
        for r in range(2):
            t.setItem(r, c, QTableWidgetItem("—"))
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    t.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    h = t.horizontalHeader().sizeHint().height() + 2 * t.verticalHeader().defaultSectionSize()
    t.setFixedHeight(h + 6)
    return t


class PlacementPanel(QGroupBox):
    """Bottom panel of the Capture tab in camera-placement mode."""

    MIN_INTERVAL_S = 0.2
    COORDSYS_FRAMES = 12
    #: (calibration path, world frame dict) after "Set origin here" saved it
    world_frame_saved = Signal(str, object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__("📐  Camera placement", parent)
        self._project_dir: str | None = None
        #: () -> default calibration path (Capture tab's calibration fields)
        self.calib_provider: Callable[[], str] = lambda: ""
        #: () -> origin board when the calibration does not record one
        self.board_provider: Callable[[], dict | None] = lambda: None
        self._calib: dict | None = None
        self._calib_path = ""
        self._origin_cfg: dict | None = None
        self._origin_src = ""
        self._tracker = None
        self._future = None
        self._last_submit = 0.0
        self._last = None  # last PlacementFrame
        self._executor: Executor | None = None
        self._target_note = ""
        self._origin_pairs: list | None = None  # frames collected for "Set origin here"
        self._origin_future = None
        self._setup_ui()

    # ── UI ─────────────────────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        s = board_widget.app_settings()
        cols = QHBoxLayout(self)

        # Column 1: calibration, target, boards
        left = QVBoxLayout()
        calib_box = QGroupBox("Calibration (intrinsics) and target")
        form = QFormLayout(calib_box)
        row = QHBoxLayout()
        self._calib_edit = QLineEdit()
        self._calib_edit.setPlaceholderText("calibration.yml")
        self._calib_edit.editingFinished.connect(self.reload)
        browse = QPushButton("…")
        browse.setFixedWidth(30)
        browse.clicked.connect(self._on_browse_calib)
        row.addWidget(self._calib_edit, 1)
        row.addWidget(browse)
        form.addRow("Calibration:", row)

        self._target_combo = QComboBox()
        self._target_combo.addItems(
            [
                "This calibration's placement",
                "Another calibration…",
                "Saved placement file…",
                "Look at the origin",
            ]
        )
        self._target_combo.setToolTip(
            "Where the cameras should be:\n"
            "• This calibration: where they were when it was made (needs its world\n"
            "  frame — 'Set coordinate system'); without one, only right vs left.\n"
            "• Another calibration / a saved placement: an earlier session.\n"
            "• Look at the origin: a pose from azimuth, tilt and distance."
        )
        form.addRow("Target:", self._target_combo)
        row = QHBoxLayout()
        self._target_edit = QLineEdit()
        self._target_edit.editingFinished.connect(self._apply_target)
        self._target_browse = QPushButton("…")
        self._target_browse.setFixedWidth(30)
        self._target_browse.clicked.connect(self._on_browse_target)
        row.addWidget(self._target_edit, 1)
        row.addWidget(self._target_browse)
        self._target_file_row = QWidget()
        self._target_file_row.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Target file:", self._target_file_row)

        self._look_box = QWidget()
        grid = QGridLayout(self._look_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.addWidget(QLabel(""), 0, 0)
        for c, name in enumerate(("Azimuth °", "Tilt °", "Distance m"), start=1):
            grid.addWidget(QLabel(name), 0, c)
        self._look_spins: dict[str, list[QDoubleSpinBox]] = {}
        defaults = {"left": (-120.0, 30.0, 3.0), "right": (-60.0, 30.0, 3.0)}
        for r, side in enumerate(("left", "right"), start=1):
            grid.addWidget(QLabel(side.capitalize()), r, 0)
            spins = []
            for c, (lo, hi, step, dec) in enumerate(
                ((-180, 180, 1, 1), (0, 89.9, 0.5, 1), (0.2, 20, 0.05, 2)), start=1
            ):
                sp = QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setSingleStep(step)
                sp.setDecimals(dec)
                sp.setValue(float(s.value(f"placement/look_{side}_{c}", defaults[side][c - 1])))
                sp.valueChanged.connect(self._on_look_changed)
                grid.addWidget(sp, r, c)
                spins.append(sp)
            self._look_spins[side] = spins
        grid.addWidget(QLabel("Aim height m"), 3, 0, 1, 2)
        self._aim_spin = QDoubleSpinBox()
        self._aim_spin.setRange(0.0, 3.0)
        self._aim_spin.setSingleStep(0.05)
        self._aim_spin.setValue(float(s.value("placement/aim_height", 1.0)))
        self._aim_spin.setToolTip("Height above the origin the cameras aim at (e.g. hip height)")
        self._aim_spin.valueChanged.connect(self._on_look_changed)
        grid.addWidget(self._aim_spin, 3, 2)
        self._use_current_btn = QPushButton("Fill from cameras")
        self._use_current_btn.setToolTip(
            "Set each camera's azimuth / tilt / distance to where it is now (seen from\n"
            "the origin), so you can save this as the target or adjust it (e.g. tilt +5°)."
        )
        self._use_current_btn.clicked.connect(self._on_use_current)
        grid.addWidget(self._use_current_btn, 3, 3)
        form.addRow(self._look_box)

        self._origin_label = QLabel("—")
        self._origin_label.setWordWrap(True)
        form.addRow("Origin board:", self._origin_label)
        tol = QHBoxLayout()
        self._tol_cm = QDoubleSpinBox()
        self._tol_cm.setRange(0.1, 20.0)
        self._tol_cm.setSingleStep(0.1)
        self._tol_cm.setSuffix(" cm")
        self._tol_cm.setValue(float(s.value("placement/tol_cm", 1.0)))
        self._tol_deg = QDoubleSpinBox()
        self._tol_deg.setRange(0.1, 10.0)
        self._tol_deg.setSingleStep(0.1)
        self._tol_deg.setSuffix(" °")
        self._tol_deg.setValue(float(s.value("placement/tol_deg", 0.5)))
        for sp in (self._tol_cm, self._tol_deg):
            sp.valueChanged.connect(self._save_settings)
        tol.addWidget(self._tol_cm)
        tol.addWidget(self._tol_deg)
        tol.addStretch()
        form.addRow("In place within:", tol)
        left.addWidget(calib_box)

        ref_box = QGroupBox("Reference board (optional)")
        ref_v = QVBoxLayout(ref_box)
        self._ref_check = QCheckBox("Use a reference board")
        self._ref_check.setToolTip(
            "A second board placed anywhere both cameras see it well (e.g. standing\n"
            "up behind the floor board).  Anchor it once while a camera also sees\n"
            "the floor board; then it guides the cameras on its own.  It must not\n"
            "move after anchoring.  Without an anchor it still checks right vs left.\n"
            "Use a different ArUco dictionary than the origin board."
        )
        self._ref_check.setChecked(s.value("placement/use_ref", False) in (True, "true"))
        self._ref_check.toggled.connect(self._on_ref_toggled)
        ref_v.addWidget(self._ref_check)
        self._ref_board = BoardConfigWidget(
            "Reference board", settings_key="capture/placement_ref_board"
        )
        self._ref_board.changed.connect(self._on_ref_board_changed)
        ref_v.addWidget(self._ref_board)
        row = QHBoxLayout()
        self._anchor_btn = QPushButton("Anchor reference board")
        self._anchor_btn.setToolTip(
            "Hold still while one camera sees both the floor board and the reference board"
        )
        self._anchor_btn.clicked.connect(self._on_anchor)
        row.addWidget(self._anchor_btn)
        self._anchor_label = QLabel("not anchored")
        self._anchor_label.setWordWrap(True)
        row.addWidget(self._anchor_label, 1)
        ref_v.addLayout(row)
        left.addWidget(ref_box)
        left.addStretch()
        cols.addLayout(left, 2)

        # Column 2: guidance
        guide = QGroupBox("Guidance")
        gv = QVBoxLayout(guide)
        self._side_labels: dict[str, QLabel] = {}
        for side in ("left", "right"):
            lab = QLabel(f"{side.capitalize()}: —")
            lab.setWordWrap(True)
            lab.setStyleSheet(_LABEL_QSS + "color:#aaa;")
            gv.addWidget(lab)
            self._side_labels[side] = lab
        self._stereo_label = QLabel("Right vs left: —")
        self._stereo_label.setWordWrap(True)
        self._stereo_label.setStyleSheet(_LABEL_QSS + "color:#aaa;")
        gv.addWidget(self._stereo_label)
        self._ro_tables: dict[str, QTableWidget] = {}
        self._ro_boxes: dict[str, QGroupBox] = {}
        for key, title in (
            ("origin", "Relative to the origin board (as seen now)"),
            ("ref", "Relative to the reference board (as seen now)"),
        ):
            box = QGroupBox(title)
            bv = QVBoxLayout(box)
            bv.setContentsMargins(4, 4, 4, 4)
            table = _readout_table()
            bv.addWidget(table)
            gv.addWidget(box)
            self._ro_tables[key] = table
            self._ro_boxes[key] = box
        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet("color:#e67e22;")
        gv.addWidget(self._status)
        row = QHBoxLayout()
        self._save_btn = QPushButton("Save current placement…")
        self._save_btn.setToolTip(
            "Average about a second of camera poses and save them as a placement file,\n"
            "to use as the target in a later session."
        )
        self._save_btn.clicked.connect(self._on_save)
        row.addWidget(self._save_btn)
        self._set_origin_btn = QPushButton("Set origin here (save to calibration)")
        self._set_origin_btn.setToolTip(
            "The origin board, where it lies now, becomes the world origin in the\n"
            "calibration file (like Calibration Mode → Set coordinate system).\n"
            "The 3D reconstruction and the guide's targets use it."
        )
        self._set_origin_btn.clicked.connect(self._on_set_origin)
        row.addWidget(self._set_origin_btn)
        row.addStretch()
        gv.addLayout(row)
        gv.addStretch()
        cols.addWidget(guide, 3)

        self._target_combo.setCurrentIndex(int(s.value("placement/target", TARGET_CALIB)))
        self._target_edit.setText(str(s.value("placement/target_file", "")))
        self._target_combo.currentIndexChanged.connect(self._on_target_kind)
        self._update_target_widgets()
        self._ref_board.setVisible(self._ref_check.isChecked())
        self._ro_boxes["ref"].setVisible(self._ref_check.isChecked())
        self._update_anchor_widgets()

    # ── settings / widgets ─────────────────────────────────────────────────

    def _save_settings(self) -> None:
        s = board_widget.app_settings()
        s.setValue("placement/target", self._target_combo.currentIndex())
        s.setValue("placement/target_file", self._target_edit.text().strip())
        s.setValue("placement/tol_cm", self._tol_cm.value())
        s.setValue("placement/tol_deg", self._tol_deg.value())
        s.setValue("placement/use_ref", self._ref_check.isChecked())
        s.setValue("placement/aim_height", self._aim_spin.value())
        for side, spins in self._look_spins.items():
            for c, sp in enumerate(spins, start=1):
                s.setValue(f"placement/look_{side}_{c}", sp.value())

    def _update_target_widgets(self) -> None:
        kind = self._target_combo.currentIndex()
        self._target_file_row.setVisible(kind in (TARGET_OTHER_CALIB, TARGET_PLACEMENT))
        self._look_box.setVisible(kind == TARGET_LOOK_AT)

    def _update_anchor_widgets(self) -> None:
        on = self._ref_check.isChecked()
        self._anchor_btn.setEnabled(on and self._tracker is not None)
        tr = self._tracker
        if not on:
            self._anchor_label.setText("")
        elif tr is not None and tr.T_world_ref is not None:
            self._anchor_label.setText("✓ " + tr.anchor_info)
        elif tr is not None and tr.anchoring:
            self._anchor_label.setText("anchoring…")
        else:
            self._anchor_label.setText("not anchored (right vs left check only)")

    @property
    def tolerance(self) -> tuple[float, float]:
        return self._tol_cm.value() / 100.0, self._tol_deg.value()

    def set_project_dir(self, path: str | None) -> None:
        self._project_dir = path
        if self._target_combo.currentIndex() == TARGET_PLACEMENT and path:
            self._target_edit.setText(ProjectPaths(path).placement)

    @property
    def tracker(self):
        return self._tracker

    @property
    def last_frame(self):
        return self._last

    # ── activation ─────────────────────────────────────────────────────────

    def activate(self, executor: Executor | None = None) -> str:
        """Load the calibration and start tracking; returns an error ("" when OK)."""
        self._executor = executor
        if not self._calib_edit.text().strip():
            self._calib_edit.setText(self.calib_provider() or "")
        return self.reload()

    def deactivate(self) -> None:
        self._tracker = None
        self._future = None
        self._last = None
        self._origin_pairs = None
        self._origin_future = None
        self._set_origin_btn.setEnabled(True)

    def reload(self) -> str:
        """(Re)build the tracker from the calibration, boards and target."""
        from app.calib.placement_live import PlacementTracker
        from app.calib.stereo import load_calibration

        self._tracker = None
        self._last = None
        self._future = None
        path = self._calib_edit.text().strip()
        if not path or not Path(path).is_file():
            return self._fail(
                "No calibration: the guide needs the cameras' intrinsics. Calibrate first, "
                "or pick a calibration.yml."
            )
        try:
            calib = load_calibration(path)
        except Exception as exc:
            return self._fail(f"Cannot read the calibration: {exc}")
        self._calib, self._calib_path = calib, path
        origin, src = self._origin_board(calib)
        self._origin_cfg, self._origin_src = origin, src
        self._origin_label.setText(f"{_board_text(origin)} ({src})" if origin else "—")
        if origin is None:
            return self._fail("No origin board: set the board in Calibration Mode.")
        ref = self._ref_board.board_cfg() if self._ref_check.isChecked() else None
        warn = ""
        conflict = pl.board_conflict(origin, ref)
        if conflict == "identical":
            warn = (
                "Both boards have the same dictionary and squares: the guide cannot tell "
                "them apart. Use boards with different square counts or dictionaries."
            )
            ref = None
        elif conflict == "same_dictionary":
            warn = (
                "Same dictionary: the boards are told apart by their layout (square "
                "counts) — keep them from touching in the image."
            )
        try:
            self._tracker = PlacementTracker(calib, origin, ref, executor=self._executor)
        except Exception as exc:
            return self._fail(f"Board config error: {exc}")
        note = self._apply_target()
        self._status.setText(" ".join(m for m in (warn, note) if m))
        self._update_anchor_widgets()
        return ""

    def _fail(self, msg: str) -> str:
        self._status.setText(msg)
        self._update_anchor_widgets()
        return msg

    def _origin_board(self, calib: dict) -> tuple[dict | None, str]:
        kind = self._target_combo.currentIndex()
        if kind == TARGET_PLACEMENT:
            try:
                data = pl.load_placement(self._target_edit.text().strip())
                if data.get("origin_board_cfg"):
                    return data["origin_board_cfg"], "from the placement file"
            except Exception:
                pass
        wf = calib.get("world_frame") or {}
        if wf.get("board_cfg"):
            return dict(wf["board_cfg"]), "from the calibration's world frame"
        cfg = self.board_provider()
        if cfg:
            return cfg, "from the Calibration Mode board settings"
        if calib.get("board_cfg"):
            return dict(calib["board_cfg"]), "the calibration board"
        return None, ""

    # ── targets ────────────────────────────────────────────────────────────

    def _apply_target(self) -> str:
        """Give the tracker the chosen target; returns a note for the status line."""
        self._save_settings()
        tr = self._tracker
        if tr is None or self._calib is None:
            return ""
        kind = self._target_combo.currentIndex()
        note = ""
        t1 = t2 = rel = None
        try:
            if kind == TARGET_CALIB:
                t1, t2, rel, note = self._targets_of_calibration(self._calib)
            elif kind == TARGET_OTHER_CALIB:
                from app.calib.stereo import load_calibration

                t1, t2, rel, note = self._targets_of_calibration(
                    load_calibration(self._target_edit.text().strip())
                )
            elif kind == TARGET_PLACEMENT:
                data = pl.load_placement(self._target_edit.text().strip())
                t1, t2, rel = data["T_world_cam1"], data["T_world_cam2"], data["T_cam2_cam1"]
            else:
                t1, t2 = self._look_at_targets()
        except Exception as exc:
            note = f"Target not available: {exc}"
        tr.set_targets(t1, t2, rel)
        self._target_note = note
        return note

    @staticmethod
    def _targets_of_calibration(calib: dict):
        rel = pl.stereo_from_calibration(calib)
        if not calib.get("world_frame"):
            return (
                None,
                None,
                rel,
                "That calibration has no world frame: only right vs left is checked "
                "(Calibration Mode → Set coordinate system adds one).",
            )
        t1, t2 = pl.targets_from_calibration(calib)
        return t1, t2, rel, ""

    def _look_at_targets(self):
        aim = self._aim_spin.value()
        out = []
        for side in ("left", "right"):
            az, el, d = (sp.value() for sp in self._look_spins[side])
            out.append(pl.look_at_pose(az, el, d, aim))
        return out[0], out[1]

    def _on_target_kind(self, _i: int) -> None:
        kind = self._target_combo.currentIndex()
        if kind == TARGET_PLACEMENT and self._project_dir and not self._target_edit.text():
            self._target_edit.setText(ProjectPaths(self._project_dir).placement)
        self._update_target_widgets()
        self._save_settings()
        if self._tracker is not None:
            self.reload()  # the origin board may come from the placement file

    def _on_look_changed(self, *_a) -> None:
        if self._target_combo.currentIndex() == TARGET_LOOK_AT:
            self._apply_target()
        else:
            self._save_settings()

    def _on_use_current(self) -> None:
        tr = self._tracker
        if tr is None:
            return
        aim = self._aim_spin.value()
        for side in ("left", "right"):
            T = tr.current(side)
            if T is None:
                continue
            p = pl.look_at_params(T, aim)
            for sp, key in zip(
                self._look_spins[side], ("azimuth_deg", "elevation_deg", "distance_m")
            ):
                sp.blockSignals(True)
                sp.setValue(p[key])
                sp.blockSignals(False)
        self._on_look_changed()

    def _on_browse_calib(self) -> None:
        start = self._calib_edit.text().strip() or (self._project_dir or "")
        path, _ = QFileDialog.getOpenFileName(self, "Calibration", start, "YAML (*.yml *.yaml)")
        if path:
            self._calib_edit.setText(path)
            self.reload()

    def _on_browse_target(self) -> None:
        start = self._target_edit.text().strip() or (self._project_dir or "")
        path, _ = QFileDialog.getOpenFileName(self, "Target", start, "YAML (*.yml *.yaml)")
        if path:
            self._target_edit.setText(path)
            self.reload()

    # ── reference board ────────────────────────────────────────────────────

    def _on_ref_toggled(self, on: bool) -> None:
        self._ref_board.setVisible(on)
        self._ro_boxes["ref"].setVisible(on)
        self._save_settings()
        if self._tracker is not None:
            self.reload()
        self._update_anchor_widgets()

    def _on_ref_board_changed(self, *_a) -> None:
        if self._tracker is not None and self._ref_check.isChecked():
            self.reload()  # a new board needs a new anchor

    def _on_anchor(self) -> None:
        if self._tracker is not None:
            self._tracker.start_anchor()
            self._update_anchor_widgets()

    # ── save ───────────────────────────────────────────────────────────────

    def _on_save(self) -> None:
        if self._tracker is None:
            return
        self._tracker.start_capture()
        self._save_btn.setEnabled(False)
        self._save_btn.setText("Measuring…")

    def _ask_save_path(self) -> str:
        default = (
            ProjectPaths(self._project_dir).placement if self._project_dir else "placement.yml"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Save camera placement", default, "Placement (*.yml)"
        )
        return path

    def _finish_save(self, captured: dict) -> None:
        self._save_btn.setEnabled(True)
        self._save_btn.setText("Save current placement…")
        t1, t2 = captured.get("left"), captured.get("right")
        if t1 is None and t2 is None:
            self._status.setText(
                "Could not save: neither camera located (origin board or anchored reference board needed)."
            )
            return
        path = self._ask_save_path()
        if not path:
            return
        tr = self._tracker
        rel = None
        if t1 is None or t2 is None:
            rel = tr.T_c2_c1_target if tr is not None else None
        pl.save_placement(
            path,
            t1,
            t2,
            T_cam2_cam1=rel,
            origin_board_cfg=self._origin_cfg,
            ref_board_cfg=tr.ref_cfg if tr is not None else None,
            T_world_ref=tr.T_world_ref if tr is not None else None,
            camera_serials=(self._calib or {}).get("camera_serials"),
            source=self._calib_path,
        )
        missing = [n for n, T in (("left", t1), ("right", t2)) if T is None]
        msg = f"Saved {Path(path).name}"
        if missing:
            msg += f" (the {missing[0]} camera was not located — it has no target)"
        self._status.setText(msg)

    # ── set origin (world frame → calibration.yml) ─────────────────────────

    def _confirm_set_origin(self) -> bool:
        note = ""
        if self._target_combo.currentIndex() == TARGET_CALIB:
            note = (
                "<br><br>The target is this calibration's placement, so it becomes where "
                "the cameras are now."
            )
        ans = QMessageBox.question(
            self,
            "Set origin here?",
            "Make the origin board, where it lies now, the world origin of "
            f"<b>{Path(self._calib_path).name}</b>?{note}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def _on_set_origin(self) -> None:
        if self._tracker is None or self._origin_pairs is not None:
            return
        if not self._confirm_set_origin():
            return
        self._origin_pairs = []
        self._set_origin_btn.setEnabled(False)
        self._status.setText(f"Analysing the origin board over {self.COORDSYS_FRAMES} frames…")

    def _origin_step(self, frame_l, frame_r, pool) -> None:
        """Collect frames for a pending "Set origin here", run the job, apply it."""
        if self._origin_future is not None and self._origin_future.done():
            fut, self._origin_future = self._origin_future, None
            try:
                res = fut.result()
            except Exception as exc:
                res = {"wf": None, "error": str(exc)}
            self._finish_set_origin(res)
        if self._origin_pairs is None or pool is None:
            return
        self._origin_pairs.append((frame_l.copy(), frame_r.copy()))
        if len(self._origin_pairs) < self.COORDSYS_FRAMES:
            return
        from app.calib.coordinate_system import board_squares, estimate_world_frame

        pairs, self._origin_pairs = self._origin_pairs, None
        sx, sy, ss = board_squares(self._origin_cfg)
        try:
            self._origin_future = pool.submit(
                estimate_world_frame,
                self._tracker.origin_detector(),
                pairs,
                self._calib,
                sx,
                sy,
                ss,
                self._tracker.fisheye,
            )
        except RuntimeError:
            self._finish_set_origin({"wf": None, "error": "detection pool is closed"})

    def _finish_set_origin(self, res: dict) -> None:
        from app.calib.stereo import update_world_frame

        self._set_origin_btn.setEnabled(True)
        wf = res.get("wf")
        if wf is None:
            self._status.setText(
                f"Could not set the origin: {res['error']}"
                if res.get("error")
                else "Could not set the origin: the origin board was not detected. Keep the "
                "whole board in view of at least one camera."
            )
            return
        wf = {**wf, "board_cfg": dict(self._origin_cfg)}
        path = self._calib_path
        update_world_frame(path, wf)
        self.reload()
        self._status.setText(
            f"✓ Origin set at the board centre ({res.get('detail', '')}); saved to "
            f"{Path(path).name}."
        )
        self.world_frame_saved.emit(path, wf)

    # ── per frame ──────────────────────────────────────────────────────────

    def on_frame(self, frame_l: np.ndarray, frame_r: np.ndarray, pool) -> tuple:
        """Collect / submit tracking on *pool* and return the two annotated frames."""
        from app.calib.placement_live import draw_side

        tr = self._tracker
        if tr is None:
            return frame_l, frame_r
        self._origin_step(frame_l, frame_r, pool)
        if self._future is not None and self._future.done():
            try:
                self._last = self._future.result()
                self._show(self._last)
            except Exception as exc:
                self._status.setText(f"Tracking error: {exc}")
            finally:
                self._future = None
        now = time.monotonic()
        if (
            self._future is None
            and pool is not None
            and now - self._last_submit >= self.MIN_INTERVAL_S
        ):
            self._last_submit = now
            try:
                self._future = pool.submit(tr.update, frame_l.copy(), frame_r.copy())
            except RuntimeError:
                self._future = None
        fr = self._last
        if fr is None:
            return frame_l, frame_r
        tol_m, tol_deg = self.tolerance
        has_t = {s: tr.targets[s] is not None for s in ("left", "right")}
        return (
            draw_side(frame_l, fr.left, "L", tol_m, tol_deg, has_t["left"]),
            draw_side(frame_r, fr.right, "R", tol_m, tol_deg, has_t["right"]),
        )

    def _show(self, fr) -> None:
        tol_m, tol_deg = self.tolerance
        tr = self._tracker
        for side in ("left", "right"):
            st = fr.side(side)
            lab = self._side_labels[side]
            name = side.capitalize()
            if st.T_world_cam is None:
                hint = "origin board not seen"
                if tr is not None and tr.ref_cfg:
                    hint += ", reference board " + (
                        "not seen" if tr.T_world_ref is not None else "not anchored"
                    )
                lab.setText(f"{name}: {hint}")
                color = "#e67e22"
            elif st.delta is None:
                lab.setText(f"{name}: located — no target")
                color = "#aaa"
            elif st.delta.ok(tol_m, tol_deg):
                lab.setText(
                    f"{name}: ✓ in place ({st.delta.distance_m * 100:.1f} cm, {st.delta.angle_deg:.2f}°)"
                )
                color = "#2ecc71"
            else:
                lab.setText(f"{name}: {st.delta.guidance(tol_m, tol_deg)}")
                color = "#e67e22"
            lab.setStyleSheet(_LABEL_QSS + f"color:{color};")
            row = 0 if side == "left" else 1
            for key, ro in (("origin", st.ro_origin), ("ref", st.ro_ref)):
                table = self._ro_tables[key]
                for c, text in enumerate(readout_cells(ro)):
                    table.item(row, c).setText(text)
        if fr.stereo is None:
            self._stereo_label.setText("Right vs left: — (both cameras must see the same board)")
            self._stereo_label.setStyleSheet(_LABEL_QSS + "color:#aaa;")
        else:
            d = fr.stereo
            ok = d.ok(tol_m, tol_deg)
            txt = (
                f"Right vs left ({fr.stereo_board} board): Δ {d.distance_m * 100:.1f} cm, "
                f"{d.angle_deg:.2f}°"
            )
            if not ok:
                txt += f" — right camera: {d.guidance(tol_m, tol_deg)}"
            self._stereo_label.setText(txt)
            self._stereo_label.setStyleSheet(
                _LABEL_QSS + ("color:#2ecc71;" if ok else "color:#e67e22;")
            )
        if fr.anchor_done or fr.anchor_progress is not None:
            self._update_anchor_widgets()
            if fr.anchor_progress is not None and not fr.anchor_done:
                n, need = fr.anchor_progress
                self._anchor_label.setText(f"anchoring… {n}/{need} views with both boards")
        if fr.captured is not None:
            self._finish_save(fr.captured)
