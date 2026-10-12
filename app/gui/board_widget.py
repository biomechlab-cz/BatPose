"""Reusable calibration-board editor with a board library (shared by Calibration + Capture).

The widget edits one ``board_cfg`` (the dict ``make_detector`` takes) and lets the user
pick a saved lab board from the library folder, save the current board to a file, or
load any board file.  The last board used is remembered per widget instance.
"""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.calib import board_library

ARUCO_DICTS = ["DICT_4X4_50", "DICT_4X4_100", "DICT_5X5_50", "DICT_6X6_250"]

DEFAULT_BOARD = {
    "type": "charuco",
    "squares_x": 5,
    "squares_y": 7,
    "square_size": 0.04,
    "marker_size": 0.024,
    "dictionary": "DICT_6X6_250",
}

_CUSTOM = "Custom"
_LIBRARY_DIR_KEY = "boards/library_dir"


def app_settings() -> QSettings:
    """Settings store for board preferences (patched to a temp file in tests)."""
    return QSettings("BatPose", "BatPose")


def library_dir() -> Path:
    raw = app_settings().value(_LIBRARY_DIR_KEY, "")
    return Path(str(raw)) if raw else board_library.default_library_dir()


def set_library_dir(path: str | Path) -> None:
    app_settings().setValue(_LIBRARY_DIR_KEY, str(path))


class _RefreshingCombo(QComboBox):
    """Combo that re-scans the library each time it opens (picks up new files)."""

    def __init__(self, on_popup, parent=None):
        super().__init__(parent)
        self._on_popup = on_popup

    def showPopup(self) -> None:  # noqa: N802
        self._on_popup()
        super().showPopup()


class BoardConfigWidget(QGroupBox):
    """Board type + parameters, with a library of saved board files.

    Signals:
        changed(): any parameter changed (including loading a board)
    """

    changed = Signal()

    def __init__(
        self,
        title: str = "Board",
        settings_key: str | None = None,
        default_cfg: dict | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(title, parent)
        self._settings_key = settings_key
        self._library_paths: dict[str, Path] = {}
        self._loading = False
        self._setup_ui()
        # Restore the remembered board before anything is saved, so the default
        # never overwrites it.
        self.set_board_cfg(self._last_board() or default_cfg or DEFAULT_BOARD)
        self.refresh_library()

    # ── UI ───────────────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        lib_row = QHBoxLayout()
        lib_row.addWidget(QLabel("Saved board:"))
        self._library_combo = _RefreshingCombo(self.refresh_library)
        self._library_combo.setToolTip("Boards saved in the library folder")
        self._library_combo.activated.connect(self._on_library_selected)
        lib_row.addWidget(self._library_combo, stretch=1)
        layout.addLayout(lib_row)

        btn_row = QHBoxLayout()
        self._save_btn = QPushButton("Save as…")
        self._save_btn.setToolTip("Save this board to a file (default: the library folder)")
        self._save_btn.clicked.connect(self._on_save_as)
        self._load_btn = QPushButton("Load file…")
        self._load_btn.setToolTip("Load a board file (or the board of a calibration.yml)")
        self._load_btn.clicked.connect(self._on_load_file)
        self._folder_btn = QPushButton("Library folder…")
        self._folder_btn.clicked.connect(self._on_choose_folder)
        for b in (self._save_btn, self._load_btn, self._folder_btn):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        type_row = QHBoxLayout()
        type_row.addWidget(QLabel("Board type:"))
        self._board_combo = QComboBox()
        self._board_combo.addItems(["ChArUco (recommended)", "Chessboard"])
        self._board_combo.currentIndexChanged.connect(self._on_type_changed)
        type_row.addWidget(self._board_combo)
        layout.addLayout(type_row)

        self._board_stack = QStackedWidget()

        charuco = QWidget()
        cform = QFormLayout(charuco)
        self._sq_x = QSpinBox()
        self._sq_x.setRange(3, 20)
        self._sq_y = QSpinBox()
        self._sq_y.setRange(3, 20)
        self._sq_size = self._metre_spin()
        self._mk_size = self._metre_spin()
        self._aruco_dict = QComboBox()
        self._aruco_dict.addItems(ARUCO_DICTS)
        cform.addRow("Squares X:", self._sq_x)
        cform.addRow("Squares Y:", self._sq_y)
        cform.addRow("Square size:", self._sq_size)
        cform.addRow("Marker size:", self._mk_size)
        cform.addRow("ArUco dict:", self._aruco_dict)
        self._board_stack.addWidget(charuco)

        chess = QWidget()
        chform = QFormLayout(chess)
        self._chess_cols = QSpinBox()
        self._chess_cols.setRange(3, 20)
        self._chess_cols.setToolTip(
            "Number of inner (non-border) corner columns.\n"
            "A 9-column printed board has 8 inner corners."
        )
        self._chess_rows = QSpinBox()
        self._chess_rows.setRange(3, 20)
        self._chess_rows.setToolTip(
            "Number of inner (non-border) corner rows.\nA 7-row printed board has 6 inner corners."
        )
        self._chess_sq_size = self._metre_spin()
        chform.addRow("Columns (inner):", self._chess_cols)
        chform.addRow("Rows (inner):", self._chess_rows)
        chform.addRow("Square size:", self._chess_sq_size)
        self._board_stack.addWidget(chess)
        layout.addWidget(self._board_stack)

        for sig in (
            self._sq_x.valueChanged,
            self._sq_y.valueChanged,
            self._sq_size.valueChanged,
            self._mk_size.valueChanged,
            self._aruco_dict.currentIndexChanged,
            self._chess_cols.valueChanged,
            self._chess_rows.valueChanged,
            self._chess_sq_size.valueChanged,
        ):
            sig.connect(self._on_param_changed)

    @staticmethod
    def _metre_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.001, 1.0)
        spin.setDecimals(4)  # before setValue → no rounding to 2 dp
        spin.setSingleStep(0.001)
        spin.setSuffix(" m")
        return spin

    # ── Board config ─────────────────────────────────────────────────

    def board_cfg(self) -> dict:
        if self._board_combo.currentIndex() == 0:
            return {
                "type": "charuco",
                "squares_x": self._sq_x.value(),
                "squares_y": self._sq_y.value(),
                "square_size": self._sq_size.value(),
                "marker_size": self._mk_size.value(),
                "dictionary": self._aruco_dict.currentText(),
            }
        return {
            "type": "checkerboard",
            "cols": self._chess_cols.value(),
            "rows": self._chess_rows.value(),
            "square_size": self._chess_sq_size.value(),
        }

    def set_board_cfg(self, cfg: dict) -> None:
        """Show *cfg* in the editor (emits ``changed`` once)."""
        cfg = board_library.board_cfg_only(cfg)
        self._loading = True
        try:
            if cfg["type"] == "checkerboard":
                self._board_combo.setCurrentIndex(1)
                self._chess_cols.setValue(int(cfg.get("cols", 9)))
                self._chess_rows.setValue(int(cfg.get("rows", 6)))
                self._chess_sq_size.setValue(float(cfg.get("square_size", 0.025)))
            else:
                self._board_combo.setCurrentIndex(0)
                self._sq_x.setValue(int(cfg.get("squares_x", 5)))
                self._sq_y.setValue(int(cfg.get("squares_y", 7)))
                self._sq_size.setValue(float(cfg.get("square_size", 0.04)))
                self._mk_size.setValue(float(cfg.get("marker_size", 0.024)))
                dictionary = str(cfg.get("dictionary", "DICT_4X4_50"))
                if self._aruco_dict.findText(dictionary) < 0:
                    self._aruco_dict.addItem(dictionary)
                self._aruco_dict.setCurrentText(dictionary)
        finally:
            self._loading = False
        self._on_param_changed()

    def _on_type_changed(self, idx: int) -> None:
        self._board_stack.setCurrentIndex(idx)
        self._on_param_changed()

    def _on_param_changed(self, *_args) -> None:
        if self._loading:
            return
        self._sync_library_selection()
        self._save_last()
        self.changed.emit()

    # ── Library ──────────────────────────────────────────────────────

    def refresh_library(self) -> None:
        boards = board_library.list_boards(library_dir())
        self._library_paths = {name: path for name, path in boards}
        current = self._library_combo.currentText()
        self._library_combo.blockSignals(True)
        self._library_combo.clear()
        self._library_combo.addItem(_CUSTOM)
        for name, _ in boards:
            self._library_combo.addItem(name)
        idx = self._library_combo.findText(current)
        self._library_combo.setCurrentIndex(max(0, idx))
        self._library_combo.blockSignals(False)
        self._sync_library_selection()

    def _sync_library_selection(self) -> None:
        """Select the library entry matching the current parameters, else 'Custom'."""
        cfg = self.board_cfg()
        match = _CUSTOM
        for name, path in self._library_paths.items():
            try:
                if _same_board(board_library.load_board(path)[1], cfg):
                    match = name
                    break
            except (ValueError, OSError):
                continue
        self._library_combo.blockSignals(True)
        self._library_combo.setCurrentIndex(max(0, self._library_combo.findText(match)))
        self._library_combo.blockSignals(False)

    def _on_library_selected(self, idx: int) -> None:
        name = self._library_combo.itemText(idx)
        path = self._library_paths.get(name)
        if path is None:
            return
        self.load_file(path)

    def load_file(self, path: str | Path) -> bool:
        try:
            _name, cfg = board_library.load_board(path)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Cannot load board", str(exc))
            return False
        self.set_board_cfg(cfg)
        return True

    def save_to(self, path: str | Path, name: str | None = None) -> Path:
        """Save the current board to *path*; return the written path."""
        path = Path(path)
        written = board_library.save_board(path, self.board_cfg(), name or path.stem)
        self.refresh_library()
        return written

    def _on_save_as(self) -> None:
        cfg = self.board_cfg()
        suggested = library_dir() / f"{board_library.safe_filename(_default_name(cfg))}.yml"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save board", str(suggested), "Board files (*.yml *.yaml)"
        )
        if not path:
            return
        try:
            self.save_to(path, Path(path).stem.replace("_", " "))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Cannot save board", str(exc))

    def _on_load_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load board", str(library_dir()), "Board / calibration files (*.yml *.yaml)"
        )
        if path:
            self.load_file(path)

    def _on_choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Board library folder", str(library_dir()))
        if path:
            set_library_dir(path)
            self.refresh_library()

    # ── Last-used board ──────────────────────────────────────────────

    def _save_last(self) -> None:
        if self._settings_key:
            app_settings().setValue(self._settings_key, json.dumps(self.board_cfg()))

    def _last_board(self) -> dict | None:
        if not self._settings_key:
            return None
        raw = app_settings().value(self._settings_key, "")
        if not raw:
            return None
        try:
            cfg = board_library.board_cfg_only(json.loads(str(raw)))
            board_library.make_detector(cfg)
        except Exception:
            return None  # stale / invalid entry — fall back to the default
        return cfg


def _same_board(a: dict, b: dict) -> bool:
    a, b = board_library.board_cfg_only(a), board_library.board_cfg_only(b)
    if a.keys() != b.keys():
        return False
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, float) or isinstance(vb, float):
            if abs(float(va) - float(vb)) > 1e-6:
                return False
        elif va != vb:
            return False
    return True


def _default_name(cfg: dict) -> str:
    mm = round(float(cfg.get("square_size", 0)) * 1000)
    if cfg.get("type") == "checkerboard":
        return f"Checkerboard {cfg['cols']}x{cfg['rows']} {mm}mm"
    return f"ChArUco {cfg['squares_x']}x{cfg['squares_y']} {mm}mm"
