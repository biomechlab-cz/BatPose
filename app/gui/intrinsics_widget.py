"""Choose between calibrating intrinsics or reusing them from a file (shared widget).

Used by the offline Calibration tab and the Capture tab's live calibration.  When the
user reuses intrinsics, only the extrinsics are solved; the saved calibration.yml is
still complete.  "Export intrinsics…" writes the intrinsics of an existing calibration
to a standalone intrinsics.yml.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.calib.intrinsics import describe, lens_family, load_intrinsics, save_intrinsics

#: lens family → index into workers.LENS_MODELS / the lens combo boxes
LENS_INDEX = {"standard": 0, "wide-angle": 1, "fisheye": 2}


class IntrinsicsSourceWidget(QGroupBox):
    """Signals:
    lens_locked(int): lens-combo index the reused file requires, or -1 when unlocked
    """

    lens_locked = Signal(int)

    def __init__(
        self,
        calibration_provider: Callable[[], str | None] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__("Intrinsics", parent)
        self._calibration_provider = calibration_provider
        self._loaded: dict | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        self._calibrate_radio = QRadioButton("Calibrate from this footage")
        self._calibrate_radio.setChecked(True)
        self._reuse_radio = QRadioButton("Reuse saved intrinsics (extrinsics only)")
        self._reuse_radio.setToolTip(
            "Keep each camera's lens/focal calibration from an earlier run and solve only\n"
            "the camera-to-camera pose.  Accepts an intrinsics.yml or any calibration.yml."
        )
        self._calibrate_radio.toggled.connect(self._on_mode_changed)
        layout.addWidget(self._calibrate_radio)
        layout.addWidget(self._reuse_radio)

        row = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("intrinsics.yml or calibration.yml…")
        self._path_edit.editingFinished.connect(lambda: self.set_path(self._path_edit.text()))
        self._browse_btn = QPushButton("Browse…")
        self._browse_btn.clicked.connect(self._on_browse)
        row.addWidget(self._path_edit)
        row.addWidget(self._browse_btn)
        layout.addLayout(row)

        self._info = QLabel("")
        self._info.setWordWrap(True)
        self._info.setStyleSheet("color: #888; font-size: 10px;")
        layout.addWidget(self._info)

        self._export_btn = QPushButton("Export intrinsics…")
        self._export_btn.setToolTip("Save the intrinsics of the current calibration to a file")
        self._export_btn.clicked.connect(self._on_export)
        layout.addWidget(self._export_btn)
        self._on_mode_changed()

    # ── Public API ───────────────────────────────────────────────────

    def intrinsics_path(self) -> str | None:
        """Path to reuse, or None when intrinsics should be calibrated."""
        if self._reuse_radio.isChecked() and self._loaded is not None:
            return self._loaded["source"]
        return None

    def is_ready(self) -> bool:
        """False when 'reuse' is selected but no valid file is loaded."""
        return self._calibrate_radio.isChecked() or self._loaded is not None

    def set_path(self, path: str) -> bool:
        path = path.strip()
        self._path_edit.setText(path)
        if not path:
            self._loaded = None
            self._info.setText("")
            self._emit_lock()
            return False
        try:
            self._loaded = load_intrinsics(path)
        except (ValueError, OSError) as exc:
            self._loaded = None
            self._info.setText(f"<span style='color:#e74c3c'>{exc}</span>")
            self._emit_lock()
            return False
        self._info.setText(describe(self._loaded))
        self._emit_lock()
        return True

    def set_reuse(self, reuse: bool) -> None:
        (self._reuse_radio if reuse else self._calibrate_radio).setChecked(True)

    def refresh_export(self) -> None:
        self._export_btn.setEnabled(self._current_calibration() is not None)

    # ── Internals ────────────────────────────────────────────────────

    def _current_calibration(self) -> str | None:
        path = self._calibration_provider() if self._calibration_provider else None
        return path if path and Path(path).is_file() else None

    def _on_mode_changed(self, *_args) -> None:
        reuse = self._reuse_radio.isChecked()
        self._path_edit.setEnabled(reuse)
        self._browse_btn.setEnabled(reuse)
        self._emit_lock()
        self.refresh_export()

    def _emit_lock(self) -> None:
        if self._reuse_radio.isChecked() and self._loaded is not None:
            family = lens_family(self._loaded["lens_model"], self._loaded["D1"])
            self.lens_locked.emit(LENS_INDEX[family])
        else:
            self.lens_locked.emit(-1)

    def _on_browse(self) -> None:
        start = self._path_edit.text() or (self._current_calibration() or "")
        path, _ = QFileDialog.getOpenFileName(
            self, "Intrinsics source", start, "Calibration / intrinsics (*.yml *.yaml)"
        )
        if path:
            self.set_path(path)

    def _on_export(self) -> None:
        src = self._current_calibration()
        if src is None:
            return
        suggested = str(Path(src).with_name("intrinsics.yml"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Export intrinsics", suggested, "YAML (*.yml *.yaml)"
        )
        if not path:
            return
        try:
            from app.calib.stereo import load_calibration

            calib = load_calibration(src)
            written = save_intrinsics(path, calib)
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot export intrinsics", str(exc))
            return
        self._info.setText(f"Exported intrinsics to {written.name}")
