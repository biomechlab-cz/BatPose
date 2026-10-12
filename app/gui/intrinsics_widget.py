"""Choose between calibrating intrinsics or reusing saved ones (shared widget).

Used by the offline Calibration tab and the Capture tab's live calibration.  Reusing
intrinsics solves only the extrinsics; the saved calibration.yml is still complete.

Intrinsics belong to a physical camera + lens, so the preferred store is the
**camera library**: one file per camera serial (``~/.config/BatPose/intrinsics``).
"Save to library" files the current calibration's cameras under their serials;
"Reuse from camera library" picks each camera's entry by the serials now connected,
so swapping the cameras between left and right just works.  A single
intrinsics.yml / calibration.yml file can still be used instead.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app.calib.intrinsics import (
    describe,
    lens_family,
    load_intrinsics,
    load_library_intrinsics,
    save_camera_intrinsics,
    save_intrinsics,
)

#: lens family → index into workers.LENS_MODELS / the lens combo boxes
LENS_INDEX = {"standard": 0, "wide-angle": 1, "fisheye": 2}

SerialProvider = Callable[[], tuple[str | None, str | None]]


class IntrinsicsSourceWidget(QGroupBox):
    """Signals:
    lens_locked(int): lens-combo index the reused intrinsics require, or -1 when unlocked
    """

    lens_locked = Signal(int)

    def __init__(
        self,
        calibration_provider: Callable[[], str | None] | None = None,
        serial_provider: SerialProvider | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__("Intrinsics", parent)
        self._calibration_provider = calibration_provider
        self._serial_provider = serial_provider
        self._loaded: dict | None = None  # from a file
        self._library: dict | None = None  # from the camera library
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        self._calibrate_radio = QRadioButton("Calibrate from this footage")
        self._calibrate_radio.setChecked(True)
        self._library_radio = QRadioButton("Reuse from camera library (by serial)")
        self._library_radio.setToolTip(
            "Each camera's lens / focal calibration is stored under its serial number.\n"
            "Only the camera-to-camera pose is solved."
        )
        self._reuse_radio = QRadioButton("Reuse from a file (extrinsics only)")
        self._reuse_radio.setToolTip("Accepts an intrinsics.yml or any calibration.yml.")
        for radio in (self._calibrate_radio, self._library_radio, self._reuse_radio):
            radio.toggled.connect(self._on_mode_changed)
            layout.addWidget(radio)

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

        btns = QHBoxLayout()
        self._save_library_btn = QPushButton("Save intrinsics to library")
        self._save_library_btn.setToolTip(
            "Store the current calibration's intrinsics under each camera's serial number"
        )
        self._save_library_btn.clicked.connect(self._on_save_library)
        self._export_btn = QPushButton("Export to file…")
        self._export_btn.setToolTip("Save the intrinsics of the current calibration to a file")
        self._export_btn.clicked.connect(self._on_export)
        btns.addWidget(self._save_library_btn)
        btns.addWidget(self._export_btn)
        layout.addLayout(btns)
        self._on_mode_changed()

    # ── Public API ───────────────────────────────────────────────────

    def intrinsics_path(self):
        """What to reuse: a file path, ``("library", serial_l, serial_r)``, or None
        when intrinsics should be calibrated."""
        if self._reuse_radio.isChecked() and self._loaded is not None:
            return self._loaded["source"]
        if self._library_radio.isChecked() and self._library is not None:
            s = self._library["serials"]
            return ("library", s["left"], s["right"])
        return None

    def is_ready(self) -> bool:
        """False when a reuse option is selected but nothing valid is loaded."""
        if self._reuse_radio.isChecked():
            return self._loaded is not None
        if self._library_radio.isChecked():
            return self._library is not None
        return True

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

    def set_library_mode(self) -> None:
        self._library_radio.setChecked(True)

    def refresh_library(self) -> None:
        """Re-resolve the library entries for the current serials (e.g. cameras changed)."""
        self._library = None
        if not self._library_radio.isChecked():
            return
        left, right = self._serials()
        if not left or not right:
            self._info.setText(
                "<span style='color:#e74c3c'>Camera serials unknown — connect the cameras "
                "(live) or use recordings with a _sync.json (offline).</span>"
            )
            self._emit_lock()
            return
        try:
            self._library = load_library_intrinsics(left, right)
        except (ValueError, OSError) as exc:
            self._info.setText(f"<span style='color:#e74c3c'>{exc}</span>")
        else:
            self._info.setText(f"Library: left {left}, right {right} — {describe(self._library)}")
        self._emit_lock()

    def refresh_export(self) -> None:
        has_calib = self._current_calibration() is not None
        self._export_btn.setEnabled(has_calib)
        self._save_library_btn.setEnabled(has_calib)

    # ── Internals ────────────────────────────────────────────────────

    def _serials(self) -> tuple[str | None, str | None]:
        if self._serial_provider is None:
            return None, None
        try:
            return self._serial_provider()
        except Exception:
            return None, None

    def _current_calibration(self) -> str | None:
        path = self._calibration_provider() if self._calibration_provider else None
        return path if path and Path(path).is_file() else None

    def _on_mode_changed(self, *_args) -> None:
        reuse = self._reuse_radio.isChecked()
        self._path_edit.setEnabled(reuse)
        self._browse_btn.setEnabled(reuse)
        if self._library_radio.isChecked():
            self.refresh_library()
        elif reuse:
            self._info.setText(describe(self._loaded) if self._loaded else "")
        else:
            self._info.setText("")
        self._emit_lock()
        self.refresh_export()

    def _active(self) -> dict | None:
        if self._reuse_radio.isChecked():
            return self._loaded
        if self._library_radio.isChecked():
            return self._library
        return None

    def _emit_lock(self) -> None:
        active = self._active()
        if active is not None:
            family = lens_family(active["lens_model"], active["D1"])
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

    def _load_current_calibration(self) -> dict | None:
        src = self._current_calibration()
        if src is None:
            return None
        from app.calib.stereo import load_calibration

        return load_calibration(src)

    def _on_save_library(self) -> None:
        try:
            calib = self._load_current_calibration()
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot read calibration", str(exc))
            return
        if calib is None:
            return
        serials = dict(calib.get("camera_serials") or {})
        live_left, live_right = self._serials()
        for side, live in (("left", live_left), ("right", live_right)):
            if not serials.get(side):
                serials[side] = live
            if not serials.get(side):
                text, ok = QInputDialog.getText(
                    self,
                    "Camera serial",
                    f"Serial number of the {side} camera in this calibration:",
                )
                if not ok or not text.strip():
                    return
                serials[side] = text.strip()
        try:
            written = save_camera_intrinsics(calib, serials)
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot save intrinsics", str(exc))
            return
        self._info.setText(
            "Saved to library: "
            + ", ".join(f"{p.stem}" for p in written)
            + f" ({written[0].parent})"
        )
        if self._library_radio.isChecked():
            self.refresh_library()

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
            calib = self._load_current_calibration()
            written = save_intrinsics(path, calib)
        except (ValueError, OSError, KeyError) as exc:
            QMessageBox.warning(self, "Cannot export intrinsics", str(exc))
            return
        self._info.setText(f"Exported intrinsics to {written.name}")
