"""Live frame setup: camera crop (sensor ROI), detection masks and MediaPipe ROI.

Opened from the Capture tab on a pair of **full-sensor** snapshots, so every
rectangle is drawn in full-sensor pixels — the coordinate system calibrations use.
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
)

from app.capture.preprocess import CameraPreprocess, PreprocessSettings

from .preprocess_tab import _CameraPanel


class FrameSetupDialog(QDialog):
    """Edit both cameras' crop / masks / MediaPipe ROI on full-sensor snapshots."""

    def __init__(
        self,
        settings: PreprocessSettings,
        frame_left: np.ndarray,
        frame_right: np.ndarray,
        hardware_sync: bool = False,
        crop_only: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Frame setup — camera crop & masks")
        self.resize(1300, 760)
        self._settings = settings
        self._hardware_sync = hardware_sync
        self._mirroring = False

        root = QVBoxLayout(self)
        hint = QLabel(
            "<b>Camera crop</b> (blue) makes the cameras send fewer pixels: less USB "
            "bandwidth and CPU, and fewer rows allow a higher frame rate. "
            "<b>Masks</b> only hide areas from detection (recordings keep every pixel). "
            "Everything is bypassed automatically for calibration and for setting the origin."
        )
        hint.setWordWrap(True)
        root.addWidget(hint)

        panels = QHBoxLayout()
        self._left = _CameraPanel("left", still=True)
        self._right = _CameraPanel("right", still=True)
        self._left.set_config(settings.left)
        self._right.set_config(settings.right)
        self._left.set_image(frame_left)
        self._right.set_image(frame_right)
        if crop_only:
            self._left.set_crop_only()
            self._right.set_crop_only()
            self.setWindowTitle("Camera crop")
            hint.setText(
                "Draw the <b>camera crop</b> (blue): the cameras send only these pixels — "
                "less USB bandwidth and CPU, and fewer rows allow a higher frame rate. "
                "Minimum 256×256 px. It is bypassed automatically for calibration and for "
                "setting the origin. Detection masks and the MediaPipe ROI are edited in "
                "the Preprocessing tab."
            )
        self._left.changed.connect(lambda: self._on_panel_changed(self._left, self._right))
        self._right.changed.connect(lambda: self._on_panel_changed(self._right, self._left))
        panels.addWidget(self._left)
        panels.addWidget(self._right)
        root.addLayout(panels, stretch=1)

        self._same_height = QCheckBox("Same row count (crop height) for both cameras")
        self._same_height.setToolTip(
            "Copy the crop height (number of rows) to the other camera when one changes.\n"
            "With hardware sync the secondary camera is triggered by the primary, so a\n"
            "taller crop on the secondary may not keep up with the primary's frame rate."
        )
        self._same_height.toggled.connect(self._on_same_height_toggled)
        opts = QHBoxLayout()
        opts.addWidget(self._same_height)
        self._live_check = QCheckBox("Live view")
        self._live_check.setChecked(True)
        self._live_check.setToolTip(
            "Show the cameras live while you edit (full sensor).  Untick to freeze\n"
            "the current frame."
        )
        opts.addWidget(self._live_check)
        opts.addStretch()
        root.addLayout(opts)
        self._last_update = 0.0
        self._warning = QLabel("")
        self._warning.setWordWrap(True)
        self._warning.setStyleSheet("color: #e67e22;")
        root.addWidget(self._warning)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._update_warning()

    # ── Live frames ──────────────────────────────────────────────────

    #: live view refresh limit (each frame is a full-sensor image per camera)
    LIVE_INTERVAL_S = 0.12

    def update_frames(self, frame_left: np.ndarray, frame_right: np.ndarray) -> bool:
        """Show new full-sensor frames (live view); False when skipped."""
        if not self._live_check.isChecked():
            return False
        now = time.monotonic()
        if now - self._last_update < self.LIVE_INTERVAL_S:
            return False
        self._last_update = now
        if frame_left is not None:
            self._left.update_frame(frame_left)
        if frame_right is not None:
            self._right.update_frame(frame_right)
        return True

    # ── Behaviour ────────────────────────────────────────────────────

    @staticmethod
    def _rows(panel: _CameraPanel) -> int | None:
        """Crop height in rows (None = full sensor)."""
        roi = panel.config.sensor_roi
        return roi[3] if roi is not None else None

    def _on_panel_changed(self, src: _CameraPanel, dst: _CameraPanel) -> None:
        if self._mirroring or not self._same_height.isChecked():
            self._update_warning()
            return
        src_roi = src.config.sensor_roi
        dst_roi = dst.config.sensor_roi
        size = dst._frame_size()
        if size is None:
            return
        w_full, h_full = size
        if src_roi is None:
            new = None
        elif dst_roi is None:
            new = (0, src_roi[1], w_full, src_roi[3])
        else:
            h = src_roi[3]
            new = (dst_roi[0], min(dst_roi[1], h_full - h), dst_roi[2], h)
        self._mirroring = True
        try:
            dst.set_sensor_roi(new)
        finally:
            self._mirroring = False
        self._update_warning()

    def _on_same_height_toggled(self, checked: bool) -> None:
        """Ticking it syncs the right camera to the left one right away."""
        if checked:
            src, dst = (
                (self._left, self._right)
                if self._left.config.sensor_roi is not None
                else (self._right, self._left)
            )
            self._on_panel_changed(src, dst)
        self._update_warning()

    def _update_warning(self, *_args) -> None:
        rows = (self._rows(self._left), self._rows(self._right))
        if self._hardware_sync and rows[0] != rows[1]:
            fmt = ["full" if r is None else f"{r} rows" for r in rows]
            self._warning.setText(
                f"⚠ The crops have different heights (left {fmt[0]}, right {fmt[1]}). "
                "With hardware sync the secondary camera may not keep up with the "
                "primary's trigger rate and miss frames."
            )
        else:
            self._warning.setText("")

    # ── Result ───────────────────────────────────────────────────────

    def result_settings(self) -> PreprocessSettings:
        """The edited settings (other project settings unchanged)."""
        return replace(
            self._settings,
            left=self._panel_config(self._left),
            right=self._panel_config(self._right),
        )

    @staticmethod
    def _panel_config(panel: _CameraPanel) -> CameraPreprocess:
        return panel.config
