"""Calibration tab: import stereo videos, configure board, run calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.capture.preprocess import PreprocessSettings

from .board_widget import BoardConfigWidget
from .error_dialog import show_worker_error
from .intrinsics_widget import IntrinsicsSourceWidget
from .layout_state import remember_splitter
from .project_paths import ProjectPaths
from .workers import CalibWorker, OriginWorker


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int = 320) -> QPixmap:
    """Convert a BGR numpy frame to a scaled QPixmap (preserving aspect ratio)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    # Use rgb.tobytes() so QImage owns a stable copy independent of the numpy array lifetime.
    qimg = QImage(rgb.tobytes(), w, h, ch * w, QImage.Format.Format_RGB888)
    pix = QPixmap.fromImage(qimg)
    if w > max_w:
        pix = pix.scaledToWidth(max_w, Qt.TransformationMode.SmoothTransformation)
    return pix


def _video_meta_str(path: str) -> str:
    """Return a short string with video metadata, or an error hint."""
    try:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return "Cannot open file"
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        dur = n / fps if fps > 0 else 0
        return f"{w}×{h}  {fps:.1f} fps  {dur:.1f} s"
    except Exception:
        return "?"


class CalibTab(QWidget):
    """
    Calibration tab widget.

    Signals:
        calibration_saved(str): emitted with path when calibration.yml is saved
    """

    calibration_saved = Signal(str)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._worker: CalibWorker | None = None
        self._origin_worker: OriginWorker | None = None
        self._project_dir: str | None = None
        # Black-out masks from the Preprocessing tab (applied to board detection).
        self._preprocess = PreprocessSettings()
        self._setup_ui()

    def set_project_dir(self, path: str) -> None:
        self._project_dir = path
        self._update_out_path()

    def set_preprocess(self, settings: PreprocessSettings) -> None:
        """Receive the project's preprocessing settings (masks / MediaPipe ROI)."""
        self._preprocess = settings

    def _serials_dict(self) -> dict | None:
        left, right = self._video_serials()
        return {"left": left, "right": right} if left and right else None

    def video_paths(self) -> tuple[str, str]:
        """Current (left, right) calibration video paths; empty strings when unset."""
        return self._left_edit.text().strip(), self._right_edit.text().strip()

    def _setup_ui(self) -> None:
        root = QHBoxLayout(self)

        # ── Left: controls ───────────────────────────────────────────
        ctrl_panel = QWidget()
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFrameShape(QFrame.Shape.NoFrame)
        ctrl_scroll.setMinimumWidth(300)
        ctrl_scroll.setWidget(ctrl_panel)

        # Video inputs
        vid_group = QGroupBox("Source Videos")
        vid_form = QFormLayout(vid_group)

        self._left_edit = QLineEdit()
        self._left_edit.setPlaceholderText("left camera video…")
        self._left_edit.textChanged.connect(self._validate_inputs)
        btn_left = QPushButton("Browse…")
        btn_left.clicked.connect(lambda: self._browse_video(self._left_edit))
        self._left_status = QLabel("✗")
        self._left_status.setFixedWidth(16)
        self._left_meta = QLabel("")
        self._left_meta.setStyleSheet("color: #888; font-size: 10px;")
        row_l = QHBoxLayout()
        row_l.addWidget(self._left_edit)
        row_l.addWidget(btn_left)
        row_l.addWidget(self._left_status)
        vid_form.addRow("Left video:", row_l)
        vid_form.addRow("", self._left_meta)

        self._right_edit = QLineEdit()
        self._right_edit.setPlaceholderText("right camera video…")
        self._right_edit.textChanged.connect(self._validate_inputs)
        btn_right = QPushButton("Browse…")
        btn_right.clicked.connect(lambda: self._browse_video(self._right_edit))
        self._right_status = QLabel("✗")
        self._right_status.setFixedWidth(16)
        self._right_meta = QLabel("")
        self._right_meta.setStyleSheet("color: #888; font-size: 10px;")
        row_r = QHBoxLayout()
        row_r.addWidget(self._right_edit)
        row_r.addWidget(btn_right)
        row_r.addWidget(self._right_status)
        vid_form.addRow("Right video:", row_r)
        vid_form.addRow("", self._right_meta)

        ctrl_layout.addWidget(vid_group)

        # Board configuration (shared widget with the board library)
        self._board = BoardConfigWidget(
            "Board Configuration", settings_key="calibration/last_board"
        )
        ctrl_layout.addWidget(self._board)

        # Lens / distortion model — must match the physical lens or the saved
        # calibration silently poisons reconstruction (a fisheye rig calibrated
        # as pinhole undistorts to garbage rays).
        lens_group = QGroupBox("Lens")
        lens_row = QHBoxLayout(lens_group)
        lens_row.addWidget(QLabel("Model:"))
        self._lens_combo = QComboBox()
        self._lens_combo.addItems(
            [
                "Standard  (normal lenses)",
                "Wide-angle  (rational model)",
                "Fisheye  (≥ 150° FOV)",
            ]
        )
        self._lens_combo.setToolTip(
            "Standard — 5 distortion coefficients, best for lenses with ≤ 90° FOV.\n"
            "Wide-angle — 8 coefficients (rational model), use for 90–150° FOV.\n"
            "Fisheye — OpenCV fisheye model (θ-based), use for > 150° FOV.\n\n"
            "If RMS > 1.5 px your lens is probably wider than the selected model allows."
        )
        self._lens_combo.setCurrentIndex(2)  # default Fisheye (the deployed rig)
        lens_row.addWidget(self._lens_combo)
        ctrl_layout.addWidget(lens_group)

        # Intrinsics: calibrate, or reuse a saved file and solve extrinsics only
        self._intrinsics = IntrinsicsSourceWidget(
            calibration_provider=self._current_output_path,
            serial_provider=self._video_serials,
        )
        self._intrinsics.lens_locked.connect(self._on_lens_locked)
        ctrl_layout.addWidget(self._intrinsics)

        # Frame selection options
        frame_group = QGroupBox("Frame Selection")
        fform = QFormLayout(frame_group)
        self._max_frames = QSpinBox()
        self._max_frames.setRange(10, 200)
        self._max_frames.setValue(60)
        self._sample_every = QSpinBox()
        self._sample_every.setRange(1, 30)
        self._sample_every.setValue(5)
        fform.addRow("Max frames:", self._max_frames)
        fform.addRow("Sample every:", self._sample_every)
        ctrl_layout.addWidget(frame_group)

        # Output
        out_group = QGroupBox("Output")
        oform = QFormLayout(out_group)
        self._out_edit = QLineEdit("calibration.yml")
        self._out_edit.textChanged.connect(self._validate_inputs)
        self._out_edit.textChanged.connect(lambda _t: self._intrinsics.refresh_export())
        btn_out = QPushButton("…")
        btn_out.setFixedWidth(30)
        btn_out.clicked.connect(self._browse_output)
        row_out = QHBoxLayout()
        row_out.addWidget(self._out_edit)
        row_out.addWidget(btn_out)
        oform.addRow("Save to:", row_out)
        ctrl_layout.addWidget(out_group)

        # World origin from recorded video (offline alternative to the live
        # "Set coordinate system" in the Capture tab).
        origin_group = QGroupBox("World origin (optional)")
        origin_v = QVBoxLayout(origin_group)
        origin_hint = QLabel(
            "Lay a board flat on the floor, record it, and set the origin from that "
            "footage: centre of the board, X along its long side, Z up."
        )
        origin_hint.setWordWrap(True)
        origin_hint.setStyleSheet("color: #888; font-size: 10px;")
        origin_v.addWidget(origin_hint)
        self._origin_other_videos = QCheckBox("Use other videos than the calibration videos")
        origin_v.addWidget(self._origin_other_videos)
        self._origin_videos = QWidget()
        ov_form = QFormLayout(self._origin_videos)
        ov_form.setContentsMargins(0, 0, 0, 0)
        self._origin_left_edit = QLineEdit()
        self._origin_left_edit.setPlaceholderText("left floor-board video…")
        self._origin_right_edit = QLineEdit()
        self._origin_right_edit.setPlaceholderText("right floor-board video…")
        for label, edit in (("Left:", self._origin_left_edit), ("Right:", self._origin_right_edit)):
            row = QHBoxLayout()
            row.addWidget(edit)
            btn = QPushButton("…")
            btn.setFixedWidth(30)
            btn.clicked.connect(lambda _c=False, e=edit: self._browse_video(e))
            row.addWidget(btn)
            ov_form.addRow(label, row)
            edit.textChanged.connect(self._update_origin_button)
        self._origin_videos.setVisible(False)
        self._origin_other_videos.toggled.connect(self._origin_videos.setVisible)
        self._origin_other_videos.toggled.connect(self._update_origin_button)
        origin_v.addWidget(self._origin_videos)
        start_row = QHBoxLayout()
        start_row.addWidget(QLabel("Start at:"))
        self._origin_start = QDoubleSpinBox()
        self._origin_start.setRange(0.0, 36000.0)
        self._origin_start.setDecimals(1)
        self._origin_start.setSuffix(" s")
        self._origin_start.setToolTip("Time in the video where the board lies still on the floor")
        start_row.addWidget(self._origin_start)
        start_row.addStretch()
        origin_v.addLayout(start_row)
        self._origin_board_check = QCheckBox("Use a different board for the origin")
        self._origin_board = BoardConfigWidget(
            "Origin board", settings_key="calibration/last_origin_board"
        )
        self._origin_board.setVisible(False)
        self._origin_board_check.toggled.connect(self._origin_board.setVisible)
        origin_v.addWidget(self._origin_board_check)
        origin_v.addWidget(self._origin_board)
        self._origin_btn = QPushButton("Set origin from video")
        self._origin_btn.setEnabled(False)
        self._origin_btn.clicked.connect(self._on_set_origin)
        origin_v.addWidget(self._origin_btn)
        ctrl_layout.addWidget(origin_group)
        self._out_edit.textChanged.connect(self._update_origin_button)
        self._left_edit.textChanged.connect(self._update_origin_button)
        self._right_edit.textChanged.connect(self._update_origin_button)

        ctrl_layout.addStretch()

        # Run / Cancel
        btn_row = QHBoxLayout()
        self._run_btn = QPushButton("Run Calibration")
        self._run_btn.setEnabled(False)
        self._run_btn.setToolTip("Select left video, right video, and output path to enable.")
        self._run_btn.clicked.connect(self._on_run)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._run_btn)
        btn_row.addWidget(self._cancel_btn)
        ctrl_layout.addLayout(btn_row)

        # Progress
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        ctrl_layout.addWidget(self._progress_bar)

        main_split = QSplitter(Qt.Orientation.Horizontal)
        main_split.addWidget(ctrl_scroll)
        root.addWidget(main_split)

        # ── Right: results log + frame preview ───────────────────────
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Frame preview (shows left/right side-by-side when board is detected)
        preview_group = QGroupBox("Live Frame Preview")
        preview_layout = QHBoxLayout(preview_group)
        self._preview_left = QLabel("No frame yet")
        self._preview_left.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_left.setMinimumWidth(240)
        self._preview_left.setStyleSheet("background:#1a1a1a; color:#888;")
        self._preview_right = QLabel("No frame yet")
        self._preview_right.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_right.setMinimumWidth(240)
        self._preview_right.setStyleSheet("background:#1a1a1a; color:#888;")
        preview_layout.addWidget(self._preview_left)
        preview_layout.addWidget(self._preview_right)
        right_split = QSplitter(Qt.Orientation.Vertical)
        right_split.addWidget(preview_group)

        log_group = QGroupBox("Results")
        log_layout = QVBoxLayout(log_group)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setFontFamily("monospace")
        log_layout.addWidget(self._log)
        right_split.addWidget(log_group)
        right_split.setStretchFactor(1, 1)
        right_layout.addWidget(right_split, 1)
        remember_splitter(right_split, "calib/right")

        main_split.addWidget(right_panel)
        main_split.setStretchFactor(0, 0)
        main_split.setStretchFactor(1, 1)
        main_split.setSizes([360, 1000])
        remember_splitter(main_split, "calib/main")

    def _validate_inputs(self) -> None:
        """Enable Run button only when all required paths are non-empty and exist."""
        left = self._left_edit.text().strip()
        right = self._right_edit.text().strip()
        out = self._out_edit.text().strip()

        left_ok = bool(left) and Path(left).is_file()
        right_ok = bool(right) and Path(right).is_file()
        out_ok = bool(out)

        self._left_status.setText("✓" if left_ok else "✗")
        self._left_status.setStyleSheet("color: green;" if left_ok else "color: red;")
        self._right_status.setText("✓" if right_ok else "✗")
        self._right_status.setStyleSheet("color: green;" if right_ok else "color: red;")

        intr_ok = self._intrinsics.is_ready()
        all_ok = left_ok and right_ok and out_ok and intr_ok
        self._run_btn.setEnabled(all_ok)
        if all_ok:
            self._run_btn.setToolTip("")
        else:
            missing = []
            if not left_ok:
                missing.append("left video")
            if not right_ok:
                missing.append("right video")
            if not out_ok:
                missing.append("output path")
            if not intr_ok:
                missing.append("intrinsics file")
            self._run_btn.setToolTip(f"Still needed: {', '.join(missing)}")

    def _browse_video(self, edit: QLineEdit) -> None:
        start = ProjectPaths(self._project_dir).start_dir("capture")
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", start, "Videos (*.mp4 *.avi *.mov *.mkv *.wmv);;All (*)"
        )
        if path:
            edit.setText(path)
            # Show metadata for the selected video
            meta_label = self._left_meta if edit is self._left_edit else self._right_meta
            meta_label.setText(_video_meta_str(path))

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Calibration", self._out_edit.text(), "YAML (*.yml *.yaml)"
        )
        if path:
            # Strip doubled extension that Qt adds on some platforms (e.g. foo.yml.yml)
            p = Path(path)
            if p.suffix in (".yml", ".yaml") and Path(p.stem).suffix in (".yml", ".yaml"):
                path = str(p.with_suffix(""))
            self._out_edit.setText(path)

    def _update_out_path(self) -> None:
        if self._project_dir:
            default = str(Path(self._project_dir) / "calibration.yml")
            self._out_edit.setText(default)

    def _board_cfg(self) -> dict:
        return self._board.board_cfg()

    def _video_serials(self) -> tuple[str | None, str | None]:
        """Camera serials of the calibration videos (from their _sync.json), if known."""
        left, right = self.video_paths()
        if not left or not right:
            return None, None
        from app.capture.sync_log import load_recording_info

        info = load_recording_info(left, right) or {}
        return info.get("serial_left"), info.get("serial_right")

    def _current_output_path(self) -> str | None:
        edit = getattr(self, "_out_edit", None)  # created after the intrinsics widget
        return edit.text().strip() if edit is not None else None

    def _on_lens_locked(self, index: int) -> None:
        """Reused intrinsics fix the lens model; unlock when calibrating them."""
        if index >= 0:
            self._lens_combo.setCurrentIndex(index)
        self._lens_combo.setEnabled(index < 0)
        self._validate_inputs()

    def _on_run(self) -> None:
        left = self._left_edit.text().strip()
        right = self._right_edit.text().strip()
        out = self._out_edit.text().strip()

        if not left or not right:
            self._log_msg("Error: select both left and right videos first.")
            return

        self._log.clear()
        self._log_msg(f"Starting calibration…\nLeft:  {left}\nRight: {right}\nOutput: {out}\n")
        intrinsics_path = self._intrinsics.intrinsics_path()
        if intrinsics_path:
            self._log_msg(f"Reusing intrinsics from {intrinsics_path} (extrinsics only)\n")
        masks_l = self._preprocess.calibration_masks("left")
        masks_r = self._preprocess.calibration_masks("right")
        if masks_l or masks_r:
            self._log_msg(
                f"Masking board detection: {len(masks_l)} left / {len(masks_r)} right "
                "rectangle(s) (Preprocessing tab)\n"
            )
        self._run_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._progress_bar.setValue(0)

        self._worker = CalibWorker(
            video_left=left,
            video_right=right,
            board_cfg=self._board_cfg(),
            output_path=out,
            max_frames=self._max_frames.value(),
            sample_every=self._sample_every.value(),
            lens_model=self._lens_combo.currentIndex(),
            masks_left=masks_l,
            masks_right=masks_r,
            intrinsics_path=intrinsics_path,
            camera_serials=self._serials_dict(),
            pool_serials=self._intrinsics.pool_serials(),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.start()

    def _on_cancel(self) -> None:
        if self._worker:
            self._worker.cancel()
        self._cancel_btn.setEnabled(False)  # prevent repeated clicks
        self._log_msg("\nCancellation requested…")

    def _on_progress(self, pct: int, msg: str) -> None:
        self._progress_bar.setValue(pct)
        if msg:
            self._log_msg(msg)

    def _on_finished(self, result: object) -> None:
        self._worker = None  # clear stale reference
        self._validate_inputs()  # re-enable Run only if fields are still valid
        self._cancel_btn.setEnabled(False)

        if result is None:
            self._log_msg("\nCancelled.")
            return

        out_path = str(result)
        self._progress_bar.setValue(100)

        # Show quality metrics with color coding
        try:
            from app.calib.stereo import load_calibration

            calib = load_calibration(out_path)
            q = calib.get("quality", {})
            rms = q.get("rms", None)
            n_frames = q.get("n_frames_used", "?")

            # Compute stereo baseline from T vector
            import numpy as np

            T = calib.get("T", None)
            baseline_str = "?"
            if T is not None:
                baseline_m = float(np.linalg.norm(T))
                baseline_str = f"{baseline_m * 100:.1f} cm"

            # Color-code RMS
            if rms is not None:
                if rms < 0.5:
                    rms_rating = "Excellent"
                    rms_color = "#2ecc71"
                elif rms <= 1.5:
                    rms_rating = "Acceptable"
                    rms_color = "#3498db"
                else:
                    rms_rating = "Poor — consider recalibrating"
                    rms_color = "#e74c3c"
                rms_str = f"{rms:.4f} px"
            else:
                rms_str, rms_rating, rms_color = "?", "", "#888888"

            html = (
                f"<br><b>✓ Calibration saved:</b> {out_path}<br>"
                f"<table style='margin-top:6px;'>"
                f"<tr><td>RMS reprojection error</td>"
                f"<td><b>{rms_str}</b></td>"
                f"<td><span style='background:{rms_color};color:white;padding:1px 6px;"
                f"border-radius:3px;'>{rms_rating}</span></td></tr>"
                f"<tr><td>Frames used</td><td><b>{n_frames}</b></td><td></td></tr>"
                f"<tr><td>Stereo baseline</td><td><b>{baseline_str}</b></td><td></td></tr>"
                f"</table>"
            )
            if rms is not None and rms > 1.5:
                html += (
                    "<br><i>Tip: recalibrate with more board positions and better "
                    "coverage of image corners.</i>"
                )
            self._log.append(html)

            # Show blocking warning dialog if frame count is below recommended minimum
            if isinstance(n_frames, int) and n_frames < 20:
                QMessageBox.warning(
                    self,
                    "Low frame count — calibration may be unreliable",
                    f"Calibration was computed from only <b>{n_frames}</b> frame(s).\n\n"
                    "At least 20 frames with a detected board pattern are recommended "
                    "for a reliable result.\n\n"
                    "The output has been saved, but the calibration may be degenerate. "
                    "Consider recording a longer calibration video with more varied "
                    "board positions covering all corners of the image.",
                )
        except Exception as e:
            self._log_msg(f"\nSaved: {out_path} (could not load metrics: {e})")

        self._intrinsics.refresh_export()
        self._update_origin_button()
        self.calibration_saved.emit(out_path)

    def _on_error(self, msg: str) -> None:
        self._worker = None  # clear stale reference
        self._validate_inputs()
        self._cancel_btn.setEnabled(False)
        self._progress_bar.setValue(0)
        self._log_msg(f"\nError: {msg}")

        if "no valid paired frames" in msg.lower():
            board_type = "ChArUco" if self._board_cfg()["type"] == "charuco" else "Chessboard"
            QMessageBox.warning(
                self,
                "Calibration failed \u2014 no patterns detected",
                f"No {board_type} pattern was detected in any frame pair.\n\n"
                "Check the following:\n"
                "  \u2022 Board type matches your printed target (ChArUco vs Chessboard)\n"
                "  \u2022 Columns and Rows are inner corner counts, not total squares\n"
                "  \u2022 The board fills at least 30% of the frame in both cameras\n"
                "  \u2022 Lighting is even and there is no motion blur\n"
                "  \u2022 The board is visible simultaneously in BOTH cameras\n\n"
                "Tip: Try lowering 'Min coverage' in advanced settings, or "
                "move the board closer to both cameras.",
            )
            self._log_msg(
                "\n\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\n"
                "Calibration failed: 0 frames detected.\n\n"
                "Troubleshooting:\n"
                "  \u2022 Board type must match your printed target\n"
                "  \u2022 Columns/Rows are INNER corner counts\n"
                "  \u2022 Board must fill \u226530% of the frame\n"
                "  \u2022 Even lighting, no motion blur\n"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500"
                "\u2500\u2500\u2500\u2500\u2500\u2500"
            )
        else:
            show_worker_error(self, msg, context="Calibration")

    # ── World origin from video ──────────────────────────────────────

    def _origin_video_paths(self) -> tuple[str, str]:
        if self._origin_other_videos.isChecked():
            return self._origin_left_edit.text().strip(), self._origin_right_edit.text().strip()
        return self.video_paths()

    def _update_origin_button(self, *_args) -> None:
        left, right = self._origin_video_paths()
        calib = self._out_edit.text().strip()
        ready = (
            bool(left)
            and bool(right)
            and Path(left).is_file()
            and Path(right).is_file()
            and bool(calib)
            and Path(calib).is_file()
            and self._worker is None
            and self._origin_worker is None
        )
        self._origin_btn.setEnabled(ready)
        self._origin_btn.setToolTip(
            "" if ready else "Needs a saved calibration (Output) and both floor-board videos."
        )

    def _on_set_origin(self) -> None:
        left, right = self._origin_video_paths()
        calib = self._out_edit.text().strip()
        board = self._origin_board.board_cfg() if self._origin_board_check.isChecked() else None
        self._log_msg(
            f"\nSetting world origin from {Path(left).name} / {Path(right).name} "
            f"at {self._origin_start.value():.1f} s…"
        )
        self._origin_worker = OriginWorker(
            video_left=left,
            video_right=right,
            calib_path=calib,
            board_cfg=board,
            start_s=self._origin_start.value(),
            masks_left=self._preprocess.calibration_masks("left"),
            masks_right=self._preprocess.calibration_masks("right"),
        )
        self._origin_worker.progress.connect(self._on_progress)
        self._origin_worker.finished.connect(self._on_origin_finished)
        self._origin_worker.error.connect(self._on_origin_error)
        self._update_origin_button()
        self._origin_worker.start()

    def _on_origin_finished(self, res: object) -> None:
        self._origin_worker = None
        self._update_origin_button()
        if not isinstance(res, dict):
            self._log_msg("Origin: cancelled.")
            return
        if res.get("wf") is None:
            if res.get("error"):
                self._log_msg(f"Origin: pose estimation failed — {res['error']}")
            else:
                self._log_msg(
                    "Origin: board not detected in either camera.\n"
                    "  • Lay it flat where at least one camera sees the whole board.\n"
                    "  • Check the board settings (or 'Use a different board').\n"
                    "  • Try another start time where the board is still and unblurred."
                )
            return
        self._log.append(f"<b>✓ World origin saved</b> — {res.get('detail', '')}")
        if res.get("preview") is not None:
            self._on_frame_ready(res["preview"])
        self.calibration_saved.emit(self._out_edit.text().strip())

    def _on_origin_error(self, msg: str) -> None:
        self._origin_worker = None
        self._update_origin_button()
        self._log_msg(f"\nOrigin error: {msg}")
        show_worker_error(self, msg, context="World origin")

    def _on_frame_ready(self, frames: tuple) -> None:
        """Display annotated left/right frame pair in the preview labels."""
        left_bgr, right_bgr = frames
        self._preview_left.setPixmap(_bgr_to_pixmap(left_bgr, 240))
        self._preview_right.setPixmap(_bgr_to_pixmap(right_bgr, 240))

    def _log_msg(self, msg: str) -> None:
        self._log.append(msg)
