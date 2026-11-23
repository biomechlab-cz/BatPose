"""Main application window."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QWidget,
)

from .analysis_tab import AnalysisTab
from .calib_tab import CalibTab
from .capture_tab import CaptureTab
from .preprocess_tab import PreprocessTab
from .project_paths import ProjectPaths
from .recon_tab import ReconTab
from .welcome_dialog import WelcomeDialog

_SESSION_FILE = Path.home() / ".config" / "BatPose" / "session.json"


class MainWindow(QMainWindow):
    """Top-level application window with Calibration, Reconstruction, and Capture tabs."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("BatPose  |  Stereo FLIR 3D Pose")
        self.resize(1280, 800)
        self._project_dir: str | None = None
        self._setup_ui()
        self._restore_session()
        self._maybe_show_welcome()

    def _setup_ui(self) -> None:
        # Menu bar
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")

        act_new = file_menu.addAction("&New Project…")
        act_new.setShortcut(QKeySequence("Ctrl+N"))
        act_new.triggered.connect(self._on_new_project)

        act_open = file_menu.addAction("&Open Project…")
        act_open.setShortcut(QKeySequence("Ctrl+O"))
        act_open.triggered.connect(self._on_open_project)

        file_menu.addSeparator()

        act_sensor = file_menu.addAction("Open &sensor recording…")
        act_sensor.setToolTip(
            "Open a Movesense recording (*_movesense.json), e.g. a sensor-only log"
        )
        act_sensor.triggered.connect(self._on_open_sensor_recording)

        act_export = file_menu.addAction("&Export CSV…")
        act_export.setShortcut(QKeySequence("Ctrl+E"))
        act_export.triggered.connect(self._on_export_csv)

        file_menu.addSeparator()

        act_quit = file_menu.addAction("&Quit")
        act_quit.setShortcut(QKeySequence("Ctrl+Q"))
        act_quit.triggered.connect(self.close)

        help_menu = mb.addMenu("&Help")
        act_guide = help_menu.addAction("User &Guide")
        act_guide.setShortcut(QKeySequence("F1"))
        act_guide.triggered.connect(self._on_user_guide)
        act_coord = help_menu.addAction("&Coordinate Reference…")
        act_coord.triggered.connect(self._on_coord_ref)
        help_menu.addSeparator()
        act_about = help_menu.addAction("&About")
        act_about.triggered.connect(self._on_about)

        # Central: tab widget
        self._tabs = QTabWidget()
        self._calib_tab = CalibTab()
        self._recon_tab = ReconTab()
        self._analysis_tab = AnalysisTab()
        self._capture_tab = CaptureTab()
        self._preprocess_tab = PreprocessTab()

        # Live Capture first — it's the primary workflow (calibrate live, then
        # track live).  Reconstruction comes next as it's used more often than
        # offline Calibration (calibration is typically done during live
        # capture); Analysis follows reconstruction so the user can inspect
        # joint angles right after the pipeline finishes; offline Calibration
        # stays last for pre-recorded videos.
        self._tabs.addTab(self._capture_tab, "Live Capture")
        self._tabs.addTab(self._recon_tab, "Reconstruction / 3D View")
        self._tabs.addTab(self._analysis_tab, "Analysis")
        # Preprocessing (masks / MediaPipe ROI) sits next to offline Calibration,
        # which it feeds along with 2D pose extraction.
        self._tabs.addTab(self._preprocess_tab, "Preprocessing")
        self._tabs.addTab(self._calib_tab, "Calibration")
        self.setCentralWidget(self._tabs)

        # Preprocessing settings → every consumer (calibration masks, pose2d, live pose)
        for tab in (self._calib_tab, self._recon_tab, self._capture_tab):
            self._preprocess_tab.settings_changed.connect(tab.set_preprocess)
        # Live frame-setup dialog edits the same per-project settings.
        self._capture_tab.preprocess_edited.connect(self._preprocess_tab.apply_settings)
        self._preprocess_tab.set_video_providers(
            recon=self._recon_tab.video_paths, calib=self._calib_tab.video_paths
        )
        # "Load last recording" looks where the Capture tab records.
        capture_folder = self._capture_tab._capture_out_folder
        self._preprocess_tab.capture_folder_provider = capture_folder
        self._recon_tab.capture_folder_provider = capture_folder

        # Wire signals between tabs
        self._calib_tab.calibration_saved.connect(self._recon_tab.set_calibration)
        self._calib_tab.calibration_saved.connect(self._on_calib_saved)
        # Live calibration from the Capture tab feeds the same pipeline
        self._capture_tab.calibration_saved.connect(self._recon_tab.set_calibration)
        self._capture_tab.calibration_saved.connect(self._on_calib_saved)
        self._recon_tab.pose3d_ready.connect(self._on_pose3d_ready)
        # When pose3d is loaded, push it and the associated video paths to the
        # Analysis tab so both its 2D preview and its 3D viewer stay in sync
        # with whatever is loaded in the Reconstruction tab.
        self._recon_tab.pose3d_ready.connect(self._sync_analysis_tab)
        # Bidirectional frame-cursor sync: Recon slider ↔ Analysis slider.
        # AnalysisTab._suppress_seek_signal breaks the feedback loop when
        # seek_to_frame() drives the internal slider programmatically.
        self._recon_tab._slider.valueChanged.connect(self._analysis_tab.seek_to_frame)
        self._analysis_tab.frame_seek.connect(self._recon_tab._slider.setValue)
        # Sync play-button state between tabs.  When one tab starts playing
        # the other tab's button shows Pause too (so the user always knows
        # playback is active regardless of which tab they are on).  The other
        # tab's OWN timer is stopped first to prevent double-advancement.
        self._recon_tab._play_btn.toggled.connect(self._on_recon_play_toggled)
        self._analysis_tab._play_btn.toggled.connect(self._on_analysis_play_toggled)
        self._capture_tab.recording_saved.connect(self._on_recording_saved)
        # A Movesense log downloaded in the Capture tab → refresh the plots.
        self._capture_tab._movesense.downloaded.connect(self._on_sensor_downloaded)
        # The manual sensor offset is shared by the Recon and Analysis plots.
        self._recon_tab._sensor_plots.offset_changed.connect(self._on_recon_sensor_offset)
        self._analysis_tab.sensor_plots.offset_changed.connect(self._on_analysis_sensor_offset)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._project_label = QLabel("No project open")
        self._status.addPermanentWidget(self._project_label)
        self._status.showMessage("Ready")

    # ------------------------------------------------------------------
    # Project management
    # ------------------------------------------------------------------

    def _on_new_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select New Project Folder")
        if path:
            self._set_project(path)

    def _on_open_project(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Open Project Folder")
        if path:
            self._set_project(path)
            self._load_cached(path)

    def _set_project(self, path: str) -> None:
        self._project_dir = path
        self._project_label.setText(f"Project: {path}")
        self._status.showMessage(f"Project: {path}")
        self._calib_tab.set_project_dir(path)
        self._recon_tab.set_project_dir(path)
        self._capture_tab.set_project_dir(path)
        self._preprocess_tab.set_project_dir(path)
        self._analysis_tab.set_project_dir(path)

    def _load_cached(self, project_dir: str) -> None:
        """Auto-load cached results if present.

        NOTE: set_project_dir() already auto-loads pose3d.npz and calibration
        from the project folder.  This method only does the incremental work
        that set_project_dir cannot do: switch the active tab and update the
        status bar.  It avoids reloading files that are already loaded.
        """
        proj = Path(project_dir)

        calib = proj / "calibration.yml"
        if calib.exists():
            # set_project_dir already set the calib path; update status bar only.
            self._status.showMessage(f"Loaded cached calibration: {calib.name}")

        pose3d = proj / "pose3d.npz"
        if pose3d.exists():
            # set_project_dir already loaded the file via _try_auto_load_pose3d.
            # Only switch the active tab and update the status bar here.
            self._tabs.setCurrentWidget(self._recon_tab)
            self._status.showMessage(f"Loaded cached pose3d: {pose3d.name}")

    # ------------------------------------------------------------------
    # Cross-tab signals
    # ------------------------------------------------------------------

    def _on_recon_play_toggled(self, playing: bool) -> None:
        """Recon tab started / stopped — mirror to Analysis tab."""
        if playing:
            self._analysis_tab._play_timer.stop()  # prevent double-advance
        self._analysis_tab.sync_play_state(playing)

    def _on_analysis_play_toggled(self, playing: bool) -> None:
        """Analysis tab started / stopped — mirror to Recon tab."""
        if playing:
            self._recon_tab._play_timer.stop()  # prevent double-advance
        self._recon_tab.sync_play_state(playing)

    def _sync_analysis_tab(self, pose3d_path: str) -> None:
        """Load pose3d into the Analysis tab and forward the current video paths.

        Called whenever pose3d_ready fires (pipeline end, auto-load on startup,
        manual file open via the Reconstruction tab's Load button).  The video
        paths are read directly from the Reconstruction tab's edit fields so
        the Analysis 2D preview always shows the correct source recordings.
        """
        self._analysis_tab.load_pose3d(pose3d_path)
        left = self._recon_tab._left_edit.text().strip()
        right = self._recon_tab._right_edit.text().strip()
        self._analysis_tab.set_video_paths(left, right)
        self._analysis_tab.set_sensor_recording(left, right)

    # ------------------------------------------------------------------
    # Movesense recordings
    # ------------------------------------------------------------------

    def _on_open_sensor_recording(self) -> None:
        from app.movesense.session import SIDECAR_SUFFIX

        start = ""
        if getattr(self, "_project_dir", None):
            cap = Path(self._project_dir) / "capture"
            start = str(cap if cap.is_dir() else self._project_dir)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open sensor recording",
            start,
            f"Movesense recording (*{SIDECAR_SUFFIX})",
        )
        if path:
            self.open_sensor_recording(path[: -len(SIDECAR_SUFFIX)])

    def open_sensor_recording(self, prefix: str) -> None:
        """Show a Movesense recording without video in the Recon and Analysis tabs."""
        msg = self._recon_tab.open_sensor_recording(prefix)
        self._analysis_tab.open_sensor_recording(prefix)
        self._tabs.setCurrentWidget(self._recon_tab)
        self._status.showMessage(msg or f"No Movesense data in {Path(prefix).name}")

    def _on_recon_sensor_offset(self, ms: float) -> None:
        src = self._recon_tab._sensor_plots
        self._analysis_tab.sensor_plots.reload_offset(ms, src.prefix)
        self._analysis_tab.refresh_sensor_views()

    def _on_analysis_sensor_offset(self, ms: float) -> None:
        src = self._analysis_tab.sensor_plots
        self._recon_tab._sensor_plots.reload_offset(ms, src.prefix)

    def _on_sensor_downloaded(self, sidecar: str) -> None:
        from app.movesense.session import SIDECAR_SUFFIX, MovesenseSession

        try:
            sensor_only = MovesenseSession.load(sidecar).record.sensor_only
        except (OSError, ValueError, TypeError):
            sensor_only = False
        if sensor_only:
            prefix = sidecar[: -len(SIDECAR_SUFFIX)]
            self._recon_tab.open_sensor_recording(prefix)
            if not self._analysis_tab._pose3d_path:  # never drop a loaded pose
                self._analysis_tab.open_sensor_recording(prefix)
            self._status.showMessage(
                f"Sensor recording {Path(prefix).name} downloaded — open the "
                "Reconstruction or Analysis tab to view it."
            )
            return
        self._recon_tab.refresh_sensor_data()
        left, right = self._recon_tab.video_paths()
        if self._analysis_tab._pose3d_path:
            self._analysis_tab.set_sensor_recording(left, right)

    def _on_calib_saved(self, path: str) -> None:
        self._status.showMessage(f"Calibration saved: {path}")

    def _on_pose3d_ready(self, path: str) -> None:
        self._status.showMessage(f"3D pose ready: {path}")

    def _on_recording_saved(self, left: str, right: str) -> None:
        self._status.showMessage(f"Recording saved: {Path(left).name}, {Path(right).name}")

    def _on_export_csv(self) -> None:
        """Delegate to recon tab export."""
        self._recon_tab._on_export()

    def _on_user_guide(self) -> None:
        guide = Path(__file__).parent.parent.parent / "docs" / "quickstart.md"
        if guide.exists():
            QMessageBox.information(
                self,
                "User Guide",
                f"<b>User Guide</b> is available at:<br><tt>{guide}</tt><br><br>"
                "Open it in any markdown viewer or text editor.",
            )
        else:
            QMessageBox.information(
                self,
                "User Guide",
                "See <tt>docs/quickstart.md</tt> in the project directory.",
            )

    # ------------------------------------------------------------------
    # Session persistence
    # ------------------------------------------------------------------

    def _save_session(self) -> None:
        try:
            ct = self._calib_tab
            rt = self._recon_tab
            session = {
                "project_dir": self._project_dir,
                "calib": {
                    "left": ct._left_edit.text(),
                    "right": ct._right_edit.text(),
                    "out": ct._out_edit.text(),
                },
                "recon": {
                    "left": rt._left_edit.text(),
                    "right": rt._right_edit.text(),
                    "calib": rt._calib_edit.text(),
                    "out": rt._out_edit.text(),
                },
                "capture": self._capture_tab.session_state(),
                "preprocess": dict(
                    zip(("left", "right"), self._preprocess_tab.video_paths(), strict=True)
                ),
            }
            _SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
            _SESSION_FILE.write_text(json.dumps(session, indent=2))
        except Exception:
            pass  # session save is best-effort

    def _restore_session(self) -> None:
        try:
            if not _SESSION_FILE.exists():
                return
            session = json.loads(_SESSION_FILE.read_text())
            if proj := session.get("project_dir"):
                if Path(proj).is_dir():
                    self._set_project(proj)
            paths = ProjectPaths(self._project_dir)

            def in_project(path: str) -> bool:
                """Restore an output/calibration path only if it is in the project
                (else the project default set by _set_project stays)."""
                return not self._project_dir or paths.contains(path)

            ct = self._calib_tab
            if calib := session.get("calib", {}):
                if left := calib.get("left"):
                    ct._left_edit.setText(left)
                if right := calib.get("right"):
                    ct._right_edit.setText(right)
                if (out := calib.get("out")) and in_project(out):
                    ct._out_edit.setText(out)

            rt = self._recon_tab
            if recon := session.get("recon", {}):
                if left := recon.get("left"):
                    rt._left_edit.setText(left)
                if right := recon.get("right"):
                    rt._right_edit.setText(right)
                if (calib_path := recon.get("calib")) and in_project(calib_path):
                    rt._calib_edit.setText(calib_path)
                if out := recon.get("out"):
                    # Only restore explicit absolute paths.  A bare relative name
                    # like "pose3d.npz" was written by an old session before the
                    # project-folder default was introduced; restoring it would
                    # shadow the correct absolute path that set_project_dir() just
                    # placed in the field.
                    if Path(out).is_absolute() and in_project(out):
                        rt._out_edit.setText(out)

            if cap := session.get("capture"):
                self._capture_tab.restore_session(cap)
            if pre := session.get("preprocess"):
                left, right = pre.get("left") or None, pre.get("right") or None
                self._preprocess_tab.load_videos(
                    left if left and Path(left).is_file() else None,
                    right if right and Path(right).is_file() else None,
                )
        except Exception:
            pass  # restore is best-effort

    def closeEvent(self, event) -> None:
        # Stop the capture thread before the window (and its children) are
        # destroyed; otherwise the QThread C++ destructor runs while the thread
        # is still blocked in GetNextImage, producing a Qt warning / crash.
        self._capture_tab.cleanup()
        self._save_session()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Welcome / first-run dialog
    # ------------------------------------------------------------------

    def _maybe_show_welcome(self) -> None:
        """Show the welcome dialog when no project has been loaded from session."""
        if self._project_dir is not None:
            return  # restored from session — skip
        dlg = WelcomeDialog(self)
        dlg.exec()
        if dlg.open_sample:
            self._load_sample_project()
        elif dlg.new_project:
            self._on_new_project()

    def _load_sample_project(self) -> None:
        """Load bundled sample data if available, otherwise prompt for a folder."""
        from pathlib import Path

        sample_dir = Path(__file__).parent.parent.parent / "data"
        if sample_dir.is_dir():
            self._set_project(str(sample_dir))
            self._load_cached(str(sample_dir))
            self._status.showMessage("Sample project loaded.")
        else:
            QMessageBox.information(
                self,
                "Sample project not found",
                "No bundled sample data was found at <tt>data/</tt>.\n\n"
                "Please use <b>New Project…</b> to select your own project folder.",
            )
            self._on_new_project()

    # ------------------------------------------------------------------
    # About dialog
    # ------------------------------------------------------------------

    def _on_coord_ref(self) -> None:
        QMessageBox.information(
            self,
            "Coordinate Reference",
            "<b>Which frame is my data in?</b><br>"
            "Check <tt>coordinate_frame</tt> in the pose3d.npz meta / the CSV sidecar "
            "<tt>*_metadata.json</tt>: <b>&quot;world&quot;</b> when <i>Set coordinate "
            "system</i> was used, otherwise <b>&quot;opencv&quot;</b>.<br><br>"
            "<b>Floor world frame</b> — defined by a board lying flat on the floor "
            "(<i>Set coordinate system</i>, Live Capture tab):"
            "<table>"
            "<tr><th align='left'>Axis</th><th align='left'>Direction</th></tr>"
            "<tr><td><b>X</b></td><td>Along the board's <b>longer</b> side</td></tr>"
            "<tr><td><b>Y</b></td><td>Along the board's <b>shorter</b> side"
            " (right-handed)</td></tr>"
            "<tr><td><b>Z</b></td><td><b>Up</b>, out of the floor</td></tr>"
            "</table>"
            "Origin = board centre, on the floor.<br><br>"
            "<b>Camera frame (no floor frame set)</b> — pose3d.npz stores the "
            "left-camera OpenCV frame: origin at the left camera, X right, "
            "Y <i>down</i>, Z forward (towards the subject). The 3D viewer shows it "
            "swapped to Z-up (X lateral, Y depth, Z up).<br><br>"
            "<b>Units:</b> metres (m)<br><br>"
            "<b>COCO-17 joint indices</b><br>"
            "<table>"
            "<tr><td>0</td><td>Nose</td>    <td>9</td> <td>L Wrist</td></tr>"
            "<tr><td>1</td><td>L Eye</td>   <td>10</td><td>R Wrist</td></tr>"
            "<tr><td>2</td><td>R Eye</td>   <td>11</td><td>L Hip</td></tr>"
            "<tr><td>3</td><td>L Ear</td>   <td>12</td><td>R Hip</td></tr>"
            "<tr><td>4</td><td>R Ear</td>   <td>13</td><td>L Knee</td></tr>"
            "<tr><td>5</td><td>L Shoulder</td><td>14</td><td>R Knee</td></tr>"
            "<tr><td>6</td><td>R Shoulder</td><td>15</td><td>L Ankle</td></tr>"
            "<tr><td>7</td><td>L Elbow</td><td>16</td><td>R Ankle</td></tr>"
            "<tr><td>8</td><td>R Elbow</td><td></td><td></td></tr>"
            "</table>",
        )

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About BatPose",
            "<b>BatPose</b> v1.1.0<br>"
            "Stereo FLIR Calibration + 3D Human Pose Estimation<br><br>"
            "CPU-first pipeline using:<br>"
            "• MediaPipe Pose Landmarker (COCO-17)<br>"
            "• ChArUco / chessboard stereo calibration<br>"
            "• Linear triangulation + OneEuro smoothing<br><br>"
            "See docs/quickstart.md for usage.",
        )
