"""Where a project's files go by default.

Layout (kept compatible with existing projects)::

    <project>/
        capture/            recordings (<prefix>_left/right.avi, sidecars) and sensor data
        calibration.yml     stereo calibration (+ world frame)
        preprocess.json     masks / MediaPipe ROI
        subject.json        Subject section (name / ID / notes)
        placement.yml       saved camera placement (camera placement guide)
        pose2d_*.npz, <recording>.npz   reconstruction results
        exports/            CSV exports

Without a project every path falls back to the old relative defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectPaths:
    root: str | None

    def _join(self, *parts: str) -> str:
        return os.path.join(self.root, *parts) if self.root else os.path.join(*parts)

    @property
    def capture(self) -> str:
        return self._join("capture")

    @property
    def calibration(self) -> str:
        return self._join("calibration.yml")

    @property
    def preprocess(self) -> str:
        return self._join("preprocess.json")

    @property
    def subject(self) -> str:
        return self._join("subject.json")

    @property
    def placement(self) -> str:
        return self._join("placement.yml")

    @property
    def exports(self) -> str:
        return self._join("exports")

    def start_dir(self, kind: str) -> str:
        """Start folder for a file dialog: ``"capture"``, ``"exports"`` or the root."""
        if not self.root:
            return ""
        if kind == "capture" and os.path.isdir(self.capture):
            return self.capture
        if kind == "exports":
            return self.exports
        return self.root

    def export_path(self, filename: str) -> str:
        """Suggested export file; creates ``exports/`` so the dialog can open there."""
        if not self.root:
            return filename
        try:
            os.makedirs(self.exports, exist_ok=True)
        except OSError:
            return os.path.join(self.root, filename)
        return os.path.join(self.exports, filename)

    def contains(self, path: str) -> bool:
        """*path* lies inside the project folder."""
        if not self.root or not path:
            return False
        try:
            root = os.path.normcase(os.path.abspath(self.root))
            p = os.path.normcase(os.path.abspath(path))
            return os.path.commonpath([root, p]) == root
        except ValueError:  # different drives
            return False
