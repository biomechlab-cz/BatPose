"""Offer the matching stereo video after the user picked one side."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QMessageBox, QWidget

from app.capture.recording_paths import sibling_video_path


def ask_load_sibling(parent: QWidget, path: str, side: str, current_other: str) -> bool:
    """Ask whether to load the other camera's video next to *path* (True = yes).

    Not asked (False) when there is no matching video or the other side already
    shows it.
    """
    other_side = "right" if side == "left" else "left"
    sib = sibling_video_path(path, side, other_side)
    if not sib or (current_other and Path(current_other) == Path(sib)):
        return False
    verb = "Replace the current" if current_other else "Set the"
    reply = QMessageBox.question(
        parent,
        "Matching video found",
        f"A matching {other_side} video was found next to your selection.\n\n"
        f"{verb} {other_side} video with:\n{Path(sib).name}?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes,
    )
    return reply == QMessageBox.StandardButton.Yes
