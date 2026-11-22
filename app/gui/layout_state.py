"""Remember splitter sizes across sessions (QSettings ``splitters/<key>``)."""

from __future__ import annotations

from PySide6.QtCore import QByteArray
from PySide6.QtWidgets import QSplitter

from app.gui import board_widget


def remember_splitter(splitter: QSplitter, key: str) -> None:
    """Restore *splitter*'s saved state now and save it whenever it moves."""
    full = f"splitters/{key}"
    raw = board_widget.app_settings().value(full, None)
    if isinstance(raw, QByteArray) and not raw.isEmpty():
        splitter.restoreState(raw)
    splitter.setChildrenCollapsible(False)

    def _save(*_args) -> None:
        board_widget.app_settings().setValue(full, splitter.saveState())

    splitter.splitterMoved.connect(_save)
