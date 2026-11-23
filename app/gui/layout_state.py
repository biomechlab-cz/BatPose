"""Remember splitter sizes across sessions (QSettings ``splitters/<key>``)."""

from __future__ import annotations

from PySide6.QtCore import QByteArray
from PySide6.QtWidgets import QSplitter

from app.gui import board_widget


def remember_splitter(splitter: QSplitter, key: str) -> bool:
    """Restore *splitter*'s saved state now and save it whenever it moves.

    Returns True when a saved state was restored (else the caller may set
    default sizes).
    """
    full = f"splitters/{key}"
    raw = board_widget.app_settings().value(full, None)
    restored = isinstance(raw, QByteArray) and not raw.isEmpty()
    if restored:
        splitter.restoreState(raw)
    splitter.setChildrenCollapsible(False)

    def _save(*_args) -> None:
        board_widget.app_settings().setValue(full, splitter.saveState())

    splitter.splitterMoved.connect(_save)
    return restored
