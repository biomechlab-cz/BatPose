"""Collapsible section: an arrow header button above a body widget."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from app.gui import board_widget


class CollapsibleSection(QWidget):
    """Header (▸ / ▾ + title) that shows or hides its body.

    The expanded state is remembered in settings under ``collapse/<key>``
    (when *key* is given).  Put content into :meth:`body_layout` or pass a
    ready widget to :meth:`set_content`.
    """

    toggled = Signal(bool)

    def __init__(self, title: str, key: str | None = None, expanded: bool = True, parent=None):
        super().__init__(parent)
        self._key = f"collapse/{key}" if key else None
        if self._key is not None:
            raw = board_widget.app_settings().value(self._key, None)
            if raw is not None:
                expanded = str(raw).lower() in ("1", "true")

        self._button = QToolButton()
        self._button.setText(title)
        self._button.setCheckable(True)
        self._button.setChecked(expanded)
        self._button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._button.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self._button.toggled.connect(self.setExpanded)

        self._body = QFrame()
        self._body.setFrameShape(QFrame.Shape.StyledPanel)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(6, 4, 6, 6)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 2, 0, 2)
        v.setSpacing(0)
        v.addWidget(self._button)
        v.addWidget(self._body)
        self._apply(expanded)

    # ── API ────────────────────────────────────────────────────────────────

    def title(self) -> str:
        return self._button.text()

    def setTitle(self, title: str) -> None:  # noqa: N802 (Qt naming)
        self._button.setText(title)

    def body_layout(self) -> QVBoxLayout:
        return self._body_layout

    def set_content(self, widget: QWidget) -> None:
        self._body_layout.addWidget(widget)

    def isExpanded(self) -> bool:  # noqa: N802
        return self._button.isChecked()

    def setExpanded(self, on: bool) -> None:  # noqa: N802
        if self._button.isChecked() != on:
            self._button.setChecked(on)  # re-enters via toggled
            return
        self._apply(on)
        if self._key is not None:
            board_widget.app_settings().setValue(self._key, bool(on))
        self.toggled.emit(on)

    def _apply(self, on: bool) -> None:
        self._button.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self._body.setVisible(on)
