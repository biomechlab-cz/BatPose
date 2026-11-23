"""A horizontal bar the user drags to resize the widget above it.

Used where a QSplitter would not do: in a scrollable column, dragging the grip
down makes the widget above taller and pushes everything below further down
(the column then scrolls), instead of squeezing the widgets below.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QWidget


class DragGrip(QWidget):
    #: new height requested for the widget above (px), while dragging
    height_dragged = Signal(int)
    #: the drag ended (save the height)
    drag_finished = Signal()

    def __init__(self, height_of, parent=None) -> None:
        """*height_of*: returns the current height of the widget above."""
        super().__init__(parent)
        self._height_of = height_of
        self._start_y: float | None = None
        self._start_h = 0
        self.setFixedHeight(8)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setToolTip("Drag to resize the camera area (the page scrolls if needed)")

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_y = event.globalPosition().y()
            self._start_h = int(self._height_of())
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._start_y is not None:
            dy = event.globalPosition().y() - self._start_y
            self.height_dragged.emit(int(self._start_h + dy))
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if self._start_y is not None:
            self._start_y = None
            self.drag_finished.emit()
            event.accept()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#2a3940"))
        cx, cy = self.width() // 2, self.height() // 2
        p.setPen(QColor("#8aa"))
        for dx in (-12, 0, 12):
            p.drawLine(cx + dx - 4, cy, cx + dx + 4, cy)
        p.end()
