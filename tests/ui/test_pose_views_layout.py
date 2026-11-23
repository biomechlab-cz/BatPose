"""2D previews scale with their row; the 3D view sticks to their right edge."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QWidget

from app.gui.pose2d_preview import (
    GAP,
    MAX_DECODE_W,
    Pose2DPreview,
    PoseViewsRow,
    _frame_to_qimage,
)


def _row(qtbot, orientation: str) -> PoseViewsRow:
    preview = Pose2DPreview(orientation=orientation)
    viewer = QWidget()
    row = PoseViewsRow(preview, viewer)
    qtbot.addWidget(row)
    row.show()  # resize events reach visible widgets
    return row


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_viewer_follows_preview_height(qtbot, orientation):
    row = _row(qtbot, orientation)
    row.max_preview_frac = 0.9
    widths = []
    for h in (300, 450):
        row.resize(2000, h)
        pw = row.preview.width_for_height(h)
        assert row.preview.geometry().width() == pw
        assert row.viewer.geometry().x() == pw + GAP  # flush, no empty gap
        assert row.viewer.geometry().right() == 1999  # fills the rest
        widths.append(pw)
    assert widths[1] > widths[0]  # taller row → wider videos, 3D view pushed right


def test_vertical_frames_fill_the_column(qtbot):
    row = _row(qtbot, "vertical")
    row.resize(1600, 604)
    fs = row.preview.frame_size()
    assert fs.height() == (604 - GAP) // 2
    assert abs(fs.width() / fs.height() - 1.6) < 0.02  # video aspect, nothing empty


def test_preview_width_is_capped(qtbot):
    row = _row(qtbot, "horizontal")
    row.max_preview_frac = 0.7
    row.resize(1000, 600)  # 2 × 600 × 1.6 would be far wider than the row
    assert row.preview.geometry().width() == 700
    assert row.viewer.geometry().width() == 1000 - 700 - GAP


def test_aspect_change_relayouts(qtbot):
    row = _row(qtbot, "vertical")
    row.resize(2000, 404)
    before = row.preview.geometry().width()
    row.preview._on_aspect(4 / 3)  # e.g. a camera crop
    assert row.preview.geometry().width() < before
    assert row.viewer.geometry().x() == row.preview.geometry().width() + GAP


def test_frames_are_decoded_at_view_size():
    frame = np.zeros((1200, 1920, 3), np.uint8)
    img = _frame_to_qimage(frame, (480, 300))
    assert img.size() == QSize(480, 300)
    big = _frame_to_qimage(frame, (4000, 4000))
    assert big.width() <= 1920 and big.width() <= max(MAX_DECODE_W, 1920)
    small_src = np.zeros((100, 160, 3), np.uint8)
    assert _frame_to_qimage(small_src, (800, 500)).size() == QSize(160, 100)  # no upscaling


def test_caption_stays_on_the_frame(qtbot):
    preview = Pose2DPreview(orientation="vertical")
    qtbot.addWidget(preview)
    preview.resize(400, 1000)
    preview.show()
    lbl = preview._left_lbl
    lbl.set_image(_frame_to_qimage(np.zeros((1200, 1920, 3), np.uint8), (400, 250)))
    r = lbl.image_rect()
    assert r.width() == lbl.width() and r.height() < lbl.height()
    assert r.top() > 0  # centred; the caption is drawn at r.top(), not far above


def test_recon_tab_stacks_previews(qtbot):
    from app.gui.recon_tab import ReconTab

    tab = ReconTab()
    qtbot.addWidget(tab)
    assert tab._preview_2d.orientation == "vertical"
    assert tab._pose_row.preview is tab._preview_2d and tab._pose_row.viewer is tab._viewer
    assert tab._view_split.widget(0) is tab._pose_row


def test_analysis_tab_rows_share_height_with_charts(qtbot):
    from app.gui.analysis_tab import AnalysisTab

    tab = AnalysisTab()
    qtbot.addWidget(tab)
    assert tab._preview_2d.orientation == "horizontal"
    assert tab._view_split.widget(0) is tab._pose_row
    assert tab._view_split.count() == 2  # videos | charts, border draggable
    assert not tab._view_split.childrenCollapsible()
