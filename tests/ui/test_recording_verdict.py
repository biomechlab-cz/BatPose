"""Capture tab shows a sync verdict for each saved recording."""

from __future__ import annotations

from app.gui.capture_tab import CaptureTab
from tests.unit.test_verify_recording import _v1_csv, _v2_csv, _videos


def test_verdict_shows_gaps(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    left, right = _videos(tmp_path, 20)
    _v2_csv(tmp_path, 20, invalid_left=(3,))
    tab._on_recording_finished(left, right)
    text = tab._rec_status.text()
    assert "20 frames" in text and "1 gaps" in text and "sync OK" in text


def test_verdict_flags_slip(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    left, right = _videos(tmp_path, 20)
    _v1_csv(tmp_path, 20, slip_at=7)
    tab._on_recording_finished(left, right)
    assert "FAIL" in tab._rec_status.text() and "slip" in tab._rec_status.text()
