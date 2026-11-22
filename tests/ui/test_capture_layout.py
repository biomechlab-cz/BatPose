"""Live tab layout (collapsible sections, splitters) and crop → frame-rate behaviour."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QGroupBox, QLabel, QSplitter, QWidget

from app.capture.simulator import SimulatorCapture, simulated_limits
from app.gui.capture_tab import CaptureTab
from app.gui.collapsible import CollapsibleSection
from app.gui.layout_state import remember_splitter


@pytest.fixture
def capture(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    return tab


def _sections(tab) -> dict[str, CollapsibleSection]:
    return {s.title(): s for s in tab.findChildren(CollapsibleSection)}


def test_left_column_sections(capture):
    secs = _sections(capture)
    for title in (
        "Status",
        "Install Spinnaker SDK",
        "Wiring instructions",
        "Cameras",
        "Recording output",
        "Movesense sensor",
        "Frame setup (camera crop)",
    ):
        assert title in secs, title
    assert not secs["Wiring instructions"].isExpanded()  # collapsed by default
    assert secs["Cameras"].isExpanded()
    # Detect cameras now lives in the Status section
    assert secs["Status"].isAncestorOf(capture._detect_btn)
    assert secs["Status"].isAncestorOf(capture._detect_msg)


def test_no_step_numbers(capture):
    texts = [s.title() for s in capture.findChildren(CollapsibleSection)]
    texts += [g.title() for g in capture.findChildren(QGroupBox)]
    texts += [lbl.text() for lbl in capture.findChildren(QLabel)]
    assert not [t for t in texts if "Step " in t]


def test_collapse_state_is_remembered(capture, qtbot):
    _sections(capture)["Recording output"].setExpanded(False)
    _sections(capture)["Wiring instructions"].setExpanded(True)
    tab2 = CaptureTab()
    qtbot.addWidget(tab2)
    assert not _sections(tab2)["Recording output"].isExpanded()
    assert _sections(tab2)["Wiring instructions"].isExpanded()


def test_section_toggle_hides_body(qtbot):
    sec = CollapsibleSection("X", key="test/x")
    qtbot.addWidget(sec)
    inner = QLabel("body")
    sec.set_content(inner)
    sec.setExpanded(False)
    assert not inner.isVisibleTo(sec)
    sec._button.click()
    assert sec.isExpanded() and inner.isVisibleTo(sec)


def test_left_panel_is_resizable(capture):
    split = capture._main_split
    assert isinstance(split, QSplitter) and split.count() == 2
    ctrl = split.widget(0)
    assert ctrl.minimumWidth() < ctrl.maximumWidth()  # no longer fixed width


def test_remember_splitter_restores_state(qtbot):
    def make():
        s = QSplitter()
        for _ in range(2):
            s.addWidget(QWidget())
        s.resize(600, 200)
        qtbot.addWidget(s)
        return s

    a = make()
    remember_splitter(a, "test/split")
    a.setSizes([150, 450])
    a.splitterMoved.emit(150, 1)  # what a drag emits
    b = make()
    remember_splitter(b, "test/split")
    assert b.saveState() == a.saveState()


# ── crop → frame rate ───────────────────────────────────────────────────────


def test_simulator_limits_follow_crop():
    full_cam, full_link = simulated_limits([(1920, 1200), (1920, 1200)])
    crop_cam, crop_link = simulated_limits([(1920, 600), (1920, 600)])
    assert crop_cam == pytest.approx(2 * full_cam)
    assert crop_link == pytest.approx(2 * full_link)
    cap = SimulatorCapture(fps=400.0, frame_size=(1920, 1200), realtime=False)
    assert cap.fps == pytest.approx(min(full_cam, full_link))  # clamped like a camera
    cap = SimulatorCapture(
        fps=250.0, frame_size=(1920, 1200), sensor_roi_left=(0, 300, 1920, 600), realtime=False
    )
    assert cap.max_fps == pytest.approx(full_cam)  # the uncropped right camera limits
    cap = SimulatorCapture(
        fps=250.0,
        frame_size=(1920, 1200),
        sensor_roi_left=(0, 300, 1920, 600),
        sensor_roi_right=(0, 300, 1920, 600),
        realtime=False,
    )
    assert cap.max_fps == pytest.approx(crop_cam) and cap.fps == pytest.approx(250.0)


def _source(max_fps: float, fps: float):
    return SimpleNamespace(
        max_fps=max_fps, link_max_fps=None, fps=fps, sensor_size=(1920, 1200), sensor_roi={}
    )


def test_crop_restarts_at_requested_fps(capture, monkeypatch):
    capture._exposure_spin.setValue(2_000)
    capture._fps_spin.setValue(120.0)  # user asks for 120
    capture._source = _source(max_fps=60.0, fps=60.0)  # full frame: camera clamps
    capture._on_source_limits_known()
    assert capture._fps_spin.value() == pytest.approx(60.0)
    assert capture._requested_fps == pytest.approx(120.0)

    restarted = []
    monkeypatch.setattr(capture, "_restart_stream_at_fps", restarted.append)
    monkeypatch.setattr(capture, "_effective_sensor_roi", lambda side: (0, 300, 1920, 600))
    capture._worker = object()
    capture._built_rois = (None, None)
    capture._ensure_stream_matches_rois()
    assert restarted == [pytest.approx(120.0)]  # not the old clamped 60

    # cameras come back faster at the crop
    capture._worker = None
    capture._source = _source(max_fps=130.0, fps=120.0)
    capture._on_source_limits_known()
    assert capture._fps_spin.value() == pytest.approx(120.0)
    assert capture._fps_spin.maximum() == pytest.approx(130.0)
    assert "Crop applied" in capture._status_label.text()
    assert capture.session_state()["fps"] == pytest.approx(120.0)
