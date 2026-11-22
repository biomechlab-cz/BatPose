"""Movesense data in the Analysis tab: sensor-only recordings, segment stats, sync."""

from __future__ import annotations

import pytest

from app.gui.analysis_tab import AnalysisTab
from app.movesense import simulator as sim
from tests.ui.test_biomech_scenarios import _make_standing_pose3d
from tests.unit.test_movesense_data import recorded_session, write_recording_sidecars


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


def _cell(tab, label: str, col: int) -> str:
    from app.movesense.stats import ROWS

    row = [r for r, _u in ROWS].index(label)
    return tab._sensor_table.item(row, col).text()


def test_sensor_only_recording(qtbot, tmp_path):
    prefix = str(tmp_path / "ms_20260101_120000")
    recorded_session(prefix, 0.5)
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.show()
    msg = tab.open_sensor_recording(prefix)
    assert msg and tab.sensor_plots.sensor_only
    assert not tab._plot_widget.isVisible() and tab.sensor_plots.isVisible()
    assert tab._stats_tabs.currentIndex() == tab._sensor_tab_index
    assert int(_cell(tab, "ECG samples", 0)) > 50
    assert _cell(tab, "ECG samples", 1) == "—"
    tab.sensor_plots.set_region(0.0, 0.2, emit=True)  # what a drag on the plots does
    seg = int(_cell(tab, "ECG samples", 1))
    assert 30 < seg < int(_cell(tab, "ECG samples", 0))


def test_video_recording_with_pose(qtbot, tmp_path):
    prefix = str(tmp_path / "rec")
    write_recording_sidecars(prefix, n=30, fps=50.0)
    recorded_session(prefix, 0.5)
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.show()
    tab.load_pose3d(_make_standing_pose3d(tmp_path, T=30, fps=50.0))
    msg = tab.set_sensor_recording(f"{prefix}_left.avi", f"{prefix}_right.avi")
    assert msg and "clock-aligned" in msg
    assert tab._plot_widget.isVisible() and not tab.sensor_plots.sensor_only
    # the angle ROI drives the sensor segment stats
    tab._roi_region.setRegion((0.0, 0.3))
    tab._roi_region.setVisible(True)
    tab._on_evaluate_segment()
    assert tab.sensor_plots.region == pytest.approx((0.0, 0.3))
    assert _cell(tab, "ECG samples", 1) != "—"
    tab._on_clear_roi()
    assert tab.sensor_plots.region is None and _cell(tab, "ECG samples", 1) == "—"


def test_loading_pose_leaves_sensor_only_mode(qtbot, tmp_path):
    prefix = str(tmp_path / "ms_1")
    recorded_session(prefix, 0.3)
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.show()
    tab.open_sensor_recording(prefix)
    tab.load_pose3d(_make_standing_pose3d(tmp_path, T=20))
    assert not tab.sensor_plots.sensor_only and tab.sensor_plots.data is None
    assert tab._plot_widget.isVisible()


def test_main_window_opens_sensor_recording(qtbot, tmp_path, monkeypatch):
    from app.gui.main_window import MainWindow

    prefix = str(tmp_path / "ms_2")
    recorded_session(prefix, 0.3)
    win = MainWindow()
    qtbot.addWidget(win)
    win.open_sensor_recording(prefix)
    assert win._recon_tab._sensor_plots.sensor_only
    assert win._analysis_tab.sensor_plots.sensor_only
    assert win._tabs.currentWidget() is win._recon_tab
    # offset changed in one tab is mirrored in the other
    win._recon_tab._sensor_plots.nudge_offset(50)
    assert win._analysis_tab.sensor_plots.offset_ms == 50
