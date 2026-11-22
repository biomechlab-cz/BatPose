"""Movesense plots under the 3D view: loading, cursor/seek mapping, manual offset."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.gui.sensor_plots import SensorPlotsWidget
from app.movesense import simulator as sim
from tests.unit.test_movesense_data import recorded_session, write_recording_sidecars


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


@pytest.fixture
def recording(tmp_path):
    prefix = str(tmp_path / "rec")
    frames = write_recording_sidecars(prefix, n=40, fps=50.0)
    recorded_session(prefix, 0.5)
    return f"{prefix}_left.avi", f"{prefix}_right.avi", frames


def test_hidden_without_sensor_data(qtbot, tmp_path):
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    assert (
        w.set_recording(str(tmp_path / "x_left.avi"), str(tmp_path / "x_right.avi"), 10, 30) is None
    )
    assert not w.isVisible() and w.data is None


def test_loads_and_maps_frames(qtbot, recording):
    left, right, frames = recording
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    msg = w.set_recording(left, right, 40, 50.0)
    assert "clock-aligned" in msg and "NOT" not in msg
    assert w.data is not None and set(w.data.streams) >= {
        "ecg",
        "acc",
        "gyro",
    }  # < 1 beat: no HR yet
    assert w.frame_x(0) == 0.0
    assert w.frame_x(10) == pytest.approx(0.2)
    assert w.frame_at(0.2) == 10 and w.frame_at(-5) == 0 and w.frame_at(99) == 39
    # sensor x is seconds since frame 0; the log started right after the video
    x = w._x_of("ecg")
    assert -0.5 < x[0] < 0.5


def test_offset_shifts_and_persists(qtbot, recording, tmp_path):
    left, right, _ = recording
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    w.set_recording(left, right, 40, 50.0)
    x0 = w._x_of("ecg")[0]
    w.nudge_offset(100, save=True)
    assert w._x_of("ecg")[0] == pytest.approx(x0 + 0.1)
    rec = json.loads((tmp_path / "rec_movesense.json").read_text())
    assert rec["offset_ms"] == 100
    # reopening restores the offset
    w2 = SensorPlotsWidget()
    qtbot.addWidget(w2)
    w2.set_recording(left, right, 40, 50.0)
    assert w2.offset_ms == 100


def test_pose_overlay_trace(qtbot, recording):
    left, right, _ = recording
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    w.set_recording(left, right, 40, 50.0)
    T = 40
    j = np.zeros((T, 1, 17, 3), np.float32)
    t = np.arange(T) / 50.0
    j[:, 0, :, :] = 0.5
    j[:, 0, :, 2] = (0.1 * np.sin(2 * np.pi * t))[:, None]  # world Z-up bobbing
    w.set_pose(j, world=True)
    w._pose_check.setChecked(True)
    assert w._pose_trace is not None and len(w._pose_trace) == T
    assert np.nanmax(np.abs(w._pose_trace)) > 0.5


def test_sensor_only_recording(qtbot, tmp_path):
    prefix = str(tmp_path / "ms_1")
    recorded_session(prefix, 0.4)
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    msg = w.set_sensor_only(prefix)
    assert msg and "sensor only" in msg
    assert w.sensor_only and w.data is not None
    assert w._x_of("ecg")[0] == pytest.approx(0.0, abs=0.05)
    assert not w._pose_check.isVisibleTo(w)
    got = []
    w.seek_frame.connect(got.append)
    w.region_select = True
    regions = []
    w.region_changed.connect(lambda lo, hi: regions.append((lo, hi)))
    w.set_region(0.1, 0.3, emit=True)
    assert regions == [(0.1, 0.3)] and w.region == (0.1, 0.3)
    w.clear_region()
    assert w.region is None


def test_reload_offset_mirrors_without_saving(qtbot, recording, tmp_path):
    left, right, _ = recording
    a, b = SensorPlotsWidget(), SensorPlotsWidget()
    qtbot.addWidget(a)
    qtbot.addWidget(b)
    a.set_recording(left, right, 40, 50.0)
    b.set_recording(left, right, 40, 50.0)
    a.offset_changed.connect(lambda ms: b.reload_offset(ms, a.prefix))
    a.nudge_offset(100, save=False)
    assert b.offset_ms == 100
    b.reload_offset(5, prefix="other")  # different recording → ignored
    assert b.offset_ms == 100


def test_unaligned_recording_falls_back(qtbot, recording, tmp_path):
    left, right, _ = recording
    (tmp_path / "rec_sync.json").write_text("{}")
    w = SensorPlotsWidget()
    qtbot.addWidget(w)
    msg = w.set_recording(left, right, 40, 50.0)
    assert "NOT clock-aligned" in msg
    assert w._x_of("ecg")[0] == pytest.approx(0.0, abs=0.05)
