"""Movesense log decoding, npz storage and placement on the video timeline."""

from __future__ import annotations

import asyncio
import json
import time

import numpy as np
import pytest

from app.movesense import data as msdata
from app.movesense import simulator as sim
from app.movesense.convert import parse_log
from app.movesense.device import MovesenseDevice
from app.movesense.session import LogConfig, MovesenseSession
from app.movesense.timesync import clock_pair


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


def _connect(serial):
    return MovesenseDevice(sim.SimulatedTransport(serial), timeout=2.0)


def write_recording_sidecars(prefix: str, n: int = 40, fps: float = 50.0) -> np.ndarray:
    """``_sync.json`` + ``_timestamps.csv`` for frames starting now; returns frame unix ns."""
    pair = clock_pair()
    with open(f"{prefix}_sync.json", "w") as fh:
        json.dump(
            {"fps": fps, "rec_start_perf_ns": pair.perf_ns, "rec_start_unix_ns": pair.unix_ns}, fh
        )
    perf = pair.perf_ns + (np.arange(n) * 1e9 / fps).astype(np.int64)
    with open(f"{prefix}_timestamps.csv", "w", newline="") as fh:
        fh.write(
            "frame,hw_left_ns,hw_right_ns,abs_delta_us,frame_id_left,frame_id_right,"
            "t_left_ns,t_right_ns,valid_left,valid_right\n"
        )
        for i, p in enumerate(perf):
            tl = "" if i == 3 else str(p)  # one missing left time → right/interp
            fh.write(f"{i},,,,{i},{i},{tl},{p},1,1\n")
    return pair.unix_ns + (perf - pair.perf_ns)


def recorded_session(prefix: str, seconds: float = 0.6) -> MovesenseSession:
    s = MovesenseSession.new(prefix, "SIM7", LogConfig(), connect=_connect)
    asyncio.run(s.start())
    time.sleep(seconds)
    asyncio.run(s.stop_and_download(reboot_wait_s=0))
    return s


def test_parse_simulated_log():
    log = {
        "start_rel_ms": 1000.0,
        "stop_rel_ms": 3000.0,
        "paths": ["/Meas/ECG/250/mV", "/Meas/IMU6/52", "/Meas/HR"],
        "time_detailed": {"relativeTime": 1000, "utcTime": 5_000_000},
    }
    d = parse_log(sim.synth_log(log, 60.0, 0.0))
    assert d.time_detailed == (1000, 5_000_000)
    assert set(d.streams) == {"ecg", "acc", "gyro", "hr"}
    assert d.streams["ecg"].rate_hz == pytest.approx(250, rel=0.01)
    assert d.streams["acc"].rate_hz == pytest.approx(52, rel=0.02)
    assert d.streams["acc"].values.shape[1] == 3
    assert d.streams["ecg"].gaps == 0
    hr = d.streams["hr"]
    assert hr.values.shape[1] == 2 and hr.values[0, 0] == 60
    assert hr.t_rel_ms[0] == pytest.approx(2000)  # first beat after one RR


def test_gap_detection():
    content = {
        "Samples": [
            {"MeasEcgmV": {"Timestamp": 0, "Samples": [0.0] * 4}},
            {"MeasEcgmV": {"Timestamp": 16, "Samples": [0.0] * 4}},
            {"MeasEcgmV": {"Timestamp": 48, "Samples": [0.0] * 4}},  # one chunk lost
            {"MeasEcgmV": {"Timestamp": 64, "Samples": [0.0] * 4}},
        ]
    }
    s = parse_log(content).streams["ecg"]
    assert s.gaps == 1 and s.rate_hz == pytest.approx(250)
    assert s.t_rel_ms[4:8].tolist() == [16, 20, 24, 28]


def test_session_data_lands_inside_the_recording(tmp_path):
    prefix = str(tmp_path / "rec")
    frames = write_recording_sidecars(prefix)
    s = recorded_session(prefix)
    loaded = msdata.load_for_prefix(prefix)
    assert loaded is not None
    data, session = loaded
    assert session.record.serial == "SIM7"
    assert data.aligned and data.meta["clock_anchored"]
    t = data.t_unix_ns["ecg"]
    # sensor samples start at the log start, i.e. within ~0.5 s of the video start
    assert abs(int(t[0]) - int(frames[0])) < 500_000_000
    assert np.all(np.diff(t) > 0)
    # npz cache is written and reused
    assert (tmp_path / "rec_movesense.npz").exists()
    again, _ = msdata.load_for_prefix(prefix)
    np.testing.assert_array_equal(again.t_unix_ns["ecg"], t)
    assert again.streams["ecg"].rate_hz == pytest.approx(data.streams["ecg"].rate_hz)
    assert s.record.files == ["rec_movesense_log1.json"]


def test_offset_saved_without_rebuild(tmp_path):
    prefix = str(tmp_path / "rec")
    recorded_session(prefix, 0.2)
    data, session = msdata.load_for_prefix(prefix)
    msdata.save_offset(session, -120.0)
    rec = json.loads((tmp_path / "rec_movesense.json").read_text())
    assert rec["offset_ms"] == -120.0
    npz_mtime = (tmp_path / "rec_movesense.npz").stat().st_mtime
    _d, s2 = msdata.load_for_prefix(prefix)
    assert s2.record.offset_ms == -120.0
    assert (tmp_path / "rec_movesense.npz").stat().st_mtime == npz_mtime


def test_video_frame_times(tmp_path):
    prefix = str(tmp_path / "rec")
    frames = write_recording_sidecars(prefix, n=10)
    got = msdata.video_frame_unix_ns(f"{prefix}_timestamps.csv", f"{prefix}_sync.json")
    np.testing.assert_array_equal(got, frames)
    (tmp_path / "rec_sync.json").write_text("{}")  # old recording: no anchor
    assert msdata.video_frame_unix_ns(f"{prefix}_timestamps.csv", f"{prefix}_sync.json") is None


def test_import_and_export(tmp_path):
    src = tmp_path / "other_tool.json"
    log = {
        "start_rel_ms": 0.0,
        "stop_rel_ms": 1000.0,
        "paths": ["/Meas/ECG/250/mV"],
        "time_detailed": {"relativeTime": 0, "utcTime": 1_700_000_000_000_000},
    }
    src.write_text(json.dumps(sim.synth_log(log, 60.0, 0.0)))
    prefix = str(tmp_path / "rec")
    msdata.import_log(prefix, str(src))
    data, session = msdata.load_for_prefix(prefix)
    assert session.record.serial == "imported" and not data.meta["clock_anchored"]
    # identity clock: sensor UTC taken as host wall time
    assert int(data.t_unix_ns["ecg"][0]) == 1_700_000_000_000_000_000
    files = data.export_csv(prefix)
    assert files == [f"{prefix}_movesense_ecg.csv"]
    head = open(files[0]).read().splitlines()[:2]
    assert head[0] == "t_sensor_ms,t_unix_ns,mV"
    assert head[1].startswith("0.000,1700000000000000000,")
