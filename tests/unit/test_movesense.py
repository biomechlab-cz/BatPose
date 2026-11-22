"""Movesense GSP protocol, clock sync, device client and session (simulated sensor)."""

from __future__ import annotations

import asyncio
import json
import struct

import numpy as np
import pytest

from app.movesense import gsp
from app.movesense import simulator as sim
from app.movesense.device import ConnectionLost, MovesenseDevice
from app.movesense.session import (
    LogConfig,
    MovesenseSession,
    State,
    find_pending,
    sidecar_path,
)
from app.movesense.timesync import (
    Anchor,
    RecordingClock,
    SensorClock,
    rel_ms_to_utc_us,
    to_video_seconds,
)


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


def sim_device(serial: str = "SIM001") -> MovesenseDevice:
    return MovesenseDevice(sim.SimulatedTransport(serial), timeout=2.0)


# ── gsp ─────────────────────────────────────────────────────────────────────


class TestGsp:
    def test_command_frames(self):
        assert gsp.cmd_hello(7) == b"\x00\x07"
        assert gsp.cmd_get(3, "/Time") == b"\x04\x03/Time\x00"
        assert gsp.cmd_datalogger_config(1, ["/a", "/b"]) == b"\x06\x01/a\x00/b\x00"
        assert gsp.cmd_utc_time(2, 1) == b"\x08\x02" + struct.pack("<Q", 1)
        assert gsp.cmd_datalogger_state(9, gsp.DLState.LOGGING) == b"\x09\x09\x03"
        assert gsp.cmd_fetch_log(4, 258) == b"\x03\x04\x02\x01\x00\x00"
        with pytest.raises(ValueError):
            gsp.frame(gsp.Cmd.GET, 256)

    def test_parse_command_and_data(self):
        n = gsp.parse_notification(b"\x01\x05\xc8\x00abc")
        assert (n.is_command, n.ref, n.status, n.payload) == (True, 5, 200, b"abc")
        d = gsp.parse_notification(b"\x02\x05" + struct.pack("<I", 16) + b"xy")
        assert d.is_data and d.status is None
        assert gsp.parse_fetch_chunk(d.payload) == (16, b"xy")

    def test_hello_has_no_status(self):
        raw = b"\x01\x02\x01" + "\x00".join(["123", "Flash", "mac", "DL", "2.3.1", "2.3"]).encode()
        n = gsp.parse_notification(raw, no_status=True)
        info = gsp.parse_hello(n.payload)
        assert (info.protocol_version, info.serial, info.app_version) == (1, "123", "2.3.1")

    def test_logbook_entries(self):
        body = bytes([2]) + struct.pack("<IIQ", 1, 10, 100) + struct.pack("<IIQ", 2, 20, 200)
        assert gsp.parse_logbook_entries(body) == [
            gsp.LogEntry(1, 10, 100),
            gsp.LogEntry(2, 20, 200),
        ]

    def test_energy_and_time(self):
        assert gsp.parse_energy(struct.pack("<BHB", 80, 3000, 9)) == gsp.Energy(80, 3000, 9)
        assert gsp.parse_utc_time(struct.pack("<q", -5)) == -5


# ── timesync ────────────────────────────────────────────────────────────────


class TestTimesync:
    def test_identity_without_anchors(self):
        assert SensorClock.fit([]).to_host_unix_ns(1)[()] == 1000

    def test_offset_and_drift_fit(self):
        host0 = 1_700_000_000_000_000_000
        # sensor UTC is 5 ms behind at t=0 and runs 50 ppm fast
        anchors = []
        for host_s in (0, 600, 1800):
            host = host0 + host_s * 10**9
            sensor_ns = host - 5_000_000 + int(host_s * 1e9 * 50e-6)
            anchors.append(Anchor("a", host, 0, sensor_utc_us=sensor_ns // 1000))
        clock = SensorClock.fit(anchors)
        assert clock.drift_ppm == pytest.approx(50, abs=0.5)
        got = clock.to_host_unix_ns(anchors[1].sensor_utc_us)[()]
        assert abs(got - anchors[1].host_unix_ns) < 2_000  # < 2 µs

    def test_time_detailed_mapping(self):
        utc = rel_ms_to_utc_us([1000, 1500], 1000, 5_000_000)
        assert utc.tolist() == [5_000_000, 5_500_000]

    def test_recording_clock(self, tmp_path):
        p = tmp_path / "x_sync.json"
        p.write_text(json.dumps({"rec_start_perf_ns": 100, "rec_start_unix_ns": 10_000}))
        rc = RecordingClock.from_sync_json(p)
        assert rc.perf_to_unix_ns(150)[()] == 10_050
        assert rc.unix_to_perf_ns(10_050)[()] == 150
        p.write_text("{}")
        assert RecordingClock.from_sync_json(p) is None

    def test_video_seconds_with_offset(self):
        s = to_video_seconds([2_000_000_000], 1_000_000_000, offset_ms=-250)
        assert s[0] == pytest.approx(0.75)


# ── LogConfig ───────────────────────────────────────────────────────────────


class TestLogConfig:
    def test_defaults(self):
        assert LogConfig().paths() == ["/Meas/ECG/250/mV", "/Meas/IMU6/52", "/Meas/HR"]

    def test_mixed_imu_rates_use_separate_paths(self):
        c = LogConfig(ecg_hz=None, acc_hz=104, gyro_hz=52, hr=False)
        assert c.paths() == ["/Meas/Acc/104", "/Meas/Gyro/52"]

    def test_imu9(self):
        assert "/Meas/IMU9/26" in LogConfig(acc_hz=26, gyro_hz=26, magn_hz=26).paths()

    def test_warnings(self):
        assert any("200" in w for w in LogConfig().warnings())  # 250 Hz > safe max
        assert any("not a supported" in w for w in LogConfig(ecg_hz=300).warnings())
        assert LogConfig(ecg_hz=200).warnings() == []
        assert LogConfig(ecg_hz=None, acc_hz=None, gyro_hz=None, hr=False).warnings()


# ── device over the simulator ───────────────────────────────────────────────


class TestDevice:
    def test_hello_state_energy_time(self):
        async def go():
            async with sim_device() as dev:
                info = await dev.hello()
                assert info.serial == "SIM001"
                assert await dev.dl_state() == gsp.DLState.READY
                assert (await dev.energy()).level_pct == 87
                a = await dev.set_utc()
                b = await dev.read_utc("check")
                assert a.rtt_ns is not None and a.rtt_ns >= 0
                # sensor clock follows the host after being set
                assert abs(b.sensor_utc_us * 1000 - b.host_unix_ns) < 50_000_000

        run(go())

    def test_log_fetch_roundtrip(self, tmp_path):
        async def go():
            async with sim_device() as dev:
                await dev.configure(["/Meas/ECG/250/mV"])
                await dev.start_logging()
                await asyncio.sleep(0.2)
                await dev.stop_logging()
                entries, more = await dev.list_logs()
                assert [e.id for e in entries] == [1] and not more
                size = await dev.fetch_log(1, tmp_path / "log.bin")
                data = json.loads((tmp_path / "log.bin").read_bytes())
                assert size > 0
                assert "TimeDetailed" in data["Samples"][0]
                with pytest.raises(gsp.GspError) as ei:
                    await dev.fetch_log(9, tmp_path / "none.bin")
                assert ei.value.status == 404
                assert not (tmp_path / "none.bin").exists()

        run(go())

    def test_config_always_logs_time_detailed(self):
        async def go():
            async with sim_device() as dev:
                paths = await dev.configure(["/Meas/HR", "/Meas/HR"])
                assert paths == ["/Meas/HR", "/Time/Detailed"]
                assert sim.get_sensor("SIM001").config == paths

        run(go())

    def test_link_loss_fails_pending_command(self):
        async def go():
            transport = sim.SimulatedTransport("SIM001")
            dev = MovesenseDevice(transport, timeout=2.0)
            lost = []
            dev.on_disconnect = lambda: lost.append(True)
            await dev.connect()
            transport.drop_link()
            await asyncio.sleep(0)
            assert lost == [True] and not dev.connected
            with pytest.raises(ConnectionLost):
                await dev.hello()

        run(go())

    def test_out_of_range_connect_fails(self):
        sim.get_sensor("SIM001").in_range = False
        with pytest.raises(ConnectionLost):
            run(sim_device().connect())


# ── session ─────────────────────────────────────────────────────────────────


def _session(tmp_path, serial="SIM001", **kw) -> MovesenseSession:
    return MovesenseSession.new(str(tmp_path / "rec1"), serial, LogConfig(**kw), connect=sim_device)


class TestSession:
    def test_full_cycle_with_out_of_range(self, tmp_path):
        s = _session(tmp_path)
        run(s.start())
        assert s.state == State.LOGGING
        sensor = sim.get_sensor("SIM001")
        assert sensor.dl_state == gsp.DLState.LOGGING

        # Subject walks away: the session can't reach the sensor, which keeps logging.
        sensor.in_range = False
        with pytest.raises(ConnectionLost):
            run(s.check())
        assert sensor.dl_state == gsp.DLState.LOGGING
        sensor.in_range = True

        # Restart-safe: reload from the sidecar.
        assert find_pending(str(tmp_path)) == [sidecar_path(str(tmp_path / "rec1"))]
        s2 = MovesenseSession.load(s.sidecar, connect=sim_device)
        files = run(s2.stop_and_download(erase=True, reboot_wait_s=0))
        assert s2.state == State.DOWNLOADED
        assert [p.endswith("rec1_movesense_log1.json") for p in files] == [True]
        assert sensor.logs == {}  # erased
        assert find_pending(str(tmp_path)) == []

        labels = [a.label for a in s2.anchors]
        assert labels == ["set_utc", "log_start", "stop", "log_stop"]
        rec = json.loads((tmp_path / "rec1_movesense.json").read_text())
        assert rec["paths"][-1] == "/Time/Detailed" and rec["log_ids"] == [1]

    def test_only_new_logs_are_downloaded(self, tmp_path):
        sensor = sim.get_sensor("SIM001")
        for _ in range(3):
            sensor.start()
            sensor.stop()
        s = _session(tmp_path)
        run(s.start())
        files = run(s.stop_and_download(reboot_wait_s=0))
        assert s.record.logs_before == [1, 2, 3]
        assert s.record.log_ids == [4]
        assert len(files) == 1

    def test_refuses_when_old_logs_are_ambiguous(self, tmp_path):
        sensor = sim.get_sensor("SIM001")
        for _ in range(5):  # listing shows 4 and reports "more"
            sensor.start()
            sensor.stop()
        with pytest.raises(RuntimeError, match="too many old logs"):
            run(_session(tmp_path).start())
        assert sensor.dl_state == gsp.DLState.READY

    def test_drift_is_measured(self, tmp_path):
        sim.get_sensor("SIM001", drift_ppm=0.0)
        s = _session(tmp_path)
        run(s.start())
        run(s.stop_and_download(reboot_wait_s=0))
        # finite, fitted from 2+ anchors (they are only ms apart here, so host
        # scheduling jitter alone can read as >1e5 ppm: no magnitude check)
        assert np.isfinite(s.sensor_clock().drift_ppm)

    def test_refuses_when_sensor_already_logging(self, tmp_path):
        sim.get_sensor("SIM001").start()
        with pytest.raises(RuntimeError, match="already logging"):
            run(_session(tmp_path).start())

    def test_retry_download_after_link_loss(self, tmp_path):
        s = _session(tmp_path)
        run(s.start())
        sensor = sim.get_sensor("SIM001")
        sensor.in_range = False
        with pytest.raises(ConnectionLost):
            run(s.stop_and_download(reboot_wait_s=0))
        assert s.state == State.LOGGING
        sensor.in_range = True
        run(s.stop_and_download(reboot_wait_s=0))
        assert s.state == State.DOWNLOADED


def test_simulated_log_content_shape():
    log = {
        "start_rel_ms": 0.0,
        "stop_rel_ms": 2000.0,
        "paths": ["/Meas/ECG/250/mV", "/Meas/IMU6/52", "/Meas/HR"],
        "time_detailed": {"relativeTime": 0, "utcTime": 1},
    }
    content = sim.synth_log(log, 60.0, 0.0)
    kinds = {next(iter(s)) for s in content["Samples"]}
    assert kinds == {"TimeDetailed", "MeasEcgmV", "MeasIMU6", "MeasHR"}
    ecg = [s["MeasEcgmV"] for s in content["Samples"] if "MeasEcgmV" in s]
    n = sum(len(c["Samples"]) for c in ecg)
    assert n == pytest.approx(500, abs=sim.ECG_CHUNK)
    ts = np.array([c["Timestamp"] for c in ecg])
    assert np.all(np.diff(ts) > 0)


# ── trace / diagnostics ─────────────────────────────────────────────────────


class _SilentTransport:
    """Accepts writes, never answers (a firmware that ignores a command)."""

    name = "Movesense SILENT"

    async def connect(self, on_notify, on_disconnect):
        pass

    async def write(self, data):
        pass

    async def disconnect(self):
        pass


def test_timeout_names_the_operation(caplog):
    import asyncio
    import logging

    import pytest

    from app.movesense.device import MovesenseDevice

    async def go():
        async with MovesenseDevice(_SilentTransport(), timeout=0.05) as dev:
            await dev.configure(["/Meas/HR"])

    with caplog.at_level(logging.DEBUG, logger="app.movesense"):
        with pytest.raises(TimeoutError, match="configure DataLogger"):
            asyncio.run(go())
    assert any("TX ref=" in r.getMessage() for r in caplog.records)
    assert any("TIMEOUT" in r.getMessage() for r in caplog.records)


def test_trace_logs_replies(caplog):
    import asyncio
    import logging

    from app.movesense import simulator as sim
    from app.movesense.session import default_device

    sim.SENSORS.clear()

    async def go():
        async with default_device("SIM77") as dev:
            await dev.hello()
            await dev.dl_state()

    with caplog.at_level(logging.DEBUG, logger="app.movesense"):
        asyncio.run(go())
    msgs = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("RX ref=") and "status=200" in m for m in msgs)
    sim.SENSORS.clear()


def test_scan_helpers():
    import asyncio

    from app.movesense.session import scan, serial_from_name

    found = asyncio.run(scan(simulated=True))
    assert [serial_from_name(n) for n, _a, _r in found] == ["SIM000001", "SIM000002"]
    assert serial_from_name("Movesense 233830000123") == "233830000123"


def test_file_logger_is_idempotent(tmp_path, monkeypatch):
    import logging

    from app import logfiles

    monkeypatch.setattr(logfiles, "LOG_DIR", tmp_path)
    name = "app.test_logfiles"
    p1 = logfiles.file_logger(name, "x.log")
    p2 = logfiles.file_logger(name, "x.log")
    logger = logging.getLogger(name)
    assert p1 == p2 and len(logger.handlers) == 1
    logger.info("hello")
    logger.handlers[0].flush()
    assert "hello" in (tmp_path / "x.log").read_text(encoding="utf-8")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
