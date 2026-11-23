"""Live streaming: reassembly, payload decoding, recorder, stream sessions (simulator)."""

from __future__ import annotations

import asyncio
import os
import struct

import numpy as np
import pytest

from app.movesense import gsp
from app.movesense import simulator as sim
from app.movesense.data import load_for_prefix
from app.movesense.device import MovesenseDevice
from app.movesense.session import LogConfig, MovesenseSession, State
from app.movesense.stream import (
    ECG_LSB_MV,
    PART1_MAX,
    DecodeError,
    Reassembler,
    StreamRecorder,
    decode,
)

DATA, PART2 = gsp.Resp.DATA, gsp.Resp.DATA_PART2


@pytest.fixture(autouse=True)
def _fresh_sensors():
    sim.SENSORS.clear()
    yield
    sim.SENSORS.clear()


class TestReassembler:
    def test_short_packet_passes(self):
        r = Reassembler()
        assert r.feed(DATA, 5, b"x" * 68) == [b"x" * 68]

    def test_split_packet_is_joined(self):
        r = Reassembler()
        assert r.feed(DATA, 5, b"a" * PART1_MAX) == []
        assert r.feed(PART2, 5, b"b" * 46) == [b"a" * PART1_MAX + b"b" * 46]

    def test_refs_are_independent_and_orphans_counted(self):
        r = Reassembler()
        r.feed(DATA, 1, b"a" * PART1_MAX)
        assert r.feed(DATA, 2, b"c" * 10) == [b"c" * 10]
        assert r.feed(PART2, 3, b"zz") == [] and r.orphans == 1
        # a held packet without part 2 is released by the next DATA of its ref
        assert r.feed(DATA, 1, b"d" * 5) == [b"a" * PART1_MAX, b"d" * 5]


class TestDecode:
    def test_ecg_raw(self):
        raw = [100, -200, 300, 0]
        p = decode("/Meas/ECG/250", struct.pack("<I4i", 1000, *raw))
        assert len(p) == 1 and p[0].kind == "ecg"
        np.testing.assert_allclose(p[0].values, np.array(raw) * ECG_LSB_MV)
        np.testing.assert_allclose(p[0].t_ms, [1000, 1004, 1008, 1012])

    def test_imu9_blocks(self):
        acc = [(1, 2, 3), (4, 5, 6)]
        gyro = [(7, 8, 9), (10, 11, 12)]
        magn = [(13, 14, 15), (16, 17, 18)]
        body = b"".join(struct.pack("<3f", *v) for v in acc + gyro + magn)
        out = decode("/Meas/IMU9/104", struct.pack("<I", 50) + body)
        assert [p.kind for p in out] == ["acc", "gyro", "magn"]
        np.testing.assert_allclose(out[1].values, gyro)
        assert out[0].t_ms[1] == pytest.approx(50 + 1000 / 104)

    def test_imu6_and_single(self):
        body = struct.pack("<I", 0) + struct.pack("<6f", 0, 0, 9.8, 1, 2, 3)
        out = decode("/Meas/IMU6/52", body)
        assert [p.kind for p in out] == ["acc", "gyro"] and out[0].values.shape == (1, 3)
        out = decode("/Meas/Acc/52", struct.pack("<I3f", 0, 0, 0, 9.8))
        assert out[0].kind == "acc"

    def test_hr(self):
        p = decode("/Meas/HR", struct.pack("<fHH", 72.0, 830, 840))[0]
        np.testing.assert_allclose(p.values, [[72, 830], [72, 840]])
        p = decode("/Meas/HR", struct.pack("<fBHH", 60.0, 1, 1000, 999))[0]  # count prefix
        np.testing.assert_allclose(p.values, [[60, 1000]])

    def test_bad_payloads_raise(self):
        with pytest.raises(DecodeError):
            decode("/Meas/ECG/250", struct.pack("<I", 0) + b"abc")
        with pytest.raises(DecodeError):
            decode("/Meas/Acc/52", struct.pack("<I3f", 0, 1e9, 0, 0))  # implausible
        with pytest.raises(DecodeError):
            decode("/Meas/Temp", b"12345678")


class TestRecorder:
    def _ecg(self, t0, n=16):
        return struct.pack(f"<I{n}i", t0, *range(n))

    def test_loss_rate_and_clock(self, tmp_path):
        rec = StreamRecorder(["/Meas/ECG/250", "/Meas/HR"], raw_path=str(tmp_path / "raw.bin"))
        host0 = 1_700_000_000_000_000_000
        for i in range(10):
            if i == 4:
                continue  # one packet lost
            t0 = i * 64  # 16 samples @ 250 Hz = 64 ms
            rec.on_packet("/Meas/ECG/250", self._ecg(t0), host0 + int((t0 + 60 + 5) * 1e6))
        rec.on_packet("/Meas/HR", struct.pack("<fH", 70.0, 857), host0)
        rec.on_packet("/Meas/ECG/250", b"bad", host0)
        st = rec.stats()
        assert st["ecg"]["lost"] == 1 and st["ecg"]["packets"] == 9
        assert st["ecg"]["hz"] == pytest.approx(250, rel=0.15)
        assert rec.decode_errors["/Meas/ECG/250"] == 1
        snap = rec.snapshot(10.0)
        assert snap["ecg"][0][-1] == pytest.approx(0.0) and len(snap["ecg"][1]) == 144
        data = rec.to_data({"serial": "X"})
        rec.close()
        assert data.streams["ecg"].gaps == 1 and data.meta["mode"] == "stream"
        # host time = sensor ms mapped with the minimum latency (5 ms here)
        t_ms = data.streams["ecg"].t_rel_ms
        expected = host0 + (t_ms + 5) * 1e6
        np.testing.assert_allclose(data.t_unix_ns["ecg"], expected, atol=2e6)
        assert (tmp_path / "raw.bin").stat().st_size > 9 * 64


def _connect(serial):
    return MovesenseDevice(sim.SimulatedTransport(serial), timeout=2.0)


def test_simulator_stream_split_packets_and_loss():
    async def go():
        async with _connect("SIM1") as dev:
            rec = StreamRecorder(["/Meas/IMU6/52"])  # 196-byte payload → DATA + PART2
            await dev.subscribe("/Meas/IMU6/52", lambda b: rec.on_packet("/Meas/IMU6/52", b))
            await asyncio.sleep(0.6)
            return rec

    rec = asyncio.run(go())
    st = rec.stats()
    assert st["acc"]["packets"] >= 2 and st["gyro"]["samples"] == st["acc"]["samples"]
    assert not any(rec.decode_errors.values())


def test_stream_session_saves_npz(tmp_path):
    sensor = sim.get_sensor("SIM2")
    sensor.stream_drop = 0.3
    prefix = str(tmp_path / "ms_stream")

    async def go():
        async with _connect("SIM2") as dev:
            s = MovesenseSession.new(prefix, "SIM2", LogConfig(), sensor_only=True, mode="stream")
            assert s.record.paths == ["/Meas/ECG/250", "/Meas/IMU6/52", "/Meas/HR"]
            rec = StreamRecorder(s.record.paths)
            await s.start_stream(rec, dev)
            assert s.state == State.LOGGING
            await asyncio.sleep(1.0)
            data = await s.stop_stream()
            return s, data

    s, data = asyncio.run(go())
    assert s.state == State.DOWNLOADED and s.record.mode == "stream"
    assert data.streams["ecg"].gaps > 0  # 30 % of packets dropped
    loaded = load_for_prefix(prefix)
    assert loaded is not None
    d2, s2 = loaded
    assert s2.record.mode == "stream" and d2.aligned
    assert set(d2.streams) >= {"ecg", "acc", "gyro"}
    assert abs(int(d2.t_unix_ns["ecg"][0]) - __import__("time").time_ns()) < 5e9


def test_stream_needs_connection(tmp_path):
    s = MovesenseSession.new(str(tmp_path / "x"), "SIM3", LogConfig(), mode="stream")
    with pytest.raises(RuntimeError, match="Connect"):
        asyncio.run(s.start_stream(StreamRecorder(s.record.paths), None))


def test_unsaved_stream_writes_nothing_until_saved(tmp_path):
    prefix = str(tmp_path / "ms_check")

    async def go():
        async with _connect("SIM4") as dev:
            s = MovesenseSession.new(prefix, "SIM4", LogConfig(), sensor_only=True, mode="stream")
            rec = StreamRecorder(s.record.paths, keep_raw=True)
            await s.start_stream(rec, dev, persist=False)
            await asyncio.sleep(0.5)
            await s.stop_stream(save=False)
            return s

    s = asyncio.run(go())
    assert s.state == State.STOPPED and s.unsaved_stream
    assert not list(tmp_path.iterdir())  # nothing on disk
    npz = s.save_stream(str(tmp_path / "sub" / "kept"))
    assert s.state == State.DOWNLOADED and not s.unsaved_stream
    assert npz.endswith("kept_movesense.npz") and os.path.exists(npz)
    raw = tmp_path / "sub" / "kept_movesense_stream_raw.bin"
    assert raw.stat().st_size > 100
    data, s2 = load_for_prefix(str(tmp_path / "sub" / "kept"))
    assert s2.record.prefix == "kept" and "ecg" in data.streams
