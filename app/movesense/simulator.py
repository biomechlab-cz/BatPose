"""In-process fake Movesense sensor speaking GSP.

Used by the tests and by the GUI when the serial starts with ``SIM`` (no
hardware needed), the same way :class:`app.capture.simulator.SimulatorCapture`
stands in for the FLIR cameras.

Sensor state lives in :data:`SENSORS` keyed by serial, so it survives
disconnect/reconnect exactly like a real sensor that keeps logging while out of
range.  Downloaded "logs" are JSON in the shape ``sbem2json`` produces
(``{"Samples": [{"TimeDetailed": …}, {"MeasEcgmV": …}, …]}``), not SBEM.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import struct
import time

from app.movesense import gsp
from app.movesense.device import ConnectionLost

ECG_CHUNK = 16
IMU_CHUNK = 8
FETCH_CHUNK = 160


class SimulatedSensor:
    def __init__(self, serial: str, *, drift_ppm: float = 0.0, hr_bpm: float = 70.0):
        self.serial = serial
        self.drift_ppm = drift_ppm
        self.hr_bpm = hr_bpm
        self.in_range = True
        self.app_version = "2.3.1"
        self.dl_state = gsp.DLState.READY
        self.config: list[str] = []
        self.logs: dict[int, dict] = {}
        self._next_log_id = 1
        self._boot_perf = time.perf_counter_ns()
        self._utc_base_us = 0  # sensor UTC at _utc_base_rel_ms
        self._utc_base_rel_ms = 0.0
        self._current: dict | None = None
        #: fraction of streamed packets dropped (BLE loss), 0..1
        self.stream_drop = 0.0
        # Quirks seen on Default Firmware 1.0.1 (hardware test 2026-11-22):
        #: replies to PUT /Time, DataLogger state and system mode carry ref 0
        self.ref0_replies = True
        #: False: UNSUBSCRIBE gets no reply at all
        self.answer_unsubscribe = True
        self._rng = random.Random(serial)

    # clocks
    def rel_ms(self) -> float:
        return (time.perf_counter_ns() - self._boot_perf) / 1e6 * (1.0 + self.drift_ppm * 1e-6)

    def utc_us(self, rel_ms: float | None = None) -> int:
        r = self.rel_ms() if rel_ms is None else rel_ms
        return int(self._utc_base_us + (r - self._utc_base_rel_ms) * 1000)

    def set_utc(self, utc_us: int) -> None:
        self._utc_base_rel_ms = self.rel_ms()
        self._utc_base_us = utc_us

    # logging
    def start(self) -> None:
        if self.dl_state == gsp.DLState.LOGGING:
            return
        r = self.rel_ms()
        self._current = {
            "id": self._next_log_id,
            "start_rel_ms": r,
            "stop_rel_ms": None,
            "paths": list(self.config),
            "time_detailed": {"relativeTime": int(r), "utcTime": self.utc_us(r)},
        }
        self.logs[self._next_log_id] = self._current
        self._next_log_id += 1
        self.dl_state = gsp.DLState.LOGGING

    def stop(self) -> None:
        if self._current is not None:
            self._current["stop_rel_ms"] = self.rel_ms()
            self._current["modified"] = int(time.time())
            self._current = None
        self.dl_state = gsp.DLState.READY

    def log_bytes(self, log_id: int) -> bytes:
        return json.dumps(synth_log(self.logs[log_id], self.hr_bpm, self.rel_ms())).encode()

    def logbook_payload(self) -> tuple[int, bytes]:
        entries = sorted(self.logs)
        shown = entries[:4]
        body = b"".join(
            struct.pack(
                "<IIQ",
                i,
                self.logs[i].get("modified", 0),
                len(self.log_bytes(i)) if self.logs[i]["stop_rel_ms"] else 0,
            )
            for i in shown
        )
        status = gsp.STATUS_CONTINUE if len(entries) > 4 else gsp.STATUS_OK
        return status, bytes([len(shown)]) + body


def _rate(path: str) -> int:
    for part in path.split("/"):
        if part.isdigit():
            return int(part)
    return 0


def _ecg_mv(t_ms: float, rr_ms: float) -> float:
    phase = (t_ms % rr_ms) / rr_ms
    return round(1.2 * math.exp(-(((phase - 0.3) / 0.01) ** 2)) - 0.1, 4)


def _acc(t_s: float) -> tuple[float, float, float]:
    return 0.1, round(math.sin(t_s), 4), round(9.81 + math.sin(3 * t_s), 4)


def _gyro(t_s: float) -> tuple[float, float, float]:
    return round(5 * math.cos(t_s), 4), 0.0, 0.0


def synth_log(log: dict, hr_bpm: float, now_rel_ms: float) -> dict:
    """Build the sbem2json-shaped content of one simulated log."""
    t0 = log["start_rel_ms"]
    t1 = log["stop_rel_ms"] if log["stop_rel_ms"] is not None else now_rel_ms
    rr_ms = 60000.0 / hr_bpm
    samples: list[dict] = [{"TimeDetailed": dict(log["time_detailed"])}]

    for path in log["paths"]:
        p = path.lower()
        if p.startswith("/meas/ecg/"):
            hz = _rate(path)
            n = int((t1 - t0) * hz / 1000)
            for c in range(0, n - ECG_CHUNK + 1, ECG_CHUNK):
                ts = t0 + c * 1000.0 / hz
                vals = [_ecg_mv(ts + k * 1000.0 / hz, rr_ms) for k in range(ECG_CHUNK)]
                samples.append({"MeasEcgmV": {"Timestamp": int(ts), "Samples": vals}})
        elif p.startswith(("/meas/imu6/", "/meas/acc/", "/meas/gyro/")):
            hz = _rate(path)
            n = int((t1 - t0) * hz / 1000)
            kind = p.split("/")[2]
            key = {"imu6": "MeasIMU6", "acc": "MeasAcc", "gyro": "MeasGyro"}[kind]
            for c in range(0, n - IMU_CHUNK + 1, IMU_CHUNK):
                ts = t0 + c * 1000.0 / hz
                acc, gyr = [], []
                for k in range(IMU_CHUNK):
                    t = (ts + k * 1000.0 / hz) / 1000.0
                    acc.append(dict(zip("xyz", _acc(t), strict=True)))
                    gyr.append(dict(zip("xyz", _gyro(t), strict=True)))
                entry: dict = {"Timestamp": int(ts)}
                if kind in ("imu6", "acc"):
                    entry["ArrayAcc"] = acc
                if kind in ("imu6", "gyro"):
                    entry["ArrayGyro"] = gyr
                samples.append({key: entry})
        elif p == "/meas/hr":
            beats = int((t1 - t0) / rr_ms)
            for _ in range(beats):
                samples.append({"MeasHR": {"average": hr_bpm, "rrData": [int(rr_ms)]}})
    return {"Samples": samples}


#: serial → sensor; persists across connections (like a real sensor).
SENSORS: dict[str, SimulatedSensor] = {}


def get_sensor(serial: str, **kwargs) -> SimulatedSensor:
    if serial not in SENSORS:
        SENSORS[serial] = SimulatedSensor(serial, **kwargs)
    return SENSORS[serial]


def fake_scan() -> list[tuple[str, str, int | None]]:
    """Scan result of the simulator: ``[(name, address, rssi)]`` like ``scan_sensors``."""
    return [
        (f"{gsp.NAME_PREFIX} SIM000001", "SIM:00:00:00:00:01", -55),
        (f"{gsp.NAME_PREFIX} SIM000002", "SIM:00:00:00:00:02", -71),
    ]


def stream_payload(path: str, t0_ms: float, n: int, hr_bpm: float) -> bytes:
    """One subscription notification payload in the layouts of app.movesense.stream."""
    from app.movesense.stream import ECG_LSB_MV, path_kinds

    hz = _rate(path)
    rr_ms = 60000.0 / hr_bpm
    kinds = path_kinds(path)
    head = struct.pack("<I", int(t0_ms) & 0xFFFFFFFF)
    ts = [t0_ms + k * 1000.0 / hz for k in range(n)]
    if kinds == ["ecg"]:
        mv = [_ecg_mv(t, rr_ms) for t in ts]
        if path.lower().endswith("/mv"):
            return head + struct.pack(f"<{n}f", *mv)
        return head + struct.pack(f"<{n}i", *(int(round(v / ECG_LSB_MV)) for v in mv))
    gen = {"acc": _acc, "gyro": _gyro, "magn": lambda _t: (20.0, -5.0, 40.0)}
    body = b""
    for k in kinds:
        for t in ts:
            body += struct.pack("<3f", *gen[k](t / 1000.0))
    return head + body


class SimulatedTransport:
    def __init__(self, serial: str):
        self.serial = serial
        self.name: str | None = None
        self._on_notify = None
        self._on_disconnect = None
        self._connected = False
        self._streams: dict[int, asyncio.Task] = {}

    def _stop_streams(self) -> None:
        for task in self._streams.values():
            task.cancel()
        self._streams.clear()

    def _send_data(self, ref: int, payload: bytes) -> None:
        from app.movesense.stream import PART1_MAX

        if len(payload) > PART1_MAX:
            self._send(bytes([gsp.Resp.DATA, ref]) + payload[:PART1_MAX])
            self._send(bytes([gsp.Resp.DATA_PART2, ref]) + payload[PART1_MAX:])
        else:
            self._send(bytes([gsp.Resp.DATA, ref]) + payload)

    async def _stream(self, ref: int, path: str) -> None:
        from app.movesense.stream import path_kinds

        s = self.sensor
        if path_kinds(path) == ["hr"]:
            while True:
                rr = 60000.0 / s.hr_bpm
                await asyncio.sleep(rr / 1000.0)
                if s._rng.random() >= s.stream_drop:
                    self._send_data(ref, struct.pack("<fH", s.hr_bpm, int(rr)))
        hz = _rate(path) or 1
        n = ECG_CHUNK if path.lower().startswith("/meas/ecg/") else IMU_CHUNK
        t_next = s.rel_ms()
        while True:
            t_end = t_next + n * 1000.0 / hz
            delay = (t_end - s.rel_ms()) / 1000.0
            if delay > 0:
                await asyncio.sleep(delay)
            if s._rng.random() >= s.stream_drop:
                self._send_data(ref, stream_payload(path, t_next, n, s.hr_bpm))
            t_next = t_end

    @property
    def sensor(self) -> SimulatedSensor:
        return get_sensor(self.serial)

    async def connect(self, on_notify, on_disconnect) -> None:
        await asyncio.sleep(0)
        if not self.sensor.in_range:
            raise ConnectionLost(f"Movesense sensor ending in '{self.serial}' not found")
        self.name = f"{gsp.NAME_PREFIX} {self.serial}"
        self._on_notify, self._on_disconnect = on_notify, on_disconnect
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False
        self._stop_streams()

    def drop_link(self) -> None:
        """Simulate walking out of range while connected."""
        self._stop_streams()
        if self._connected:
            self._connected = False
            self._on_disconnect()

    def _send(self, data: bytes) -> None:
        if self._connected:
            asyncio.get_running_loop().call_soon(self._on_notify, data)

    def _reply(self, ref: int, status: int, payload: bytes = b"") -> None:
        self._send(bytes([gsp.Resp.COMMAND, ref]) + struct.pack("<H", status) + payload)

    async def write(self, data: bytes) -> None:
        if not self._connected:
            raise ConnectionLost("not connected")
        await asyncio.sleep(0.001)
        s = self.sensor
        cmd, ref, body = data[0], data[1], data[2:]
        if cmd == gsp.Cmd.HELLO:
            text = "\x00".join(
                [s.serial, "Movesense Flash", "", "DataLogger", s.app_version, "2.3"]
            )
            self._send(bytes([gsp.Resp.COMMAND, ref, 1]) + text.encode())
        elif cmd == gsp.Cmd.GET:
            path = body.rstrip(b"\x00").decode()
            if path == gsp.PATH_DL_STATE:
                self._reply(ref, 200, bytes([s.dl_state]))
            elif path == gsp.PATH_ENERGY:
                self._reply(ref, 200, struct.pack("<BHB", 87, 2950, 10))
            elif path == gsp.PATH_TIME:
                self._reply(ref, 200, struct.pack("<q", s.utc_us()))
            elif path == gsp.PATH_TIME_DETAILED:
                self._reply(ref, 200, struct.pack("<qI", s.utc_us(), int(s.rel_ms())))
            elif path == gsp.PATH_LOGBOOK_ENTRIES:
                status, payload = s.logbook_payload()
                self._reply(ref, status, payload)
            else:
                self._reply(ref, 404)
        elif cmd == gsp.Cmd.PUT_UTCTIME:
            s.set_utc(struct.unpack("<Q", body[:8])[0])
            self._reply(0 if s.ref0_replies else ref, 200)
        elif cmd == gsp.Cmd.PUT_DATALOGGER_CONFIG:
            if s.dl_state == gsp.DLState.LOGGING:
                self._reply(ref, 409)
                return
            s.config = [p for p in body.decode().split("\x00") if p]
            self._reply(ref, 200)
        elif cmd == gsp.Cmd.PUT_DATALOGGER_STATE:
            (s.start if body[0] == gsp.DLState.LOGGING else s.stop)()
            self._reply(0 if s.ref0_replies else ref, 200)
        elif cmd == gsp.Cmd.PUT_SYSTEMMODE:
            self._reply(0 if s.ref0_replies else ref, 202)
            s.stop()
            asyncio.get_running_loop().call_later(0.01, self.drop_link)
        elif cmd == gsp.Cmd.CLEAR_LOGBOOK:
            if s.dl_state == gsp.DLState.LOGGING:
                self._reply(ref, 409)
                return
            s.logs.clear()
            self._reply(ref, 200)
        elif cmd == gsp.Cmd.FETCH_LOG:
            log_id = struct.unpack("<I", body[:4])[0]
            if log_id not in s.logs:
                self._reply(ref, 404)
                return
            self._reply(ref, 200)
            content = s.log_bytes(log_id)
            for off in range(0, len(content), FETCH_CHUNK):
                self._send(
                    bytes([gsp.Resp.DATA, ref])
                    + struct.pack("<I", off)
                    + content[off : off + FETCH_CHUNK]
                )
            self._send(bytes([gsp.Resp.DATA, ref]) + struct.pack("<I", len(content)))
        elif cmd == gsp.Cmd.SUBSCRIBE:
            from app.movesense.stream import path_kinds

            path = body.rstrip(b"\x00").decode()
            if not path_kinds(path):
                self._reply(ref, 404)
                return
            self._reply(ref, 200)
            old = self._streams.pop(ref, None)
            if old is not None:
                old.cancel()
            self._streams[ref] = asyncio.get_running_loop().create_task(self._stream(ref, path))
        elif cmd == gsp.Cmd.UNSUBSCRIBE:
            task = self._streams.pop(ref, None)
            if task is not None:
                task.cancel()
            if s.answer_unsubscribe:
                self._reply(ref, 200)
        else:
            self._reply(ref, 400)
