"""Live GSP subscription data: packet reassembly, payload decoding, recording.

Payload layouts (bytes after ``[code, ref]``, little-endian):

=====================  ==============================================  =========
path                   payload                                          source
=====================  ==============================================  =========
/Meas/ECG/<hz>         u32 timestamp ms + N x i32 (x ECG_LSB_MV -> mV)  confirmed
/Meas/IMU9/<hz>        u32 + 3 consecutive blocks of N x (x,y,z) f32    confirmed
/Meas/Acc|Gyro|Magn    u32 + N x (x,y,z) f32                            inferred
/Meas/IMU6/<hz>        u32 + 2 blocks (acc, gyro)                       inferred
/Meas/ECG/<hz>/mV      u32 + N x f32 mV                                 inferred
/Meas/HR               f32 average bpm + u16 RR ms ...                  inferred
=====================  ==============================================  =========

"confirmed" = as decoded by Movesense's public GSP sample client; "inferred" =
the same pattern for the other resources, to be verified on hardware.  Every
notification can be dumped raw (:class:`StreamRecorder` ``raw_path``) so data
can be re-decoded if a layout turns out different.

Firmware sends at most :data:`PART1_MAX` payload bytes in a DATA packet and the
rest in an immediately following DATA_PART2 packet with the same reference.
"""

from __future__ import annotations

import io
import json
import math
import struct
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from app.movesense import gsp
from app.movesense.convert import Stream

PART1_MAX = 150
#: raw ECG LSB in mV (0.38 µV per sample unit)
ECG_LSB_MV = 0.000381469726563
#: plausibility limits for inferred layouts
#: Sanity limits that catch a wrong payload layout.  ECG is loose: its raw layout
#: is confirmed on hardware, and floating electrodes (sensor off the strap) give
#: spikes of tens of mV that are real data.
_MAX_ABS = {"acc": 2000.0, "gyro": 10000.0, "magn": 10000.0, "ecg": 1000.0}


class DecodeError(ValueError):
    pass


# ── reassembly ──────────────────────────────────────────────────────────────


class Reassembler:
    """Joins DATA + DATA_PART2 notifications per subscription reference."""

    def __init__(self) -> None:
        self._held: dict[int, bytes] = {}
        self.orphans = 0

    def feed(self, code: int, ref: int, payload: bytes) -> list[bytes]:
        """Returns the complete payloads this notification finishes (0..2)."""
        out: list[bytes] = []
        if code == gsp.Resp.DATA:
            prev = self._held.pop(ref, None)
            if prev is not None:  # held packet had no part 2 after all
                out.append(prev)
            if len(payload) >= PART1_MAX:
                self._held[ref] = payload
            else:
                out.append(payload)
        elif code == gsp.Resp.DATA_PART2:
            prev = self._held.pop(ref, None)
            if prev is None:
                self.orphans += 1
            else:
                out.append(prev + payload)
        return out

    def flush(self) -> list[tuple[int, bytes]]:
        held, self._held = self._held, {}
        return list(held.items())


# ── decoding ────────────────────────────────────────────────────────────────


@dataclass
class Packet:
    kind: str
    t_ms: np.ndarray  # sensor ms of each sample
    values: np.ndarray  # [N] or [N, 3]; hr: [N, 2] (bpm, rr_ms)
    t_last_ms: float  # sensor time of the packet's last sample


def path_rate(path: str) -> int:
    for part in path.split("/"):
        if part.isdigit():
            return int(part)
    return 0


def path_kinds(path: str) -> list[str]:
    p = path.lower()
    if p.startswith("/meas/ecg/"):
        return ["ecg"]
    if p.startswith("/meas/imu9/"):
        return ["acc", "gyro", "magn"]
    if p.startswith("/meas/imu6/"):
        return ["acc", "gyro"]
    for k in ("acc", "gyro", "magn"):
        if p.startswith(f"/meas/{k}/"):
            return [k]
    if p == "/meas/hr":
        return ["hr"]
    return []


def _check(kind: str, v: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(v)) or np.any(np.abs(v) > _MAX_ABS.get(kind, 1e9)):
        raise DecodeError(f"{kind}: implausible values (payload layout?)")
    return v


def decode(path: str, payload: bytes) -> list[Packet]:
    """Decode one complete notification payload of subscription *path*."""
    kinds = path_kinds(path)
    if not kinds:
        raise DecodeError(f"no decoder for {path}")
    if kinds == ["hr"]:
        return [_decode_hr(payload)]
    if len(payload) < 8:
        raise DecodeError(f"{path}: payload too short ({len(payload)} B)")
    hz = path_rate(path) or 1
    (t0,) = struct.unpack_from("<I", payload, 0)
    body = payload[4:]
    out: list[Packet] = []
    if kinds == ["ecg"]:
        if len(body) % 4:
            raise DecodeError(f"{path}: {len(body)} B is not a multiple of 4")
        n = len(body) // 4
        if path.lower().endswith("/mv"):
            v = np.frombuffer(body, "<f4").astype(np.float64)
        else:
            v = np.frombuffer(body, "<i4").astype(np.float64) * ECG_LSB_MV
        t = t0 + np.arange(n) * 1000.0 / hz
        return [Packet("ecg", t, _check("ecg", v), float(t[-1]))]
    per = 12 * len(kinds)
    if len(body) % per:
        raise DecodeError(f"{path}: {len(body)} B is not a multiple of {per}")
    n = len(body) // per
    floats = np.frombuffer(body, "<f4").astype(np.float64).reshape(len(kinds), n, 3)
    t = t0 + np.arange(n) * 1000.0 / hz
    for i, k in enumerate(kinds):
        out.append(Packet(k, t, _check(k, floats[i]), float(t[-1])))
    return out


def _decode_hr(payload: bytes) -> Packet:
    if len(payload) < 4:
        raise DecodeError("HR payload too short")
    (avg,) = struct.unpack_from("<f", payload, 0)
    rest = payload[4:]
    if len(rest) % 2:  # assume a u8 count prefix before the RR array
        count, rest = rest[0], rest[1:]
        rest = rest[: 2 * count]
    rr = np.frombuffer(rest[: len(rest) // 2 * 2], "<u2").astype(np.float64)
    if not math.isfinite(avg) or not 0 <= avg < 300 or np.any(rr > 5000):
        raise DecodeError("HR: implausible values (payload layout?)")
    if len(rr) == 0:
        vals = np.array([[avg, np.nan]])
    else:
        vals = np.stack([np.full(len(rr), avg), rr], axis=1)
    # HR packets carry no sensor timestamp: the recorder stamps them
    return Packet("hr", np.full(len(vals), np.nan), vals, float("nan"))


# ── recording ───────────────────────────────────────────────────────────────


@dataclass
class _Channel:
    kind: str
    rate_hz: float
    t: list[np.ndarray] = field(default_factory=list)
    v: list[np.ndarray] = field(default_factory=list)
    n: int = 0
    packets: int = 0
    lost: int = 0
    next_t: float | None = None  # expected first-sample time of the next packet


class StreamRecorder:
    """Collects decoded samples from the BLE thread; GUI reads snapshots.

    ``on_packet`` runs on the BLE event-loop thread, ``snapshot`` / ``stats``
    on the GUI thread (guarded by a lock).
    """

    def __init__(self, paths: list[str], raw_path: str | None = None, keep_raw: bool = False):
        """*raw_path*: dump every packet to that file as it arrives.  *keep_raw*
        (without *raw_path*): keep the packets in memory for :meth:`write_raw`."""
        self.paths = [p for p in paths if path_kinds(p)]
        self._lock = threading.Lock()
        self._ch: dict[str, _Channel] = {}
        for p in self.paths:
            for k in path_kinds(p):
                self._ch[k] = _Channel(k, float(path_rate(p)))
        self.decode_errors: dict[str, int] = {p: 0 for p in self.paths}
        self.last_error = ""
        #: (sensor ms of the last sample, host unix ns at arrival) per packet
        self._sync: list[tuple[float, int]] = []
        self._latest_ms: float | None = None
        self._started_ns = time.time_ns()
        self._raw = None
        self._raw_mem: io.BytesIO | None = None
        self.raw_path = raw_path
        if raw_path:
            self._raw = open(raw_path, "wb")  # noqa: SIM115 - closed in close()
            self._raw.write(self._raw_header())
        elif keep_raw:
            self._raw = io.BytesIO()

    def _raw_header(self) -> bytes:
        return json.dumps({"paths": self.paths}).encode() + b"\n"

    def write_raw(self, path: str) -> None:
        """Write the packets kept in memory (``keep_raw=True``) as a raw dump."""
        with self._lock:
            buf = self._raw_mem if self._raw is None else self._raw
            data = buf.getvalue() if isinstance(buf, io.BytesIO) else b""
        with open(path, "wb") as fh:
            fh.write(self._raw_header())
            fh.write(data)
        self.raw_path = path

    def kinds(self) -> list[str]:
        return list(self._ch)

    def on_packet(self, path: str, payload: bytes, host_unix_ns: int | None = None) -> None:
        host = time.time_ns() if host_unix_ns is None else host_unix_ns
        with self._lock:
            if self._raw is not None and path in self.paths:
                self._raw.write(struct.pack("<qBH", host, self.paths.index(path), len(payload)))
                self._raw.write(payload)
            try:
                packets = decode(path, payload)
            except DecodeError as exc:
                self.decode_errors[path] = self.decode_errors.get(path, 0) + 1
                self.last_error = str(exc)
                return
            for pk in packets:
                ch = self._ch.get(pk.kind)
                if ch is None:
                    continue
                t = pk.t_ms
                if pk.kind == "hr":
                    # stamp HR at the latest sensor time seen (arrival)
                    base = self._latest_ms if self._latest_ms is not None else 0.0
                    rr = pk.values[:, 1]
                    if np.all(np.isfinite(rr)):
                        t = base - np.cumsum(rr[::-1])[::-1] + rr
                    else:
                        t = np.full(len(pk.values), base)
                else:
                    dur = len(t) * 1000.0 / ch.rate_hz if ch.rate_hz else 0.0
                    if ch.next_t is not None and dur > 0:
                        gap = t[0] - ch.next_t
                        if gap > 0.5 * dur:
                            ch.lost += int(round(gap / dur))
                    ch.next_t = t[0] + dur
                    self._sync.append((pk.t_last_ms, host))
                    if self._latest_ms is None or pk.t_last_ms > self._latest_ms:
                        self._latest_ms = pk.t_last_ms
                ch.t.append(np.asarray(t, np.float64))
                ch.v.append(pk.values)
                ch.n += len(t)
                ch.packets += 1

    # ── views ───────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, dict]:
        """Per channel: samples, packets, lost packets, lost %, effective Hz."""
        out = {}
        with self._lock:
            for k, ch in self._ch.items():
                span_s = 0.0
                if ch.t:
                    span_s = (ch.t[-1][-1] - ch.t[0][0]) / 1000.0
                hz = (ch.n - 1) / span_s if span_s > 0 and ch.n > 1 else 0.0
                total = ch.packets + ch.lost
                out[k] = {
                    "samples": ch.n,
                    "packets": ch.packets,
                    "lost": ch.lost,
                    "lost_pct": 100.0 * ch.lost / total if total else 0.0,
                    "hz": hz,
                }
        return out

    def snapshot(self, window_s: float = 10.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Last *window_s* seconds per channel: (x seconds relative to now, values)."""
        out = {}
        with self._lock:
            latest = self._latest_ms
            for k, ch in self._ch.items():
                if not ch.t:
                    continue
                t, v = [], []
                need = window_s * (ch.rate_hz or 5) * 1.2 + 64
                got = 0
                for tt, vv in zip(reversed(ch.t), reversed(ch.v), strict=True):
                    t.append(tt)
                    v.append(vv)
                    got += len(tt)
                    if got >= need:
                        break
                tt = np.concatenate(t[::-1])
                vv = np.concatenate(v[::-1])
                ref = latest if latest is not None else tt[-1]
                x = (tt - ref) / 1000.0
                keep = x >= -window_s
                out[k] = (x[keep], vv[keep])
        return out

    # ── result ──────────────────────────────────────────────────────────────

    def _clock(self) -> tuple[float, float]:
        """Linear map sensor ms → host unix ns: ``unix = a + b * ms``.

        Uses the lower envelope of arrival times (least BLE latency): the
        minimum host-minus-sensor offset per 10 s window, fitted linearly.
        """
        if not self._sync:
            return float(self._started_ns), 1e6
        s = np.array([p[0] for p in self._sync])
        h = np.array([p[1] for p in self._sync], dtype=np.float64)
        off = h - s * 1e6
        win = np.floor((s - s.min()) / 10_000.0)
        xs, ys = [], []
        for w in np.unique(win):
            m = win == w
            i = int(np.argmin(off[m]))
            xs.append(s[m][i])
            ys.append(off[m][i])
        if len(xs) >= 2:
            slope, icpt = np.polyfit(xs, ys, 1)
            return float(icpt), 1e6 + float(slope)
        return float(ys[0]), 1e6

    def to_data(self, meta: dict | None = None):
        from app.movesense.data import MovesenseData

        with self._lock:
            a, b = self._clock()
            data = MovesenseData()
            for k, ch in self._ch.items():
                if not ch.t:
                    continue
                t = np.concatenate(ch.t)
                v = np.concatenate(ch.v)
                order = np.argsort(t, kind="stable")
                t, v = t[order], v[order]
                rate = ch.rate_hz if k != "hr" else 0.0
                data.streams[k] = Stream(k, t, v, rate, ch.lost, "stream")
                data.t_unix_ns[k] = np.round(a + b * t).astype(np.int64)
            data.meta = dict(meta or {})
            data.meta.update(
                {
                    "mode": "stream",
                    "paths": self.paths,
                    "clock": {"unix_ns_at_0ms": a, "ns_per_ms": b},
                    "clock_anchored": True,
                    "rates_hz": {k: s.rate_hz for k, s in data.streams.items()},
                    "gaps": {k: s.gaps for k, s in data.streams.items()},
                    "units": {k: s.unit for k, s in data.streams.items()},
                    "decode_errors": dict(self.decode_errors),
                    "stream_stats": None,
                }
            )
        data.meta["stream_stats"] = self.stats()
        return data

    def close(self) -> None:
        with self._lock:
            if isinstance(self._raw, io.BytesIO):
                self._raw_mem = self._raw  # kept for write_raw()
            elif self._raw is not None:
                self._raw.close()
            self._raw = None
