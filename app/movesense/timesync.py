"""Clock anchors and the Movesense-time → host/video-time map.

Three clocks are involved:

* **sensor relative time** (ms since sensor boot) — every logged sample chunk's
  ``Timestamp``;
* **sensor UTC** (µs) — set from the host at session start; the log's own
  ``TimeDetailed`` sample pairs it with relative time;
* **host clocks** — ``time.time_ns()`` (wall, survives a restart) and
  ``time.perf_counter_ns()`` (the domain of video frame times in
  ``<prefix>_timestamps.csv``).

Chain used to place a sample on the video timeline::

    rel_ms ─TimeDetailed→ sensor_utc_us ─SensorClock→ host_unix_ns ─RecordingClock→ video s

``SensorClock`` is a linear fit over anchors taken when the host talked to the
sensor (UTC set at start, ``GET /Time`` at stop), so it absorbs both offset and
crystal drift.  A manual offset (ms) is applied on top for user correction.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ClockPair:
    """Simultaneous reading of the two host clocks."""

    perf_ns: int
    unix_ns: int
    uncertainty_ns: int = 0


def clock_pair() -> ClockPair:
    p0 = time.perf_counter_ns()
    u = time.time_ns()
    p1 = time.perf_counter_ns()
    return ClockPair((p0 + p1) // 2, u, p1 - p0)


@dataclass
class Anchor:
    """One host↔sensor time correspondence.

    Host times are the midpoint of the command round trip that read or set the
    sensor clock; ``rtt_ns`` bounds the error.
    """

    label: str
    host_unix_ns: int
    host_perf_ns: int
    sensor_utc_us: int | None = None
    sensor_rel_ms: int | None = None
    rtt_ns: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Anchor:
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


def anchor_between(
    label: str,
    before: ClockPair,
    after: ClockPair,
    *,
    sensor_utc_us: int | None = None,
    sensor_rel_ms: int | None = None,
) -> Anchor:
    return Anchor(
        label=label,
        host_unix_ns=(before.unix_ns + after.unix_ns) // 2,
        host_perf_ns=(before.perf_ns + after.perf_ns) // 2,
        sensor_utc_us=sensor_utc_us,
        sensor_rel_ms=sensor_rel_ms,
        rtt_ns=after.perf_ns - before.perf_ns,
    )


class SensorClock:
    """``host_unix_ns = ref_host + scale * (sensor_utc_us * 1000 - ref_sensor)``."""

    def __init__(self, ref_sensor_ns: int = 0, ref_host_ns: int = 0, scale: float = 1.0):
        self.ref_sensor_ns = int(ref_sensor_ns)
        self.ref_host_ns = int(ref_host_ns)
        self.scale = float(scale)

    @classmethod
    def fit(cls, anchors: list[Anchor]) -> SensorClock:
        pts = [
            (a.sensor_utc_us * 1000, a.host_unix_ns) for a in anchors if a.sensor_utc_us is not None
        ]
        if not pts:
            return cls()
        s = np.array([p[0] for p in pts], dtype=np.int64)
        h = np.array([p[1] for p in pts], dtype=np.int64)
        ref_s, ref_h = int(s[0]), int(h[0])
        if len(pts) == 1:
            return cls(ref_s, ref_h, 1.0)
        ds = (s - ref_s).astype(np.float64)
        dh = (h - ref_h).astype(np.float64)
        if np.ptp(ds) <= 0:
            return cls(ref_s, int(round(ref_h + dh.mean())), 1.0)
        # least squares dh = scale * ds + c, then fold c into the reference
        scale, c = np.polyfit(ds, dh, 1)
        return cls(ref_s, int(round(ref_h + c)), float(scale))

    @property
    def drift_ppm(self) -> float:
        """How much faster the sensor clock runs than the host clock, in ppm."""
        return (1.0 / self.scale - 1.0) * 1e6 if self.scale else 0.0

    def to_host_unix_ns(self, sensor_utc_us) -> np.ndarray:
        s = np.asarray(sensor_utc_us, dtype=np.int64) * 1000 - self.ref_sensor_ns
        return self.ref_host_ns + np.round(s.astype(np.float64) * self.scale).astype(np.int64)

    def to_dict(self) -> dict:
        return {
            "ref_sensor_ns": self.ref_sensor_ns,
            "ref_host_ns": self.ref_host_ns,
            "scale": self.scale,
            "drift_ppm": self.drift_ppm,
        }


def rel_ms_to_utc_us(t_rel_ms, time_detailed_rel_ms: int, time_detailed_utc_us: int) -> np.ndarray:
    """Sensor relative ms → sensor UTC µs using the log's ``TimeDetailed`` pair."""
    t = np.asarray(t_rel_ms, dtype=np.float64)
    return int(time_detailed_utc_us) + np.round((t - time_detailed_rel_ms) * 1000.0).astype(
        np.int64
    )


@dataclass(frozen=True)
class RecordingClock:
    """Host perf ↔ wall clock for one video recording (from ``<prefix>_sync.json``)."""

    rec_start_perf_ns: int
    rec_start_unix_ns: int

    def perf_to_unix_ns(self, perf_ns) -> np.ndarray:
        p = np.asarray(perf_ns, dtype=np.int64)
        return self.rec_start_unix_ns + (p - self.rec_start_perf_ns)

    def unix_to_perf_ns(self, unix_ns) -> np.ndarray:
        u = np.asarray(unix_ns, dtype=np.int64)
        return self.rec_start_perf_ns + (u - self.rec_start_unix_ns)

    @classmethod
    def from_sync_json(cls, path: str | os.PathLike) -> RecordingClock | None:
        """``None`` for recordings made before the wall-clock anchor existed."""
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            return cls(int(d["rec_start_perf_ns"]), int(d["rec_start_unix_ns"]))
        except (OSError, KeyError, TypeError, ValueError):
            return None


def to_video_seconds(host_unix_ns, video_t0_unix_ns: int, offset_ms: float = 0.0) -> np.ndarray:
    """Host wall time → seconds on the video timeline (+ user offset)."""
    u = np.asarray(host_unix_ns, dtype=np.int64) - int(video_t0_unix_ns)
    return u.astype(np.float64) / 1e9 + offset_ms / 1000.0
