"""Downloaded Movesense log → per-channel arrays.

``.sbem`` logs are decoded with Movesense's optional ``sbem_tools`` package
into the same JSON ``sbem2json`` writes::

    {"Samples": [{"TimeDetailed": {"relativeTime": ms, "utcTime": us}},
                 {"MeasEcgmV": {"Timestamp": ms, "Samples": [...]}},
                 {"MeasIMU6": {"Timestamp": ms, "ArrayAcc": [{x,y,z}..], "ArrayGyro": [..]}},
                 {"MeasHR": {"average": bpm, "rrData": [ms, ..]}}, ...]}

Chunk ``Timestamp`` is the sensor time (ms since boot) of the chunk's first
sample; the others follow at the stream's sample interval, estimated robustly
from the chunk timestamps.  HR entries carry no timestamp: beats are placed by
cumulative RR from the log start (approximate).
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field

import numpy as np

KINDS = ("ecg", "acc", "gyro", "magn", "hr")
UNITS = {"ecg": "mV", "acc": "m/s²", "gyro": "°/s", "magn": "µT", "hr": "bpm"}


def sbem_tools_available() -> bool:
    try:
        import sbem_tools  # noqa: F401
    except ImportError:
        return False
    return True


async def sbem_to_json(sbem_path: str, json_path: str | None = None) -> str:
    from sbem_tools import SBEM2JSONConverter

    json_path = json_path or os.path.splitext(sbem_path)[0] + ".json"
    await SBEM2JSONConverter(sbem_path, output_format="json").convert(json_path)
    return json_path


def load_log_content(path: str) -> dict:
    """JSON content of a downloaded log (converting ``.sbem`` once, next to it)."""
    if path.lower().endswith(".sbem"):
        json_path = os.path.splitext(path)[0] + ".json"
        if not os.path.isfile(json_path):
            if not sbem_tools_available():
                raise RuntimeError(
                    "decoding .sbem logs needs Movesense sbem-tools: "
                    'uv pip install "git+https://bitbucket.org/movesense/sbem-tools.git"'
                )
            asyncio.run(sbem_to_json(path, json_path))
        path = json_path
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class Stream:
    kind: str
    t_rel_ms: np.ndarray  # float64 [N] sensor ms since boot
    values: np.ndarray  # float32 [N] or [N, 3]; for "hr": [N, 2] = (bpm, rr_ms)
    rate_hz: float = 0.0
    gaps: int = 0  # missing chunks detected
    source: str = ""  # JSON key, e.g. "MeasIMU6"

    @property
    def unit(self) -> str:
        return UNITS.get(self.kind, "")


@dataclass
class LogData:
    streams: dict[str, Stream] = field(default_factory=dict)
    time_detailed: tuple[int, int] | None = None  # (relativeTime ms, utcTime µs)


def _kind_of(key: str) -> str | None:
    k = key.lower()
    if "ecg" in k:
        return "ecg"
    if "hr" == k.removeprefix("meas") or k.endswith("hr"):
        return "hr"
    for kind in ("acc", "gyro", "magn"):
        if k.endswith(kind):
            return kind
    return None


def _xyz(arr) -> list[list[float]]:
    out = []
    for s in arr:
        if isinstance(s, dict):
            out.append([s.get("x", 0.0), s.get("y", 0.0), s.get("z", 0.0)])
        else:
            out.append(list(s))
    return out


def _expand(chunks: list[tuple[float, list]], kind: str, source: str) -> Stream:
    """Chunk (timestamp, samples) list → per-sample stream with gap count."""
    chunks = sorted((c for c in chunks if c[1]), key=lambda c: c[0])
    if not chunks:
        return Stream(kind, np.zeros(0), np.zeros((0,), np.float32), source=source)
    ts = np.array([c[0] for c in chunks], dtype=np.float64)
    n = np.array([len(c[1]) for c in chunks], dtype=np.float64)
    if len(chunks) > 1:
        per = np.diff(ts) / n[:-1]
        dt = float(np.median(per[per > 0])) if np.any(per > 0) else 0.0
    else:
        dt = 0.0
    gaps = 0
    if dt > 0 and len(chunks) > 1:
        expected = n[:-1] * dt
        gaps = int(np.sum(np.diff(ts) > 1.5 * expected))
    t = np.concatenate([t0 + np.arange(len(s)) * dt for t0, (_, s) in zip(ts, chunks)])
    vals = np.asarray([v for _, s in chunks for v in s], dtype=np.float32)
    return Stream(kind, t, vals, rate_hz=1000.0 / dt if dt > 0 else 0.0, gaps=gaps, source=source)


def parse_log(content: dict) -> LogData:
    out = LogData()
    chunks: dict[str, list[tuple[float, list]]] = {}
    sources: dict[str, str] = {}
    hr: list[tuple[float, float]] = []
    for sample in content.get("Samples", []):
        if not isinstance(sample, dict) or not sample:
            continue
        key, entry = next(iter(sample.items()))
        if key == "TimeDetailed":
            if out.time_detailed is None:
                out.time_detailed = (int(entry["relativeTime"]), int(entry["utcTime"]))
            continue
        if not isinstance(entry, dict):
            continue
        if _kind_of(key) == "hr" and "Timestamp" not in entry:
            rr = entry.get("rrData", [])
            rr = rr if isinstance(rr, list) else [rr]
            for r in rr:
                hr.append((float(entry.get("average", 0.0)), float(r)))
            continue
        ts = entry.get("Timestamp", entry.get("timestamp"))
        if ts is None:
            continue
        arrays = {k: v for k, v in entry.items() if isinstance(v, list)}
        if not arrays:
            continue
        for akey, arr in arrays.items():
            if akey.startswith("Array"):  # ArrayAcc / ArrayGyro / ArrayMagn
                kind = _kind_of(akey[5:])
                vals = _xyz(arr)
            else:  # "Samples" etc. → the stream named by the key
                kind = _kind_of(key)
                vals = _xyz(arr) if arr and isinstance(arr[0], dict) else arr
            if kind is None:
                continue
            chunks.setdefault(kind, []).append((float(ts), vals))
            sources[kind] = key
    for kind, ch in chunks.items():
        out.streams[kind] = _expand(ch, kind, sources[kind])
    if hr:
        t0 = float(out.time_detailed[0]) if out.time_detailed else 0.0
        rr = np.array([h[1] for h in hr], dtype=np.float64)
        t = t0 + np.cumsum(rr)  # beat i ends after the cumulative RR
        out.streams["hr"] = Stream(
            "hr", t, np.asarray(hr, dtype=np.float32), rate_hz=0.0, source="MeasHR"
        )
    return out
