"""Movesense data next to a recording: build, save/load, place on the video timeline.

``<prefix>_movesense.npz`` holds, per channel ``k``: ``k_t_ms`` (sensor ms),
``k_v`` (values), ``k_t_unix_ns`` (host wall time, if the clock chain is
known) and a pickled ``meta`` dict.  The user's manual offset lives in the
session sidecar (``<prefix>_movesense.json``, ``offset_ms``) so it can change
without rebuilding the npz.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np

from app.capture.verify_recording import read_sidecar
from app.movesense.convert import KINDS, LogData, Stream, load_log_content, parse_log
from app.movesense.session import SIDECAR_SUFFIX, MovesenseSession
from app.movesense.timesync import RecordingClock, rel_ms_to_utc_us

NPZ_SUFFIX = "_movesense.npz"


def npz_path(prefix: str) -> str:
    return f"{prefix}{NPZ_SUFFIX}"


@dataclass
class MovesenseData:
    streams: dict[str, Stream] = field(default_factory=dict)
    t_unix_ns: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def aligned(self) -> bool:
        return bool(self.t_unix_ns)

    def summary(self) -> str:
        parts = []
        for k in KINDS:
            s = self.streams.get(k)
            if s is None or not len(s.t_rel_ms):
                continue
            rate = f" {s.rate_hz:.0f} Hz" if s.rate_hz else ""
            gaps = f", {s.gaps} gaps" if s.gaps else ""
            parts.append(f"{k} {len(s.t_rel_ms)} samples{rate}{gaps}")
        return "; ".join(parts) or "no data"

    def export_csv(self, out_prefix: str) -> list[str]:
        files = []
        for k, s in self.streams.items():
            path = f"{out_prefix}_movesense_{k}.csv"
            cols = {
                "ecg": ["mV"],
                "hr": ["bpm", "rr_ms"],
            }.get(k, ["x", "y", "z"])
            t_unix = self.t_unix_ns.get(k)
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["t_sensor_ms", "t_unix_ns", *cols])
                vals = s.values.reshape(len(s.t_rel_ms), -1)
                for i in range(len(s.t_rel_ms)):
                    tu = "" if t_unix is None else int(t_unix[i])
                    w.writerow([f"{s.t_rel_ms[i]:.3f}", tu, *(f"{v:.6g}" for v in vals[i])])
            files.append(path)
        return files


def build_from_session(session: MovesenseSession) -> MovesenseData:
    """Decode the session's downloaded log(s) and map them onto host time."""
    merged = LogData()
    for path in session.file_paths():
        log = parse_log(load_log_content(path))
        if merged.time_detailed is None:
            merged.time_detailed = log.time_detailed
        for k, s in log.streams.items():
            if k in merged.streams:
                a = merged.streams[k]
                order = np.argsort(np.concatenate([a.t_rel_ms, s.t_rel_ms]), kind="stable")
                a.t_rel_ms = np.concatenate([a.t_rel_ms, s.t_rel_ms])[order]
                a.values = np.concatenate([a.values, s.values])[order]
                a.gaps += s.gaps
            else:
                merged.streams[k] = s

    clock = session.sensor_clock()
    data = MovesenseData(streams=merged.streams)
    # Without anchors (log from another tool) the identity clock still holds
    # approximately: whoever set the sensor's UTC set it from a host clock.
    if merged.time_detailed is not None:
        rel0, utc0 = merged.time_detailed
        for k, s in merged.streams.items():
            data.t_unix_ns[k] = clock.to_host_unix_ns(rel_ms_to_utc_us(s.t_rel_ms, rel0, utc0))
    rec = session.record
    data.meta = {
        "serial": rec.serial,
        "paths": rec.paths,
        "files": rec.files,
        "device_info": rec.device_info,
        "time_detailed": merged.time_detailed,
        "clock": clock.to_dict(),
        "clock_anchored": bool(session.anchors),
        "rates_hz": {k: s.rate_hz for k, s in merged.streams.items()},
        "gaps": {k: s.gaps for k, s in merged.streams.items()},
        "units": {k: s.unit for k, s in merged.streams.items()},
    }
    return data


def save_npz(path: str, data: MovesenseData) -> None:
    arrays: dict[str, np.ndarray] = {}
    for k, s in data.streams.items():
        arrays[f"{k}_t_ms"] = s.t_rel_ms
        arrays[f"{k}_v"] = s.values
        if k in data.t_unix_ns:
            arrays[f"{k}_t_unix_ns"] = data.t_unix_ns[k]
    meta = dict(data.meta)
    meta["sources"] = {k: s.source for k, s in data.streams.items()}
    np.savez_compressed(path, meta=np.array(meta, dtype=object), **arrays)


def load_npz(path: str) -> MovesenseData:
    with np.load(path, allow_pickle=True) as d:
        meta = d["meta"].item()
        data = MovesenseData(meta=meta)
        for k in KINDS:
            if f"{k}_t_ms" not in d.files:
                continue
            data.streams[k] = Stream(
                k,
                d[f"{k}_t_ms"],
                d[f"{k}_v"],
                rate_hz=meta.get("rates_hz", {}).get(k, 0.0),
                gaps=meta.get("gaps", {}).get(k, 0),
                source=meta.get("sources", {}).get(k, ""),
            )
            if f"{k}_t_unix_ns" in d.files:
                data.t_unix_ns[k] = d[f"{k}_t_unix_ns"]
    return data


def load_for_prefix(prefix: str) -> tuple[MovesenseData, MovesenseSession | None] | None:
    """Data for a recording: the npz if present, else built from the session's logs.

    Returns ``None`` when the recording has no downloaded Movesense log.
    """
    sidecar = f"{prefix}{SIDECAR_SUFFIX}"
    session = MovesenseSession.load(sidecar) if os.path.isfile(sidecar) else None
    npz = npz_path(prefix)
    if session is not None and session.record.mode == "stream":
        # streamed data exists only as the npz (nothing to rebuild it from)
        return (load_npz(npz), session) if os.path.isfile(npz) else None
    if os.path.isfile(npz) and (
        session is None or os.path.getmtime(npz) >= os.path.getmtime(sidecar)
    ):
        return load_npz(npz), session
    if session is None or not session.record.files:
        return None
    data = build_from_session(session)
    save_npz(npz, data)
    return data, session


def import_log(prefix: str, log_path: str) -> MovesenseSession:
    """Attach a log downloaded with another tool (``.sbem`` / ``.json``) to a recording."""
    import shutil

    from app.movesense.session import LogConfig, State

    ext = os.path.splitext(log_path)[1].lower()
    dest = f"{prefix}_movesense_import{ext}"
    if os.path.abspath(log_path) != os.path.abspath(dest):
        shutil.copyfile(log_path, dest)
    session = MovesenseSession.new(prefix, "imported", LogConfig())
    session.record.files = [os.path.basename(dest)]
    session.record.state = State.DOWNLOADED.value
    session.save()
    npz = npz_path(prefix)
    if os.path.isfile(npz):
        os.remove(npz)
    return session


def save_offset(session: MovesenseSession, offset_ms: float) -> None:
    """Persist the manual sync offset without making the npz look stale."""
    npz = npz_path(os.path.join(session.folder, session.record.prefix))
    session.record.offset_ms = float(offset_ms)
    session.save()
    if os.path.isfile(npz):
        os.utime(npz)  # keep npz newer than the sidecar → no needless rebuild


def video_frame_unix_ns(timestamps_csv: str, sync_json: str) -> np.ndarray | None:
    """Wall-clock time of every recorded frame, or ``None`` if not derivable."""
    clock = RecordingClock.from_sync_json(sync_json)
    if clock is None or not os.path.isfile(timestamps_csv):
        return None
    rows = read_sidecar(timestamps_csv)
    if not rows:
        return None
    t = np.array(
        [
            r["t_left_ns"] if r.get("t_left_ns") is not None else (r.get("t_right_ns") or -1)
            for r in rows
        ],
        dtype=np.float64,
    )
    ok = t > 0
    if not ok.any():
        return None
    idx = np.arange(len(t))
    t = np.interp(idx, idx[ok], t[ok]) if not ok.all() else t
    return clock.perf_to_unix_ns(np.round(t).astype(np.int64))
