"""Summary statistics of Movesense channels over a time range (Analysis tab)."""

from __future__ import annotations

import numpy as np

from app.movesense.convert import Stream

#: (row label, unit) in display order; values come from :func:`sensor_stats`.
ROWS: list[tuple[str, str]] = [
    ("ECG samples", ""),
    ("ECG rate", "Hz"),
    ("ECG gaps", ""),
    ("HR mean", "bpm"),
    ("HR min", "bpm"),
    ("HR max", "bpm"),
    ("RR mean", "ms"),
    ("RR SDNN", "ms"),
    ("RR RMSSD", "ms"),
    ("|Acc| mean", "m/s²"),
    ("|Acc| max", "m/s²"),
    ("Acc rate", "Hz"),
    ("|Gyro| mean", "°/s"),
    ("|Gyro| max", "°/s"),
]


def _in_range(x: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    m = np.ones(len(x), bool)
    if lo is not None:
        m &= x >= lo
    if hi is not None:
        m &= x <= hi
    return m


def _rate_and_gaps(x: np.ndarray) -> tuple[float | None, int]:
    if len(x) < 2:
        return None, 0
    dt = np.diff(x)
    med = float(np.median(dt))
    span = float(x[-1] - x[0])
    rate = (len(x) - 1) / span if span > 0 else None
    gaps = int(np.sum(dt > 1.5 * med)) if med > 0 else 0
    return rate, gaps


def sensor_stats(
    streams: dict[str, Stream],
    x_of: dict[str, np.ndarray],
    lo: float | None = None,
    hi: float | None = None,
) -> dict[str, float | None]:
    """Statistics per :data:`ROWS` label for samples with ``lo <= x <= hi``.

    *x_of* maps a stream kind to the x (seconds) of each of its samples, i.e. the
    same time axis as the plots (offset applied).  Missing channels give None.
    """
    out: dict[str, float | None] = {label: None for label, _ in ROWS}

    if "ecg" in streams and "ecg" in x_of:
        x = x_of["ecg"]
        m = _in_range(x, lo, hi)
        out["ECG samples"] = float(m.sum())
        out["ECG rate"], gaps = _rate_and_gaps(x[m])
        out["ECG gaps"] = float(gaps)

    if "hr" in streams and "hr" in x_of:
        v = np.asarray(streams["hr"].values, np.float64)
        m = _in_range(x_of["hr"], lo, hi)
        bpm = v[m, 0] if v.ndim == 2 else v[m]
        bpm = bpm[np.isfinite(bpm) & (bpm > 0)]
        if len(bpm):
            out["HR mean"], out["HR min"], out["HR max"] = (
                float(bpm.mean()),
                float(bpm.min()),
                float(bpm.max()),
            )
        if v.ndim == 2 and v.shape[1] > 1:
            rr = v[m, 1]
            rr = rr[np.isfinite(rr) & (rr > 0)]
            if len(rr):
                out["RR mean"] = float(rr.mean())
                out["RR SDNN"] = float(rr.std(ddof=1)) if len(rr) > 1 else None
                out["RR RMSSD"] = float(np.sqrt(np.mean(np.diff(rr) ** 2))) if len(rr) > 1 else None

    for kind, label in (("acc", "Acc"), ("gyro", "Gyro")):
        if kind in streams and kind in x_of:
            v = np.asarray(streams[kind].values, np.float64)
            m = _in_range(x_of[kind], lo, hi)
            if v.ndim == 2 and v.shape[1] == 3 and m.any():
                mag = np.linalg.norm(v[m], axis=1)
                out[f"|{label}| mean"] = float(mag.mean())
                out[f"|{label}| max"] = float(mag.max())
            if kind == "acc":
                out["Acc rate"], _g = _rate_and_gaps(x_of[kind][m])
    return out


#: Channels that can be overlaid on the Analysis angle chart: (kind, label, unit).
OVERLAY_CHANNELS: list[tuple[str, str, str]] = [
    ("hr", "HR", "bpm"),
    ("acc", "|Acc|", "m/s²"),
    ("gyro", "|Gyro|", "°/s"),
    ("ecg", "ECG", "mV"),
]


def channel_series(stream: Stream) -> np.ndarray:
    """One value per sample for plotting: HR bpm, |xyz| for 3-axis, else the samples."""
    v = np.asarray(stream.values, np.float64)
    if stream.kind == "hr":
        return v[:, 0] if v.ndim == 2 else v
    if v.ndim == 2 and v.shape[1] == 3:
        return np.linalg.norm(v, axis=1)
    return v.reshape(len(v), -1)[:, 0] if v.ndim == 2 else v
