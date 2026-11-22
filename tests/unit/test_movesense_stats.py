"""Movesense channel statistics over a time range."""

from __future__ import annotations

import numpy as np
import pytest

from app.movesense.convert import Stream
from app.movesense.stats import ROWS, sensor_stats


def _streams():
    t = np.arange(0, 10_000, 4.0)  # 250 Hz ECG, 10 s
    ecg = Stream("ecg", t, np.zeros(len(t)), 250.0, 0, "x")
    ta = np.arange(0, 10_000, 1000 / 52)
    acc = np.tile([0.0, 0.0, 9.81], (len(ta), 1))
    acc[len(ta) // 2 :, 2] = 19.62
    accs = Stream("acc", ta, acc, 52.0, 0, "x")
    rr = np.array([800, 820, 780, 800, 810, 790], float)
    th = np.cumsum(rr)
    hr = Stream("hr", th, np.stack([60000 / rr, rr], axis=1), 0.0, 0, "x")
    streams = {"ecg": ecg, "acc": accs, "hr": hr}
    x_of = {k: s.t_rel_ms / 1000.0 for k, s in streams.items()}
    return streams, x_of


def test_full_recording():
    streams, x_of = _streams()
    s = sensor_stats(streams, x_of)
    assert set(s) == {label for label, _ in ROWS}
    assert s["ECG samples"] == 2500
    assert s["ECG rate"] == pytest.approx(250, rel=1e-3)
    assert s["ECG gaps"] == 0
    rr = np.array([800, 820, 780, 800, 810, 790], float)
    assert s["RR mean"] == pytest.approx(rr.mean())
    assert s["RR SDNN"] == pytest.approx(rr.std(ddof=1))
    assert s["RR RMSSD"] == pytest.approx(np.sqrt(np.mean(np.diff(rr) ** 2)))
    assert s["HR max"] == pytest.approx(60000 / 780)
    assert s["|Acc| max"] == pytest.approx(19.62)
    assert s["|Gyro| mean"] is None  # channel not recorded


def test_segment_and_gaps():
    streams, x_of = _streams()
    s = sensor_stats(streams, x_of, 0.0, 4.0)
    assert s["ECG samples"] == pytest.approx(1001)
    assert s["|Acc| max"] == pytest.approx(9.81)
    # drop a chunk of ECG → one gap
    keep = np.ones(2500, bool)
    keep[1000:1016] = False
    ecg = streams["ecg"]
    streams["ecg"] = Stream("ecg", ecg.t_rel_ms[keep], ecg.values[keep], 250.0, 1, "x")
    x_of["ecg"] = streams["ecg"].t_rel_ms / 1000.0
    assert sensor_stats(streams, x_of)["ECG gaps"] == 1
