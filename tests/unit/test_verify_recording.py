"""verify_recording: slips in old sidecars, explicit gaps in new ones, JSON output."""

from __future__ import annotations

import json

import cv2
import numpy as np

from app.capture.verify_recording import analyze, find_slips, main, summary_line
from app.gui.workers import TIMESTAMP_COLUMNS

P = 50_000_000


def _videos(tmp_path, n_left, n_right=None):
    paths = []
    for side, n in (("left", n_left), ("right", n_left if n_right is None else n_right)):
        p = str(tmp_path / f"rec_{side}.avi")
        vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (32, 24))
        for _ in range(n):
            vw.write(np.zeros((24, 32, 3), np.uint8))
        vw.release()
        paths.append(p)
    return paths


def _v1_csv(tmp_path, n, slip_at=None):
    """Old format: raw clocks ~2.1 s apart; right shifts one frame at *slip_at*."""
    lines = ["frame,hw_left_ns,hw_right_ns,abs_delta_us"]
    for i in range(n):
        tl = 1_764_160_638_816 + i * P
        tr = 1_766_227_679_432 + i * P + (P if slip_at is not None and i >= slip_at else 0)
        lines.append(f"{i},{tl},{tr},{abs(tl - tr) / 1000:.3f}")
    (tmp_path / "rec_timestamps.csv").write_text("\n".join(lines) + "\n")


def _v2_csv(tmp_path, n, invalid_left=()):
    lines = [",".join(TIMESTAMP_COLUMNS)]
    for i in range(n):
        vl = i not in invalid_left
        t = i * P
        lines.append(
            ",".join(
                str(v)
                for v in (
                    i,
                    t if vl else "",
                    t + 2_067_000_000,
                    "",
                    i if vl else "",
                    i,
                    t if vl else "",
                    t + 300_000,
                    int(vl),
                    1,
                )
            )
        )
    (tmp_path / "rec_timestamps.csv").write_text("\n".join(lines) + "\n")


def test_find_slips():
    assert find_slips([5, 5, 5 + P, 5 + P], P) == [2]
    assert find_slips([5, 6, 4, 5], P) == []


def test_v1_slip_detected_like_the_example(tmp_path):
    left, right = _videos(tmp_path, 30)
    _v1_csv(tmp_path, 30, slip_at=1)
    rep = analyze(left, right)
    assert rep["format"] == "v1" and rep["slips"] == [1]
    assert rep["slip_segments"] == [(0, 0), (1, 29)]
    assert not rep["passed"]
    assert rep["jitter_us"] < 1  # steady segments only — the slip does not count as jitter


def test_v1_clean_passes(tmp_path):
    left, right = _videos(tmp_path, 30)
    _v1_csv(tmp_path, 30)
    rep = analyze(left, right)
    assert rep["passed"] and rep["slips"] == []


def test_v2_gaps_reported_but_pass(tmp_path):
    left, right = _videos(tmp_path, 20)
    _v2_csv(tmp_path, 20, invalid_left=(5, 6))
    rep = analyze(left, right)
    assert rep["format"] == "v2" and rep["passed"]
    assert rep["invalid_left"] == 2 and rep["invalid_right"] == 0
    assert rep["mean_offset_us"] == -300.0  # aligned clocks: the true offset
    assert "2 gaps" in summary_line(rep)


def test_v2_row_count_mismatch_fails(tmp_path):
    left, right = _videos(tmp_path, 20)
    _v2_csv(tmp_path, 18)
    assert not analyze(left, right)["passed"]


def test_frame_count_mismatch_and_no_sidecar(tmp_path):
    left, right = _videos(tmp_path, 10, 9)
    rep = analyze(left, right)
    assert rep["format"] is None and not rep["passed"]


def test_cli_json(tmp_path, capsys):
    left, right = _videos(tmp_path, 30)
    _v1_csv(tmp_path, 30, slip_at=3)
    assert main([left, right, "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["slips"] == [3]
