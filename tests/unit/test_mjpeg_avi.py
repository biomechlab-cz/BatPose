"""MJPEG AVI muxer: files read back frame-exact in OpenCV, also past a RIFF boundary."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from app.capture.mjpeg_avi import MjpegAviWriter, encode_jpeg


def _frames(n: int, w: int = 160, h: int = 120) -> list[np.ndarray]:
    out = []
    for i in range(n):
        img = np.full((h, w, 3), (i * 37) % 256, np.uint8)
        cv2.putText(img, str(i), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        out.append(img)
    return out


def _write(path, frames, fps=50.0, riff_limit=1 << 30):
    h, w = frames[0].shape[:2]
    with MjpegAviWriter(str(path), fps, w, h, riff_limit=riff_limit) as wr:
        for img in frames:
            wr.write_jpeg(encode_jpeg(img, 90))
    return wr


@pytest.mark.parametrize("riff_limit", [1 << 30, 60_000])  # one RIFF / many AVIX
def test_round_trip(tmp_path, riff_limit):
    frames = _frames(80)
    path = tmp_path / "v.avi"
    wr = _write(path, frames, riff_limit=riff_limit)
    if riff_limit < 1 << 30:
        assert len(wr._segments) > 3  # really exercised the OpenDML path

    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 80
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 50.0) < 1e-6
    assert (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (160, 120)
    for img in frames:
        ok, got = cap.read()
        assert ok
        assert np.abs(got.astype(int) - img).mean() < 2.0
    assert not cap.read()[0]
    # seeking (index-based) lands on the right frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 70)
    ok, got = cap.read()
    assert ok and np.abs(got.astype(int) - frames[70]).mean() < 2.0
    cap.release()


def test_fractional_fps(tmp_path):
    path = tmp_path / "f.avi"
    _write(path, _frames(5), fps=49.98)
    cap = cv2.VideoCapture(str(path))
    assert abs(cap.get(cv2.CAP_PROP_FPS) - 49.98) < 0.01
    cap.release()


def test_odd_sized_chunks_are_padded(tmp_path):
    # JPEG bytes of odd length must be padded to keep RIFF chunks word-aligned.
    good = encode_jpeg(_frames(1)[0], 90)
    odd = good if len(good) % 2 else good + b"\0"
    path = tmp_path / "o.avi"
    with MjpegAviWriter(str(path), 25.0, 160, 120) as wr:
        for _ in range(3):
            wr.write_jpeg(odd)
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert all(cap.read()[0] for _ in range(3))
    cap.release()


def test_bad_path_raises(tmp_path):
    with pytest.raises(OSError):
        MjpegAviWriter(str(tmp_path / "missing" / "x.avi"), 30.0, 64, 48)


def test_verdict_names_slow_writing(tmp_path):
    from app.capture.verify_recording import analyze, summary_line
    from app.gui.workers import TIMESTAMP_COLUMNS

    frames = _frames(4, 64, 48)
    for side in ("left", "right"):
        _write(tmp_path / f"r_{side}.avi", frames)
    rows = [",".join(TIMESTAMP_COLUMNS)]
    for i in range(4):
        valid = "0" if i == 3 else "1"
        t = 1_000_000_000 + i * 20_000_000
        rows.append(f"{i},{t},{t},0,{i},{i},{t},{t + 1000 * i},{valid},{valid}")
    (tmp_path / "r_timestamps.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "r_sync.json").write_text(json.dumps({"queue_full_slots": 1}))

    rep = analyze(str(tmp_path / "r_left.avi"), str(tmp_path / "r_right.avi"))
    assert rep["write_gaps"] == 1
    assert any("write the video fast enough" in w for w in rep["warnings"])
    assert "1 black: writing too slow" in summary_line(rep)
