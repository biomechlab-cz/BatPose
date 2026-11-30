"""
Tests for CaptureWorker's recording path (two writer threads, one per camera).

Uses a fake capture source + tiny synthetic frames so the write pipeline can be
exercised without FLIR hardware.  Verifies that every captured frame is written
(no time-compressing drops) and the timestamp sidecar matches.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from app.gui.workers import CaptureWorker


class _FakeFrame:
    def __init__(self, idx: int, fps: float, h: int, w: int):
        # Distinct-ish content per frame (not strictly needed, but realistic).
        self.frame_left = np.full((h, w, 3), (idx * 3) % 255, dtype=np.uint8)
        self.frame_right = np.full((h, w, 3), (idx * 7) % 255, dtype=np.uint8)
        self.frame_index = idx
        self.timestamp = idx / fps
        # Hardware clocks at a steady nominal period (ns).
        period_ns = int(1e9 / fps)
        self.hw_timestamp_left_ns = 1_000_000_000 + idx * period_ns
        self.hw_timestamp_right_ns = 1_000_000_000 + idx * period_ns + 80_000_000
        self.hw_delta_us = 80_000.0


class _FakeSource:
    """Yields *n* frames then None, mimicking BaseCapture."""

    def __init__(self, n: int, fps: float = 50.0, h: int = 48, w: int = 64):
        self.fps = fps
        self._n = n
        self._i = 0
        self._h, self._w = h, w
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def read(self):
        if self._i >= self._n:
            return None
        f = _FakeFrame(self._i, self.fps, self._h, self._w)
        self._i += 1
        return f

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture(scope="module", autouse=True)
def _qapp():
    app = QCoreApplication.instance() or QCoreApplication([])
    yield app


def _run_recording(tmp_path: Path, n: int, fps: float = 50.0):
    out_l = str(tmp_path / "rec_left.avi")
    out_r = str(tmp_path / "rec_right.avi")
    worker = CaptureWorker(_FakeSource(n, fps=fps))
    worker.begin_recording(out_l, out_r)  # record from the first frame
    worker._run()  # synchronous — no QThread needed
    return out_l, out_r


def _frame_count(path: str) -> int:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


class TestCaptureWriter:
    def test_both_videos_created(self, tmp_path):
        out_l, out_r = _run_recording(tmp_path, n=30)
        assert Path(out_l).exists()
        assert Path(out_r).exists()

    def test_all_frames_written_left(self, tmp_path):
        """No frames dropped — written count equals captured count (no time compression)."""
        out_l, _ = _run_recording(tmp_path, n=30)
        assert _frame_count(out_l) == 30

    def test_all_frames_written_right(self, tmp_path):
        _, out_r = _run_recording(tmp_path, n=30)
        assert _frame_count(out_r) == 30

    def test_left_and_right_have_equal_frame_counts(self, tmp_path):
        out_l, out_r = _run_recording(tmp_path, n=45)
        assert _frame_count(out_l) == _frame_count(out_r) == 45

    def test_timestamp_sidecar_row_per_frame(self, tmp_path):
        out_l, out_r = _run_recording(tmp_path, n=30)
        ts = CaptureWorker._timestamps_path(out_l, out_r)
        assert Path(ts).exists()
        with open(ts, newline="") as f:
            rows = list(csv.reader(f))
        # header + one row per written frame
        assert len(rows) == 30 + 1
        # original columns stay first (older readers), sync columns follow
        assert rows[0][:4] == ["frame", "hw_left_ns", "hw_right_ns", "abs_delta_us"]
        assert rows[0][4:] == [
            "frame_id_left",
            "frame_id_right",
            "t_left_ns",
            "t_right_ns",
            "valid_left",
            "valid_right",
        ]
        # frame indices are sequential 0..29
        assert [int(r[0]) for r in rows[1:]] == list(range(30))

    def test_video_fps_tag_matches_nominal(self, tmp_path):
        """With no drops the file's fps tag is correct, so playback duration is right."""
        out_l, _ = _run_recording(tmp_path, n=50, fps=50.0)
        cap = cv2.VideoCapture(out_l)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        assert abs(fps - 50.0) < 0.5

    def test_source_started_and_stopped(self, tmp_path):
        src = _FakeSource(10)
        worker = CaptureWorker(src)
        worker.begin_recording(str(tmp_path / "l.avi"), str(tmp_path / "r.avi"))
        worker._run()
        assert src.started and src.stopped


class TestWriterOpenFailure:
    """A VideoWriter that never opens must FAIL LOUDLY, not look like a saved
    recording — cv2 silently discards write() on an unopened writer."""

    def test_open_writer_bad_path_raises(self, tmp_path):
        bad = tmp_path / "no_such_dir" / "out.avi"
        with pytest.raises(RuntimeError, match="Could not open video writer"):
            CaptureWorker._open_video_writer(str(bad), 30.0, 64, 48)

    def test_open_writer_good_path_opens(self, tmp_path):
        w = CaptureWorker._open_video_writer(str(tmp_path / "ok.avi"), 30.0, 64, 48)
        try:
            assert w.isOpened()
        finally:
            w.close()

    def test_recording_to_bad_path_aborts_with_error(self, tmp_path):
        """End-to-end: begin_recording into a missing folder must raise (the
        worker surfaces it as an error dialog), never emit recording_finished."""
        src = _FakeSource(10)
        worker = CaptureWorker(src)
        finished: list = []
        worker.recording_finished.connect(lambda left, right: finished.append((left, right)))
        worker.begin_recording(
            str(tmp_path / "missing" / "l.avi"), str(tmp_path / "missing" / "r.avi")
        )
        with pytest.raises(RuntimeError, match="Could not open video writer"):
            worker._run()
        assert finished == []  # no fake success
        assert src.stopped  # source released despite the failure

    def test_camera_writer_drains_queue_after_write_error(self):
        """A crashed writer keeps draining so the producer's blocking sentinel
        put can never deadlock the stop path."""
        import queue

        class _BadWriter:
            released = False

            def write_jpeg(self, data):
                raise RuntimeError("disk full")

            def close(self):
                self.released = True

        q: queue.Queue = queue.Queue()
        for _ in range(3):
            q.put(b"\xff\xd8jpeg")
        q.put(None)  # sentinel

        bad = _BadWriter()
        errors: list = []
        CaptureWorker._camera_writer(q, bad, errors)

        assert errors and "disk full" in str(errors[0])
        assert q.empty()  # fully drained — stop can't block
        assert bad.released


class TestGapsStayAligned:
    """Lost exposures and writer back-pressure become explicit gaps, never a
    shorter clip: both videos and the CSV keep one entry per frame period."""

    def _rows(self, out_l, out_r):
        with open(CaptureWorker._timestamps_path(out_l, out_r), newline="") as f:
            return list(csv.DictReader(f))

    def test_simulator_drops_become_invalid_rows(self, tmp_path):
        from app.capture.simulator import SimulatorCapture

        src = SimulatorCapture(
            fps=50.0, frame_size=(64, 48), max_frames=20, drop_left_every=7, realtime=False
        )
        out_l, out_r = str(tmp_path / "s_left.avi"), str(tmp_path / "s_right.avi")
        worker = CaptureWorker(src)
        worker.begin_recording(out_l, out_r)
        worker._run()

        rows = self._rows(out_l, out_r)
        assert len(rows) == 20 == _frame_count(out_l) == _frame_count(out_r)
        invalid_left = [int(r["frame"]) for r in rows if r["valid_left"] == "0"]
        assert invalid_left == [7, 14]
        assert all(r["valid_right"] == "1" for r in rows)
        assert [r["frame_id_right"] for r in rows] == [str(i) for i in range(20)]

        import json

        summary = json.loads(Path(CaptureWorker._sync_summary_path(out_l, out_r)).read_text())
        assert summary["frames"] == 20 and summary["invalid_left"] == 2
        assert summary["clock_alignment"] == "simulated"
        # wall-clock anchor for aligning external sensors (Movesense)
        assert summary["rec_start_unix_ns"] > 1_600_000_000 * 10**9
        assert isinstance(summary["rec_start_perf_ns"], int)

    def test_queue_full_writes_gap_frames(self, tmp_path, monkeypatch):
        monkeypatch.setattr(CaptureWorker, "_WRITE_QUEUE_FRAMES", 0)  # always "full"
        out_l, out_r = _run_recording(tmp_path, n=12)
        rows = self._rows(out_l, out_r)
        assert len(rows) == 12 == _frame_count(out_l) == _frame_count(out_r)
        assert all(r["valid_left"] == "0" and r["valid_right"] == "0" for r in rows)


class TestSlowWriterRecovers:
    """Field bug (2026-11): on a laptop the writers fell behind at 50 fps, the
    queue filled after ~7 s and — because black gap tokens counted as queued —
    every later frame was black.  Gaps must not lock the recording into black."""

    def test_backlog_full_then_real_frames_resume(self, tmp_path, monkeypatch):
        import json
        import threading
        import time

        from app.capture.mjpeg_avi import MjpegAviWriter

        monkeypatch.setattr(CaptureWorker, "_WRITE_QUEUE_FRAMES", 3)
        gate = threading.Event()
        real_write = MjpegAviWriter.write_jpeg
        calls = [0]

        def slow_write(self, data):
            calls[0] += 1
            if calls[0] <= 2:  # the first frames stall until the producer ran ahead
                gate.wait(5.0)
            real_write(self, data)

        monkeypatch.setattr(MjpegAviWriter, "write_jpeg", slow_write)

        class _PacedSource(_FakeSource):
            def read(self):
                if self._i == 10:
                    gate.set()  # the disk "recovers"
                if self._i > 10:
                    time.sleep(0.01)  # give the writers time between frames
                return super().read()

        out_l, out_r = str(tmp_path / "w_left.avi"), str(tmp_path / "w_right.avi")
        worker = CaptureWorker(_PacedSource(60))
        worker.begin_recording(out_l, out_r)
        worker._run()

        with open(CaptureWorker._timestamps_path(out_l, out_r), newline="") as f:
            rows = list(csv.DictReader(f))
        valid = [r["valid_left"] == "1" for r in rows]
        assert len(rows) == 60 == _frame_count(out_l) == _frame_count(out_r)
        assert not all(valid[3:10])  # the backlog filled: some gaps
        assert all(valid[-20:])  # ...and recording recovered (no black tail)
        summary = json.loads(Path(CaptureWorker._sync_summary_path(out_l, out_r)).read_text())
        assert summary["queue_full_slots"] == valid.count(False) == worker.gap_frames
        assert summary["write_backlog_max"] >= 3

    def test_recorded_frames_match_the_images(self, tmp_path):
        out_l, out_r = _run_recording(tmp_path, n=6)
        cap = cv2.VideoCapture(out_r)
        for i in range(6):
            ok, img = cap.read()
            assert ok
            assert abs(float(img.mean()) - (i * 7) % 255) < 2.0
        cap.release()


def test_sync_summary_records_subject(tmp_path):
    import json

    worker = CaptureWorker(_FakeSource(5))
    worker.begin_recording(
        str(tmp_path / "t_left.avi"), str(tmp_path / "t_right.avi"), subject={"id": "S9"}
    )
    worker._run()
    summary = json.loads((tmp_path / "t_sync.json").read_text())
    assert summary["subject"] == {"id": "S9"}
