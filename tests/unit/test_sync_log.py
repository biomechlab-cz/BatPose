"""Placeholder frames from gap-aware recordings are ignored by 2D pose (sync_log)."""

from __future__ import annotations

import numpy as np

from app.capture.simulator import SimulatorCapture
from app.capture.sync_log import invalid_frames, load_sync_log, mask_invalid
from app.gui.workers import CaptureWorker, Pose2DWorker


def _record(tmp_path, **sim_kw):
    src = SimulatorCapture(fps=50.0, frame_size=(64, 48), max_frames=16, realtime=False, **sim_kw)
    left, right = str(tmp_path / "rec_left.avi"), str(tmp_path / "rec_right.avi")
    worker = CaptureWorker(src)
    worker.begin_recording(left, right)
    worker._run()
    return left, right


def test_load_and_invalid_frames(tmp_path):
    left, right = _record(tmp_path, drop_right_every=5)
    rows = load_sync_log(left, right)
    assert rows is not None and len(rows) == 16
    assert invalid_frames(rows, "right").tolist() == [5, 10, 15]
    assert invalid_frames(rows, "left").size == 0


def test_old_or_missing_sidecar_is_none(tmp_path):
    assert load_sync_log(str(tmp_path / "x_left.avi"), str(tmp_path / "x_right.avi")) is None
    (tmp_path / "old_timestamps.csv").write_text(
        "frame,hw_left_ns,hw_right_ns,abs_delta_us\n0,1,2,0\n"
    )
    assert load_sync_log(str(tmp_path / "old_left.avi"), str(tmp_path / "old_right.avi")) is None
    assert invalid_frames(None, "left").size == 0


def test_mask_invalid():
    conf = np.ones((4, 1, 17), np.float32)
    mask_invalid(conf, np.array([1, 3, 9]))
    assert conf[:, 0, 0].tolist() == [1, 0, 1, 0]


class _ConstBackend:
    name = "const"

    def detect(self, frame):
        kps = np.full((1, 17, 2), 10.0, np.float32)
        return kps, np.ones((1, 17), np.float32)

    def set_fps(self, fps):
        pass

    def close(self):
        pass


def test_pose2d_worker_zeroes_placeholder_frames(tmp_path, monkeypatch):
    from app.pose2d.pipeline import load_pose2d

    left, right = _record(tmp_path, drop_left_every=4)
    out_l, out_r = str(tmp_path / "p_left.npz"), str(tmp_path / "p_right.npz")
    worker = Pose2DWorker(left, right, out_l, out_r)
    monkeypatch.setattr(worker, "_make_backend", _ConstBackend)
    worker._run()

    _, conf_l, meta_l = load_pose2d(out_l)
    _, conf_r, meta_r = load_pose2d(out_r)
    assert meta_l["invalid_frames"] == [4, 8, 12]
    assert conf_l[[4, 8, 12]].max() == 0 and conf_l[[0, 1, 5]].min() == 1
    assert "invalid_frames" not in meta_r and conf_r.min() == 1
