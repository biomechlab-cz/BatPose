"""Camera crop (sensor ROI): data model, camera snapping, simulator, offline offsets."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import pytest

from app.capture.preprocess import (
    CameraPreprocess,
    PreprocessSettings,
    load_preprocess,
    save_preprocess,
    to_full_sensor,
)
from app.capture.simulator import SimulatorCapture
from app.gui.viewer3d import floor_grid_extent, robust_fit
from app.gui.workers import CaptureWorker, Pose2DWorker

# ── viewer framing (the "bounding box") ───────────────────────────────────


def test_grid_covers_origin_and_subject_like_p3():
    rng = np.random.default_rng(0)
    # P3-like: subject ~2.2 m from the origin, standing (z 0..1.8)
    pts = np.column_stack(
        [rng.uniform(-0.6, 0.2, 2000), rng.uniform(1.9, 2.4, 2000), rng.uniform(0, 1.8, 2000)]
    )
    cx, cy, size = floor_grid_extent(pts)
    assert cy - size / 2 <= 0 and cy + size / 2 >= 2.4  # origin and subject on the grid
    centre, dist = robust_fit(pts)
    assert 1.9 < centre[1] < 2.4 and dist >= 2.0


def test_outliers_do_not_drag_the_framing():
    pts = np.zeros((1000, 3)) + [0.0, 2.0, 1.0]
    pts[:5] = [40.0, -30.0, 9.0]  # a few wild triangulations
    centre, _ = robust_fit(pts)
    np.testing.assert_allclose(centre, [0.0, 2.0, 1.0], atol=1e-6)


# ── data model ────────────────────────────────────────────────────────────


def test_sensor_roi_round_trip_and_validation(tmp_path):
    s = PreprocessSettings(left=CameraPreprocess(sensor_roi=(0, 300, 1920, 600)))
    save_preprocess(tmp_path, s)
    assert load_preprocess(tmp_path).left.sensor_roi == (0, 300, 1920, 600)
    with pytest.raises(ValueError):
        CameraPreprocess(sensor_roi=(0, 0, 0, 10))


def test_shifted_into_cropped_frame():
    cfg = CameraPreprocess(masks=((100, 350, 50, 50), (0, 0, 10, 10)), roi=(500, 400, 300, 300))
    out = cfg.shifted(0, -300, 1920, 600)
    assert out.masks == ((100, 50, 50, 50),)  # second mask was above the crop → dropped
    assert out.roi == (500, 100, 300, 300)
    fitted = cfg.shifted(0, -300, 1920, 200).roi  # partly inside → fitted, still square
    assert fitted is not None and fitted[2] == fitted[3] <= 200
    assert cfg.shifted(0, -300, 1920, 50).roi is None  # entirely below the crop → dropped
    assert CameraPreprocess(roi=(0, 0, 100, 100)).shifted(0, -900, 1920, 200).roi is None


def test_to_full_sensor_only_valid_joints():
    kps = np.full((1, 17, 2), 5.0, np.float32)
    conf = np.ones((1, 17), np.float32)
    conf[0, 3] = 0
    out = to_full_sensor(kps, conf, (10, 300))
    assert out[0, 0].tolist() == [15.0, 305.0] and out[0, 3].tolist() == [5.0, 5.0]


# ── camera snapping (fake PySpin nodes) ───────────────────────────────────


class _IntNode:
    def __init__(self, value, lo, hi, inc):
        self.value, self._lo, self._hi, self._inc = value, lo, hi, inc

    def GetMin(self):  # noqa: N802
        return self._lo

    def GetMax(self):  # noqa: N802
        return self._hi

    def GetInc(self):  # noqa: N802
        return self._inc

    def GetValue(self):  # noqa: N802
        return self.value

    def SetValue(self, v):  # noqa: N802
        assert self._lo <= v <= self._hi and (v - self._lo) % self._inc == 0, v
        self.value = v


def _fake_cam():
    return types.SimpleNamespace(
        WidthMax=_IntNode(1920, 1920, 1920, 1),
        HeightMax=_IntNode(1200, 1200, 1200, 1),
        Width=_IntNode(1920, 16, 1920, 16),
        Height=_IntNode(1200, 8, 1200, 8),
        OffsetX=_IntNode(0, 0, 1904, 4),
        OffsetY=_IntNode(0, 0, 1192, 2),
    )


def test_apply_sensor_roi_snaps_to_increments(monkeypatch):
    monkeypatch.setitem(sys.modules, "PySpin", types.ModuleType("PySpin"))
    from app.capture.flir import _apply_sensor_roi

    cam = _fake_cam()
    applied, size = _apply_sensor_roi(cam, (7, 301, 1000, 603))
    assert size == (1920, 1200)
    assert applied == (4, 300, 992, 600)  # snapped down to the increments
    assert (cam.Width.value, cam.Height.value) == (992, 600)
    full, _ = _apply_sensor_roi(_fake_cam(), None)
    assert full == (0, 0, 1920, 1200)


# ── simulator + recording + offline pose ──────────────────────────────────


def test_simulator_crops_and_reports_offsets():
    sim = SimulatorCapture(
        fps=50.0,
        frame_size=(320, 240),
        max_frames=3,
        realtime=False,
        sensor_roi_left=(0, 60, 320, 120),
    )
    sim.start()
    f = sim.read()
    assert f.frame_left.shape == (120, 320, 3) and f.frame_right.shape == (240, 320, 3)
    assert f.roi_offset_left == (0, 60) and f.roi_offset_right == (0, 0)


class _ConstBackend:
    name = "const"

    def detect(self, frame):
        return np.full((1, 17, 2), 10.0, np.float32), np.ones((1, 17), np.float32)

    def set_fps(self, fps):
        pass

    def close(self):
        pass


def test_cropped_recording_poses_come_back_in_full_sensor_pixels(tmp_path, monkeypatch):
    from app.pose2d.pipeline import load_pose2d

    src = SimulatorCapture(
        fps=50.0,
        frame_size=(320, 240),
        max_frames=6,
        realtime=False,
        sensor_roi_left=(16, 60, 256, 120),
    )
    left, right = str(tmp_path / "c_left.avi"), str(tmp_path / "c_right.avi")
    worker = CaptureWorker(src)
    worker.begin_recording(left, right)
    worker._run()
    info = json.loads((tmp_path / "c_sync.json").read_text())
    assert info["sensor_roi_left"] == [16, 60, 256, 120] and info["sensor_size"] == [320, 240]

    out_l, out_r = str(tmp_path / "p_left.npz"), str(tmp_path / "p_right.npz")
    # Mixed separators, as the recon tab produced them (dialog "/" + auto sibling "\\").
    # This combination used to hide _sync.json and silently drop the crop offsets.
    pw = Pose2DWorker(left.replace("\\", "/"), right.replace("/", "\\"), out_l, out_r)
    monkeypatch.setattr(pw, "_make_backend", _ConstBackend)
    pw._run()
    kps_l, _, meta_l = load_pose2d(out_l)
    kps_r, _, meta_r = load_pose2d(out_r)
    assert kps_l[0, 0, 0].tolist() == [26.0, 70.0]  # +(16, 60)
    assert meta_l["image_size"] == [320, 240] and meta_l["sensor_roi"] == [16, 60, 256, 120]
    assert kps_r[0, 0, 0].tolist() == [10.0, 10.0] and "sensor_roi" not in meta_r
