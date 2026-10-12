"""Unit tests for app.pose2d.roi — masks + temporary square ROI for pose backends."""

import numpy as np
import pytest

from app.capture.preprocess import CameraPreprocess
from app.pose2d.base import PoseBackend
from app.pose2d.roi import ROIBackend, preprocess_meta, wrap_backend


class _FakeBackend(PoseBackend):
    """Records the frame it is given; returns fixed keypoints in *input* pixels."""

    name = "fake"

    def __init__(self, kps: np.ndarray, conf: np.ndarray):
        self.kps, self.conf = kps, conf
        self.seen: list[np.ndarray] = []
        self.fps = None
        self.closed = False

    def detect(self, frame_bgr):
        self.seen.append(frame_bgr)
        return self.kps.copy(), self.conf.copy()

    def set_fps(self, fps):
        self.fps = fps

    def close(self):
        self.closed = True


def _frame(h=200, w=300):
    # Each pixel encodes its own (x, y) so we can tell exactly which region was passed.
    ys, xs = np.mgrid[0:h, 0:w]
    f = np.zeros((h, w, 3), dtype=np.uint8)
    f[..., 0] = xs % 256
    f[..., 1] = ys % 256
    f[..., 2] = 255
    return f


def _fake(p=2):
    kps = np.full((p, 17, 2), 10.0, dtype=np.float32)
    conf = np.ones((p, 17), dtype=np.float32)
    conf[1] = 0.0  # second person is zero padding
    kps[1] = 0.0
    conf[0, 3] = 0.0  # one rejected joint
    kps[0, 3] = 0.0
    return _FakeBackend(kps, conf)


def test_backend_sees_square_roi_slice_with_masks():
    inner = _fake()
    cfg = CameraPreprocess(masks=((60, 40, 10, 10),), roi=(50, 30, 100, 100))
    ROIBackend(inner, cfg).detect(_frame())
    seen = inner.seen[0]
    assert seen.shape == (100, 100, 3)
    assert seen.flags["C_CONTIGUOUS"]
    # top-left of the crop is full-frame pixel (50, 30)
    assert seen[0, 0, 0] == 50 and seen[0, 0, 1] == 30
    # mask at full-frame (60..70, 40..50) → crop (10..20, 10..20) is black
    assert np.all(seen[10:20, 10:20] == 0)
    assert seen[25, 25, 2] == 255


def test_keypoints_shifted_back_to_full_frame():
    inner = _fake()
    kps, conf = ROIBackend(inner, CameraPreprocess(roi=(50, 30, 100, 100))).detect(_frame())
    assert np.allclose(kps[0, 0], [60.0, 40.0])
    np.testing.assert_array_equal(conf, inner.conf)


def test_zero_conf_entries_stay_zero():
    kps, _ = ROIBackend(_fake(), CameraPreprocess(roi=(50, 30, 100, 100))).detect(_frame())
    assert np.all(kps[1] == 0.0)  # padded person
    assert np.all(kps[0, 3] == 0.0)  # rejected joint


def test_roi_crossing_edge_is_shifted_and_offset_matches():
    inner = _fake()
    # 150×150 at (250, 120) overflows a 300×200 frame → shifted to (150, 50).
    kps, _ = ROIBackend(inner, CameraPreprocess(roi=(250, 120, 150, 150))).detect(_frame())
    seen = inner.seen[0]
    assert seen.shape == (150, 150, 3)
    assert seen[0, 0, 0] == 150 and seen[0, 0, 1] == 50
    assert np.allclose(kps[0, 0], [160.0, 60.0])


def test_non_square_roi_rejected():
    with pytest.raises(ValueError, match="square"):
        CameraPreprocess(roi=(0, 0, 100, 80))


def test_masks_only_keeps_full_frame_and_coordinates():
    inner = _fake()
    frame = _frame()
    kps, _ = ROIBackend(inner, CameraPreprocess(masks=((0, 0, 5, 5),))).detect(frame)
    assert inner.seen[0].shape == frame.shape
    assert np.all(inner.seen[0][:5, :5] == 0)
    assert np.all(frame[:5, :5, 2] == 255)  # caller's frame untouched
    assert np.allclose(kps[0, 0], [10.0, 10.0])


def test_noop_passes_frame_through_and_wrap_returns_inner():
    inner = _fake()
    frame = _frame()
    ROIBackend(inner, CameraPreprocess()).detect(frame)
    assert inner.seen[0] is frame
    assert wrap_backend(inner, None) is inner
    assert wrap_backend(inner, CameraPreprocess()) is inner


def test_delegates_fps_close_and_name():
    inner = _fake()
    wrapped = wrap_backend(inner, CameraPreprocess(roi=(0, 0, 10, 10)))
    wrapped.set_fps(50.0)
    wrapped.close()
    assert inner.fps == 50.0 and inner.closed
    assert wrapped.name == "fake"


def test_preprocess_meta():
    meta = preprocess_meta(CameraPreprocess(masks=((1, 2, 3, 4),), roi=(5, 6, 7, 7)))
    assert meta == {"roi": [5, 6, 7, 7], "masks": [[1, 2, 3, 4]], "keypoint_frame": "full"}
