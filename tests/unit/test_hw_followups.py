"""Follow-ups from the first hardware test: recording paths, rejection diagnostics,
crop-aware preview, timing limits, camera-setup errors, minimum crop, intrinsics library."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from app.calib.intrinsics import (
    load_library_intrinsics,
    save_camera_intrinsics,
)
from app.capture.preprocess import MEDIAPIPE_MIN_PX, CameraPreprocess
from app.capture.recording_paths import recording_prefix, sync_summary_path
from app.capture.timing import bandwidth_level, data_rate_mb_s, fps_limit, max_exposure_us
from app.gui.pose2d_preview import keypoints_in_video_pixels
from app.recon3d.diagnostics import joint_rejection_stats, problem_lines

# ── recording paths (the root cause of the lost crop offsets) ──────────────


def test_prefix_with_mixed_separators():
    left = "C:/data/TempProject/20261012_164342_left.avi"
    right = r"C:\data\TempProject\20261012_164342_right.avi"
    assert recording_prefix(left, right).endswith("20261012_164342")
    assert sync_summary_path(left, right).endswith("20261012_164342_sync.json")


def test_prefix_falls_back_for_other_names(tmp_path):
    left, right = str(tmp_path / "camA.avi"), str(tmp_path / "camB.avi")
    assert recording_prefix(left, right).endswith("cam")


# ── rejection diagnostics ──────────────────────────────────────────────────


def _arrays(T=50):
    cl = np.ones((T, 1, 17)) * 0.9
    cr = np.ones((T, 1, 17)) * 0.9
    err = np.full((T, 1, 17), 3.0)
    return cl, cr, err


def test_stats_explain_low_confidence():
    cl, cr, err = _arrays()
    cl[:, 0, 15] = 0.1  # left ankle never confident on the left view
    stats = joint_rejection_stats(cl, cr, err, 0.3, 20.0)
    assert stats[15]["kept_pct"] == 0 and stats[15]["low_conf_left_pct"] == 100
    assert "low confidence (left view)" in problem_lines(stats)[0]


def test_stats_explain_reprojection():
    cl, cr, err = _arrays()
    err[:, 0, 13] = 40.0  # left knee: confident in 2D but geometry disagrees
    stats = joint_rejection_stats(cl, cr, err, 0.3, 20.0)
    assert stats[13]["high_reproj_pct"] == 100 and stats[13]["median_reproj_px"] == 40.0
    line = problem_lines(stats)[0]
    assert line.startswith("l_knee") and "reprojection" in line
    assert all(s["kept_pct"] == 100 for i, s in enumerate(stats) if i != 13)


# ── crop-aware 2D preview ──────────────────────────────────────────────────


def test_preview_keypoints_back_in_cropped_video_pixels():
    kps = np.full((2, 1, 17, 2), 500.0, np.float32)
    conf = np.ones((2, 1, 17), np.float32)
    conf[0, 0, 0] = 0
    out = keypoints_in_video_pixels(kps, conf, {"sensor_roi": [416, 8, 1040, 848]})
    assert out[1, 0, 0].tolist() == [84.0, 492.0]
    assert out[0, 0, 0].tolist() == [500.0, 500.0]  # unconfident: untouched
    assert keypoints_in_video_pixels(kps, conf, {}) is kps


# ── timing limits ──────────────────────────────────────────────────────────


def test_exposure_and_fps_limit_each_other():
    assert max_exposure_us(50) == pytest.approx(19_000)
    limit, reason = fps_limit(19_000)
    assert limit == pytest.approx(50) and reason.startswith("exposure")
    limit, reason = fps_limit(5_000, camera_max=72.0, link_max=300.0)
    assert limit == 72.0 and "camera" in reason
    limit, reason = fps_limit(5_000, camera_max=None, link_max=None, remembered=41.0)
    assert limit == 41.0 and "last measured" in reason


def test_data_rate_and_level():
    assert data_rate_mb_s(1040, 848, 40) == pytest.approx(35.3, abs=0.1)
    assert bandwidth_level(2 * data_rate_mb_s(1920, 1200, 40)) == "ok"
    assert bandwidth_level(2 * data_rate_mb_s(1920, 1200, 80)) == "high"
    assert bandwidth_level(2 * data_rate_mb_s(1920, 1200, 100)) == "over"


# ── camera setup errors become messages ────────────────────────────────────


class _SpinErr(Exception):
    pass


def _fake_pyspin_system():
    released = {"system": False}

    class _Cam:
        def __init__(self, serial):
            self.TLDevice = types.SimpleNamespace(
                DeviceSerialNumber=types.SimpleNamespace(GetValue=lambda: serial)
            )

        def Init(self):  # noqa: N802
            pass

        def IsStreaming(self):  # noqa: N802
            return False

        def IsInitialized(self):  # noqa: N802
            return True

        def DeInit(self):  # noqa: N802
            pass

    cams = [_Cam("111"), _Cam("222")]
    cam_list = types.SimpleNamespace(
        GetSize=lambda: 2, GetByIndex=lambda i: cams[i], Clear=lambda: None
    )

    class _System:
        def GetCameras(self):  # noqa: N802
            return cam_list

        def ReleaseInstance(self):  # noqa: N802
            released["system"] = True

    m = types.ModuleType("PySpin")
    m.SpinnakerException = _SpinErr
    m.System = types.SimpleNamespace(GetInstance=lambda: _System())
    return m, released


def test_rejected_settings_raise_runtime_error_not_crash(monkeypatch):
    fake, released = _fake_pyspin_system()
    monkeypatch.setitem(sys.modules, "PySpin", fake)
    from app.capture.flir import FlirCapture

    cap = FlirCapture(fps=60.0, exposure_us=20_000, sync=True)

    def boom():
        raise _SpinErr("AcquisitionFrameRate out of range")

    monkeypatch.setattr(cap, "_configure_and_begin", boom)
    with pytest.raises(RuntimeError, match="rejected the capture settings"):
        cap.start()
    assert released["system"]  # SDK released so the next start can work
    assert cap.serials == {"left": "111", "right": "222"}


# ── minimum crop ───────────────────────────────────────────────────────────


def test_crop_below_mediapipe_minimum_rejected():
    with pytest.raises(ValueError, match=str(MEDIAPIPE_MIN_PX)):
        CameraPreprocess(sensor_roi=(0, 0, 1920, 200))
    CameraPreprocess(sensor_roi=(0, 0, MEDIAPIPE_MIN_PX, MEDIAPIPE_MIN_PX))


def test_flir_crop_never_below_minimum(monkeypatch):
    monkeypatch.setitem(sys.modules, "PySpin", types.ModuleType("PySpin"))
    from app.capture.flir import _apply_sensor_roi
    from tests.unit.test_sensor_roi import _fake_cam

    applied, _ = _apply_sensor_roi(_fake_cam(), (0, 0, 100, 50))
    assert applied[2] >= MEDIAPIPE_MIN_PX and applied[3] >= MEDIAPIPE_MIN_PX


# ── intrinsics library by serial ───────────────────────────────────────────


def _calib(k1=1500.0, k2=1070.0):
    def K(f):
        return np.array([[f, 0, 960.0], [0, f, 600.0], [0, 0, 1]])

    return {
        "lens_model": "standard",
        "image_size": (1920, 1200),
        "K1": K(k1),
        "D1": np.zeros((1, 5)),
        "K2": K(k2),
        "D2": np.ones((1, 5)) * 0.01,
        "quality": {"rms_left": 0.88, "rms_right": 0.82},
    }


def test_library_round_trip_and_swapped_cameras(tmp_path):
    paths = save_camera_intrinsics(_calib(), {"left": "111", "right": "222"}, tmp_path)
    assert sorted(p.name for p in paths) == ["111.yml", "222.yml"]

    same = load_library_intrinsics("111", "222", tmp_path)
    assert same["K1"][0, 0] == 1500.0 and same["rms_right"] == pytest.approx(0.82)

    # Cameras swapped between the positions: each keeps its own lens calibration.
    swapped = load_library_intrinsics("222", "111", tmp_path)
    assert swapped["K1"][0, 0] == 1070.0 and swapped["K2"][0, 0] == 1500.0
    assert swapped["serials"] == {"left": "222", "right": "111"}


def test_library_missing_camera_is_named(tmp_path):
    save_camera_intrinsics(_calib(), {"left": "111", "right": "222"}, tmp_path)
    with pytest.raises(ValueError, match="333"):
        load_library_intrinsics("111", "333", tmp_path)
