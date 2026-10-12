"""Reusable intrinsics: file round-trips, compatibility checks, extrinsics-only calibration."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import yaml

from app.calib.board import DetectionResult
from app.calib.frame_select import FrameSelection
from app.calib.intrinsics import (
    INTRINSICS_KIND,
    check_compatible,
    describe,
    lens_family,
    load_intrinsics,
    save_intrinsics,
)
from app.calib.stereo import (
    calibrate_stereo,
    calibrate_stereo_fisheye,
    load_calibration,
    save_calibration,
)

IMG = (1280, 960)
K1 = np.array([[900.0, 0, 640.0], [0, 900.0, 480.0], [0, 0, 1]])
K2 = np.array([[910.0, 0, 630.0], [0, 905.0, 470.0], [0, 0, 1]])
D1 = np.array([[-0.10, 0.02, 0.001, -0.001, 0.0]])
D2 = np.array([[-0.12, 0.03, 0.0, 0.001, 0.0]])
R_TRUE = cv2.Rodrigues(np.array([0.02, -0.15, 0.01]))[0]
T_TRUE = np.array([[-0.30], [0.01], [0.02]])


def _board(cols=8, rows=6, sq=0.04):
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
    return np.hstack([grid, np.zeros((len(grid), 1))]).astype(np.float64)


def _views(n=15, seed=0):
    """Random board poses in front of the left camera (camera-1 frame)."""
    rng = np.random.default_rng(seed)
    poses = []
    for _ in range(n):
        rvec = rng.uniform(-0.4, 0.4, 3)
        tvec = np.array([rng.uniform(-0.25, 0.1), rng.uniform(-0.2, 0.05), rng.uniform(1.0, 1.6)])
        poses.append((rvec, tvec))
    return poses


def _project(obj, rvec, tvec, K, D, fisheye):
    if fisheye:
        pts, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D)
    else:
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    return pts.reshape(-1, 2).astype(np.float32)


def _selections(K1_, D1_, K2_, D2_, fisheye=False, n=15):
    obj = _board()
    ids = np.arange(len(obj), dtype=np.int32)
    frame = np.zeros((IMG[1], IMG[0], 3), np.uint8)
    sels = []
    for rvec, tvec in _views(n):
        R_b = cv2.Rodrigues(rvec)[0]
        # pose of the board in camera 2: X2 = R X1 + T
        r2 = cv2.Rodrigues(R_TRUE @ R_b)[0].ravel()
        t2 = (R_TRUE @ tvec.reshape(3, 1) + T_TRUE).ravel()
        pl = _project(obj, rvec, tvec, K1_, D1_, fisheye)
        pr = _project(obj, r2, t2, K2_, D2_, fisheye)
        det_l = DetectionResult(obj.astype(np.float32), pl, ids)
        det_r = DetectionResult(obj.astype(np.float32), pr, ids)
        sels.append(FrameSelection(frame, frame, det_l, det_r, score=0.5))
    return sels


def _intr(lens_model="standard", D1_=D1, D2_=D2, **extra):
    return {
        "lens_model": lens_model,
        "image_size": IMG,
        "K1": K1,
        "D1": D1_,
        "K2": K2,
        "D2": D2_,
        "rms_left": 0.31,
        "rms_right": 0.29,
        "source": "intrinsics.yml",
        **extra,
    }


# ── Files ──────────────────────────────────────────────────────────────────


def test_save_load_round_trip(tmp_path):
    path = save_intrinsics(
        tmp_path / "intrinsics.yml",
        {**_intr(), "rms_left": 0.31, "rms_right": 0.29},
        board_cfg={"type": "charuco", "squares_x": 5},
    )
    raw = yaml.safe_load(path.read_text())
    assert raw["kind"] == INTRINSICS_KIND and raw["board_cfg"]["squares_x"] == 5
    intr = load_intrinsics(path)
    np.testing.assert_allclose(intr["K1"], K1)
    np.testing.assert_allclose(intr["D2"], D2)
    assert intr["image_size"] == IMG
    assert intr["rms_left"] == pytest.approx(0.31)
    assert intr["source"] == str(path)


def test_load_from_full_calibration(tmp_path):
    calib = {
        **_intr(),
        "R": np.eye(3),
        "T": np.zeros((3, 1)),
        "E": np.zeros((3, 3)),
        "F": np.zeros((3, 3)),
        "rms": 0.4,
        "n_frames": 20,
    }
    path = tmp_path / "calibration.yml"
    save_calibration(calib, {"type": "charuco"}, str(path))
    intr = load_intrinsics(path)
    np.testing.assert_allclose(intr["K2"], K2)
    assert intr["rms_right"] == pytest.approx(0.29)  # quality.rms_right written


def test_load_rejects_unrelated_yaml(tmp_path):
    p = tmp_path / "x.yml"
    p.write_text("foo: 1\n")
    with pytest.raises(ValueError, match="no intrinsics"):
        load_intrinsics(p)


def test_check_compatible():
    check_compatible(_intr(), IMG, "standard")
    with pytest.raises(ValueError, match="1280×960"):
        check_compatible(_intr(), (1920, 1200), "standard")
    with pytest.raises(ValueError, match="lens model"):
        check_compatible(_intr(), IMG, "fisheye")
    rational = _intr(D1_=np.zeros((1, 8)), D2_=np.zeros((1, 8)))
    assert lens_family("standard", rational["D1"]) == "wide-angle"
    check_compatible(rational, IMG, "wide-angle")


def test_describe():
    assert describe(_intr()) == "standard · 1280×960 · RMS L 0.31 / R 0.29 px · intrinsics.yml"


def test_strict_load_calibration_still_rejects_missing_keys(tmp_path):
    p = tmp_path / "c.yml"
    p.write_text("image_size: [10, 10]\n")
    with pytest.raises(ValueError, match="K1"):
        load_calibration(str(p))


# ── Extrinsics-only calibration ────────────────────────────────────────────


def test_pinhole_fixed_intrinsics_recovers_extrinsics():
    sels = _selections(K1, D1, K2, D2)
    out = calibrate_stereo(sels, IMG, fixed_intrinsics=_intr())
    np.testing.assert_allclose(out["K1"], K1)
    np.testing.assert_allclose(out["D2"].ravel(), D2.ravel())
    np.testing.assert_allclose(out["R"], R_TRUE, atol=1e-6)
    np.testing.assert_allclose(out["T"], T_TRUE, atol=1e-6)
    assert out["rms"] < 0.01
    assert out["rms_left"] == pytest.approx(0.31)


def test_pinhole_rejects_fisheye_intrinsics():
    sels = _selections(K1, D1, K2, D2)
    with pytest.raises(ValueError, match="pinhole"):
        calibrate_stereo(sels, IMG, fixed_intrinsics=_intr("fisheye"))


def test_fisheye_fixed_intrinsics_recovers_extrinsics():
    D1f = np.array([[0.05], [-0.01], [0.002], [0.0]])
    D2f = np.array([[0.04], [-0.02], [0.001], [0.0]])
    sels = _selections(K1, D1f, K2, D2f, fisheye=True)
    out = calibrate_stereo_fisheye(sels, IMG, fixed_intrinsics=_intr("fisheye", D1_=D1f, D2_=D2f))
    np.testing.assert_allclose(out["K1"], K1)
    np.testing.assert_allclose(out["D1"].ravel(), D1f.ravel())
    np.testing.assert_allclose(out["R"], R_TRUE, atol=1e-3)
    np.testing.assert_allclose(out["T"], T_TRUE, atol=1e-3)
    assert out["lens_model"] == "fisheye"


def test_saved_calibration_records_intrinsics_source(tmp_path):
    sels = _selections(K1, D1, K2, D2)
    out = calibrate_stereo(sels, IMG, fixed_intrinsics=_intr())
    out["intrinsics_source"] = "intrinsics.yml"
    path = tmp_path / "calibration.yml"
    save_calibration(out, {"type": "charuco"}, str(path))
    calib = load_calibration(str(path))
    assert calib["intrinsics_source"] == "intrinsics.yml"
    np.testing.assert_allclose(calib["K1"], K1)  # still a full, normal calibration
