"""Anatomical (clinical) angle convention: 0 = upright standing, flexion positive."""

from __future__ import annotations

import numpy as np
import pytest

from app.biomech import (
    ANATOMICAL_DEFINITIONS,
    ANATOMICAL_PAIRS,
    ANGLE_DEFINITIONS,
    angle_definitions,
    angle_pairs,
    compute_joint_angles,
)

# Person faces +Y, right = +X, Z up (same layout as test_joint_angles).
STANDING = {
    0: (0.0, 0.05, 1.70),
    1: (-0.03, 0.05, 1.72),
    2: (0.03, 0.05, 1.72),
    3: (-0.08, 0.0, 1.70),
    4: (0.08, 0.0, 1.70),
    5: (-0.18, 0.0, 1.45),
    6: (0.18, 0.0, 1.45),
    7: (-0.18, 0.0, 1.15),
    8: (0.18, 0.0, 1.15),
    9: (-0.18, 0.0, 0.85),
    10: (0.18, 0.0, 0.85),
    11: (-0.10, 0.0, 0.90),
    12: (0.10, 0.0, 0.90),
    13: (-0.10, 0.0, 0.50),
    14: (0.10, 0.0, 0.50),
    15: (-0.10, 0.0, 0.0),
    16: (0.10, 0.0, 0.0),
}

IDX = {d.name: k for k, d in enumerate(ANATOMICAL_DEFINITIONS)}


def _angles(changes: dict | None = None, conf: np.ndarray | None = None) -> dict[str, float]:
    pos = dict(STANDING)
    pos.update(changes or {})
    pose = np.zeros((1, 1, 17, 3), np.float32)
    for i, p in pos.items():
        pose[0, 0, i] = p
    if conf is None:
        conf = np.ones((1, 1, 17), np.float32)
    out = compute_joint_angles(pose, conf, convention="anatomical")[0, 0]
    return {d.name: float(out[k]) for k, d in enumerate(ANATOMICAL_DEFINITIONS)}


def _rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]], np.float32)


def test_set_shape_and_pairs():
    assert len(ANATOMICAL_DEFINITIONS) == 14
    assert angle_definitions("anatomical") is ANATOMICAL_DEFINITIONS
    assert angle_definitions() is ANGLE_DEFINITIONS
    assert angle_pairs("anatomical") is ANATOMICAL_PAIRS
    for li, ri, _ in ANATOMICAL_PAIRS:
        assert ANATOMICAL_DEFINITIONS[li].side == "left"
        assert ANATOMICAL_DEFINITIONS[ri].side == "right"
    with pytest.raises(ValueError):
        angle_definitions("nope")


def test_standing_is_zero():
    a = _angles()
    for name, v in a.items():
        assert v == pytest.approx(0.0, abs=1.0), name


def test_heading_does_not_matter():
    pose = np.zeros((1, 1, 17, 3), np.float32)
    for i, p in STANDING.items():
        pose[0, 0, i] = p
    pose[0, 0, 13] = (-0.10, 0.4, 0.90)  # L hip flexed 90
    pose[0, 0, 15] = (-0.10, 0.4, 0.50)
    conf = np.ones((1, 1, 17), np.float32)
    base = compute_joint_angles(pose, conf, convention="anatomical")
    turned = compute_joint_angles(pose @ _rot_z(137).T, conf, convention="anatomical")
    np.testing.assert_allclose(turned, base, atol=1e-3)


def test_squat_knee_and_hip():
    # thigh horizontal forward, shank vertical down from the knee
    a = _angles({13: (-0.10, 0.4, 0.90), 15: (-0.10, 0.4, 0.50)})
    assert a["L Hip Flexion"] == pytest.approx(90.0, abs=0.5)
    assert a["L Knee Flexion"] == pytest.approx(90.0, abs=0.5)
    assert a["R Hip Flexion"] == pytest.approx(0.0, abs=0.5)


def test_hip_extension_is_negative():
    a = _angles({14: (0.10, -0.2, 0.55), 16: (0.10, -0.45, 0.12)})  # R leg behind
    assert a["R Hip Flexion"] < -20
    assert a["R Knee Flexion"] == pytest.approx(0.0, abs=2.0)


def test_shoulder_flexion_and_abduction():
    a = _angles({7: (-0.18, 0.3, 1.45), 9: (-0.18, 0.6, 1.45)})  # L arm forward
    assert a["L Shoulder Flexion"] == pytest.approx(90.0, abs=0.5)
    assert np.isnan(a["L Shoulder Abduction"])  # undefined in the frontal plane
    assert a["L Elbow Flexion"] == pytest.approx(0.0, abs=0.5)
    # both arms sideways → +90 abduction on both sides
    a = _angles(
        {7: (-0.48, 0.0, 1.45), 9: (-0.78, 0.0, 1.45), 8: (0.48, 0, 1.45), 10: (0.78, 0, 1.45)}
    )
    assert a["L Shoulder Abduction"] == pytest.approx(90.0, abs=0.5)
    assert a["R Shoulder Abduction"] == pytest.approx(90.0, abs=0.5)
    # overhead
    a = _angles({8: (0.18, 0.0, 1.75), 10: (0.18, 0.0, 2.05)})
    assert a["R Shoulder Flexion"] == pytest.approx(180.0, abs=0.5)


def test_hip_abduction_sign():
    a = _angles({13: (-0.30, 0.0, 0.55), 15: (-0.50, 0.0, 0.2)})  # L leg out
    assert a["L Hip Abduction"] > 20
    a = _angles({13: (0.05, 0.0, 0.5), 15: (0.0, 0.0, 0.0)})  # L leg crosses midline
    assert a["L Hip Abduction"] < 0


def test_elbow_flexion():
    a = _angles({10: (0.18, 0.3, 1.15)})  # R forearm forward, upper arm down
    assert a["R Elbow Flexion"] == pytest.approx(90.0, abs=0.5)


def test_trunk_flexion_and_lateral():
    lean = {5: (-0.18, 0.4, 1.35), 6: (0.18, 0.4, 1.35)}  # shoulders forward
    a = _angles(lean)
    assert a["Trunk Flexion"] > 30
    assert a["Trunk Lateral Flexion"] == pytest.approx(0.0, abs=1.0)
    side = {5: (0.12, 0.0, 1.40), 6: (0.48, 0.0, 1.35)}  # shoulders shifted right
    a = _angles(side)
    assert a["Trunk Lateral Flexion"] > 20


def test_missing_trunk_joint_gives_nan_except_flexion():
    conf = np.ones((1, 1, 17), np.float32)
    conf[0, 0, 6] = 0  # R shoulder missing
    a = _angles(conf=conf)
    assert np.isnan(a["L Hip Flexion"]) and np.isnan(a["Trunk Flexion"])
    assert a["L Knee Flexion"] == pytest.approx(0.0, abs=1.0)  # needs only the leg
    assert np.isnan(a["R Elbow Flexion"])


def test_geometric_unchanged():
    pose = np.zeros((1, 1, 17, 3), np.float32)
    for i, p in STANDING.items():
        pose[0, 0, i] = p
    conf = np.ones((1, 1, 17), np.float32)
    geo = compute_joint_angles(pose, conf)
    assert geo.shape[-1] == 9
    assert geo[0, 0, 0] == pytest.approx(180.0, abs=1.0)
    np.testing.assert_array_equal(geo, compute_joint_angles(pose, conf, convention="geometric"))
