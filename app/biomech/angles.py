"""
Joint-angle computation for biomechanical analysis (ADR-008).

Public API:
    ANGLE_DEFINITIONS    — list[AngleDef], the geometric (3-point) set
    ANATOMICAL_DEFINITIONS — clinical set (0 = upright standing)
    ANGLE_SETS / angle_set / angle_definitions / angle_pairs — per convention
    compute_joint_angles — vectorised angle extraction from a [T, P, 17, 3]
                           pose array, returning [T, P, N_ANGLES] degrees
    compute_stats        — per-angle / per-person min, max, mean, ROM

The 3D pose data is expected to be in the Z-up world frame (X lateral, Y
anterior, Z vertical) — the same frame the SkeletonViewer3D uses.  The
caller is responsible for applying the OpenCV→Z-up axis swap *before*
passing data into compute_joint_angles, since `pose3d.npz` files are
written in the original OpenCV camera frame (see ``viewer3d.set_data``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# COCO-17 joint indices (matching docs/skeleton_mapping.md):
#   0  Nose          5  L Shoulder   10 R Wrist     15 L Ankle
#   1  L Eye         6  R Shoulder   11 L Hip       16 R Ankle
#   2  R Eye         7  L Elbow      12 R Hip
#   3  L Ear         8  R Elbow      13 L Knee
#   4  R Ear         9  L Wrist      14 R Knee


@dataclass(frozen=True)
class AngleDef:
    """Definition of one biomechanical angle.

    For a standard 3-point joint angle, *indices* holds (proximal, vertex,
    distal) — the angle is the interior angle at *vertex* formed by the two
    segments running to *proximal* and *distal*.

    For special-cased virtual angles (currently only Trunk Inclination),
    *indices* is None and the computation is dispatched to a dedicated
    helper inside :func:`compute_joint_angles`.
    """

    name: str  # display name (e.g. "L Knee Flex")
    indices: tuple[int, int, int] | None  # (A, B, C) COCO-17 indices or None
    side: str  # "left" | "right" | "centre" — used for default plot colours
    #: How the value is computed (see :func:`_compute_one`).  Geometric angles
    #: use "three_point" / "trunk_incl"; the anatomical set uses the others.
    kind: str = "three_point"


#: The geometric angle set — order is significant; the third axis of
#: :func:`compute_joint_angles` output indexes into this list.
ANGLE_DEFINITIONS: list[AngleDef] = [
    AngleDef("L Knee Flex", (11, 13, 15), "left"),
    AngleDef("R Knee Flex", (12, 14, 16), "right"),
    AngleDef("L Hip Flex", (5, 11, 13), "left"),
    AngleDef("R Hip Flex", (6, 12, 14), "right"),
    AngleDef("L Elbow Flex", (5, 7, 9), "left"),
    AngleDef("R Elbow Flex", (6, 8, 10), "right"),
    AngleDef("L Shoulder Flex", (11, 5, 7), "left"),
    AngleDef("R Shoulder Flex", (12, 6, 8), "right"),
    AngleDef("Trunk Inclination", None, "centre", "trunk_incl"),
]

#: Anatomical (clinical) angle set: 0° = upright standing, arms at the sides.
#: For segment angles *indices* is (proximal, distal, unused) = the segment
#: proximal→distal; flexion/abduction are positive.  See docs/angle_definitions.md.
ANATOMICAL_DEFINITIONS: list[AngleDef] = [
    AngleDef("L Knee Flexion", (11, 13, 15), "left", "flexion"),
    AngleDef("R Knee Flexion", (12, 14, 16), "right", "flexion"),
    AngleDef("L Hip Flexion", (11, 13, 13), "left", "sagittal"),
    AngleDef("R Hip Flexion", (12, 14, 14), "right", "sagittal"),
    AngleDef("L Hip Abduction", (11, 13, 13), "left", "abduction"),
    AngleDef("R Hip Abduction", (12, 14, 14), "right", "abduction"),
    AngleDef("L Elbow Flexion", (5, 7, 9), "left", "flexion"),
    AngleDef("R Elbow Flexion", (6, 8, 10), "right", "flexion"),
    AngleDef("L Shoulder Flexion", (5, 7, 7), "left", "sagittal"),
    AngleDef("R Shoulder Flexion", (6, 8, 8), "right", "sagittal"),
    AngleDef("L Shoulder Abduction", (5, 7, 7), "left", "frontal"),
    AngleDef("R Shoulder Abduction", (6, 8, 8), "right", "frontal"),
    AngleDef("Trunk Flexion", None, "centre", "trunk_flexion"),
    AngleDef("Trunk Lateral Flexion", None, "centre", "trunk_lateral"),
]

# Numerical floor used to keep the arccos argument inside [-1, 1] after
# normalisation — without it, sub-eps floating drift produces NaN.
_EPS = 1e-9


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------


def _three_point_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at vertex *b* between segments b→a and b→c, in degrees.

    Args:
        a, b, c: arrays broadcastable to a common shape ``(..., 3)``.

    Returns:
        Array of degrees in [0, 180] with shape ``a.shape[:-1]``.
    """
    v1 = a - b
    v2 = c - b
    # Norm along the last (xyz) axis.
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    # Dot product along the last axis.
    dot = np.einsum("...i,...i->...", v1, v2)
    cos_a = dot / (n1 * n2 + _EPS)
    cos_a = np.clip(cos_a, -1.0, 1.0)
    return np.degrees(np.arccos(cos_a))


def _trunk_inclination(joints: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Angle of the trunk segment against the vertical Z-up axis.

    The trunk is the line from the mid-hip to the mid-shoulder.  An upright
    person yields ~0°, a person lying flat yields ~90°.

    Args:
        joints:  ``[T, P, 17, 3]`` float array in the Z-up world frame.
        present: ``[T, P, 17]`` bool — True where a joint is considered
                 detected (confidence ≥ the caller's threshold).

    Returns:
        Tuple ``(angle_deg, valid_mask)``:
            angle_deg  — ``[T, P]`` float angles in degrees
            valid_mask — ``[T, P]`` bool, True where both hips (11, 12) AND
                         both shoulders (5, 6) are present
    """
    # Mid-points along the lateral axis — both averaged in the [T, P, 3] frame.
    mid_hip = 0.5 * (joints[..., 11, :] + joints[..., 12, :])
    mid_sh = 0.5 * (joints[..., 5, :] + joints[..., 6, :])
    trunk = mid_sh - mid_hip  # [T, P, 3]
    norm = np.linalg.norm(trunk, axis=-1)
    # Z component over total length → cosine of angle with vertical.
    cos_a = trunk[..., 2] / (norm + _EPS)
    cos_a = np.clip(cos_a, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_a))

    valid = present[..., 5] & present[..., 6] & present[..., 11] & present[..., 12]
    return angle.astype(np.float32), valid


#: A planar-projection angle is undefined when the segment is nearly
#: perpendicular to the plane; below this fraction of the segment length the
#: projected angle is reported as NaN (≈ 72° out of plane).
MIN_PROJECTION = 0.3


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + _EPS)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", a, b)


def _trunk_frame(joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame trunk axes ``(right, up, anterior)``, each ``[T, P, 3]`` unit.

    right = mean of hip and shoulder lines (L→R); up = mid-hip→mid-shoulder,
    orthogonalised to right; anterior = up × right.
    """
    lh, rh = joints[..., 11, :], joints[..., 12, :]
    ls, rs = joints[..., 5, :], joints[..., 6, :]
    right = _unit((rh - lh) + (rs - ls))
    up = 0.5 * (ls + rs) - 0.5 * (lh + rh)
    up = _unit(up - _dot(up, right)[..., None] * right)
    return right, up, np.cross(up, right)


def _planar_angle(
    v: np.ndarray, forward: np.ndarray, down: np.ndarray, ref_len: np.ndarray
) -> np.ndarray:
    """Angle of *v* in the plane (forward, down), measured from *down* towards
    *forward*, in (−180, 180].  NaN when the projection is too short."""
    f = _dot(v, forward)
    d = _dot(v, down)
    ang = np.degrees(np.arctan2(f, d))
    return np.where(np.hypot(f, d) >= MIN_PROJECTION * ref_len, ang, np.nan)


def _anatomical_angle(
    adef: AngleDef, joints: np.ndarray, present: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    frame_ok = present[..., 5] & present[..., 6] & present[..., 11] & present[..., 12]
    if adef.kind == "flexion":
        a, b, c = adef.indices
        angle = 180.0 - _three_point_angle(joints[..., a, :], joints[..., b, :], joints[..., c, :])
        return angle, present[..., a] & present[..., b] & present[..., c]

    if adef.kind in ("trunk_flexion", "trunk_lateral"):
        mid_hip = 0.5 * (joints[..., 11, :] + joints[..., 12, :])
        trunk = 0.5 * (joints[..., 5, :] + joints[..., 6, :]) - mid_hip
        right_h = (joints[..., 12, :] - joints[..., 11, :]).copy()
        right_h[..., 2] = 0.0  # pelvis heading in the horizontal plane
        right_h = _unit(right_h)
        z = np.zeros_like(right_h)
        z[..., 2] = 1.0
        ant_h = np.cross(z, right_h)
        axis = ant_h if adef.kind == "trunk_flexion" else right_h
        length = np.linalg.norm(trunk, axis=-1)
        # angle measured from world +Z towards *axis* (0 = upright)
        return _planar_angle(trunk, axis, z, length), frame_ok

    p, d, _ = adef.indices
    seg = joints[..., d, :] - joints[..., p, :]
    length = np.linalg.norm(seg, axis=-1)
    right, up, ant = _trunk_frame(joints)
    out = -right if adef.side == "left" else right  # lateral, away from the midline
    valid = frame_ok & present[..., p] & present[..., d]
    if adef.kind == "sagittal":
        return _planar_angle(seg, ant, -up, length), valid
    if adef.kind == "frontal":
        return _planar_angle(seg, out, -up, length), valid
    if adef.kind == "abduction":
        s = np.clip(_dot(seg, out) / (length + _EPS), -1.0, 1.0)
        return np.degrees(np.arcsin(s)), valid
    raise ValueError(f"unknown angle kind {adef.kind!r}")


def compute_joint_angles(
    joints3d: np.ndarray,
    conf3d: np.ndarray,
    min_conf: float = 0.0,
    convention: str = "geometric",
) -> np.ndarray:
    """Compute all angles of the *convention* set for every frame/person.

    ``convention`` is a key of :data:`ANGLE_SETS`: ``"geometric"`` (default,
    :data:`ANGLE_DEFINITIONS`, unsigned 3-point angles) or ``"anatomical"``
    (:data:`ANATOMICAL_DEFINITIONS`, clinical 0 = standing).

    Args:
        joints3d: ``[T, P, 17, 3]`` float — 3D positions in the **Z-up world
                   frame** (X lateral, Y anterior, Z vertical).  Apply the
                   OpenCV→Z-up swap before calling this function if the data
                   came directly from a `pose3d.npz` file.
        conf3d:   ``[T, P, 17]`` float — per-joint confidence ∈ [0, 1].
        min_conf: confidence threshold.  A joint counts as detected only when
                  ``conf3d > 0`` **and** ``conf3d >= min_conf``.  The default
                  of 0.0 reproduces the original behaviour (any non-zero
                  confidence counts).  The Analysis tab raises this to let the
                  user discard low-confidence keypoints interactively.

    Returns:
        ``[T, P, len(definitions)]`` float32 array of degrees.
        Entries are ``np.nan`` for frames in which any flanking joint of the
        corresponding angle is below the confidence threshold.
    """
    definitions = angle_definitions(convention)
    joints3d = np.asarray(joints3d, dtype=np.float32)
    conf3d = np.asarray(conf3d, dtype=np.float32)

    if joints3d.ndim != 4 or joints3d.shape[-1] != 3:
        raise ValueError(f"joints3d must have shape [T, P, J, 3]; got {joints3d.shape}")
    if conf3d.shape != joints3d.shape[:3]:
        raise ValueError(
            f"conf3d shape {conf3d.shape} does not match joints3d {joints3d.shape[:3]}"
        )

    T, P, J = conf3d.shape
    N = len(definitions)
    out = np.full((T, P, N), np.nan, dtype=np.float32)

    # A joint is "present" when it was detected (conf > 0) AND clears the
    # requested threshold.  At min_conf=0 this is just conf > 0.
    present = (conf3d > 0.0) & (conf3d >= min_conf)

    for k, adef in enumerate(definitions):
        if adef.indices is not None:
            if max(adef.indices) >= J or min(adef.indices) < 0:
                raise IndexError(f"Angle {adef.name!r} references joint index outside [0, {J})")
        if adef.kind == "trunk_incl":
            # Trunk inclination — special case handled separately.
            angle, valid = _trunk_inclination(joints3d, present)
            out[..., k] = np.where(valid, angle, np.nan)
            continue
        if adef.kind != "three_point":
            with np.errstate(invalid="ignore"):
                angle, valid = _anatomical_angle(adef, joints3d, present)
            out[..., k] = np.where(valid, angle, np.nan).astype(np.float32)
            continue

        a_idx, b_idx, c_idx = adef.indices
        angle = _three_point_angle(
            joints3d[..., a_idx, :],
            joints3d[..., b_idx, :],
            joints3d[..., c_idx, :],
        )
        valid = present[..., a_idx] & present[..., b_idx] & present[..., c_idx]
        out[..., k] = np.where(valid, angle, np.nan).astype(np.float32)

    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AngleStats:
    """Summary statistics over the non-NaN frames of a single angle/person."""

    min_deg: float
    max_deg: float
    mean_deg: float
    rom_deg: float  # range of motion = max - min

    @property
    def is_finite(self) -> bool:
        """True iff every field is a finite real number."""
        return all(
            math.isfinite(v) for v in (self.min_deg, self.max_deg, self.mean_deg, self.rom_deg)
        )


@dataclass(frozen=True)
class ExtendedAngleStats:
    """Richer statistics used in the Analysis tab (research-driven, ADR-008).

    Covers: descriptive (SD, CV, median), signal quality (NaN coverage, peak
    angular velocity), and excursion (total arc = sum |Δθ|).
    """

    min_deg: float
    max_deg: float
    mean_deg: float
    median_deg: float
    std_deg: float
    cv_pct: float  # coefficient of variation (SD / |mean| × 100)
    rom_deg: float  # range of motion = max − min
    nan_pct: float  # % of frames with NaN (tracking loss)
    peak_vel_deg_s: float  # max |dθ/dt| in deg/s
    excursion_deg: float  # Σ |θ[t+1] − θ[t]| over non-NaN spans

    @property
    def is_finite(self) -> bool:
        return all(
            math.isfinite(v)
            for v in (
                self.min_deg,
                self.max_deg,
                self.mean_deg,
                self.median_deg,
                self.std_deg,
                self.cv_pct,
                self.rom_deg,
                self.nan_pct,
                self.peak_vel_deg_s,
                self.excursion_deg,
            )
        )


#: Paired left/right angle indices for bilateral symmetry analysis.
#: Each entry is (left_idx, right_idx, display_name) where the indices
#: reference :data:`ANGLE_DEFINITIONS`.
ANGLE_PAIRS: list[tuple[int, int, str]] = [
    (0, 1, "Knee"),
    (2, 3, "Hip"),
    (4, 5, "Elbow"),
    (6, 7, "Shoulder"),
]

#: Left/right pairs of :data:`ANATOMICAL_DEFINITIONS`.
ANATOMICAL_PAIRS: list[tuple[int, int, str]] = [
    (0, 1, "Knee Flex"),
    (2, 3, "Hip Flex"),
    (4, 5, "Hip Abd"),
    (6, 7, "Elbow Flex"),
    (8, 9, "Shoulder Flex"),
    (10, 11, "Shoulder Abd"),
]


@dataclass(frozen=True)
class AngleSet:
    """One angle convention: its definitions, L/R pairs and a plot y-range."""

    key: str
    label: str
    definitions: list[AngleDef]
    pairs: list[tuple[int, int, str]]
    y_range: tuple[float, float]


ANGLE_SETS: dict[str, AngleSet] = {
    "geometric": AngleSet(
        "geometric", "Geometric (3-point)", ANGLE_DEFINITIONS, ANGLE_PAIRS, (0.0, 200.0)
    ),
    "anatomical": AngleSet(
        "anatomical",
        "Anatomical (clinical)",
        ANATOMICAL_DEFINITIONS,
        ANATOMICAL_PAIRS,
        (-90.0, 190.0),
    ),
}


def angle_set(convention: str = "geometric") -> AngleSet:
    try:
        return ANGLE_SETS[convention]
    except KeyError:
        raise ValueError(
            f"unknown angle convention {convention!r}; expected one of {list(ANGLE_SETS)}"
        ) from None


def angle_definitions(convention: str = "geometric") -> list[AngleDef]:
    return angle_set(convention).definitions


def angle_pairs(convention: str = "geometric") -> list[tuple[int, int, str]]:
    return angle_set(convention).pairs


def compute_symmetry_index(left_val: float, right_val: float) -> float | None:
    """Robinson (1987) Symmetry Index.

    SI = 100 × (X_left − X_right) / (0.5 × (|X_left| + |X_right|))

    Returns *None* when the denominator is effectively zero (both values NaN
    or zero — avoids division by zero on missing data).  Positive values
    mean left-dominant; negative values mean right-dominant.
    """
    if not (math.isfinite(left_val) and math.isfinite(right_val)):
        return None
    denom = 0.5 * (abs(left_val) + abs(right_val))
    if denom < _EPS:
        return None
    return 100.0 * (left_val - right_val) / denom


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def compute_stats(angles: np.ndarray, angle_idx: int, person_idx: int) -> AngleStats | None:
    """Per-angle / per-person ROM statistics, ignoring NaN frames.

    Args:
        angles:     ``[T, P, N_ANGLES]`` float array (typically the return
                    value of :func:`compute_joint_angles`).
        angle_idx:  index into ``ANGLE_DEFINITIONS``.
        person_idx: which person to summarise.

    Returns:
        :class:`AngleStats` or ``None`` if every frame is NaN for the
        requested angle/person.
    """
    if angles.ndim != 3:
        raise ValueError(f"angles must be [T, P, N]; got {angles.shape}")
    series = angles[:, person_idx, angle_idx]
    finite = series[~np.isnan(series)]
    if finite.size == 0:
        return None
    mn = float(finite.min())
    mx = float(finite.max())
    return AngleStats(
        min_deg=mn,
        max_deg=mx,
        mean_deg=float(finite.mean()),
        rom_deg=mx - mn,
    )


def compute_extended_stats(
    angles: np.ndarray,
    angle_idx: int,
    person_idx: int,
    fps: float = 30.0,
) -> ExtendedAngleStats | None:
    """Compute all extended statistics for a single angle/person time series.

    Args:
        angles:     ``[T, P, N_ANGLES]`` float array.
        angle_idx:  column index into :data:`ANGLE_DEFINITIONS`.
        person_idx: which person slot to summarise.
        fps:        frame rate (Hz) — used to compute angular velocity.

    Returns:
        :class:`ExtendedAngleStats` or ``None`` when *every* frame is NaN.
    """
    if angles.ndim != 3:
        raise ValueError(f"angles must be [T, P, N]; got {angles.shape}")
    if fps <= 0:
        raise ValueError(f"fps must be positive; got {fps}")

    series = angles[:, person_idx, angle_idx].astype(np.float64)
    T = len(series)
    nan_count = int(np.sum(np.isnan(series)))
    nan_pct = 100.0 * nan_count / T if T > 0 else 100.0

    finite = series[~np.isnan(series)]
    if finite.size == 0:
        return None

    mn = float(finite.min())
    mx = float(finite.max())
    mean_v = float(finite.mean())
    std_v = float(finite.std(ddof=0))
    median_v = float(np.median(finite))
    cv_pct = 100.0 * std_v / abs(mean_v) if abs(mean_v) > _EPS else 0.0

    # Peak angular velocity (deg/s): central finite-difference WITHIN each
    # contiguous run of valid samples.  Differentiating the NaN-COMPACTED series
    # with a uniform dt=1/fps (the previous approach) treated two samples that
    # straddle an N-frame gap as one frame apart — inflating the peak by up to
    # Nx.  Differentiating each gap-free run separately compares only genuinely
    # adjacent frames, so a tracking gap can never inflate the peak velocity.
    dt = 1.0 / fps
    valid = ~np.isnan(series)
    peak_vel = 0.0
    start = 0
    while start < T:
        if not valid[start]:
            start += 1
            continue
        end = start
        while end < T and valid[end]:
            end += 1
        run = series[start:end]  # contiguous → genuinely 1/fps-spaced
        if run.size >= 2:
            peak_vel = max(peak_vel, float(np.max(np.abs(np.gradient(run, dt)))))
        start = end

    # Total angular excursion: Σ |θ[t+1] − θ[t]| skipping NaN gaps.
    excursion = 0.0
    for i in range(T - 1):
        if not np.isnan(series[i]) and not np.isnan(series[i + 1]):
            excursion += abs(series[i + 1] - series[i])

    return ExtendedAngleStats(
        min_deg=mn,
        max_deg=mx,
        mean_deg=mean_v,
        median_deg=median_v,
        std_deg=std_v,
        cv_pct=cv_pct,
        rom_deg=mx - mn,
        nan_pct=nan_pct,
        peak_vel_deg_s=peak_vel,
        excursion_deg=excursion,
    )
