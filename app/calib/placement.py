"""Camera placement guide: where each camera is relative to the floor origin, and how
to move it back to a target pose.

Pure numpy / OpenCV (no Qt) so it is unit-testable and reusable from a CLI.

Conventions
-----------
* ``T_a_b`` is a 4x4 rigid transform that maps points from frame *b* into frame *a*
  (``x_a = T_a_b @ x_b``).  ``world`` is the floor frame of
  :mod:`app.calib.coordinate_system` (origin at the origin board's centre, X along its
  long side, Z up); ``cam`` is an OpenCV camera frame (x right, y down, z forward);
  ``board`` is a board's own frame with its origin moved to the board centre.
* A camera's *placement* is ``T_world_cam``.  ``calibration.yml``'s ``world_frame``
  stores exactly that for camera 1 (``R``, ``t``: camera-1 → world).
* The guidance compares the current placement with a target one and says how to move
  the camera, in the camera's own axes (right / down / forward, pan / tilt / roll).

Reference board: any second board both cameras see well.  It is *anchored* to the
world once (one camera sees both boards in the same frame); from then on, as long as
it does not move, it gives the camera's world placement on its own.  Without an
anchor it still gives the left↔right relative pose (both cameras see it).
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from ..recon3d.triangulate import project_points
from .board import DetectionResult
from .coordinate_system import board_squares, world_frame_from_board_pose

PLACEMENT_KIND = "batpose-placement"
_MIN_POINTS = 6

# ── rigid transforms ─────────────────────────────────────────────────────────


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, np.float64)
    T[:3, 3] = np.asarray(t, np.float64).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R: np.ndarray) -> float:
    """Rotation angle of *R* (atan2 form: accurate near 0° too)."""
    R = np.asarray(R, np.float64)
    s = 0.5 * np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    c = (float(np.trace(R)) - 1.0) / 2.0
    return math.degrees(math.atan2(s, c))


def average_poses(Ts: list[np.ndarray]) -> np.ndarray:
    """Mean of rigid transforms: mean translation, rotation projected back onto SO(3)."""
    if not Ts:
        raise ValueError("no poses to average")
    Rsum = sum(T[:3, :3] for T in Ts)
    U, _s, Vt = np.linalg.svd(Rsum)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = np.mean([T[:3, 3] for T in Ts], axis=0)
    return make_T(R, t)


def blend_T(prev: np.ndarray | None, new: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential smoothing of a pose (alpha = weight of *new*)."""
    if prev is None or alpha >= 1.0:
        return new
    R = (1 - alpha) * prev[:3, :3] + alpha * new[:3, :3]
    U, _s, Vt = np.linalg.svd(R)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return make_T(R, (1 - alpha) * prev[:3, 3] + alpha * new[:3, 3])


# ── boards ───────────────────────────────────────────────────────────────────


def board_centre(board_cfg: dict) -> np.ndarray:
    """Board centre in the detector's object-point frame.

    ChArUco object points start at a board corner (centre = squares·ss/2); a plain
    chessboard's start at the first inner corner (centre = (inner-1)·ss/2).
    """
    sx, sy, ss = board_squares(board_cfg)
    if sx < 2:
        raise ValueError(f"unusable board config: {board_cfg!r}")
    if board_cfg.get("type", "charuco") == "charuco":
        return np.array([sx * ss / 2.0, sy * ss / 2.0, 0.0])
    return np.array([(sx - 2) * ss / 2.0, (sy - 2) * ss / 2.0, 0.0])


def board_outline(board_cfg: dict, n_grid: int = 4) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Outline + a coarse grid of the board, centred, in the board frame (Z = 0).

    Returns (points [N,3], segments [(i, j)]).  The first 4 points are the corners.
    """
    sx, sy, ss = board_squares(board_cfg)
    hx, hy = sx * ss / 2.0, sy * ss / 2.0
    pts = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    segs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    for k in range(1, n_grid):
        f = -1.0 + 2.0 * k / n_grid
        i = len(pts)
        pts += [(f * hx, -hy), (f * hx, hy), (-hx, f * hy), (hx, f * hy)]
        segs += [(i, i + 1), (i + 2, i + 3)]
    arr = np.array([(x, y, 0.0) for x, y in pts], np.float64)
    return arr, segs


def board_conflict(cfg_a: dict | None, cfg_b: dict | None) -> str:
    """How two boards interact in one image.

    ``""``: independent (different dictionaries, or not both ChArUco);
    ``"same_dictionary"``: same marker ids, told apart by their layout
    (:class:`app.calib.multi_board.MultiBoardDetector`);
    ``"identical"``: same dictionary and squares — cannot be told apart.
    """
    from .multi_board import identical_layout

    if not cfg_a or not cfg_b:
        return ""
    if cfg_a.get("type", "charuco") != "charuco" or cfg_b.get("type", "charuco") != "charuco":
        return ""
    if cfg_a.get("dictionary", "DICT_4X4_50") != cfg_b.get("dictionary", "DICT_4X4_50"):
        return ""
    return "identical" if identical_layout(cfg_a, cfg_b) else "same_dictionary"


@dataclass
class BoardPose:
    T_cam_board: np.ndarray  # board (centred) → camera
    rms_px: float
    n_points: int


def _rz180() -> np.ndarray:
    return make_T(np.diag([-1.0, -1.0, 1.0]), np.zeros(3))


def _closest(cands: list[np.ndarray], prefer: np.ndarray) -> int:
    return int(np.argmin([rotation_angle_deg(c[:3, :3].T @ prefer[:3, :3]) for c in cands]))


def board_pose(
    det: DetectionResult | None,
    board_cfg: dict,
    K: np.ndarray,
    D: np.ndarray,
    fisheye: bool = False,
    prefer: np.ndarray | None = None,
) -> BoardPose | None:
    """Pose of a detected board in the camera (``T_cam_board``, board centre at 0).

    Planar PnP (IPPE, both solutions, LM-refined).  The lower reprojection error wins;
    when the two are about as good, the one closest to *prefer* (previous frame or
    target ``T_cam_board``) wins.  A plain chessboard's corner order may start at
    either end, so its 180°-turned twin is a candidate too when *prefer* is given.
    """
    if det is None or det.partial or len(det.img_pts) < _MIN_POINTS:
        return None
    obj = np.asarray(det.obj_pts, np.float64).reshape(-1, 3) - board_centre(board_cfg)
    img = np.asarray(det.img_pts, np.float64).reshape(-1, 2)
    K = np.asarray(K, np.float64)
    D = np.asarray(D, np.float64)
    if fisheye:
        pts = cv2.fisheye.undistortPoints(img.reshape(-1, 1, 2), K, D.reshape(4, 1))
        pts = pts.reshape(-1, 2)
        Kp, Dp = np.eye(3), np.zeros(5)
    else:
        pts, Kp, Dp = img, K, D
    try:
        n, rvecs, tvecs, _errs = cv2.solvePnPGeneric(obj, pts, Kp, Dp, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    cands: list[tuple[float, np.ndarray]] = []
    for k in range(int(n)):
        rvec, tvec = rvecs[k].copy(), tvecs[k].copy()
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj, pts, Kp, Dp, rvec, tvec)
        except cv2.error:
            pass
        R, _ = cv2.Rodrigues(rvec)
        T = make_T(R, tvec.reshape(3))
        if T[2, 3] <= 0:
            continue  # board behind the camera
        proj = project_points(obj, K, D, R, tvec, fisheye)
        rms = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
        cands.append((rms, T))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0])
    best_rms, best = cands[0]
    if prefer is not None:
        pool = [T for rms, T in cands if rms <= 1.5 * best_rms + 0.5]
        if board_cfg.get("type", "charuco") != "charuco":
            pool += [T @ _rz180() for T in pool]
        best = pool[_closest(pool, prefer)]
    return BoardPose(best, best_rms, len(img))


def T_world_board_from_view(T_cam_board: np.ndarray, board_cfg: dict) -> np.ndarray:
    """Origin board pose → world frame, using the same axis rules as the calibration's
    world frame (X along the long side, Z toward the camera = up)."""
    sx, sy, ss = board_squares(board_cfg)
    wf = world_frame_from_board_pose(T_cam_board[:3, :3], T_cam_board[:3, 3], sx, sy, ss)
    T_world_cam = make_T(np.array(wf["R"]), np.array(wf["t"]))
    return T_world_cam @ T_cam_board


def T_world_cam_from_origin(T_cam_board: np.ndarray, board_cfg: dict) -> np.ndarray:
    """Camera placement from a view of the origin board."""
    return T_world_board_from_view(T_cam_board, board_cfg) @ inv_T(T_cam_board)


def world_board_outline(board_cfg: dict) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """The origin board's outline in world coordinates (X long side, centred, Z = 0)."""
    sx, sy, _ss = board_squares(board_cfg)
    pts, segs = board_outline(board_cfg)
    if sy > sx:  # long side along the board's y → world X (outline is symmetric)
        pts = pts[:, [1, 0, 2]]
    return pts, segs


# ── reference board anchor ──────────────────────────────────────────────────


def anchor_reference(
    samples: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, float]:
    """``T_world_ref`` from (T_world_cam, T_cam_ref) pairs seen in the same frames.

    Returns (T_world_ref, spread_m): spread = largest distance of one sample's
    reference-board centre from the mean (how still / consistent it was).
    """
    Ts = [Twc @ Tcr for Twc, Tcr in samples]
    T = average_poses(Ts)
    spread = max(float(np.linalg.norm(t[:3, 3] - T[:3, 3])) for t in Ts)
    return T, spread


def T_world_cam_from_reference(T_world_ref: np.ndarray, T_cam_ref: np.ndarray) -> np.ndarray:
    return T_world_ref @ inv_T(T_cam_ref)


# ── targets ─────────────────────────────────────────────────────────────────


def targets_from_calibration(calib: dict) -> tuple[np.ndarray, np.ndarray]:
    """(T_world_cam1, T_world_cam2) of a calibration with a world frame."""
    wf = calib.get("world_frame")
    if not wf:
        raise ValueError("this calibration has no world frame (set the coordinate system first)")
    T_w_c1 = make_T(np.array(wf["R"]), np.array(wf["t"]))
    T_c2_c1 = make_T(np.asarray(calib["R"]), np.asarray(calib["T"]).reshape(3))
    return T_w_c1, T_w_c1 @ inv_T(T_c2_c1)


def stereo_from_calibration(calib: dict) -> np.ndarray:
    """T_cam2_cam1 of a calibration."""
    return make_T(np.asarray(calib["R"]), np.asarray(calib["T"]).reshape(3))


def look_at_pose(
    azimuth_deg: float, elevation_deg: float, distance_m: float, aim_height_m: float = 0.0
) -> np.ndarray:
    """Camera placement looking at the point *aim_height_m* above the origin.

    The camera sits *distance_m* from the aim point, at *azimuth_deg* around world Z
    (0° = +X, 90° = +Y) and *elevation_deg* above the aim point (so it looks down by
    that angle), with a level horizon (camera x axis horizontal).
    """
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    aim = np.array([0.0, 0.0, aim_height_m])
    d = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = aim + distance_m * d
    z = -d
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-9:  # looking straight down: keep image x along world X
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.column_stack([x, y, z]), pos)


def look_at_params(T_world_cam: np.ndarray, aim_height_m: float = 0.0) -> dict[str, float]:
    """Inverse of :func:`look_at_pose` for the camera's position (fills the spin boxes)."""
    p = T_world_cam[:3, 3] - np.array([0.0, 0.0, aim_height_m])
    dist = float(np.linalg.norm(p))
    el = math.degrees(math.asin(max(-1.0, min(1.0, p[2] / dist)))) if dist > 0 else 0.0
    return {
        "azimuth_deg": math.degrees(math.atan2(p[1], p[0])),
        "elevation_deg": el,
        "distance_m": dist,
        "aim_height_m": aim_height_m,
    }


def board_readouts(T_cam_board: np.ndarray, board_cfg: dict) -> dict[str, float]:
    """The camera's :func:`camera_readouts` in a board's own frame (centre origin,
    X along the long side, Z toward the camera): for a floor board these are the
    world readouts; for a standing board, the same quantities about its plane."""
    T_frame_board = T_world_board_from_view(T_cam_board, board_cfg)
    return camera_readouts(T_frame_board @ inv_T(T_cam_board))


# ── comparison ──────────────────────────────────────────────────────────────


@dataclass
class PlacementDelta:
    """How to move a camera from where it is to the target, in the camera's axes."""

    right_m: float  # + = move right
    down_m: float  # + = move down
    forward_m: float  # + = move forward (along the view direction)
    pan_deg: float  # + = turn right
    tilt_deg: float  # + = tilt up
    roll_deg: float  # + = roll clockwise (seen from behind the camera)
    angle_deg: float  # total rotation
    distance_m: float  # total translation

    def ok(self, tol_m: float, tol_deg: float) -> bool:
        return self.distance_m <= tol_m and self.angle_deg <= tol_deg

    def guidance(self, tol_m: float = 0.01, tol_deg: float = 0.5) -> str:
        """Short instruction, e.g. "move 3.2 cm right, 5.0 cm back · pan left 2.1°"."""
        if self.ok(tol_m, tol_deg):
            return "in place"
        moves = []
        for v, pos, neg in (
            (self.right_m, "right", "left"),
            (self.down_m, "down", "up"),
            (self.forward_m, "forward", "back"),
        ):
            if abs(v) > tol_m / 2:
                moves.append(f"{abs(v) * 100:.1f} cm {pos if v > 0 else neg}")
        turns = []
        for v, verb, pos, neg in (
            (self.pan_deg, "pan", "right", "left"),
            (self.tilt_deg, "tilt", "up", "down"),
            (self.roll_deg, "roll", "clockwise", "counter-clockwise"),
        ):
            if abs(v) > tol_deg / 2:
                turns.append(f"{verb} {pos if v > 0 else neg} {abs(v):.1f}°")
        parts = []
        if moves:
            parts.append("move " + ", ".join(moves))
        if turns:
            parts.append(", ".join(turns))
        return " · ".join(parts) or "in place"


def delta_from_T(T_cur_tgt: np.ndarray) -> PlacementDelta:
    """Delta from the target camera pose expressed in the current camera frame."""
    t = T_cur_tgt[:3, 3]
    R = T_cur_tgt[:3, :3]
    z = R[:, 2]  # target view direction, in current camera axes
    pan = math.degrees(math.atan2(z[0], z[2]))
    tilt = math.degrees(math.atan2(-z[1], math.hypot(z[0], z[2])))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return PlacementDelta(
        right_m=float(t[0]),
        down_m=float(t[1]),
        forward_m=float(t[2]),
        pan_deg=pan,
        tilt_deg=tilt,
        roll_deg=roll,
        angle_deg=rotation_angle_deg(R),
        distance_m=float(np.linalg.norm(t)),
    )


def pose_delta(T_world_cur: np.ndarray, T_world_tgt: np.ndarray) -> PlacementDelta:
    return delta_from_T(inv_T(T_world_cur) @ T_world_tgt)


def relative_target(T_c2_c1_cur: np.ndarray, T_c2_c1_tgt: np.ndarray) -> np.ndarray:
    """Target camera-2 pose in the current camera-2 frame, camera 1 held still."""
    return T_c2_c1_cur @ inv_T(T_c2_c1_tgt)


def camera_readouts(T_world_cam: np.ndarray) -> dict[str, float]:
    """Height, tilt below the horizon, roll, azimuth / distance from the origin, and
    the angle between the view direction and the direction to the origin."""
    p = T_world_cam[:3, 3]
    R = T_world_cam[:3, :3]
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    dist = float(np.linalg.norm(p))
    to_origin = -p / dist if dist > 0 else z
    return {
        "height_m": float(p[2]),
        "tilt_deg": math.degrees(math.asin(max(-1.0, min(1.0, -z[2])))),
        "roll_deg": math.degrees(math.atan2(x[2], -y[2])),
        "azimuth_deg": math.degrees(math.atan2(p[1], p[0])),
        "distance_m": dist,
        "aim_off_deg": math.degrees(
            math.atan2(float(np.linalg.norm(np.cross(z, to_origin))), float(z @ to_origin))
        ),
    }


# ── overlay geometry ────────────────────────────────────────────────────────


def project_outline(
    pts: np.ndarray,
    T_cam_pts: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
    fisheye: bool = False,
) -> np.ndarray | None:
    """Pixels of *pts* seen from a camera at ``T_cam_pts``; None if any is behind it."""
    cam = apply_T(T_cam_pts, pts)
    if np.any(cam[:, 2] <= 1e-3):
        return None
    px = project_points(
        np.asarray(pts, np.float64),
        np.asarray(K),
        np.asarray(D),
        T_cam_pts[:3, :3].copy(),
        T_cam_pts[:3, 3].copy(),  # fisheye.projectPoints needs contiguous arrays
        fisheye,
    )
    return px if np.all(np.isfinite(px)) else None


# ── placement.yml ───────────────────────────────────────────────────────────


def save_placement(
    path: str | Path,
    T_world_cam1: np.ndarray | None,
    T_world_cam2: np.ndarray | None,
    T_cam2_cam1: np.ndarray | None = None,
    origin_board_cfg: dict | None = None,
    ref_board_cfg: dict | None = None,
    T_world_ref: np.ndarray | None = None,
    camera_serials: list[str] | None = None,
    source: str = "",
) -> Path:
    """Write a placement file (``kind: batpose-placement``)."""

    def _m(T):
        return None if T is None else np.asarray(T, np.float64).round(9).tolist()

    data: dict[str, Any] = {
        "kind": PLACEMENT_KIND,
        "version": 1,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "T_world_cam1": _m(T_world_cam1),
        "T_world_cam2": _m(T_world_cam2),
    }
    if T_cam2_cam1 is not None:
        data["T_cam2_cam1"] = _m(T_cam2_cam1)
    elif T_world_cam1 is not None and T_world_cam2 is not None:
        data["T_cam2_cam1"] = _m(inv_T(T_world_cam2) @ T_world_cam1)
    if origin_board_cfg:
        data["origin_board_cfg"] = dict(origin_board_cfg)
    if ref_board_cfg:
        data["ref_board_cfg"] = dict(ref_board_cfg)
    if T_world_ref is not None:
        data["T_world_ref"] = _m(T_world_ref)  # informational: re-anchored each session
    if camera_serials:
        data["camera_serials"] = [str(s) for s in camera_serials]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, default_flow_style=None, sort_keys=False)
    return p


def load_placement(path: str | Path) -> dict[str, Any]:
    """Read a placement file; matrices come back as 4x4 arrays (or None)."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if data.get("kind") != PLACEMENT_KIND:
        raise ValueError(f"{Path(path).name} is not a BatPose placement file")
    for key in ("T_world_cam1", "T_world_cam2", "T_cam2_cam1", "T_world_ref"):
        if data.get(key) is not None:
            T = np.asarray(data[key], np.float64)
            if T.shape != (4, 4):
                raise ValueError(f"{key} must be 4x4, got {T.shape}")
            data[key] = T
        else:
            data[key] = None
    return data
