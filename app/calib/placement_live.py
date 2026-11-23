"""Live camera placement tracking: detect the origin / reference boards in both
views, work out where each camera is, compare with the target and draw the guide.

No Qt.  :class:`PlacementTracker.update` runs on a worker thread (one call at a
time); the setters are called from the GUI thread and guarded by a lock.
"""

from __future__ import annotations

import threading
from concurrent.futures import Executor
from dataclasses import dataclass, field

import cv2
import numpy as np

from .board import make_detector
from .multi_board import MultiBoardDetector, OneBoard
from .placement import (
    BoardPose,
    PlacementDelta,
    T_world_board_from_view,
    T_world_cam_from_reference,
    anchor_reference,
    average_poses,
    blend_T,
    board_conflict,
    board_outline,
    board_pose,
    board_readouts,
    camera_readouts,
    delta_from_T,
    inv_T,
    pose_delta,
    project_outline,
    relative_target,
    rotation_angle_deg,
    world_board_outline,
)

SIDES = ("left", "right")
#: a jump this large resets the smoothing (the camera is being moved on purpose)
_JUMP_M = 0.05
_JUMP_DEG = 3.0

GHOST = (255, 255, 0)  # BGR cyan
GHOST_REF = (255, 120, 255)  # BGR pink: reference-board ghost
SEEN = (0, 220, 0)
SEEN_REF = (0, 200, 255)
OK = (0, 220, 0)
BAD = (0, 140, 255)


@dataclass
class SideState:
    """One camera in one update."""

    T_world_cam: np.ndarray | None = None  # smoothed
    source: str = ""  # "origin" | "reference" | ""
    origin: BoardPose | None = None
    ref: BoardPose | None = None
    delta: PlacementDelta | None = None
    readouts: dict | None = None
    #: readouts relative to each board as seen now (None when not detected)
    ro_origin: dict | None = None
    ro_ref: dict | None = None
    #: (pixels [N,2], segments, colour, dashed)
    lines: list = field(default_factory=list)


@dataclass
class PlacementFrame:
    left: SideState
    right: SideState
    stereo: PlacementDelta | None = None  # right vs left (left held still)
    stereo_board: str = ""
    anchor_progress: tuple[int, int] | None = None
    anchor_done: str = ""  # message once an anchor was just set
    captured: dict | None = None  # {"left": T|None, "right": T|None} when a capture ends

    def side(self, name: str) -> SideState:
        return self.left if name == "left" else self.right


class PlacementTracker:
    """Keeps the per-session state: targets, reference anchor, smoothing, captures."""

    def __init__(
        self,
        calib: dict,
        origin_cfg: dict,
        ref_cfg: dict | None = None,
        alpha: float = 0.5,
        executor: Executor | None = None,
    ):
        self.K = (np.asarray(calib["K1"], np.float64), np.asarray(calib["K2"], np.float64))
        self.D = (np.asarray(calib["D1"], np.float64), np.asarray(calib["D2"], np.float64))
        self.fisheye = calib.get("lens_model", "standard") == "fisheye"
        self.origin_cfg = dict(origin_cfg)
        self.ref_cfg = dict(ref_cfg) if ref_cfg else None
        self.conflict = board_conflict(self.origin_cfg, self.ref_cfg)
        if self.conflict == "identical":
            raise ValueError(
                "both boards have the same dictionary and squares: they cannot be told apart"
            )
        # Same dictionary: one marker pass, split between the boards by layout.
        self._multi = (
            MultiBoardDetector([self.origin_cfg, self.ref_cfg])
            if self.conflict == "same_dictionary"
            else None
        )
        self._origin_det = make_detector(self.origin_cfg)
        self._ref_det = make_detector(self.ref_cfg) if self.ref_cfg else None
        self.alpha = alpha
        self._executor = executor
        self._lock = threading.Lock()
        self.targets: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self.T_c2_c1_target: np.ndarray | None = None
        self.T_world_ref: np.ndarray | None = None
        self.anchor_info = ""
        self._anchor_need = 0
        self._anchor_samples: list = []
        self._capture_need = 0
        self._capture_left = 0
        self._captures: dict[str, list] = {"left": [], "right": []}
        self._smoothed: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._source: dict[str, str] = {"left": "", "right": ""}
        self._prev: dict[tuple[str, str], np.ndarray] = {}

    # ── GUI-thread setters ──────────────────────────────────────────────────

    def set_targets(
        self,
        T_world_cam1: np.ndarray | None,
        T_world_cam2: np.ndarray | None,
        T_cam2_cam1: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self.targets = {"left": T_world_cam1, "right": T_world_cam2}
            if T_cam2_cam1 is None and T_world_cam1 is not None and T_world_cam2 is not None:
                T_cam2_cam1 = inv_T(T_world_cam2) @ T_world_cam1
            self.T_c2_c1_target = T_cam2_cam1

    def start_anchor(self, n_frames: int = 15) -> None:
        with self._lock:
            self._anchor_need = n_frames
            self._anchor_samples = []

    def clear_anchor(self) -> None:
        with self._lock:
            self.T_world_ref = None
            self.anchor_info = ""
            self._anchor_need = 0

    @property
    def anchoring(self) -> bool:
        return self._anchor_need > 0

    def start_capture(self, n_frames: int = 8) -> None:
        """Average the next *n_frames* placements (for "Save current placement")."""
        with self._lock:
            self._capture_need = n_frames
            self._capture_left = 3 * n_frames  # give up waiting after this many updates
            self._captures = {"left": [], "right": []}

    @property
    def capturing(self) -> bool:
        return self._capture_need > 0

    def origin_detector(self):
        """A BoardDetector for the origin board alone (ignores the reference board's
        markers when both share a dictionary)."""
        return OneBoard(self._multi, 0) if self._multi is not None else self._origin_det

    def current(self, side: str) -> np.ndarray | None:
        return self._smoothed[side]

    # ── worker thread ───────────────────────────────────────────────────────

    def _detect(self, bgr: np.ndarray):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        if self._multi is not None:
            o, r = self._multi.detect(gray)
            return o, r
        o = self._origin_det.detect(gray)
        r = self._ref_det.detect(gray) if self._ref_det is not None else None
        return o, r

    def update(self, bgr_left: np.ndarray, bgr_right: np.ndarray) -> PlacementFrame:
        dets = None
        if self._executor is not None:
            try:
                fl = self._executor.submit(self._detect, bgr_left)
                fr = self._executor.submit(self._detect, bgr_right)
                dets = {"left": fl.result(), "right": fr.result()}
            except RuntimeError:  # executor shut down: detect here instead
                self._executor = None
        if dets is None:
            dets = {"left": self._detect(bgr_left), "right": self._detect(bgr_right)}
        with self._lock:
            return self._evaluate(dets)

    def _pose(self, side: str, kind: str, det) -> BoardPose | None:
        i = SIDES.index(side)
        cfg = self.origin_cfg if kind == "origin" else self.ref_cfg
        bp = board_pose(det, cfg, self.K[i], self.D[i], self.fisheye, self._prev.get((side, kind)))
        if bp is not None:
            self._prev[(side, kind)] = bp.T_cam_board
        return bp

    def _evaluate(self, dets: dict) -> PlacementFrame:
        states = {s: SideState() for s in SIDES}
        anchor_samples = []
        for side in SIDES:
            st = states[side]
            det_o, det_r = dets[side]
            st.origin = self._pose(side, "origin", det_o)
            st.ref = self._pose(side, "ref", det_r) if self.ref_cfg else None
            if st.origin is not None:
                st.ro_origin = board_readouts(st.origin.T_cam_board, self.origin_cfg)
            if st.ref is not None:
                st.ro_ref = board_readouts(st.ref.T_cam_board, self.ref_cfg)
            raw, source = None, ""
            if st.origin is not None:
                T_wb = T_world_board_from_view(st.origin.T_cam_board, self.origin_cfg)
                raw, source = T_wb @ inv_T(st.origin.T_cam_board), "origin"
                if st.ref is not None:
                    anchor_samples.append((raw, st.ref.T_cam_board))
            elif st.ref is not None and self.T_world_ref is not None:
                raw = T_world_cam_from_reference(self.T_world_ref, st.ref.T_cam_board)
                source = "reference"
            st.source = source
            st.T_world_cam = self._smooth(side, raw, source)
            if st.T_world_cam is not None:
                st.readouts = camera_readouts(st.T_world_cam)
                tgt = self.targets[side]
                if tgt is not None:
                    st.delta = pose_delta(st.T_world_cam, tgt)

        frame = PlacementFrame(states["left"], states["right"])
        self._stereo(frame)
        self._anchor_step(frame, anchor_samples)
        self._capture_step(frame)
        for side in SIDES:
            self._overlay_lines(side, states[side], frame)
        return frame

    def _smooth(self, side: str, raw: np.ndarray | None, source: str) -> np.ndarray | None:
        prev = self._smoothed[side]
        if raw is None:
            self._smoothed[side] = None
            self._source[side] = ""
            return None
        if prev is not None and source == self._source[side]:
            jump_m = float(np.linalg.norm(raw[:3, 3] - prev[:3, 3]))
            jump_deg = rotation_angle_deg(prev[:3, :3].T @ raw[:3, :3])
            if jump_m < _JUMP_M and jump_deg < _JUMP_DEG:
                raw = blend_T(prev, raw, self.alpha)
        self._smoothed[side] = raw
        self._source[side] = source
        return raw

    def _stereo(self, frame: PlacementFrame) -> None:
        if self.T_c2_c1_target is None:
            return
        for kind in ("ref", "origin"):
            a = getattr(frame.left, kind)
            b = getattr(frame.right, kind)
            if a is not None and b is not None:
                cur = b.T_cam_board @ inv_T(a.T_cam_board)
                frame.stereo = delta_from_T(relative_target(cur, self.T_c2_c1_target))
                frame.stereo_board = "reference" if kind == "ref" else "origin"
                return

    def _anchor_step(self, frame: PlacementFrame, samples: list) -> None:
        if self._anchor_need <= 0:
            return
        self._anchor_samples.extend(samples)
        n = len(self._anchor_samples)
        frame.anchor_progress = (min(n, self._anchor_need), self._anchor_need)
        if n >= self._anchor_need:
            T, spread = anchor_reference(self._anchor_samples)
            self.T_world_ref = T
            self._anchor_need = 0
            self.anchor_info = f"anchored from {n} views, spread {spread * 1000:.1f} mm"
            frame.anchor_done = self.anchor_info

    def _capture_step(self, frame: PlacementFrame) -> None:
        if self._capture_need <= 0:
            return
        for side in SIDES:
            T = frame.side(side).T_world_cam
            if T is not None:
                self._captures[side].append(T)
        self._capture_left -= 1
        got = [len(self._captures[s]) for s in SIDES]
        if min(got) >= self._capture_need or (self._capture_left <= 0 and max(got) > 0):
            frame.captured = {
                s: average_poses(self._captures[s]) if self._captures[s] else None for s in SIDES
            }
            self._capture_need = 0
        elif self._capture_left <= 0:
            frame.captured = {"left": None, "right": None}
            self._capture_need = 0

    # ── overlay geometry ────────────────────────────────────────────────────

    def _overlay_lines(self, side: str, st: SideState, frame: PlacementFrame) -> None:
        i = SIDES.index(side)
        K, D, fe = self.K[i], self.D[i], self.fisheye
        for bp, cfg, colour in (
            (st.origin, self.origin_cfg, SEEN),
            (st.ref, self.ref_cfg, SEEN_REF),
        ):
            if bp is not None:
                pts, segs = board_outline(cfg, n_grid=2)
                px = project_outline(pts, bp.T_cam_board, K, D, fe)
                if px is not None:
                    st.lines.append((px, segs, colour, False))
        tgt = self.targets[side]
        if tgt is not None:
            T_tgt_w = inv_T(tgt)
            pts, segs = world_board_outline(self.origin_cfg)
            px = project_outline(pts, T_tgt_w, K, D, fe)
            if px is not None:
                st.lines.append((px, segs, GHOST, True))
            if self.T_world_ref is not None and self.ref_cfg:
                pts, segs = board_outline(self.ref_cfg)
                px = project_outline(pts, T_tgt_w @ self.T_world_ref, K, D, fe)
                if px is not None:
                    st.lines.append((px, segs, GHOST_REF, True))
        elif side == "right" and self.T_c2_c1_target is not None:
            # no world target: ghost of what the left camera sees, from the right
            # camera's target pose relative to the left one (left held still)
            for kind, cfg in (("ref", self.ref_cfg), ("origin", self.origin_cfg)):
                a = getattr(frame.left, kind)
                if a is not None and cfg:
                    pts, segs = board_outline(cfg)
                    px = project_outline(pts, self.T_c2_c1_target @ a.T_cam_board, K, D, fe)
                    if px is not None:
                        st.lines.append((px, segs, GHOST if kind == "origin" else GHOST_REF, True))
                    break


# ── drawing ─────────────────────────────────────────────────────────────────


def _dashed(img, p0, p1, colour, thick, dash):
    p0 = np.asarray(p0, np.float64)
    p1 = np.asarray(p1, np.float64)
    length = float(np.linalg.norm(p1 - p0))
    if not np.isfinite(length) or length < 1:
        return
    n = max(1, int(length // dash))
    for k in range(0, n, 2):
        a = p0 + (p1 - p0) * (k / n)
        b = p0 + (p1 - p0) * (min(k + 1, n) / n)
        cv2.line(
            img, tuple(int(v) for v in a), tuple(int(v) for v in b), colour, thick, cv2.LINE_AA
        )


def _in_view(px: np.ndarray, w: int, h: int) -> bool:
    return bool(np.any((px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)))


def draw_side(
    bgr: np.ndarray,
    st: SideState,
    label: str,
    tol_m: float,
    tol_deg: float,
    has_target: bool,
) -> np.ndarray:
    """A copy of *bgr* with the detected boards (solid), the target ghost (dashed),
    an arrow toward an off-screen ghost, the guidance line and a status border."""
    out = bgr.copy() if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    h, w = out.shape[:2]
    s = max(1.0, w / 1280.0)
    thick = max(2, int(round(2 * s)))
    for px, segs, colour, dashed in st.lines:
        for a, b in segs:
            if dashed:
                _dashed(out, px[a], px[b], colour, thick, 14 * s)
            else:
                cv2.line(
                    out,
                    tuple(int(v) for v in px[a]),
                    tuple(int(v) for v in px[b]),
                    colour,
                    thick,
                    cv2.LINE_AA,
                )
        if dashed and not _in_view(px, w, h):
            c = np.clip(px[:4].mean(axis=0), [-1e6, -1e6], [1e6, 1e6])
            centre = np.array([w / 2, h / 2])
            d = c - centre
            if np.linalg.norm(d) > 1:
                d = d / np.linalg.norm(d)
                tip = centre + d * min(w, h) * 0.42
                cv2.arrowedLine(
                    out,
                    tuple(int(v) for v in centre + d * min(w, h) * 0.2),
                    tuple(int(v) for v in tip),
                    colour,
                    thick + 2,
                    cv2.LINE_AA,
                    tipLength=0.3,
                )

    ok = st.delta is not None and st.delta.ok(tol_m, tol_deg)
    if st.T_world_cam is None:
        text, colour = (
            f"{label}: no origin board" + (" / anchored reference" if has_target else ""),
            BAD,
        )
    elif st.delta is None:
        text, colour = f"{label}: located ({st.source}) - no target", (200, 200, 200)
    else:
        text = f"{label}: " + ascii_text(st.delta.guidance(tol_m, tol_deg))
        colour = OK if ok else BAD
    fs = 0.8 * s
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
    cv2.rectangle(out, (0, 0), (min(w, tw + int(24 * s)), th + int(24 * s)), (0, 0, 0), -1)
    cv2.putText(
        out,
        text,
        (int(12 * s), th + int(10 * s)),
        cv2.FONT_HERSHEY_SIMPLEX,
        fs,
        colour,
        thick,
        cv2.LINE_AA,
    )
    if st.delta is not None:
        cv2.rectangle(out, (2, 2), (w - 3, h - 3), OK if ok else BAD, max(4, int(6 * s)))
    return out


def ascii_text(text: str) -> str:
    """cv2.putText draws ASCII only."""
    return text.replace("°", " deg").replace(" · ", " | ").replace("·", "|")
