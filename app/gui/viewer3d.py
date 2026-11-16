"""
3D skeleton viewer widget using pyqtgraph.opengl.

Renders COCO-17 skeleton joints and edges in an interactive 3D view
with mouse orbit/pan/zoom and a frame-stepped timeline.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

#: Floor grid line spacing (m) and the smallest grid drawn.
GRID_SPACING_M = 0.5
GRID_MIN_SIZE_M = 4.0
#: Frames with a detected person before the live view re-aims at the subject.
LIVE_REFIT_FRAMES = 15


def robust_extent(points: np.ndarray, lo_pct: float = 2.0, hi_pct: float = 98.0):
    """(low, high) corners of *points* [N, 3], ignoring the outer percentiles.

    A few wild triangulations must not drag the framing or the grid off the
    subject, so the extremes are trimmed.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.percentile(pts, lo_pct, axis=0), np.percentile(pts, hi_pct, axis=0)


def floor_grid_extent(
    points: np.ndarray, pad: float = GRID_SPACING_M, min_size: float = GRID_MIN_SIZE_M
) -> tuple[float, float, float]:
    """Square floor grid ``(centre_x, centre_y, size)`` covering the origin and the data.

    The grid is purely a visual reference — it never limits what is drawn — but a
    fixed grid around the origin looks like a bounding box the subject stands
    outside of when they are a few metres from the origin.
    """
    lo, hi = robust_extent(points)
    lo_xy = np.minimum(lo[:2], 0.0) - pad  # always include the origin
    hi_xy = np.maximum(hi[:2], 0.0) + pad
    size = max(min_size, float(np.ceil((hi_xy - lo_xy).max())))
    centre = np.round((lo_xy + hi_xy) / 2 / GRID_SPACING_M) * GRID_SPACING_M
    return float(centre[0]), float(centre[1]), size


def robust_fit(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Camera target (centre of the trimmed extent) and a comfortable orbit distance."""
    lo, hi = robust_extent(points)
    span = float(np.linalg.norm(hi - lo))
    return (lo + hi) / 2, max(2.0, span * 1.5)


# COCO-17 edge list (from docs/skeleton_mapping.md §5)
COCO17_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

# Per-edge colour: left-side = blue, right-side = red, centre = green
_LEFT_JOINTS = {1, 3, 5, 7, 9, 11, 13, 15}
_RIGHT_JOINTS = {2, 4, 6, 8, 10, 12, 14, 16}

_EDGE_COLORS = []
for _i, _j in COCO17_EDGES:
    if _i in _LEFT_JOINTS or _j in _LEFT_JOINTS:
        _EDGE_COLORS.append((0.2, 0.5, 1.0, 1.0))  # blue — left
    elif _i in _RIGHT_JOINTS or _j in _RIGHT_JOINTS:
        _EDGE_COLORS.append((1.0, 0.3, 0.3, 1.0))  # red — right
    else:
        _EDGE_COLORS.append((0.3, 1.0, 0.3, 1.0))  # green — centre


def _try_import_gl():
    """Return pyqtgraph.opengl, or None if unavailable."""
    try:
        import pyqtgraph.opengl as gl

        return gl
    except Exception:
        return None


class SkeletonViewer3D(QWidget):
    """
    Interactive 3D viewer for a COCO-17 skeleton sequence.

    Usage:
        viewer = SkeletonViewer3D(parent)
        viewer.set_data(joints3d, conf3d)  # [T, P, 17, 3], [T, P, 17]
        viewer.show_frame(t)

    Emits *clicked* on a clean left click (press + release without dragging) —
    a drag is reserved for orbit, so this lets a plain click toggle fullscreen
    just like the camera previews.  *double_clicked* is also emitted for the
    double-click gesture (kept for backward compatibility).
    """

    clicked = Signal()
    double_clicked = Signal()

    # Max pointer travel (px) between press and release still counted as a
    # "click" rather than a drag/orbit.
    _CLICK_DRAG_TOLERANCE = 4

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._joints3d: np.ndarray | None = None  # [T, P, 17, 3]
        self._conf3d: np.ndarray | None = None  # [T, P, 17]
        self._T = 0
        self._P = 0
        self._current_frame = 0
        # Live-tracking helpers — set by setup_live_view().
        self._live_mode: bool = False
        self._live_floor_item = None  # second GLGridItem at the floor plane
        self._live_world = False
        self._live_points: list[np.ndarray] = []  # detected joints until the one-time refit
        self._live_refitted = False
        self._grid = None
        # Click-vs-drag discrimination for the *clicked* signal.
        self._press_pos = None

        self._gl = _try_import_gl()
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # Expand to fill whatever space the parent layout grants — otherwise the
        # GL canvas sits at its minimum size and the scene occupies only part of
        # the panel.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        if self._gl is None:
            label = QLabel(
                "3D viewer unavailable.\n"
                "Install: pip install pyqtgraph PyOpenGL PyOpenGL-accelerate",
                self,
            )
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
            return

        gl = self._gl
        self._glview = gl.GLViewWidget()
        self._glview.setBackgroundColor((30, 30, 30, 255))
        self._glview.setCameraPosition(distance=3.0, elevation=20, azimuth=45)
        # Forward double-clicks on the GL canvas to a signal — single-click
        # is reserved by pyqtgraph for orbit, so double-click is the natural
        # gesture for "pop out / fullscreen".
        self._glview.installEventFilter(self)
        self._glview.setToolTip("Click to view fullscreen · drag to orbit")
        # Hand cursor for click-to-fullscreen, consistent with the camera previews.
        self._glview.setCursor(Qt.CursorShape.PointingHandCursor)

        # Grid
        grid = gl.GLGridItem()
        grid.setSize(x=GRID_MIN_SIZE_M, y=GRID_MIN_SIZE_M, z=1)
        grid.setSpacing(x=GRID_SPACING_M, y=GRID_SPACING_M, z=GRID_SPACING_M)
        grid.setColor((80, 80, 80, 100))
        self._glview.addItem(grid)
        self._grid = grid  # resized / re-centred to cover the data (_place_grid)

        # Axes helper (RGB = XYZ); 0.6 m arms so the origin triad reads clearly
        # against a person-scale skeleton.
        axes_pts = np.array(
            [
                [0, 0, 0],
                [0.6, 0, 0],
                [0, 0, 0],
                [0, 0.6, 0],
                [0, 0, 0],
                [0, 0, 0.6],
            ],
            dtype=np.float32,
        )
        axes_colors = np.array(
            [
                [1, 0, 0, 0.8],
                [1, 0, 0, 0.8],
                [0, 1, 0, 0.8],
                [0, 1, 0, 0.8],
                [0, 0, 1, 0.8],
                [0, 0, 1, 0.8],
            ],
            dtype=np.float32,
        )
        axes_item = gl.GLLinePlotItem(pos=axes_pts, color=axes_colors, mode="lines", width=2)
        self._glview.addItem(axes_item)

        # Placeholder skeleton items (will be updated per frame)
        self._edge_items: list = []
        self._dot_items: list = []

        # The GL canvas takes all the vertical space; the legend row below sits
        # at its natural height.  stretch=1 ensures the canvas — not empty space —
        # absorbs any extra height in the panel.
        self._glview.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._glview, 1)

        # Coordinate system legend
        legend = QHBoxLayout()
        legend.addWidget(QLabel("<span style='color:#ff4444;'>■ X lateral</span>"))
        legend.addWidget(QLabel("<span style='color:#44ff44;'>■ Y anterior</span>"))
        legend.addWidget(QLabel("<span style='color:#4488ff;'>■ Z vertical (up)</span>"))
        self._origin_note = QLabel()
        self._world_note: bool | None = None
        self._set_origin_note(False)
        legend.addWidget(self._origin_note)
        legend.addStretch()
        # Explains an empty view (e.g. "No 3D joints in this frame …").
        self._frame_note = QLabel("")
        self._frame_note.setStyleSheet("color: #e67e22;")
        legend.addWidget(self._frame_note)
        # Wrap in a label-row widget
        legend_widget = QWidget()
        legend_widget.setLayout(legend)
        layout.addWidget(legend_widget)

    def set_data(self, joints3d: np.ndarray, conf3d: np.ndarray, world_frame: bool = False) -> None:
        """
        Load a new skeleton sequence.

        By default the incoming data is in OpenCV camera-1 coordinates (X right,
        Y down, Z forward — the raw triangulator output) and we swap it to the
        viewer's Z-up world frame so the skeleton appears upright:

            viewer.X =  cam.X   (lateral, right positive)
            viewer.Y =  cam.Z   (anterior / depth)
            viewer.Z = -cam.Y   (vertical, up positive)

        If *world_frame* is True the data is ALREADY in a Z-up floor world frame
        (a "Set coordinate system" board frame), so the swap is skipped and the
        points are shown as-is (origin on the floor, real metres).

        Args:
            joints3d: float32 [T, P, 17, 3] — 3D positions in metres
            conf3d:   float32 [T, P, 17]    — confidence [0, 1]
            world_frame: True if joints3d is already a Z-up world frame.
        """
        joints3d = np.nan_to_num(joints3d, nan=0.0, posinf=0.0, neginf=0.0)
        if not world_frame:
            # OpenCV camera → Z-up world frame (same swap as live set_frame).
            j = joints3d
            joints3d = np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)
        joints3d = joints3d.astype(np.float32)
        self._set_origin_note(world_frame)

        self._joints3d = joints3d
        self._conf3d = conf3d
        if joints3d.ndim == 4:
            self._T, self._P = joints3d.shape[:2]
        else:
            self._T = self._P = 0

        self._current_frame = 0
        self._rebuild_items()
        # Open on the first frame that actually has a reconstructed joint — a clip
        # whose subject walks in later would otherwise open on an empty view.
        self.show_frame(self.first_valid_frame())
        pts = self._valid_points()
        try:
            if pts is not None:
                self._place_grid(self._grid, pts)
            self._fit_camera_to_data()
        except Exception as exc:  # a GL / pyqtgraph difference must never blank the view
            print(f"[viewer3d] framing failed, keeping the default view: {exc}")

    def first_valid_frame(self) -> int:
        """Index of the first frame with any joint of confidence > 0.1 (0 if none)."""
        if self._conf3d is None or self._T == 0:
            return 0
        per_frame = (np.asarray(self._conf3d).reshape(self._T, -1) > 0.1).any(axis=1)
        idx = np.flatnonzero(per_frame)
        return int(idx[0]) if idx.size else 0

    def data_summary(self) -> dict:
        """What reached the viewer: valid joints, frames with joints, centre and span (m)."""
        pts = self._valid_points()
        if pts is None or self._conf3d is None:
            return {"joints": 0, "frames_with_joints": 0, "frames": self._T}
        per_frame = (np.asarray(self._conf3d).reshape(self._T, -1) > 0.1).any(axis=1)
        lo, hi = robust_extent(pts)
        return {
            "joints": int(len(pts)),
            "frames_with_joints": int(per_frame.sum()),
            "frames": int(self._T),
            "first_frame": self.first_valid_frame(),
            "centre": [round(float(v), 2) for v in (lo + hi) / 2],
            "span_m": round(float(np.linalg.norm(hi - lo)), 2),
        }

    def _valid_points(self) -> np.ndarray | None:
        """All joints with confidence > 0.1 (viewer coordinates), or None."""
        if self._joints3d is None or self._conf3d is None:
            return None
        mask = self._conf3d.reshape(-1) > 0.1
        pts = self._joints3d.reshape(-1, 3)[mask]
        return pts if len(pts) else None

    @staticmethod
    def _place_grid(grid, points: np.ndarray, z: float = 0.0) -> None:
        """Resize and re-centre a floor grid so it covers the origin and *points*."""
        if grid is None:
            return
        cx, cy, size = floor_grid_extent(points)
        grid.setSize(x=size, y=size, z=1)
        grid.resetTransform()
        grid.translate(cx, cy, z)

    def _set_origin_note(self, world: bool) -> None:
        """Update the legend's origin description when the frame kind changes."""
        if getattr(self, "_world_note", None) is world or not hasattr(self, "_origin_note"):
            return
        self._world_note = world
        origin = "floor board centre (world frame)" if world else "left camera"
        self._origin_note.setText(
            f"<span style='color:#888;'>  Units: metres · Z-up right-handed · origin: {origin}</span>"
        )

    def eventFilter(self, obj, event) -> bool:  # noqa: D401
        """Emit *clicked* on a no-drag left click and *double_clicked* on dbl-click.

        We must not consume the press / move / release events — pyqtgraph needs
        them to orbit the camera.  We only observe them: record the press
        position, and on release emit *clicked* if the pointer barely moved
        (a genuine click, not an orbit drag).
        """
        if obj is self._glview:
            et = event.type()
            if (
                et == QEvent.Type.MouseButtonDblClick
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self.double_clicked.emit()
                return True
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._press_pos = event.position().toPoint()
            elif (
                et == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton
                and self._press_pos is not None
            ):
                delta = event.position().toPoint() - self._press_pos
                self._press_pos = None
                if (
                    abs(delta.x()) <= self._CLICK_DRAG_TOLERANCE
                    and abs(delta.y()) <= self._CLICK_DRAG_TOLERANCE
                ):
                    self.clicked.emit()
                # fall through (return False) so orbit release is handled too
        return super().eventFilter(obj, event)

    def set_frame(self, joints: np.ndarray, conf: np.ndarray, world_frame: bool = False) -> None:
        """Live-update helper: render a single frame without a time loop.

        Args:
            joints: [P, 17, 3] float32 — current pose joints in metres
            conf:   [P, 17]    float32 — current confidence
            world_frame: True when *joints* are ALREADY in the Z-up floor world
                frame (a "Set coordinate system" board frame) — the OpenCV→Z-up
                swap is then skipped, so the viewer origin IS the board centre.
        """
        if joints.ndim == 3:
            joints = joints[None]  # add T dim
            conf = conf[None]
        # Guard against NaN/inf coordinates — a bad triangulation (e.g. a
        # lens-model mismatch) yields non-finite points, and pyqtgraph's GL
        # items raise "Error while drawing item" for every such frame.  Replace
        # non-finite values with 0 so the canvas stays drawable.
        joints = np.nan_to_num(joints, nan=0.0, posinf=0.0, neginf=0.0)
        if not world_frame:
            # The triangulator returns points in the left-camera OpenCV frame
            # (X right, Y DOWN, Z forward).  Convert to the viewer's Z-up world
            # frame so the person appears standing upright:
            #     viewer.X =  cv.X  (right / lateral)
            #     viewer.Y =  cv.Z  (forward / anterior)
            #     viewer.Z = -cv.Y  (up — flip the downward Y axis)
            j = joints
            joints = np.stack([j[..., 0], j[..., 2], -j[..., 1]], axis=-1)
        self._set_origin_note(world_frame)
        # Only rebuild GL items if the person count changed; otherwise just
        # update in-place — rebuilding allocates new line/scatter items per
        # call and is too expensive for live tracking at 5-10 Hz.
        P_new = int(joints.shape[1])
        if P_new != self._P or self._joints3d is None:
            self._joints3d = joints
            self._conf3d = conf
            self._T = 1
            self._P = P_new
            self._rebuild_items()
        else:
            self._joints3d = joints
            self._conf3d = conf
            self._T = 1
        self.show_frame(0)
        self._maybe_refit_live()

    def _maybe_refit_live(self) -> None:
        """Once a person has been seen for a while, aim the live view at them.

        The live view starts aimed at where a subject is *expected* (the origin
        in world mode); a subject standing a few metres away would otherwise sit
        at the edge of the view.  This re-aims once (no continuous camera motion
        while the user orbits) and, in world mode, grows the floor grid to cover
        both the origin and the subject.
        """
        if not self._live_mode or self._live_refitted or self._gl is None:
            return
        pts = self._valid_points()
        if pts is None:
            return
        self._live_points.append(pts)
        if len(self._live_points) < LIVE_REFIT_FRAMES:
            return
        self._live_refitted = True
        allpts = np.concatenate(self._live_points)
        self._live_points = []
        try:
            if self._live_world:
                self._place_grid(self._live_floor_item, allpts)
            center, distance = robust_fit(allpts)
        except Exception as exc:  # never let view framing break live tracking
            print(f"[viewer3d] live refit failed: {exc}")
            return
        try:
            from pyqtgraph import Vector  # noqa: PLC0415

            self._glview.setCameraPosition(
                pos=Vector(float(center[0]), float(center[1]), float(center[2])),
                distance=max(distance, 3.0),
            )
        except Exception:
            pass

    def setup_live_view(
        self,
        person_depth: float = 2.0,
        person_height: float = 1.0,
        camera_height_above_floor: float = 1.5,
        world_frame: bool = False,
    ) -> None:
        """Frame the viewer for typical live-tracking volume.

        Zooms to the volume where a standing person typically appears and drops
        a translucent floor grid for orientation.

        Camera-frame mode (default): joints arrive in left-camera coords and
        set_frame() applies the OpenCV→Z-up swap; the viewer origin is the
        camera, so the floor sits at -camera_height_above_floor and the subject
        ~person_depth metres out.

        World-frame mode (``world_frame=True``, "Set coordinate system" active):
        joints are already floor-anchored — the origin IS the board on the
        floor, so the floor grid lies at Z = 0 and the subject stands at/near
        the origin.

        Args:
            person_depth:  expected metres from the left camera to the subject's
                            torso (camera-frame mode only).
            person_height: subject's expected vertical centre (~0.5–1.0 m above
                            the floor, for a standing-pose midpoint).
            camera_height_above_floor: where the left camera sits above the
                            floor (camera-frame mode only).
            world_frame:   True when live frames are in the floor world frame.
        """
        self._live_mode = True
        self._live_world = world_frame
        self._live_points = []
        self._live_refitted = False
        if self._gl is None:
            return
        gl = self._gl
        # Drop an existing live floor before redoing.
        if self._live_floor_item is not None:
            try:
                self._glview.removeItem(self._live_floor_item)
            except Exception:
                pass
            self._live_floor_item = None
        floor = gl.GLGridItem()
        floor.setSize(x=6, y=6, z=1)
        floor.setSpacing(x=0.5, y=0.5, z=0.5)
        floor.setColor((120, 120, 120, 140))
        if world_frame:
            target = (0.0, 0.0, person_height)  # subject stands at the origin
            # floor grid stays at Z = 0 — the world origin is ON the floor
        else:
            target = (0.0, person_depth, person_height - camera_height_above_floor)
            # Camera is at viewer-Z = 0 → floor at -camera_height_above_floor.
            floor.translate(0.0, person_depth, -camera_height_above_floor)
        self._glview.addItem(floor)
        self._live_floor_item = floor
        self._set_origin_note(world_frame)

        # Aim the camera at the person's expected position and pull back
        # enough to see ~2 m vertical and ~2 m lateral comfortably.
        try:
            from pyqtgraph import Vector

            self._glview.setCameraPosition(
                pos=Vector(*target),
                distance=4.0,
                elevation=10,
                azimuth=-60,
            )
        except Exception:
            # Older pyqtgraph without Vector kwarg — best-effort fall back.
            self._glview.setCameraPosition(distance=4.0, elevation=10, azimuth=-60)

    def clear(self) -> None:
        """Remove all skeleton data and any live-mode helpers (floor grid)."""
        self._joints3d = None
        self._conf3d = None
        self._T = self._P = 0
        self._rebuild_items()
        if self._gl is not None and self._live_floor_item is not None:
            try:
                self._glview.removeItem(self._live_floor_item)
            except Exception:
                pass
            self._live_floor_item = None
        self._live_mode = False

    def show_frame(self, t: int) -> None:
        """Update display for frame index *t*."""
        if self._gl is None or self._joints3d is None:
            return
        t = max(0, min(t, self._T - 1))
        self._current_frame = t
        self._update_items(t)
        self._update_frame_note(t)

    def _update_frame_note(self, t: int) -> None:
        """Say why the view is empty when frame *t* has no reconstructed joints."""
        if self._live_mode or self._conf3d is None or self._T <= 1:
            self._frame_note.setText("")
            return
        conf = np.asarray(self._conf3d)
        if (conf[t] > 0.1).any():
            self._frame_note.setText("")
            return
        pct = 100.0 * (conf.reshape(self._T, -1) > 0.1).any(axis=1).mean()
        self._frame_note.setText(
            f"No 3D joints in this frame (reconstructed in {pct:.0f}% of frames)"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit_camera_to_data(self) -> None:
        """Position the camera to frame all detected joints after set_data().

        Computes the centroid and bounding-box span of all joints with
        confidence > 0.1 and sets the camera to orbit that point from a
        comfortable distance.  Falls back gracefully if pyqtgraph or
        the data are unavailable.
        """
        if self._gl is None:
            return
        pts = self._valid_points()
        if pts is None:
            return
        center, distance = robust_fit(pts)
        try:
            from pyqtgraph import Vector  # noqa: PLC0415

            self._glview.setCameraPosition(
                pos=Vector(float(center[0]), float(center[1]), float(center[2])),
                distance=distance,
                elevation=20,
                azimuth=45,
            )
        except Exception:
            self._glview.setCameraPosition(distance=distance, elevation=20, azimuth=45)

    def _rebuild_items(self) -> None:
        """Remove old GL items and create fresh ones for current P."""
        if self._gl is None:
            return
        gl = self._gl

        for item in self._edge_items + self._dot_items:
            try:
                self._glview.removeItem(item)
            except Exception:
                pass
        self._edge_items.clear()
        self._dot_items.clear()

        P = max(1, self._P)
        for _p in range(P):
            # Edge lines (one GLLinePlotItem in 'lines' mode per skeleton)
            n_edges = len(COCO17_EDGES)
            dummy_pos = np.zeros((n_edges * 2, 3), dtype=np.float32)
            dummy_col = np.zeros((n_edges * 2, 4), dtype=np.float32)
            edge_item = gl.GLLinePlotItem(
                pos=dummy_pos, color=dummy_col, mode="lines", width=2, antialias=True
            )
            self._glview.addItem(edge_item)
            self._edge_items.append(edge_item)

            # Joint dots
            dot_item = gl.GLScatterPlotItem(
                pos=np.zeros((17, 3), dtype=np.float32),
                color=np.ones((17, 4), dtype=np.float32),
                size=6,
                pxMode=True,
            )
            self._glview.addItem(dot_item)
            self._dot_items.append(dot_item)

    def _update_items(self, t: int) -> None:
        """Push frame *t* geometry to GL items."""
        if self._joints3d is None or self._P == 0:
            return

        for p in range(self._P):
            joints = self._joints3d[t, p]  # [17, 3]
            conf = self._conf3d[t, p]  # [17]

            # ── Edge lines ──────────────────────────────────────────
            n_edges = len(COCO17_EDGES)
            edge_pos = np.zeros((n_edges * 2, 3), dtype=np.float32)
            edge_col = np.zeros((n_edges * 2, 4), dtype=np.float32)

            for idx, (i, j) in enumerate(COCO17_EDGES):
                v0 = joints[i]
                v1 = joints[j]
                edge_pos[idx * 2] = v0
                edge_pos[idx * 2 + 1] = v1

                vis = min(conf[i], conf[j])
                base_col = _EDGE_COLORS[idx]
                alpha = float(vis) * base_col[3]
                edge_col[idx * 2] = (*base_col[:3], alpha)
                edge_col[idx * 2 + 1] = (*base_col[:3], alpha)

            if p < len(self._edge_items):
                self._edge_items[p].setData(pos=edge_pos, color=edge_col)

            # ── Joint dots ───────────────────────────────────────────
            dot_col = np.zeros((17, 4), dtype=np.float32)
            for j_idx in range(17):
                vis = float(conf[j_idx])
                dot_col[j_idx] = (1.0, 1.0, 0.0, vis)  # yellow

            if p < len(self._dot_items):
                self._dot_items[p].setData(pos=joints.astype(np.float32), color=dot_col)

    @property
    def frame_count(self) -> int:
        return self._T

    @property
    def current_frame(self) -> int:
        return self._current_frame
