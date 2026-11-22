"""Synthetic stereo capture source used when FLIR/PySpin is unavailable."""

from __future__ import annotations

import dataclasses
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .base import BaseCapture, CaptureFrame
from .sync import PairedFrames, StereoPairer, TaggedFrame

#: Raw right-camera clock origin, like two real cameras powered on at different times.
_RIGHT_CLOCK_ORIGIN_NS = 2_067_000_000
#: True exposure offset between the simulated cameras (right fires slightly later).
_TRUE_OFFSET_NS = 250_000


@dataclass(frozen=True)
class SimulatorConfig:
    """Configuration for :class:`SimulatorCapture`."""

    width: int = 1280
    height: int = 720
    fps: float = 30.0
    max_frames: int | None = None


#: Simulated readout model, roughly a Blackfly S: full rate at 1200 rows, the
#: maximum rate scales with 1 / rows; the USB link carries ~380 MB/s (1 B/px).
SIM_BASE_FPS = 163.0
SIM_BASE_ROWS = 1200
SIM_LINK_BYTES_S = 380e6


def simulated_limits(sizes: list[tuple[int, int]]) -> tuple[float, float]:
    """``(camera max fps, link max fps)`` for the frame sizes ``[(w, h), ...]``."""
    cam = min(SIM_BASE_FPS * SIM_BASE_ROWS / max(1, h) for _w, h in sizes)
    link = min(SIM_LINK_BYTES_S / max(1, w * h) for w, h in sizes)
    return float(cam), float(link)


class SimulatorCapture(BaseCapture):
    """A deterministic CPU-only stereo source for development and demos.

    The source generates a moving synthetic scene with a small left/right
    disparity and monotonic hardware-like timestamps.  It is intentionally not
    a pose or calibration benchmark; its purpose is to keep Live Capture,
    recording, and UI plumbing usable on machines without the FLIR SDK.

    Frames go through the same :class:`~app.capture.sync.StereoPairer` as the FLIR
    source.  *drop_left_every* / *drop_right_every* drop every N-th exposure on one
    camera, to exercise gap handling end-to-end; *realtime=False* skips the
    frame-rate sleep (tests).
    """

    def __init__(
        self,
        fps: float = 30.0,
        frame_size: tuple[int, int] = (1280, 720),
        max_frames: int | None = None,
        drop_left_every: int | None = None,
        drop_right_every: int | None = None,
        realtime: bool = True,
        sensor_roi_left: tuple[int, int, int, int] | None = None,
        sensor_roi_right: tuple[int, int, int, int] | None = None,
    ):
        width, height = frame_size
        if width <= 0 or height <= 0:
            raise ValueError(f"frame_size must be positive, got {frame_size!r}")
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        self._cfg = SimulatorConfig(
            width=int(width), height=int(height), fps=float(fps), max_frames=max_frames
        )
        self._drop = {"left": drop_left_every, "right": drop_right_every}
        # Simulated camera-side crop: frame_size is the full "sensor"; images are
        # cropped to the ROI (clamped to the sensor) like FlirCapture would.
        self.sensor_size = (int(width), int(height))
        self.sensor_roi = {
            side: self._clamp_roi(r)
            for side, r in (("left", sensor_roi_left), ("right", sensor_roi_right))
        }
        # Like a camera: the maximum rate grows as the crop gets shorter, and the
        # requested rate is clamped to what the "camera" can do at this crop.
        self.max_fps, self.link_max_fps = simulated_limits(
            [self._frame_wh(side) for side in ("left", "right")]
        )
        limit = min(self.max_fps, self.link_max_fps)
        if self._cfg.fps > limit:
            self._cfg = dataclasses.replace(self._cfg, fps=limit)
        self.serials = {"left": "SIM-LEFT", "right": "SIM-RIGHT"}
        self._realtime = realtime
        self._started = False
        self._frame_index = 0  # exposures generated
        self._start_perf = 0.0
        self._next_perf = 0.0
        self._pairer: StereoPairer | None = None
        self._ready: deque[PairedFrames] = deque()
        self._lost = 0

    def start(self) -> None:
        self._started = True
        self._frame_index = 0
        self._start_perf = time.perf_counter()
        self._next_perf = self._start_perf
        self._pairer = StereoPairer(int(1e9 / self._cfg.fps))
        self._ready.clear()
        self._lost = 0

    def stop(self) -> None:
        self._started = False

    def read(self) -> CaptureFrame | None:
        if not self._started:
            return None
        while not self._ready:
            if self._cfg.max_frames is not None and self._frame_index >= self._cfg.max_frames:
                self._ready.extend(self._pairer.flush())
                if not self._ready:
                    return None
                break
            self._expose()
            self._ready.extend(self._pairer.pop_ready())
        return self._to_capture_frame(self._ready.popleft())

    def _clamp_roi(self, roi):
        if roi is None:
            return None
        sw, sh = self.sensor_size
        x, y, w, h = (int(v) for v in roi)
        w, h = max(1, min(w, sw)), max(1, min(h, sh))
        return (max(0, min(x, sw - w)), max(0, min(y, sh - h)), w, h)

    def _frame_wh(self, side: str) -> tuple[int, int]:
        roi = self.sensor_roi[side]
        return (roi[2], roi[3]) if roi else self.sensor_size

    def _crop(self, img: np.ndarray, side: str) -> np.ndarray:
        roi = self.sensor_roi[side]
        if roi is None:
            return img
        x, y, w, h = roi
        return np.ascontiguousarray(img[y : y + h, x : x + w])

    def _offset(self, side: str) -> tuple[int, int]:
        roi = self.sensor_roi[side]
        return (roi[0], roi[1]) if roi else (0, 0)

    def sync_info(self) -> dict:
        """Recording-level facts for ``<prefix>_sync.json`` (mirrors FlirCapture)."""
        return {
            "serial_left": self.serials["left"],
            "serial_right": self.serials["right"],
            "sensor_size": list(self.sensor_size),
            "sensor_roi_left": list(self.sensor_roi["left"]) if self.sensor_roi["left"] else None,
            "sensor_roi_right": (
                list(self.sensor_roi["right"]) if self.sensor_roi["right"] else None
            ),
        }

    def _dropped(self, side: str, idx: int) -> bool:
        every = self._drop[side]
        return bool(every) and idx > 0 and idx % every == 0

    def _expose(self) -> None:
        """Generate one exposure on both cameras (minus any injected drops)."""
        if self._realtime:
            now = time.perf_counter()
            if now < self._next_perf:
                time.sleep(self._next_perf - now)
        idx = self._frame_index
        t_ns = int(idx * 1_000_000_000 / self._cfg.fps)
        if not self._dropped("left", idx):
            frame = TaggedFrame(
                self._crop(self._render(idx, 0), "left"), t_ns, frame_id=idx, t_cam_ns=t_ns
            )
            self._pairer.push("left", frame)
        if not self._dropped("right", idx):
            t_r = t_ns + _TRUE_OFFSET_NS
            frame = TaggedFrame(
                self._crop(self._render(idx, -18), "right"),
                t_r,
                frame_id=idx,
                t_cam_ns=t_r + _RIGHT_CLOCK_ORIGIN_NS,
            )
            self._pairer.push("right", frame)
        self._frame_index += 1
        self._next_perf = self._start_perf + self._frame_index / self._cfg.fps

    def _to_capture_frame(self, slot: PairedFrames) -> CaptureFrame:
        left, right = slot.left, slot.right
        blank = {}
        for side, tf in (("left", left), ("right", right)):
            if tf is None:
                roi = self.sensor_roi[side]
                h, w = (roi[3], roi[2]) if roi else (self._cfg.height, self._cfg.width)
                blank[side] = np.zeros((h, w, 3), dtype=np.uint8)
                self._lost += 1
        return CaptureFrame(
            frame_left=left.image if left else blank["left"],
            frame_right=right.image if right else blank["right"],
            timestamp=slot.index / self._cfg.fps,
            frame_index=slot.index,
            hw_timestamp_left_ns=left.t_cam_ns if left else None,
            hw_timestamp_right_ns=right.t_cam_ns if right else None,
            dropped_frames=self._lost,
            frame_id_left=left.frame_id if left else None,
            frame_id_right=right.frame_id if right else None,
            t_left_ns=left.t_ns if left else None,
            t_right_ns=right.t_ns if right else None,
            valid_left=left is not None,
            valid_right=right is not None,
            clock_alignment="simulated",
            roi_offset_left=self._offset("left"),
            roi_offset_right=self._offset("right"),
        )

    @property
    def fps(self) -> float:
        return self._cfg.fps

    @property
    def frame_size(self) -> tuple[int, int]:
        return (self._cfg.width, self._cfg.height)

    def _render(self, idx: int, disparity_px: int) -> np.ndarray:
        w, h = self._cfg.width, self._cfg.height
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:] = (24, 24, 28)

        # Subtle grid gives the preview a camera-like sense of motion/scale.
        step = 80
        for x in range(0, w, step):
            cv2.line(frame, (x, 0), (x, h), (42, 42, 48), 1, cv2.LINE_AA)
        for y in range(0, h, step):
            cv2.line(frame, (0, y), (w, y), (42, 42, 48), 1, cv2.LINE_AA)

        phase = idx * 0.08
        cx = int(w * 0.5 + np.sin(phase) * w * 0.18) + disparity_px
        cy = int(h * 0.48 + np.cos(phase * 0.7) * h * 0.10)
        radius = max(28, min(w, h) // 14)

        cv2.circle(frame, (cx, cy), radius, (70, 150, 240), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), radius, (220, 235, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (cx - 90, cy + 120), (cx + 90, cy + 120), (80, 220, 120), 3, cv2.LINE_AA)
        cv2.line(frame, (cx, cy + radius), (cx, cy + 120), (210, 210, 210), 3, cv2.LINE_AA)
        cv2.putText(
            frame,
            "SIMULATED CAPTURE",
            (24, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (210, 210, 210),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"frame {idx:06d}",
            (24, 82),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (160, 160, 170),
            2,
            cv2.LINE_AA,
        )
        return frame
