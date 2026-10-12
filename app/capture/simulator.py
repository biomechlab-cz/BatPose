"""Synthetic stereo capture source used when FLIR/PySpin is unavailable."""

from __future__ import annotations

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
            frame = TaggedFrame(self._render(idx, 0), t_ns, frame_id=idx, t_cam_ns=t_ns)
            self._pairer.push("left", frame)
        if not self._dropped("right", idx):
            t_r = t_ns + _TRUE_OFFSET_NS
            frame = TaggedFrame(
                self._render(idx, -18), t_r, frame_id=idx, t_cam_ns=t_r + _RIGHT_CLOCK_ORIGIN_NS
            )
            self._pairer.push("right", frame)
        self._frame_index += 1
        self._next_perf = self._start_perf + self._frame_index / self._cfg.fps

    def _to_capture_frame(self, slot: PairedFrames) -> CaptureFrame:
        left, right = slot.left, slot.right
        black = None
        if left is None or right is None:
            black = np.zeros((self._cfg.height, self._cfg.width, 3), dtype=np.uint8)
            self._lost += (left is None) + (right is None)
        return CaptureFrame(
            frame_left=left.image if left else black,
            frame_right=right.image if right else black,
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
