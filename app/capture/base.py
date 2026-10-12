"""Abstract base class for stereo capture sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class CaptureFrame:
    """A synchronized stereo frame pair."""

    frame_left: np.ndarray  # BGR uint8 [H, W, 3]
    frame_right: np.ndarray  # BGR uint8 [H, W, 3]
    timestamp: float  # seconds from capture start
    frame_index: int
    # Hardware timestamps from the camera's internal clock (nanoseconds).
    # Set by FlirCapture via img.GetTimeStamp(); None when unavailable.
    # The delta between the two values measures hardware sync quality.
    hw_timestamp_left_ns: int | None = None
    hw_timestamp_right_ns: int | None = None
    # Cumulative frames lost since start() (either camera).  Sources that pair on
    # a common clock count exact missing slots; older logic estimated drops from
    # hardware-timestamp gaps larger than 1.5× the frame period.
    dropped_frames: int = 0
    # ── Sync bookkeeping (set by sources that pair on a common clock) ──────────
    # Camera frame counters (chunk FrameID) — gaps reveal exactly which exposure
    # a camera lost.  None when the source has no counter.
    frame_id_left: int | None = None
    frame_id_right: int | None = None
    # Exposure times on the shared host-aligned clock (ns).  Unlike the raw
    # hw_timestamp_* values (each camera's own clock, arbitrary origin), these are
    # directly comparable between the cameras.
    t_left_ns: int | None = None
    t_right_ns: int | None = None
    # False when that camera has no frame for this slot: the image is then a black
    # placeholder kept only so both videos stay index-aligned.
    valid_left: bool = True
    valid_right: bool = True
    # How t_*_ns were put on one clock: "latch", "first_pair", "simulated" or "none".
    clock_alignment: str = "none"
    # Sensor-ROI origin of each image in full-sensor pixels: image pixel (0, 0) is
    # sensor pixel roi_offset_*.  Add it to image coordinates before using the
    # (full-sensor) calibration.  (0, 0) when the full sensor is captured.
    roi_offset_left: tuple[int, int] = (0, 0)
    roi_offset_right: tuple[int, int] = (0, 0)

    @property
    def hw_delta_us(self) -> float | None:
        """|left − right| exposure-time difference in µs, or None.

        Uses the host-aligned times when available (meaningful across cameras);
        otherwise the raw camera clocks (only their *jitter* is meaningful then).
        """
        if self.t_left_ns is not None and self.t_right_ns is not None:
            return abs(self.t_left_ns - self.t_right_ns) / 1_000.0
        if self.hw_timestamp_left_ns is None or self.hw_timestamp_right_ns is None:
            return None
        return abs(self.hw_timestamp_left_ns - self.hw_timestamp_right_ns) / 1_000.0


class BaseCapture(ABC):
    """
    Abstract interface for a synchronized stereo capture source.

    Implementors:
    - FlirCapture: live capture from two FLIR cameras via PySpin
    """

    @abstractmethod
    def start(self) -> None:
        """Initialize hardware / open files."""

    @abstractmethod
    def stop(self) -> None:
        """Release all resources."""

    @abstractmethod
    def read(self) -> CaptureFrame | None:
        """
        Return the next synchronized frame pair, or None if exhausted / stopped.
        Must be non-blocking in terms of indefinite waits (may block briefly for sync).
        """

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frame rate."""

    @property
    @abstractmethod
    def frame_size(self) -> tuple[int, int]:
        """(width, height) of each frame."""

    def __enter__(self) -> BaseCapture:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
