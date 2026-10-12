"""Pose-backend wrapper that applies black-out masks and a temporary square ROI crop.

The wrapped backend only ever sees the masked ROI view; returned keypoints are shifted
back by the ROI origin, so callers (``process_video``, live triangulation) keep
receiving **full-frame** pixel coordinates that match the calibration.
"""

from __future__ import annotations

import numpy as np

from app.capture.preprocess import CameraPreprocess, apply_masks, fit_square_roi

from .base import PoseBackend


class ROIBackend(PoseBackend):
    """Wrap *inner* so it detects on ``frame[mask][roi]`` and reports full-frame pixels."""

    def __init__(self, inner: PoseBackend, config: CameraPreprocess | None = None) -> None:
        self._inner = inner
        self._config = config or CameraPreprocess()
        self.name = inner.name

    @property
    def inner(self) -> PoseBackend:
        return self._inner

    @property
    def config(self) -> CameraPreprocess:
        return self._config

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self._config
        if cfg.is_noop:
            return self._inner.detect(frame_bgr)

        frame = apply_masks(frame_bgr, cfg.masks)
        if cfg.roi is None:
            return self._inner.detect(frame)

        h, w = frame.shape[:2]
        x, y, side, _ = fit_square_roi(cfg.roi, w, h)
        crop = np.ascontiguousarray(frame[y : y + side, x : x + side])
        kps, conf = self._inner.detect(crop)

        kps = np.array(kps, dtype=np.float32, copy=True)
        # Shift only detected joints; zero-padded persons / rejected joints stay at 0.
        valid = np.asarray(conf) > 0
        kps[valid] += np.array([x, y], dtype=np.float32)
        return kps, conf

    def set_fps(self, fps: float) -> None:
        self._inner.set_fps(fps)

    def close(self) -> None:
        self._inner.close()


def wrap_backend(backend: PoseBackend, config: CameraPreprocess | None) -> PoseBackend:
    """Return *backend* wrapped in :class:`ROIBackend`, or unchanged when *config* is a no-op."""
    if config is None or config.is_noop:
        return backend
    return ROIBackend(backend, config)


def preprocess_meta(config: CameraPreprocess | None) -> dict:
    """Traceability record stored as ``meta["preprocess"]`` in pose2d NPZ files."""
    cfg = config or CameraPreprocess()
    return {
        "roi": list(cfg.roi) if cfg.roi is not None else None,
        "masks": [list(m) for m in cfg.masks],
        "keypoint_frame": "full",
    }
