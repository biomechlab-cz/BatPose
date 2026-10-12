"""Per-camera frame preprocessing: black-out masks and a square MediaPipe ROI.

All rectangles are ``(x, y, w, h)`` in **full-frame pixels**.  Nothing here changes
the frame size, so calibration intrinsics, ``pose2d_*.npz`` keypoints and
triangulation keep working in the original pixel grid:

- masks fill pixels with black in place (frame size unchanged);
- the ROI is only ever a temporary view handed to the pose backend — the caller
  adds the ROI origin back to the keypoints (see ``app.pose2d.roi.ROIBackend``).

The ROI must be square: MediaPipe's detector and landmark models take square
inputs and letterbox anything else, wasting input resolution on padding.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

Rect = tuple[int, int, int, int]

PREPROCESS_FILENAME = "preprocess.json"


def _as_rect(value: object) -> Rect:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"rectangle must be [x, y, w, h], got {value!r}")
    x, y, w, h = (int(v) for v in value)
    return (x, y, w, h)


@dataclass(frozen=True)
class CameraPreprocess:
    """Masks and optional square ROI for one camera."""

    masks: tuple[Rect, ...] = ()
    roi: Rect | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "masks", tuple(_as_rect(m) for m in self.masks))
        if self.roi is not None:
            roi = _as_rect(self.roi)
            if roi[2] <= 0 or roi[2] != roi[3]:
                raise ValueError(f"ROI must be a non-empty square, got {roi!r}")
            object.__setattr__(self, "roi", roi)

    @property
    def is_noop(self) -> bool:
        return not self.masks and self.roi is None


@dataclass(frozen=True)
class PreprocessSettings:
    """Project-level preprocessing settings for the stereo pair."""

    left: CameraPreprocess = field(default_factory=CameraPreprocess)
    right: CameraPreprocess = field(default_factory=CameraPreprocess)
    masks_for_calibration: bool = True
    masks_for_pose: bool = True
    roi_for_pose: bool = True

    def calibration_masks(self, side: str) -> tuple[Rect, ...]:
        """Masks to apply to board detection for ``side`` ('left' / 'right')."""
        return self._camera(side).masks if self.masks_for_calibration else ()

    def pose_config(self, side: str) -> CameraPreprocess:
        """Masks + ROI to apply to pose detection for ``side``, honouring the flags."""
        cam = self._camera(side)
        return CameraPreprocess(
            masks=cam.masks if self.masks_for_pose else (),
            roi=cam.roi if self.roi_for_pose else None,
        )

    def _camera(self, side: str) -> CameraPreprocess:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        return self.left if side == "left" else self.right


def clamp_rect(rect: Rect, width: int, height: int) -> Rect | None:
    """Intersect *rect* with the frame; ``None`` if nothing is left."""
    x, y, w, h = rect
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def fit_square_roi(roi: Rect, width: int, height: int) -> Rect:
    """Fit a square ROI inside the frame by shifting it (never by shrinking to non-square).

    The side is capped at ``min(width, height)``.  Unlike :func:`clamp_rect` the result
    is always square, so MediaPipe never letterboxes it.
    """
    x, y, w, h = roi
    side = max(1, min(max(w, h), width, height))
    x = min(max(0, x), width - side)
    y = min(max(0, y), height - side)
    return (x, y, side, side)


def apply_masks(frame: np.ndarray, masks: tuple[Rect, ...] | list[Rect]) -> np.ndarray:
    """Return a copy of *frame* with every mask rectangle filled black.

    Works on gray ``[H, W]`` and colour ``[H, W, C]`` frames; the shape never changes.
    Returns *frame* itself when there is nothing to mask.
    """
    if not masks:
        return frame
    h, w = frame.shape[:2]
    out = frame
    for rect in masks:
        r = clamp_rect(rect, w, h)
        if r is None:
            continue
        if out is frame:
            out = frame.copy()
        x, y, rw, rh = r
        out[y : y + rh, x : x + rw] = 0
    return out


def _camera_to_dict(cam: CameraPreprocess) -> dict:
    return {
        "masks": [list(m) for m in cam.masks],
        "roi": list(cam.roi) if cam.roi is not None else None,
    }


def _camera_from_dict(d: object) -> CameraPreprocess:
    if not isinstance(d, dict):
        return CameraPreprocess()
    return CameraPreprocess(masks=tuple(d.get("masks") or ()), roi=d.get("roi"))


def settings_to_dict(settings: PreprocessSettings) -> dict:
    d = asdict(settings)
    d["left"] = _camera_to_dict(settings.left)
    d["right"] = _camera_to_dict(settings.right)
    return d


def settings_from_dict(d: dict) -> PreprocessSettings:
    defaults = PreprocessSettings()
    return PreprocessSettings(
        left=_camera_from_dict(d.get("left")),
        right=_camera_from_dict(d.get("right")),
        masks_for_calibration=bool(d.get("masks_for_calibration", defaults.masks_for_calibration)),
        masks_for_pose=bool(d.get("masks_for_pose", defaults.masks_for_pose)),
        roi_for_pose=bool(d.get("roi_for_pose", defaults.roi_for_pose)),
    )


def load_preprocess(project_dir: str | Path | None) -> PreprocessSettings:
    """Load ``<project_dir>/preprocess.json``; no-op defaults when absent.

    Raises ``ValueError`` for a malformed file (e.g. a hand-edited non-square ROI).
    """
    if not project_dir:
        return PreprocessSettings()
    path = Path(project_dir) / PREPROCESS_FILENAME
    if not path.is_file():
        return PreprocessSettings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return settings_from_dict(data)


def save_preprocess(project_dir: str | Path, settings: PreprocessSettings) -> Path:
    """Write *settings* to ``<project_dir>/preprocess.json`` and return the path."""
    path = Path(project_dir) / PREPROCESS_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings_to_dict(settings), indent=2), encoding="utf-8")
    return path
