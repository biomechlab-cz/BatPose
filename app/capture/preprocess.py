"""Per-camera frame preprocessing: black-out masks and a square MediaPipe ROI.

All rectangles are ``(x, y, w, h)`` in **full-frame pixels**.  Nothing here changes
the frame size, so calibration intrinsics, ``pose2d_*.npz`` keypoints and
triangulation keep working in the original pixel grid:

- masks fill pixels with black in place (frame size unchanged);
- the ROI is only ever a temporary view handed to the pose backend — the caller
  adds the ROI origin back to the keypoints (see ``app.pose2d.roi.ROIBackend``).

The ROI must be square: MediaPipe's detector and landmark models take square
inputs and letterbox anything else, wasting input resolution on padding.

A **sensor ROI** is different: it is a camera-side crop (any rectangle) that cuts
USB bandwidth and raises the maximum frame rate.  Frames captured with it are
smaller, so their pixel (0, 0) is the sensor pixel ``(offset_x, offset_y)``; the
helpers :meth:`CameraPreprocess.shifted` and :func:`to_full_sensor` translate
between the cropped frame and full-sensor coordinates.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

Rect = tuple[int, int, int, int]

PREPROCESS_FILENAME = "preprocess.json"

#: Smallest camera crop side (px): MediaPipe's pose landmark model takes 256×256
#: input, so a smaller crop would only be upscaled (no detail gained).
MEDIAPIPE_MIN_PX = 256


def _as_rect(value: object) -> Rect:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"rectangle must be [x, y, w, h], got {value!r}")
    x, y, w, h = (int(v) for v in value)
    return (x, y, w, h)


@dataclass(frozen=True)
class CameraPreprocess:
    """Masks, optional square MediaPipe ROI and optional sensor ROI for one camera.

    All rectangles are in full-sensor pixels.  ``is_noop`` concerns detection
    only (masks / MediaPipe ROI); the sensor ROI is applied by the camera.
    """

    masks: tuple[Rect, ...] = ()
    roi: Rect | None = None
    sensor_roi: Rect | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "masks", tuple(_as_rect(m) for m in self.masks))
        if self.roi is not None:
            roi = _as_rect(self.roi)
            if roi[2] <= 0 or roi[2] != roi[3]:
                raise ValueError(f"ROI must be a non-empty square, got {roi!r}")
            object.__setattr__(self, "roi", roi)
        if self.sensor_roi is not None:
            sroi = _as_rect(self.sensor_roi)
            if sroi[0] < 0 or sroi[1] < 0:
                raise ValueError(f"sensor ROI offset must be ≥ 0, got {sroi!r}")
            if sroi[2] < MEDIAPIPE_MIN_PX or sroi[3] < MEDIAPIPE_MIN_PX:
                raise ValueError(
                    f"camera crop must be at least {MEDIAPIPE_MIN_PX}×{MEDIAPIPE_MIN_PX} px "
                    f"(MediaPipe's input size), got {sroi[2]}×{sroi[3]}"
                )
            object.__setattr__(self, "sensor_roi", sroi)

    @property
    def is_noop(self) -> bool:
        return not self.masks and self.roi is None

    def shifted(self, dx: int, dy: int, width: int, height: int) -> CameraPreprocess:
        """Masks / MediaPipe ROI translated by (dx, dy) into a *width*×*height* frame.

        Used for frames captured with a sensor ROI at offset (ox, oy): call with
        ``dx=-ox, dy=-oy``.  Masks are clipped to the frame (dropped if outside);
        the square ROI is fitted inside the frame, or dropped if it lies outside.
        The sensor ROI is not carried over (it describes the frame itself).
        """
        masks = []
        for x, y, w, h in self.masks:
            r = clamp_rect((x + dx, y + dy, w, h), width, height)
            if r is not None:
                masks.append(r)
        roi = None
        if self.roi is not None:
            x, y, side, _ = self.roi
            if clamp_rect((x + dx, y + dy, side, side), width, height) is not None:
                roi = fit_square_roi((x + dx, y + dy, side, side), width, height)
        return CameraPreprocess(masks=tuple(masks), roi=roi)


def translated(config: CameraPreprocess, dx: int, dy: int) -> CameraPreprocess:
    """*config*'s masks / ROI moved by (dx, dy), without clipping (e.g. video → sensor px)."""
    masks = tuple((x + dx, y + dy, w, h) for x, y, w, h in config.masks)
    roi = None
    if config.roi is not None:
        x, y, w, h = config.roi
        roi = (x + dx, y + dy, w, h)
    return CameraPreprocess(masks=masks, roi=roi)


def describe_pose_input(
    configured: CameraPreprocess | None,
    used: CameraPreprocess | None,
    crop: tuple[int, int, int, int] | None = None,
) -> tuple[str, str | None]:
    """(what MediaPipe gets, warning or None) for one camera, for the run log.

    *configured* is in sensor pixels, *used* in the video's pixels (after the camera
    *crop* shift).  The warning says when the ROI had to be moved, shrunk or dropped.
    """
    ox, oy = (crop[0], crop[1]) if crop is not None else (0, 0)
    used = used or CameraPreprocess()
    parts = []
    if used.roi is not None:
        x, y, side, _ = used.roi
        where = f"({x},{y})" + (f" = sensor ({x + ox},{y + oy})" if crop is not None else "")
        parts.append(f"ROI {side}x{side} at {where}")
    else:
        parts.append("full frame (no ROI)")
    if used.masks:
        parts.append(f"{len(used.masks)} mask(s)")
    warning = None
    if configured is not None and configured.roi is not None:
        cx, cy, cs, _ = configured.roi
        if used.roi is None:
            warning = (
                f"MediaPipe ROI {cs}x{cs} at ({cx},{cy}) lies outside the camera crop: not used"
            )
        elif used.roi != (cx - ox, cy - oy, cs, cs):
            warning = (
                f"MediaPipe ROI {cs}x{cs} at ({cx},{cy}) did not fit the camera crop: "
                f"moved / shrunk to {used.roi[2]}x{used.roi[2]}"
            )
    return "MediaPipe input: " + ", ".join(parts), warning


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


def to_full_sensor(kps: np.ndarray, conf: np.ndarray, offset: tuple[int, int] | None) -> np.ndarray:
    """Keypoints ``[..., 2]`` from a cropped frame → full-sensor pixels.

    Adds *offset* = (x, y) only where ``conf > 0``, so zero-padded people and
    rejected joints stay at 0.  Returns a new float32 array.
    """
    out = np.array(kps, dtype=np.float32, copy=True)
    if offset is None or (offset[0] == 0 and offset[1] == 0):
        return out
    valid = np.asarray(conf) > 0
    out[valid] += np.array(offset, dtype=np.float32)
    return out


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
        "sensor_roi": list(cam.sensor_roi) if cam.sensor_roi is not None else None,
    }


def _camera_from_dict(d: object) -> CameraPreprocess:
    if not isinstance(d, dict):
        return CameraPreprocess()
    return CameraPreprocess(
        masks=tuple(d.get("masks") or ()), roi=d.get("roi"), sensor_roi=d.get("sensor_roi")
    )


def settings_to_dict(settings: PreprocessSettings) -> dict:
    d = asdict(settings)
    d["left"] = _camera_to_dict(settings.left)
    d["right"] = _camera_to_dict(settings.right)
    # Marks the rectangles as full-sensor pixels.  Files written before this key
    # existed may hold rectangles drawn on a camera-cropped video (crop pixels).
    d["coords"] = "sensor"
    return d


def preprocess_needs_review(project_dir: str | Path | None) -> bool:
    """True for a preprocess.json from before sensor coordinates were guaranteed.

    Such a file may hold masks / a MediaPipe ROI drawn on a camera-cropped video,
    i.e. in crop pixels, which are now read as sensor pixels (wrong position).
    Only files that actually contain masks or a MediaPipe ROI need review.
    """
    if not project_dir:
        return False
    path = Path(project_dir) / PREPROCESS_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("coords") == "sensor":
        return False
    for side in ("left", "right"):
        cam = data.get(side) or {}
        if cam.get("masks") or cam.get("roi"):
            return True
    return False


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
