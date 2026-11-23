"""Read a recording's timestamp sidecar for downstream processing.

Recordings made with gap-aware capture (sidecar format v2) mark every slot where a
camera had no frame (``valid_left`` / ``valid_right`` = 0).  Those frames are black
placeholders kept only for index alignment, so pose estimation must ignore them.
Older recordings (v1) have no validity columns and are processed as before.
"""

from __future__ import annotations

import os

import numpy as np

from .verify_recording import _timestamps_path, read_sidecar


def sidecar_path(video_left: str, video_right: str) -> str:
    """'<prefix>_timestamps.csv' for a '<prefix>_left.avi' / '<prefix>_right.avi' pair."""
    return _timestamps_path(video_left, video_right)


def load_sync_log(video_left: str, video_right: str) -> list[dict] | None:
    """Sidecar rows for a gap-aware (v2) recording, or None (absent / old format)."""
    path = sidecar_path(video_left, video_right)
    if not os.path.isfile(path):
        return None
    rows = read_sidecar(path)
    if not rows or rows[0].get("valid_left") is None:
        return None
    return rows


def invalid_frames(rows: list[dict] | None, side: str) -> np.ndarray:
    """Frame indices where *side* ('left' / 'right') has no real image."""
    if not rows:
        return np.zeros(0, dtype=np.int64)
    key = f"valid_{side}"
    return np.array([i for i, r in enumerate(rows) if r.get(key) is False], dtype=np.int64)


def mask_invalid(conf: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    """Zero the confidence ``conf[T, P, J]`` of placeholder frames (in place; returns it)."""
    idx = invalid[invalid < conf.shape[0]]
    if idx.size:
        conf[idx] = 0.0
    return conf


def recording_info_path(video_left: str, video_right: str) -> str:
    """'<prefix>_sync.json' for a '<prefix>_left.avi' / '<prefix>_right.avi' pair."""
    from .recording_paths import sync_summary_path

    return sync_summary_path(video_left, video_right)


def load_recording_info(video_left: str, video_right: str) -> dict | None:
    """The recording's ``<prefix>_sync.json`` summary, or None if absent / unreadable."""
    import json

    path = recording_info_path(video_left, video_right)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def sensor_roi(info: dict | None, side: str) -> tuple[int, int, int, int] | None:
    """The camera-side crop ``(x, y, w, h)`` a recording was made with, or None."""
    roi = (info or {}).get(f"sensor_roi_{side}")
    if not roi or len(roi) != 4:
        return None
    roi = tuple(int(v) for v in roi)
    if roi[2] <= 0 or roi[3] <= 0:
        return None  # unknown size (sensor size could not be read): treat as no crop
    return roi


def recording_info_for_video(video: str) -> tuple[dict | None, str | None]:
    """``(info, side)`` for one video of a ``<prefix>_left/_right`` pair, else (None, None)."""
    stem, ext = os.path.splitext(video)
    for side, other in (("left", "right"), ("right", "left")):
        if stem.endswith(f"_{side}"):
            sibling = f"{stem[: -len(side)]}{other}{ext}"
            pair = (video, sibling) if side == "left" else (sibling, video)
            return load_recording_info(*pair), side
    return None, None
