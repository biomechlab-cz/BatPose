"""Locate a stereo recording's sidecar files from its two video paths.

A recording is ``<prefix>_left.avi`` + ``<prefix>_right.avi`` with sidecars
``<prefix>_timestamps.csv`` and ``<prefix>_sync.json``.  The prefix must be derived
robustly: the two paths often come from different places (a file dialog returns
``C:/a/b``, ``pathlib`` on Windows returns ``C:\\a\\b``), and a plain
``os.path.commonprefix`` over mixed separators collapses to ``C:`` — silently
losing the sidecars (and with them the camera-crop offsets).
"""

from __future__ import annotations

import os


def recording_prefix(video_left: str, video_right: str) -> str:
    """``<dir>/<name>`` such that the sidecars are ``<prefix>_timestamps.csv`` etc."""
    left = os.path.normpath(os.path.abspath(video_left))
    right = os.path.normpath(os.path.abspath(video_right))
    stem_l, _ = os.path.splitext(left)
    stem_r, _ = os.path.splitext(right)
    if stem_l.endswith("_left") and stem_r.endswith("_right"):
        base_l, base_r = stem_l[: -len("_left")], stem_r[: -len("_right")]
        if os.path.normcase(base_l) == os.path.normcase(base_r):
            return base_l
    return os.path.commonprefix([left, right]).rstrip("_")


def timestamps_path(video_left: str, video_right: str) -> str:
    return f"{recording_prefix(video_left, video_right)}_timestamps.csv"


def sync_summary_path(video_left: str, video_right: str) -> str:
    return f"{recording_prefix(video_left, video_right)}_sync.json"
