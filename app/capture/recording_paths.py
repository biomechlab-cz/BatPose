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
import re
from datetime import datetime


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


# ── stereo pairs and recording names ────────────────────────────────────────


def sibling_video_path(path: str, from_side: str, to_side: str) -> str | None:
    """The matching stereo-pair video (``…_left.avi`` → ``…_right.avi``), or None.

    Replaces the first ``_<from_side>`` token in the file name (case-insensitive)
    and returns the path only if that file exists.
    """
    folder, name = os.path.split(path)
    token = f"_{from_side}"
    idx = name.lower().find(token)
    if idx == -1:
        return None
    sib = os.path.join(folder, name[:idx] + f"_{to_side}" + name[idx + len(token) :])
    return sib if os.path.isfile(sib) else None


def find_last_recording(folder: str | None) -> tuple[str, str] | None:
    """(left, right) of the newest ``*_left.avi`` in *folder* that has a right video."""
    if not folder or not os.path.isdir(folder):
        return None
    lefts = [os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith("_left.avi")]
    lefts.sort(key=os.path.getmtime, reverse=True)
    for left in lefts:
        right = left[: -len("_left.avi")] + "_right.avi"
        if os.path.isfile(right):
            return left, right
    return None


_UNSAFE = re.compile(r"[^A-Za-z0-9.-]+")


def safe_name_part(text: str) -> str:
    """*text* usable in a file name: runs of other characters become ``-``."""
    return _UNSAFE.sub("-", text.strip()).strip("-.")


def auto_prefix(subject_id: str = "", now: datetime | None = None) -> str:
    """Default recording prefix ``YYYYMMDD_HHMMSS[_<subject id>]``.

    Only the subject *ID* goes into file names; the name stays in metadata.
    """
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    sid = safe_name_part(subject_id or "")
    return f"{stamp}_{sid}" if sid else stamp
