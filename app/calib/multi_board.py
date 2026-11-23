"""Detect several boards in one image, even when they share an ArUco dictionary.

Boards printed with OpenCV's defaults all number their markers from 0, so two
ChArUco boards with the same dictionary carry the same marker ids and a plain
detector mixes them up.  Here the markers are detected once, split into spatial
clusters (markers of one board sit next to each other), and each cluster is given
to the board whose *layout* (square counts) explains it: a cluster interpolated with
the wrong layout puts its chessboard corners in the wrong places, which a homography
fit exposes.  Boards with identical layouts cannot be told apart.
"""

from __future__ import annotations

import cv2
import numpy as np

from .board import BoardDetector, CharucoDetector, DetectionResult, make_detector

#: two markers belong to one cluster when their centres are closer than this many
#: marker sides (neighbouring ChArUco markers are ~1.9 sides apart)
LINK_FACTOR = 2.5


def _dictionary(cfg: dict) -> str | None:
    if cfg.get("type", "charuco") != "charuco":
        return None
    return cfg.get("dictionary", "DICT_4X4_50")


def identical_layout(a: dict | None, b: dict | None) -> bool:
    """Same dictionary and the same squares: indistinguishable in an image."""
    if not a or not b or _dictionary(a) is None or _dictionary(a) != _dictionary(b):
        return False
    return (int(a["squares_x"]), int(a["squares_y"])) in (
        (int(b["squares_x"]), int(b["squares_y"])),
        (int(b["squares_y"]), int(b["squares_x"])),
    )


def _clusters(corners: list[np.ndarray]) -> list[list[int]]:
    """Group markers whose centres are within LINK_FACTOR marker sides (union-find)."""
    n = len(corners)
    pts = [np.asarray(c, np.float64).reshape(4, 2) for c in corners]
    centres = np.array([p.mean(axis=0) for p in pts])
    sides = np.array([np.mean(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) for p in pts])
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(centres[i] - centres[j]) < LINK_FACTOR * max(sides[i], sides[j]):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _fit_rms(det: DetectionResult) -> float:
    """RMS (px) of a board-plane → image homography through the detected corners."""
    obj = np.asarray(det.obj_pts, np.float64)[:, :2]
    img = np.asarray(det.img_pts, np.float64)
    if len(obj) < 4:
        return float("inf")
    Hm, _ = cv2.findHomography(obj, img, 0)
    if Hm is None:
        return float("inf")
    proj = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))


def _accepted(det: DetectionResult | None) -> bool:
    if det is None or det.partial or len(det.img_pts) < 6:
        return False
    extent = float(np.ptp(np.asarray(det.img_pts), axis=0).max())
    return _fit_rms(det) < max(3.0, 0.02 * extent)


class MultiBoardDetector:
    """``detect(gray) -> [DetectionResult | None, …]``, one entry per board config."""

    def __init__(self, cfgs: list[dict]):
        self.cfgs = [dict(c) for c in cfgs]
        self.detectors: list[BoardDetector] = [make_detector(c) for c in self.cfgs]
        dicts = [_dictionary(c) for c in self.cfgs]
        #: dictionary → indices of the ChArUco boards that share it
        self._shared: dict[str, list[int]] = {}
        for i, d in enumerate(dicts):
            if d is not None and dicts.count(d) > 1:
                self._shared.setdefault(d, []).append(i)
        self._aruco: dict[str, cv2.aruco.ArucoDetector] = {}
        for d, idx in self._shared.items():
            det = self.detectors[idx[0]]
            assert isinstance(det, CharucoDetector)
            self._aruco[d] = cv2.aruco.ArucoDetector(det.aruco_dictionary, det.aruco_params)

    def detect(self, gray: np.ndarray) -> list[DetectionResult | None]:
        out: list[DetectionResult | None] = [None] * len(self.cfgs)
        shared = {i for idx in self._shared.values() for i in idx}
        for i, det in enumerate(self.detectors):
            if i not in shared:
                out[i] = det.detect(gray)
        for d, idx in self._shared.items():
            for i, res in self._detect_shared(gray, d, idx).items():
                out[i] = res
        return out

    def _detect_shared(self, gray, dictionary: str, idx: list[int]) -> dict:
        corners, ids, _rej = self._aruco[dictionary].detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return {}
        ids = np.asarray(ids).reshape(-1)
        corners = list(corners)
        owned: dict[int, list[int]] = {i: [] for i in idx}
        for group in _clusters(corners):
            if len(group) < 2:
                continue
            best, best_n = None, 0
            for i in idx:
                det = self.detectors[i]
                n_mk = det.n_markers
                use = [m for m in group if ids[m] < n_mk]
                if len(use) < 2:
                    continue
                res = det.detect_from_markers(gray, [corners[m] for m in use], ids[use])
                if _accepted(res) and len(res.img_pts) > best_n:
                    best, best_n = i, len(res.img_pts)
            if best is not None:
                owned[best].extend(m for m in group if ids[m] < self.detectors[best].n_markers)
        out = {}
        for i, members in owned.items():
            if len(members) >= 2:
                res = self.detectors[i].detect_from_markers(
                    gray, [corners[m] for m in members], ids[members]
                )
                out[i] = res if res is not None and not res.partial else None
        return out


class OneBoard(BoardDetector):
    """Adapter: one board of a :class:`MultiBoardDetector`, with the BoardDetector API."""

    def __init__(self, multi: MultiBoardDetector, index: int):
        self._multi = multi
        self._index = index

    def detect(self, gray: np.ndarray) -> DetectionResult | None:
        return self._multi.detect(gray)[self._index]

    @property
    def is_charuco(self) -> bool:
        """ChArUco ids are physical corners (estimate_world_frame's stereo path)."""
        return isinstance(self._multi.detectors[self._index], CharucoDetector)

    @property
    def board_cfg(self) -> dict:
        return self._multi.detectors[self._index].board_cfg

    @property
    def min_corners(self) -> int:
        return self._multi.detectors[self._index].min_corners
