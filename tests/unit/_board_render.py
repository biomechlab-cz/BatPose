"""Render ChArUco boards into synthetic pinhole views (for detection / placement tests)."""

from __future__ import annotations

import cv2
import numpy as np

from app.calib import placement as pl

W, H = 1280, 800
K = np.array([[1000.0, 0, W / 2], [0, 1000.0, H / 2], [0, 0, 1]])
D = np.zeros(5)
PPM = 2000  # board image pixels per metre


def board_image(cfg: dict) -> np.ndarray:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dictionary"]))
    board = cv2.aruco.CharucoBoard(
        (cfg["squares_x"], cfg["squares_y"]), cfg["square_size"], cfg["marker_size"], d
    )
    size = (
        int(cfg["squares_x"] * cfg["square_size"] * PPM),
        int(cfg["squares_y"] * cfg["square_size"] * PPM),
    )
    return board.generateImage(size, marginSize=0)


def render(img: np.ndarray, boards) -> np.ndarray:
    """Warp each (cfg, T_cam_board) board into *img* (pinhole, no distortion).

    ``T_cam_board`` uses the centred board frame of :func:`placement.board_centre`;
    the printed face is the board's -Z side.
    """
    for cfg, T in boards:
        if T[2, 3] <= 0:
            continue
        src = board_image(cfg)
        c = pl.board_centre(cfg)
        A = np.array([[1 / PPM, 0, -c[0]], [0, 1 / PPM, -c[1]], [0, 0, 1.0]])
        Hm = K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]]) @ A
        mask = cv2.warpPerspective(np.full(src.shape, 255, np.uint8), Hm, (W, H))
        warped = cv2.warpPerspective(src, Hm, (W, H))
        img[mask > 0] = warped[mask > 0]
    return img


def view(T_world_cam: np.ndarray, boards_world) -> np.ndarray:
    """BGR view from a camera at *T_world_cam* of (cfg, T_world_board) boards."""
    img = np.full((H, W), 110, np.uint8)
    T_cam_world = pl.inv_T(T_world_cam)
    img = render(img, [(cfg, T_cam_world @ T_wb) for cfg, T_wb in boards_world])
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
