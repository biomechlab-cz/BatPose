"""MultiBoardDetector: two ChArUco boards with the same dictionary in one view."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.calib import placement as pl
from app.calib.multi_board import MultiBoardDetector, OneBoard, identical_layout
from tests.unit._board_render import D, K, view
from tests.unit.test_placement_live import CAM_L, CAM_R, ORIGIN, ORIGIN_W, REF_SAME, REF_W


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


@pytest.mark.parametrize("cam", [CAM_L, CAM_R])
def test_same_dictionary_boards_told_apart(cam):
    multi = MultiBoardDetector([ORIGIN, REF_SAME])
    det_o, det_r = multi.detect(_gray(view(cam, [(ORIGIN, ORIGIN_W), (REF_SAME, REF_W)])))
    assert det_o is not None and det_r is not None
    T_cam_world = pl.inv_T(cam)
    for det, cfg, T_wb in ((det_o, ORIGIN, ORIGIN_W), (det_r, REF_SAME, REF_W)):
        bp = pl.board_pose(det, cfg, K, D)
        assert bp is not None
        truth = T_cam_world @ T_wb
        assert np.linalg.norm(bp.T_cam_board[:3, 3] - truth[:3, 3]) < 0.01


def test_one_board_in_view():
    multi = MultiBoardDetector([ORIGIN, REF_SAME])
    det_o, det_r = multi.detect(_gray(view(CAM_L, [(REF_SAME, REF_W)])))
    assert det_o is None and det_r is not None
    det_o, det_r = multi.detect(_gray(view(CAM_L, [(ORIGIN, ORIGIN_W)])))
    assert det_o is not None and det_r is None
    assert OneBoard(multi, 0).detect(_gray(view(CAM_L, [(ORIGIN, ORIGIN_W)]))) is not None


def test_different_dictionaries_use_plain_detection():
    ref = dict(REF_SAME, dictionary="DICT_5X5_100")
    multi = MultiBoardDetector([ORIGIN, ref])
    assert not multi._shared
    det_o, det_r = multi.detect(_gray(view(CAM_L, [(ORIGIN, ORIGIN_W), (ref, REF_W)])))
    assert det_o is not None and det_r is not None


def test_identical_layout():
    assert identical_layout(ORIGIN, dict(ORIGIN, square_size=0.05, marker_size=0.04))
    assert identical_layout(ORIGIN, dict(ORIGIN, squares_x=5, squares_y=7))
    assert not identical_layout(ORIGIN, REF_SAME)
    assert not identical_layout(ORIGIN, dict(ORIGIN, dictionary="DICT_5X5_100"))
    assert pl.board_conflict(ORIGIN, REF_SAME) == "same_dictionary"
    assert pl.board_conflict(ORIGIN, dict(ORIGIN)) == "identical"
    assert pl.board_conflict(ORIGIN, dict(REF_SAME, dictionary="DICT_5X5_100")) == ""
    assert pl.board_conflict(ORIGIN, None) == ""
