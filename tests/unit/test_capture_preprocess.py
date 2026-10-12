"""Unit tests for app.capture.preprocess (masks, square ROI fitting, project JSON)."""

import json

import numpy as np
import pytest

from app.capture.preprocess import (
    PREPROCESS_FILENAME,
    CameraPreprocess,
    PreprocessSettings,
    apply_masks,
    clamp_rect,
    fit_square_roi,
    load_preprocess,
    save_preprocess,
)


class TestApplyMasks:
    def test_fills_black_and_keeps_shape(self):
        frame = np.full((80, 120, 3), 200, dtype=np.uint8)
        out = apply_masks(frame, [(10, 20, 30, 15)])
        assert out.shape == frame.shape
        assert np.all(out[20:35, 10:40] == 0)
        assert out[0, 0, 0] == 200 and out[79, 119, 2] == 200

    def test_does_not_modify_input(self):
        frame = np.full((40, 40), 255, dtype=np.uint8)
        apply_masks(frame, [(0, 0, 10, 10)])
        assert np.all(frame == 255)

    def test_gray_frame(self):
        frame = np.full((40, 50), 9, dtype=np.uint8)
        out = apply_masks(frame, [(45, 35, 100, 100)])  # clipped at the corner
        assert out.shape == (40, 50)
        assert np.all(out[35:, 45:] == 0)
        assert out[34, 44] == 9

    def test_no_masks_returns_same_object(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        assert apply_masks(frame, ()) is frame

    def test_out_of_frame_mask_ignored(self):
        frame = np.full((20, 20), 7, dtype=np.uint8)
        out = apply_masks(frame, [(50, 50, 5, 5), (-10, -10, 5, 5)])
        assert np.all(out == 7)


class TestRects:
    def test_clamp_rect(self):
        assert clamp_rect((-5, -5, 20, 20), 100, 100) == (0, 0, 15, 15)
        assert clamp_rect((90, 90, 20, 20), 100, 100) == (90, 90, 10, 10)
        assert clamp_rect((200, 0, 5, 5), 100, 100) is None

    def test_fit_square_roi_inside_is_unchanged(self):
        assert fit_square_roi((10, 20, 300, 300), 1280, 720) == (10, 20, 300, 300)

    def test_fit_square_roi_shifts_not_shrinks(self):
        # Crosses the right / bottom edge → shifted back, still 400×400.
        assert fit_square_roi((1100, 500, 400, 400), 1280, 720) == (880, 320, 400, 400)
        # Crosses the left / top edge.
        assert fit_square_roi((-50, -30, 200, 200), 1280, 720) == (0, 0, 200, 200)

    def test_fit_square_roi_caps_side_to_short_edge(self):
        assert fit_square_roi((0, 0, 1000, 1000), 1280, 720) == (0, 0, 720, 720)


class TestConfig:
    def test_non_square_roi_rejected(self):
        with pytest.raises(ValueError, match="square"):
            CameraPreprocess(roi=(0, 0, 100, 50))

    def test_empty_roi_rejected(self):
        with pytest.raises(ValueError):
            CameraPreprocess(roi=(0, 0, 0, 0))

    def test_lists_are_normalised_to_tuples(self):
        cfg = CameraPreprocess(masks=[[1, 2, 3, 4]], roi=[5, 6, 7, 7])
        assert cfg.masks == ((1, 2, 3, 4),)
        assert cfg.roi == (5, 6, 7, 7)

    def test_flags_gate_what_consumers_see(self):
        cam = CameraPreprocess(masks=((0, 0, 5, 5),), roi=(0, 0, 10, 10))
        s = PreprocessSettings(
            left=cam, masks_for_calibration=False, masks_for_pose=True, roi_for_pose=False
        )
        assert s.calibration_masks("left") == ()
        assert s.pose_config("left") == CameraPreprocess(masks=cam.masks, roi=None)
        assert s.pose_config("right").is_noop


class TestProjectFile:
    def test_missing_file_gives_noop_defaults(self, tmp_path):
        s = load_preprocess(tmp_path)
        assert s.left.is_noop and s.right.is_noop
        assert load_preprocess(None) == PreprocessSettings()

    def test_round_trip(self, tmp_path):
        s = PreprocessSettings(
            left=CameraPreprocess(masks=((1, 2, 30, 40),), roi=(100, 50, 300, 300)),
            right=CameraPreprocess(masks=((0, 0, 10, 10), (5, 5, 5, 5))),
            masks_for_calibration=False,
        )
        path = save_preprocess(tmp_path, s)
        assert path.name == PREPROCESS_FILENAME
        assert load_preprocess(tmp_path) == s

    def test_hand_edited_non_square_roi_rejected(self, tmp_path):
        (tmp_path / PREPROCESS_FILENAME).write_text(
            json.dumps({"left": {"masks": [], "roi": [0, 0, 100, 90]}})
        )
        with pytest.raises(ValueError, match="square"):
            load_preprocess(tmp_path)

    def test_invalid_json_raises_value_error(self, tmp_path):
        (tmp_path / PREPROCESS_FILENAME).write_text("{not json")
        with pytest.raises(ValueError):
            load_preprocess(tmp_path)
