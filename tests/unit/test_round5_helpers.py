"""Round-5 helpers: sensor sampling at frame times, CSV extra columns, ROI run log,
zero-size crop."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from app.biomech.export import angles_to_csv
from app.capture.preprocess import CameraPreprocess, describe_pose_input, translated
from app.capture.sync_log import sensor_roi
from app.movesense.stats import sample_at


def test_sample_at_interpolates_and_blanks_gaps():
    x = np.array([0.0, 0.1, 0.2, 0.3, 1.0, 1.1])  # 0.3 → 1.0 is a gap
    y = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0])
    v = sample_at(x, y, np.array([-0.1, 0.05, 0.25, 0.6, 1.05, 2.0]))
    assert np.isnan(v[0]) and np.isnan(v[3]) and np.isnan(v[5])
    assert v[1] == pytest.approx(0.5) and v[2] == pytest.approx(2.5) and v[4] == pytest.approx(10.5)
    assert np.all(np.isnan(sample_at(np.array([1.0]), np.array([2.0]), np.array([1.0]))))


def test_angles_to_csv_extra_and_offset(tmp_path):
    angles = np.array([[[1.0, np.nan]], [[2.0, 3.0]]])
    out = tmp_path / "a.csv"
    angles_to_csv(
        str(out),
        angles,
        fps=10.0,
        angle_names=["A", "B"],
        extra={"HR_bpm": np.array([60.0, np.nan])},
        frame_offset=7,
    )
    rows = list(csv.reader(out.open(encoding="utf-8")))
    assert rows[0] == ["frame", "time_s", "person", "A", "B", "HR_bpm"]
    assert rows[1] == ["7", "0.700000", "0", "1.0000", "", "60.0000"]
    assert rows[2][-1] == ""
    with pytest.raises(ValueError):
        angles_to_csv(str(out), angles, fps=10.0, angle_names=["A", "B"], extra={"x": [1.0]})


def test_describe_pose_input():
    cfg = CameraPreprocess(roi=(360, 300, 600, 600))
    info, warn = describe_pose_input(cfg, cfg)
    assert "ROI 600x600 at (360,300)" in info and warn is None
    crop = (0, 300, 1920, 600)
    used = cfg.shifted(-0, -300, 1920, 600)
    info, warn = describe_pose_input(cfg, used, crop)
    assert "sensor (360,300)" in info and warn is None
    outside = CameraPreprocess(roi=(0, 0, 200, 200))
    used = outside.shifted(0, -300, 1920, 600)
    info, warn = describe_pose_input(outside, used, crop)
    assert "full frame" in info and "outside the camera crop" in warn
    big = CameraPreprocess(roi=(0, 200, 1000, 1000))
    info, warn = describe_pose_input(big, big.shifted(0, -300, 1920, 600), crop)
    assert "moved / shrunk to 600x600" in warn
    assert translated(CameraPreprocess(roi=(1, 2, 5, 5)), 10, 20).roi == (11, 22, 5, 5)


def test_zero_size_crop_is_no_crop():
    assert sensor_roi({"sensor_roi_left": [0, 0, 0, 0]}, "left") is None
    assert sensor_roi({"sensor_roi_left": [0, 8, 1920, 600]}, "left") == (0, 8, 1920, 600)
