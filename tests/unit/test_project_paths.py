"""Project folder defaults, recording names, stereo pairs, single-person backends."""

from __future__ import annotations

import inspect
import os
import time
from datetime import datetime

import numpy as np

from app.capture.recording_paths import (
    auto_prefix,
    find_last_recording,
    safe_name_part,
    sibling_video_path,
)
from app.gui.project_paths import ProjectPaths
from app.movesense.session import LogConfig


class TestAutoPrefix:
    NOW = datetime(2026, 11, 23, 14, 15, 2)

    def test_date_time_then_id(self):
        assert auto_prefix("S012", self.NOW) == "20261123_141502_S012"

    def test_no_id(self):
        assert auto_prefix("", self.NOW) == "20261123_141502"
        assert auto_prefix("  ", self.NOW) == "20261123_141502"

    def test_unsafe_characters(self):
        assert safe_name_part("a b/c\\d:e") == "a-b-c-d-e"
        assert auto_prefix("../x y", self.NOW) == "20261123_141502_x-y"


def _touch(path, age_s=0.0):
    with open(path, "wb") as fh:
        fh.write(b"x")
    t = time.time() - age_s
    os.utime(path, (t, t))


class TestPairs:
    def test_sibling(self, tmp_path):
        _touch(tmp_path / "rec_left.avi")
        _touch(tmp_path / "rec_right.avi")
        assert sibling_video_path(str(tmp_path / "rec_left.avi"), "left", "right") == str(
            tmp_path / "rec_right.avi"
        )
        assert sibling_video_path(str(tmp_path / "rec_LEFT.avi"), "left", "right")  # any case
        assert sibling_video_path(str(tmp_path / "other.avi"), "left", "right") is None

    def test_last_recording_needs_both_sides(self, tmp_path):
        assert find_last_recording(str(tmp_path / "missing")) is None
        _touch(tmp_path / "old_left.avi", 100)
        _touch(tmp_path / "old_right.avi", 100)
        _touch(tmp_path / "new_left.avi", 1)  # no right video
        assert find_last_recording(str(tmp_path)) == (
            str(tmp_path / "old_left.avi"),
            str(tmp_path / "old_right.avi"),
        )
        _touch(tmp_path / "new_right.avi", 1)
        assert find_last_recording(str(tmp_path))[0].endswith("new_left.avi")


class TestProjectPaths:
    def test_layout(self, tmp_path):
        p = ProjectPaths(str(tmp_path))
        assert p.capture == str(tmp_path / "capture")
        assert p.calibration == str(tmp_path / "calibration.yml")
        assert p.preprocess == str(tmp_path / "preprocess.json")
        assert p.export_path("a.csv") == str(tmp_path / "exports" / "a.csv")
        assert (tmp_path / "exports").is_dir()

    def test_no_project(self):
        p = ProjectPaths(None)
        assert p.capture == "capture" and p.start_dir("capture") == ""
        assert p.export_path("a.csv") == "a.csv"

    def test_contains(self, tmp_path):
        p = ProjectPaths(str(tmp_path / "proj"))
        assert p.contains(str(tmp_path / "proj" / "capture"))
        assert not p.contains(str(tmp_path / "other" / "capture"))
        assert not p.contains("")


class TestSinglePerson:
    def test_mediapipe_has_no_num_poses(self):
        from app.pose2d.mediapipe_backend import MediaPipeBackend

        assert "num_poses" not in inspect.signature(MediaPipeBackend.__init__).parameters

    def test_rtmpose_keeps_most_confident(self):
        from app.pose2d.rtmpose_backend import keep_most_confident

        kps = np.stack([np.zeros((17, 2)), np.ones((17, 2))]).astype(np.float32)
        conf = np.stack([np.full(17, 0.2), np.full(17, 0.9)]).astype(np.float32)
        k, c = keep_most_confident(kps, conf)
        assert k.shape == (1, 17, 2) and c.shape == (1, 17)
        assert k[0, 0, 0] == 1.0 and c[0, 0] == np.float32(0.9)

    def test_pose2d_cli_has_no_num_poses(self):
        from app.pose2d.__main__ import build_parser

        assert "--num-poses" not in build_parser().format_help()


class TestSensorWarnings:
    def test_datalogger_limits_only_for_onboard(self):
        cfg = LogConfig(ecg_hz=250)
        assert any("may drop samples" in w for w in cfg.warnings("onboard"))
        assert not any("may drop samples" in w for w in cfg.warnings("stream"))

    def test_stream_bandwidth_warning(self):
        low = LogConfig(ecg_hz=250, acc_hz=52, gyro_hz=52)
        assert not any("Bluetooth" in w for w in low.warnings("stream"))
        high = LogConfig(ecg_hz=500, acc_hz=208, gyro_hz=208, magn_hz=208)
        assert any("Bluetooth" in w for w in high.warnings("stream"))
