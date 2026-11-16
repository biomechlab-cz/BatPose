"""Accumulating intrinsics frames per camera (library frame pool)."""

from __future__ import annotations

import numpy as np
import pytest

from app.calib.intrinsics import (
    clear_frame_pool,
    load_frame_pool,
    load_library_intrinsics,
    merge_with_pool,
    pool_summary,
    save_frame_pool,
)
from app.calib.stereo import load_calibration
from app.gui.workers import LiveCalibWorker
from tests.unit.test_intrinsics import D1, D2, IMG, K1, K2, _selections

SERIALS = {"left": "111", "right": "222"}
BOARD = {"type": "checkerboard", "cols": 7, "rows": 5, "square_size": 0.05}


def _dets(side="left", n=15):
    return [getattr(s, f"det_{side}") for s in _selections(K1, D1, K2, D2, n=n)]


def test_save_load_round_trip_and_clear(tmp_path):
    dets = _dets()
    save_frame_pool("111", dets, ["s1"] * len(dets), IMG, "standard", tmp_path)
    loaded, meta = load_frame_pool("111", tmp_path)
    assert len(loaded) == len(dets) and meta["image_size"] == IMG
    np.testing.assert_allclose(loaded[3].img_pts, dets[3].img_pts, atol=1e-4)
    np.testing.assert_array_equal(loaded[3].ids, dets[3].ids)
    assert pool_summary("111", tmp_path) == "15 frames from 1 session(s)"
    assert clear_frame_pool("111", tmp_path) and load_frame_pool("111", tmp_path) is None


def test_pool_is_capped(tmp_path):
    dets = _dets(n=30)
    save_frame_pool("111", dets, ["s"] * 30, IMG, "standard", tmp_path, max_frames=10)
    assert len(load_frame_pool("111", tmp_path)[0]) == 10


def test_merge_refuses_other_size_or_lens(tmp_path):
    dets = _dets()
    save_frame_pool("111", dets, ["s1"] * len(dets), IMG, "standard", tmp_path)
    merged, tags = merge_with_pool("111", dets[:3], IMG, "standard", tmp_path)
    assert len(merged) == 18 and tags.count("s1") == 15
    with pytest.raises(ValueError, match="1920"):
        merge_with_pool("111", dets, (1920, 1200), "standard", tmp_path)
    with pytest.raises(ValueError, match="fisheye"):
        merge_with_pool("111", dets, IMG, "fisheye", tmp_path)


def _live_calibrate(tmp_path, name):
    out = str(tmp_path / f"{name}.yml")
    sels = _selections(K1, D1, K2, D2, n=20)
    LiveCalibWorker(
        selections=sels,
        img_size=IMG,
        board_cfg=BOARD,
        output_path=out,
        lens_model=0,
        all_det_l=[s.det_left for s in sels],
        all_det_r=[s.det_right for s in sels],
        camera_serials=SERIALS,
        pool_serials=SERIALS,
    )._run()
    return out


def test_live_calibration_grows_pool_and_updates_library(tmp_path):
    # the conftest fixture points the library at a per-test temp folder
    _live_calibrate(tmp_path, "c1")
    first = len(load_frame_pool("111")[0])
    out = _live_calibrate(tmp_path, "c2")
    pool, meta = load_frame_pool("111")
    assert len(pool) == 2 * first and len(set(meta["sessions"])) >= 1

    lib = load_library_intrinsics("111", "222")
    np.testing.assert_allclose(lib["K1"], K1, rtol=1e-3, atol=0.5)
    np.testing.assert_allclose(lib["K2"], K2, rtol=1e-3, atol=0.5)
    calib = load_calibration(out)
    np.testing.assert_allclose(calib["K1"], lib["K1"])  # calibration and library agree


def test_offline_pipeline_adds_to_pool(tmp_path, monkeypatch):
    import app.calib.stereo as stereo

    sels = _selections(K1, D1, K2, D2, n=20)

    def fake_extract(video_left, video_right, detector, **kw):
        kw["all_det_l_out"].extend(s.det_left for s in sels)
        kw["all_det_r_out"].extend(s.det_right for s in sels)
        return list(sels)

    monkeypatch.setattr(stereo, "extract_calibration_frames", fake_extract)
    for name in ("o1", "o2"):
        stereo.run_calibration_pipeline(
            "l.avi", "r.avi", BOARD, str(tmp_path / f"{name}.yml"), pool_serials=SERIALS
        )
    assert len(load_frame_pool("222")[0]) == 40
    np.testing.assert_allclose(load_library_intrinsics("111", "222")["K2"], K2, rtol=1e-3, atol=0.5)
