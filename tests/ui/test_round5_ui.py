"""Round-5 GUI feedback: record button look, analysis legend, export with sensor data,
the Preprocessing MediaPipe test, and the camera placement guide."""

from __future__ import annotations

import csv
from concurrent.futures import Future

import numpy as np
import pytest

from app.calib import placement as pl
from app.capture.preprocess import CameraPreprocess
from app.gui.analysis_tab import AnalysisTab
from app.gui.capture_tab import CaptureTab
from app.gui.preprocess_tab import _CameraPanel, _TestPoseWorker


@pytest.fixture
def capture(qtbot):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    yield tab


def test_record_and_mode_buttons_not_sunken(capture):
    assert ":checked" in capture._record_btn.styleSheet()
    for b in (capture._calib_mode_btn, capture._pose_mode_btn, capture._place_mode_btn):
        assert ":checked" in b.styleSheet()


# ── Analysis: legend + export ───────────────────────────────────────────────


@pytest.fixture
def analysis_with_sensor(qtbot, tmp_path):
    from tests.ui.test_biomech_scenarios import _make_standing_pose3d
    from tests.unit.test_movesense_data import recorded_session, write_recording_sidecars

    prefix = str(tmp_path / "rec")
    write_recording_sidecars(prefix, n=30, fps=50.0)
    recorded_session(prefix, 0.5)
    tab = AnalysisTab()
    qtbot.addWidget(tab)
    tab.show()
    tab.load_pose3d(_make_standing_pose3d(tmp_path, T=30, fps=50.0))
    tab._ask_sensor_file = lambda: f"{prefix}_movesense.json"
    tab._on_browse_sensor()
    return tab


def test_legend_lists_checked_angles_and_overlays(analysis_with_sensor):
    tab = analysis_with_sensor
    tab._set_all_angles(True)
    for kind, cb in tab._overlay_checks.items():
        cb.setChecked(kind in ("acc", "gyro"))
    labels = tab.legend_labels
    assert len(labels) == len(tab._angle_checks) + 2
    assert tab._legend.columnCount >= 2  # many entries → several columns
    tab._angle_checks[0].setChecked(False)
    assert tab._angle_checks[0].text() not in tab.legend_labels
    assert "|Gyro| (°/s)" in tab.legend_labels


def test_export_checked_angles_with_sensor_columns(analysis_with_sensor, tmp_path):
    tab = analysis_with_sensor
    tab._set_all_angles(False)
    tab._angle_checks[1].setChecked(True)
    for kind, cb in tab._overlay_checks.items():
        cb.setChecked(kind in ("acc", "gyro"))
    out = tmp_path / "exp.csv"
    tab._write_export(str(out), 5, 14)
    rows = list(csv.reader(out.open(encoding="utf-8")))
    assert rows[0] == [
        "frame",
        "time_s",
        "person",
        tab._angle_checks[1].text(),
        "acc_norm_m_s2",
        "gyro_norm_deg_s",
    ]
    assert rows[1][0] == "5" and len(rows) == 11  # segment keeps the frame numbers
    acc = [float(r[4]) for r in rows[1:] if r[4]]
    assert acc and all(5.0 < a < 15.0 for a in acc)  # |acc| ≈ g
    tab._set_all_angles(False)
    for cb in tab._overlay_checks.values():
        cb.setChecked(False)
    with pytest.raises(ValueError):
        tab._write_export(str(tmp_path / "none.csv"), 0, 5)


# ── Preprocessing: Test MediaPipe = the real input + comparison ─────────────


def test_pose_test_input_honours_flags_and_crop(qtbot):
    panel = _CameraPanel("left")
    qtbot.addWidget(panel)
    panel._config = CameraPreprocess(masks=((0, 0, 10, 10),), roi=(400, 300, 600, 600))
    panel._frame = np.zeros((1200, 1920, 3), np.uint8)
    panel.pose_flags_provider = lambda: (True, False)  # ROI → MediaPipe unticked
    frame, cfg, off = panel.pose_test_input()
    assert cfg.roi is None and cfg.masks and off == (0, 0)
    # cropped recording: the cropped frame, the ROI shifted (and fitted) into it
    panel.pose_flags_provider = lambda: (True, True)
    panel._video_crop = (0, 300, 1920, 600)
    panel._raw_frame = np.zeros((600, 1920, 3), np.uint8)
    frame, cfg, off = panel.pose_test_input()
    assert frame.shape[:2] == (600, 1920) and off == (0, 300)
    assert cfg.roi == (400, 0, 600, 600)


class _FakeBackend:
    name = "fake"

    def __init__(self):
        self.shapes = []

    def detect(self, bgr):
        self.shapes.append(bgr.shape[:2])
        conf = np.full((1, 17), 0.9 if bgr.shape[0] < 1000 else 0.4, np.float32)
        return np.full((1, 17, 2), 10.0, np.float32), conf

    def close(self):
        pass


def test_test_worker_compares_roi_with_full_frame(qtbot):
    fake = _FakeBackend()
    w = _TestPoseWorker(
        np.zeros((1200, 1920, 3), np.uint8),
        CameraPreprocess(roi=(360, 300, 600, 600)),
        offset=(0, 0),
        backend_factory=lambda: fake,
    )
    res = w._run()
    assert fake.shapes == [(600, 600), (1200, 1920)]  # ROI crop, then the full frame
    assert res["roi"][0][0, 0, 0] == pytest.approx(370.0)  # ROI offset added back
    text = _CameraPanel.test_summary(res)
    assert "17/17 joints, mean conf 0.90" in text and "full frame: 0/17, 0.40" in text


# ── Camera placement guide ──────────────────────────────────────────────────


class _SyncPool:
    def submit(self, fn, *args):
        f = Future()
        f.set_result(fn(*args))
        return f


def _placement_views(moved_left=None):
    from tests.unit import test_placement_live as t

    boards = [(t.ORIGIN, t.ORIGIN_W)]
    cam_l = t.CAM_L if moved_left is None else moved_left
    return t._view(cam_l, boards), t._view(t.CAM_R, boards)


@pytest.fixture
def placement(capture, tmp_path, monkeypatch):
    from tests.unit import test_placement_live as t

    calib_path = tmp_path / "calibration.yml"
    calib_path.write_text("stub")
    calib = t._calib()
    calib["world_frame"]["board_cfg"] = t.ORIGIN
    monkeypatch.setattr("app.calib.stereo.load_calibration", lambda _p: calib)
    capture.set_project_dir(str(tmp_path))
    capture._place_mode_btn.setEnabled(True)
    capture._calib_mode_btn.setChecked(True)  # another mode was open
    capture._calib_panel.setVisible(True)
    capture._on_place_mode_clicked(True)
    return capture


def test_placement_mode_opens_exclusive_with_bypass(placement):
    cap = placement
    panel = cap._placement_panel
    assert not panel.isHidden() and cap._place_mode_btn.isChecked()
    assert not cap._calib_mode_btn.isChecked() and cap._calib_panel.isHidden()
    assert "placement" in cap._bypass_reasons
    assert panel.tracker is not None, panel._status.text()
    assert "world frame" in panel._origin_label.text()
    cap._on_pose_mode_clicked(True)  # opening Live Pose closes it
    assert panel.isHidden() and "placement" not in cap._bypass_reasons


def test_placement_guidance_and_save(placement, tmp_path):
    from tests.unit import test_placement_live as t

    panel = placement._placement_panel
    pool = _SyncPool()
    fl, fr = _placement_views()
    panel.on_frame(fl, fr, pool)  # submit
    panel._last_submit = 0.0
    out_l, _out_r = panel.on_frame(fl, fr, pool)  # collect (+ resubmit)
    assert "in place" in panel._side_labels["left"].text()
    assert "Right vs left" in panel._stereo_label.text()
    assert out_l is not fl and out_l.shape == fl.shape  # overlay drawn on a copy

    moved = t.CAM_L @ pl.make_T(np.eye(3), [-0.06, 0.0, 0.0])
    fl2, fr2 = _placement_views(moved)
    for _ in range(2):
        panel._last_submit = 0.0
        panel.on_frame(fl2, fr2, pool)
    assert "right" in panel._side_labels["left"].text()

    saved = tmp_path / "placement.yml"
    panel._ask_save_path = lambda: str(saved)
    panel._on_save()
    for _ in range(12):
        panel._last_submit = 0.0
        panel.on_frame(fl, fr, pool)
        if saved.exists():
            break
    data = pl.load_placement(saved)
    assert np.linalg.norm(data["T_world_cam1"][:3, 3] - t.CAM_L[:3, 3]) < 0.01
    assert data["origin_board_cfg"]["squares_x"] == 7


def test_placement_look_at_target_and_use_current(placement):
    from app.gui.placement_panel import TARGET_LOOK_AT

    panel = placement._placement_panel
    pool = _SyncPool()
    fl, fr = _placement_views()
    panel._target_combo.setCurrentIndex(TARGET_LOOK_AT)
    panel._aim_spin.setValue(0.0)
    for _ in range(2):
        panel._last_submit = 0.0
        panel.on_frame(fl, fr, pool)
    panel._on_use_current()  # target = where the cameras are now
    az, el, d = (sp.value() for sp in panel._look_spins["left"])
    assert az == pytest.approx(-115, abs=1) and el == pytest.approx(40, abs=1)
    assert d == pytest.approx(1.6, abs=0.02)
    for _ in range(2):
        panel._last_submit = 0.0
        panel.on_frame(fl, fr, pool)
    assert "in place" in panel._side_labels["left"].text()


def test_placement_without_calibration_explains(capture):
    capture._place_mode_btn.setEnabled(True)
    capture._on_place_mode_clicked(True)
    panel = capture._placement_panel
    assert panel.tracker is None
    assert "calibration" in panel._status.text().lower()
    frame = np.zeros((100, 100, 3), np.uint8)
    assert panel.on_frame(frame, frame, _SyncPool())[0] is frame


def test_same_dictionary_reference_board_is_used(placement):
    from tests.unit import test_placement_live as t

    panel = placement._placement_panel
    panel._ref_board.set_board_cfg(t.REF_SAME)
    panel._ref_check.setChecked(True)
    assert panel.tracker is not None and panel.tracker.ref_cfg is not None
    assert panel.tracker.conflict == "same_dictionary"
    assert "layout" in panel._status.text()
    panel._ref_board.set_board_cfg(dict(t.ORIGIN, square_size=0.05, marker_size=0.04))
    assert panel.tracker.ref_cfg is None and "cannot tell" in panel._status.text()


def test_readout_tables_fill_per_visible_board(placement):
    from tests.unit import test_placement_live as t

    panel = placement._placement_panel
    panel._ref_board.set_board_cfg(t.REF_SAME)
    panel._ref_check.setChecked(True)
    pool = _SyncPool()
    origin_only = [(t.ORIGIN, t.ORIGIN_W)]
    fl, fr = t._view(t.CAM_L, origin_only), t._view(t.CAM_R, origin_only)
    for _ in range(2):
        panel._last_submit = 0.0
        panel.on_frame(fl, fr, pool)
    org, ref = panel._ro_tables["origin"], panel._ro_tables["ref"]
    assert float(org.item(0, 2).text()) == pytest.approx(1.6, abs=0.02)  # distance
    assert float(org.item(0, 1).text()) == pytest.approx(40, abs=0.5)  # elevation
    assert ref.item(0, 2).text() == "—" and ref.item(1, 2).text() == "—"
    assert not panel._ro_boxes["ref"].isHidden()


def test_set_origin_here_saves_world_frame(placement, monkeypatch):
    from tests.unit import test_placement_live as t

    cap = placement
    panel = cap._placement_panel
    saved, emitted = [], []
    monkeypatch.setattr(
        "app.calib.stereo.update_world_frame", lambda path, wf: saved.append((path, wf))
    )
    cap.calibration_saved.connect(emitted.append)
    panel._confirm_set_origin = lambda: True
    panel._on_set_origin()
    assert not panel._set_origin_btn.isEnabled()
    pool = _SyncPool()
    boards = [(t.ORIGIN, t.ORIGIN_W)]
    fl, fr = t._view(t.CAM_L, boards), t._view(t.CAM_R, boards)
    for _ in range(panel.COORDSYS_FRAMES + 1):
        panel.on_frame(fl, fr, pool)
    assert saved, panel._status.text()
    path, wf = saved[0]
    assert path == panel._calib_path and wf["board_cfg"]["squares_x"] == 7
    T_w_c1 = pl.make_T(np.array(wf["R"]), np.array(wf["t"]))
    assert np.linalg.norm(T_w_c1[:3, 3] - t.CAM_L[:3, 3]) < 0.01  # origin = board centre
    assert emitted == [path] and panel._set_origin_btn.isEnabled()
    assert "Origin set" in panel._status.text()
