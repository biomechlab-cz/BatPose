"""Board library widget, reusable intrinsics and origin board in the Calibration / Capture tabs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from app.calib.board import ChessboardDetector
from app.calib.intrinsics import save_intrinsics
from app.calib.stereo import load_calibration, save_calibration
from app.gui import board_widget
from app.gui.board_widget import BoardConfigWidget
from app.gui.calib_tab import CalibTab
from app.gui.capture_tab import CaptureTab
from app.gui.workers import LiveCalibWorker
from tests.unit.test_intrinsics import D1, D2, IMG, K1, K2, R_TRUE, T_TRUE, _selections

CHESS = {"type": "checkerboard", "cols": 7, "rows": 5, "square_size": 0.05}


class _FakeWorker(QObject):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)
    frame_ready = Signal(object)
    captured: dict = {}

    def __init__(self, **kwargs):
        super().__init__()
        type(self).captured = kwargs

    def start(self):
        pass


def _intrinsics_file(tmp_path, lens_model="standard", D1_=D1, D2_=D2):
    calib = {"lens_model": lens_model, "image_size": IMG, "K1": K1, "D1": D1_, "K2": K2, "D2": D2_}
    return str(save_intrinsics(tmp_path / "intrinsics.yml", calib))


def _full_calibration(tmp_path) -> str:
    path = str(tmp_path / "calibration.yml")
    calib = {
        "lens_model": "standard",
        "image_size": IMG,
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R_TRUE,
        "T": T_TRUE,
        "E": np.zeros((3, 3)),
        "F": np.zeros((3, 3)),
        "rms": 0.3,
        "n_frames": 20,
    }
    save_calibration(
        calib,
        {
            "type": "charuco",
            "squares_x": 5,
            "squares_y": 7,
            "square_size": 0.04,
            "marker_size": 0.024,
        },
        path,
    )
    return path


# ── Board library widget ───────────────────────────────────────────────────


def test_board_widget_library_round_trip(qtbot, tmp_path):
    board_widget.set_library_dir(tmp_path / "lib")
    w = BoardConfigWidget("Board")
    qtbot.addWidget(w)
    w.set_board_cfg(CHESS)
    w.save_to(tmp_path / "lib" / "floor.yml", "Floor checkerboard")
    assert w._library_combo.currentText() == "Floor checkerboard"

    w.set_board_cfg({**CHESS, "cols": 9})
    assert w._library_combo.currentText() == "Custom"

    with qtbot.waitSignal(w.changed):
        w._on_library_selected(w._library_combo.findText("Floor checkerboard"))
    assert w.board_cfg() == CHESS


def test_board_widget_remembers_last_board(qtbot):
    a = BoardConfigWidget("Board", settings_key="test/last_board")
    qtbot.addWidget(a)
    a.set_board_cfg(CHESS)
    b = BoardConfigWidget("Board", settings_key="test/last_board")
    qtbot.addWidget(b)
    assert b.board_cfg() == CHESS


# ── Calibration tab: reuse intrinsics ─────────────────────────────────────


def test_calib_tab_reuse_intrinsics_locks_lens_and_reaches_worker(qtbot, tmp_path, monkeypatch):
    tab = CalibTab()
    qtbot.addWidget(tab)
    monkeypatch.setattr("app.gui.calib_tab.CalibWorker", _FakeWorker)
    left, right = tmp_path / "l.avi", tmp_path / "r.avi"
    left.write_bytes(b"x")
    right.write_bytes(b"x")
    tab._left_edit.setText(str(left))
    tab._right_edit.setText(str(right))

    tab._intrinsics.set_reuse(True)
    assert not tab._run_btn.isEnabled()  # reuse selected, no file yet

    path = _intrinsics_file(tmp_path)
    assert tab._intrinsics.set_path(path)
    assert tab._lens_combo.currentIndex() == 0 and not tab._lens_combo.isEnabled()
    assert tab._run_btn.isEnabled()

    tab._on_run()
    assert _FakeWorker.captured["intrinsics_path"] == path
    assert _FakeWorker.captured["lens_model"] == 0

    tab._intrinsics.set_reuse(False)
    assert tab._lens_combo.isEnabled()
    tab._on_run()
    assert _FakeWorker.captured["intrinsics_path"] is None


def test_calib_tab_board_widget_feeds_worker(qtbot, monkeypatch):
    tab = CalibTab()
    qtbot.addWidget(tab)
    monkeypatch.setattr("app.gui.calib_tab.CalibWorker", _FakeWorker)
    tab._board.set_board_cfg(CHESS)
    tab._left_edit.setText("l.avi")
    tab._right_edit.setText("r.avi")
    tab._on_run()
    assert _FakeWorker.captured["board_cfg"] == CHESS


# ── Live calibration worker with reused intrinsics ────────────────────────


def test_live_calib_worker_fixed_intrinsics(tmp_path):
    out = str(tmp_path / "calibration.yml")
    worker = LiveCalibWorker(
        selections=_selections(K1, D1, K2, D2, n=20),
        img_size=IMG,
        board_cfg=CHESS,
        output_path=out,
        lens_model=0,
        intrinsics_path=_intrinsics_file(tmp_path),
    )
    assert worker._run() == out
    calib = load_calibration(out)
    np.testing.assert_allclose(calib["K1"], K1)
    np.testing.assert_allclose(calib["T"], T_TRUE, atol=1e-6)
    assert calib["intrinsics_source"].endswith("intrinsics.yml")


def test_live_calib_worker_rejects_wrong_lens(tmp_path):
    worker = LiveCalibWorker(
        selections=_selections(K1, D1, K2, D2),
        img_size=IMG,
        board_cfg=CHESS,
        output_path=str(tmp_path / "c.yml"),
        lens_model=2,  # fisheye selected, pinhole file
        intrinsics_path=_intrinsics_file(tmp_path),
    )
    with pytest.raises(ValueError, match="lens model"):
        worker._run()


# ── Capture tab: origin board ─────────────────────────────────────────────


@pytest.fixture
def capture_tab(qtbot, tmp_path):
    tab = CaptureTab()
    qtbot.addWidget(tab)
    tab._calib_saved_path = _full_calibration(tmp_path)
    frame = np.zeros((IMG[1], IMG[0], 3), np.uint8)
    tab._last_frame = SimpleNamespace(frame_left=frame, frame_right=frame)
    submitted: list = []

    class _Pool:
        def submit(self, fn, *args):
            submitted.append(args)
            return SimpleNamespace(done=lambda: False)

    tab._detect_pool = _Pool()
    tab._submitted = submitted
    return tab


def test_set_coordinate_system_uses_origin_board(capture_tab):
    capture_tab._origin_board_check.setChecked(True)
    capture_tab._origin_board.set_board_cfg(CHESS)
    capture_tab._on_set_coordinate_system()

    detector, _pairs, _calib, sx, sy, ss, _fisheye = capture_tab._submitted[-1]
    assert isinstance(detector, ChessboardDetector)
    assert (sx, sy, ss) == (8, 6, 0.05)  # 7×5 inner corners → 8×6 squares
    assert capture_tab._coordsys_ctx["board_cfg"] == CHESS


def test_set_coordinate_system_defaults_to_calibration_board(capture_tab):
    capture_tab._on_set_coordinate_system()
    detector, _pairs, _calib, sx, sy, ss, _fisheye = capture_tab._submitted[-1]
    assert detector is capture_tab._detector
    assert (sx, sy, ss) == (5, 7, 0.04)  # from calibration.yml's board_cfg
