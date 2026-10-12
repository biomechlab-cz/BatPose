"""Board definition files (app.calib.board_library)."""

from __future__ import annotations

import pytest
import yaml

from app.calib.board_library import (
    board_cfg_only,
    describe_board,
    list_boards,
    load_board,
    safe_filename,
    save_board,
)

CHARUCO = {
    "type": "charuco",
    "squares_x": 5,
    "squares_y": 7,
    "square_size": 0.04,
    "marker_size": 0.024,
    "dictionary": "DICT_6X6_250",
}
CHESS = {"type": "checkerboard", "cols": 9, "rows": 6, "square_size": 0.025}


def test_round_trip(tmp_path):
    path = save_board(tmp_path / "lab_a3", CHARUCO, "Lab A3")
    assert path.suffix == ".yml"
    name, cfg = load_board(path)
    assert name == "Lab A3"
    assert cfg == CHARUCO


def test_list_sorted_and_skips_invalid(tmp_path):
    save_board(tmp_path / "b.yml", CHESS, "beta chess")
    save_board(tmp_path / "a.yml", CHARUCO, "Alpha")
    (tmp_path / "broken.yml").write_text("type: charuco\nsquares_x: 5\n")
    (tmp_path / "notes.txt").write_text("ignore me")
    assert [n for n, _ in list_boards(tmp_path)] == ["Alpha", "beta chess"]


def test_missing_folder_is_empty(tmp_path):
    assert list_boards(tmp_path / "nope") == []


def test_invalid_board_rejected_on_load(tmp_path):
    p = tmp_path / "bad.yml"
    p.write_text(yaml.safe_dump({**CHARUCO, "marker_size": 0.05}))  # marker ≥ square
    with pytest.raises(ValueError, match="invalid board"):
        load_board(p)


def test_invalid_board_rejected_on_save(tmp_path):
    with pytest.raises(ValueError):
        save_board(tmp_path / "x.yml", {**CHESS, "square_size": 0.0}, "x")


def test_calibration_yml_works_as_board_source(tmp_path):
    p = tmp_path / "calibration.yml"
    p.write_text(yaml.safe_dump({"K1": [[1]], "board_cfg": CHESS}))
    name, cfg = load_board(p)
    assert cfg == CHESS and name == "calibration"


def test_helpers():
    assert board_cfg_only({**CHESS, "name": "x", "type": "chessboard"}) == CHESS
    assert safe_filename(" Lab ChArUco / A3 ") == "Lab_ChArUco_A3"
    assert "ChArUco 5×7" in describe_board(CHARUCO)
    assert "Checkerboard 9×6" in describe_board(CHESS)
