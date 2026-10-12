"""Board definition files: save the lab's calibration boards once, load them by name.

A board file is a small YAML document holding a ``name`` plus exactly the keys
:func:`app.calib.board.make_detector` accepts (the same ``board_cfg`` stored in
calibration.yml), e.g.::

    name: Lab ChArUco A3
    type: charuco
    squares_x: 5
    squares_y: 7
    square_size: 0.04
    marker_size: 0.024
    dictionary: DICT_6X6_250

Boards live in a library folder (default ``~/.config/BatPose/boards``) but any file
can be loaded or saved directly, so boards can be shared between lab machines.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from .board import make_detector

BOARD_SUFFIX = ".yml"

_CFG_KEYS = {
    "charuco": ("type", "squares_x", "squares_y", "square_size", "marker_size", "dictionary"),
    "checkerboard": ("type", "cols", "rows", "square_size"),
}


def default_library_dir() -> Path:
    return Path.home() / ".config" / "BatPose" / "boards"


def board_cfg_only(cfg: dict) -> dict:
    """Strip a board dict down to the keys ``make_detector`` uses (drops ``name`` etc.)."""
    btype = "checkerboard" if cfg.get("type") in ("checkerboard", "chessboard") else "charuco"
    out = {k: cfg[k] for k in _CFG_KEYS[btype] if k in cfg}
    out["type"] = btype
    return out


def describe_board(cfg: dict) -> str:
    """Short human summary, e.g. 'ChArUco 5×7, 40 mm squares, DICT_6X6_250'."""
    mm = float(cfg.get("square_size", 0)) * 1000
    if cfg.get("type") in ("checkerboard", "chessboard"):
        return f"Checkerboard {cfg.get('cols')}×{cfg.get('rows')} corners, {mm:g} mm squares"
    return (
        f"ChArUco {cfg.get('squares_x')}×{cfg.get('squares_y')}, {mm:g} mm squares, "
        f"{cfg.get('dictionary', 'DICT_4X4_50')}"
    )


def safe_filename(name: str) -> str:
    """File stem for a board name ('Lab ChArUco A3' → 'Lab_ChArUco_A3')."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._")
    return stem or "board"


def load_board(path: str | Path) -> tuple[str, dict]:
    """Return ``(name, board_cfg)`` from a board file.

    Raises ``ValueError`` if the file is not a valid board (validated by building
    the detector, so a bad dictionary or impossible geometry fails here, not later).
    """
    path = Path(path)
    try:
        with open(path) as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path.name}: not valid YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: not a board file")
    # A calibration.yml also works as a board source: use its board_cfg.
    if "board_cfg" in data and "type" not in data:
        data = dict(data["board_cfg"] or {})
    cfg = board_cfg_only(data)
    try:
        make_detector(cfg)
    except Exception as exc:
        raise ValueError(f"{path.name}: invalid board — {exc}") from exc
    return str(data.get("name") or path.stem), cfg


def save_board(path: str | Path, cfg: dict, name: str) -> Path:
    """Validate *cfg* and write it with *name* to *path*."""
    cfg = board_cfg_only(cfg)
    make_detector(cfg)  # raises ValueError for an invalid board
    path = Path(path)
    if path.suffix.lower() not in (".yml", ".yaml"):
        path = path.with_suffix(BOARD_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.dump({"name": name, **cfg}, fh, default_flow_style=False, sort_keys=False)
    return path


def list_boards(library_dir: str | Path) -> list[tuple[str, Path]]:
    """``(name, path)`` for every valid board file in *library_dir*, sorted by name.

    Invalid files are skipped; a missing folder gives an empty list.
    """
    d = Path(library_dir)
    if not d.is_dir():
        return []
    boards = []
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in (".yml", ".yaml"):
            continue
        try:
            name, _ = load_board(p)
        except (ValueError, OSError):
            continue
        boards.append((name, p))
    return sorted(boards, key=lambda b: b[0].lower())
