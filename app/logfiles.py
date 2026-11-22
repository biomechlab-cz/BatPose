"""Per-subsystem log files under ``~/.config/BatPose`` (flir.log, movesense.log)."""

from __future__ import annotations

import logging
from pathlib import Path

LOG_DIR = Path.home() / ".config" / "BatPose"
_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def file_logger(name: str, filename: str, level: int = logging.DEBUG) -> Path:
    """Send logger *name* (and its children) to ``LOG_DIR/filename``; idempotent.

    Only this logger tree is written, so third-party DEBUG output (OpenGL,
    matplotlib, ...) stays out of the file.  Returns the log path.
    """
    path = LOG_DIR / filename
    logger = logging.getLogger(name)
    logger.setLevel(level)
    for h in logger.handlers:
        if isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path:
            return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    except OSError:
        return path
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    return path
