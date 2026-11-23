"""
Top-level pytest configuration.

Sets QT_QPA_PLATFORM=offscreen so Qt widgets render without a display,
which is required for headless CI and for the UI tests to run in parallel
with other tests without popping windows.

Also patches blocking modal dialogs so tests never hang waiting for a
human to click OK.  (show_worker_error, QMessageBox.warning, etc.)
"""

import os
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _suppress_modal_dialogs():
    """Prevent any blocking modal dialog from hanging headless tests.

    - show_worker_error: shown by CalibTab/_ReconTab on worker errors
    - QMessageBox.warning / .question / .information: board-detection alerts,
      frame-count mismatch confirmations, welcome dialog, etc.

    Tests that specifically need to inspect dialog content should override
    this fixture locally with their own monkeypatch.
    """
    # Configure WelcomeDialog mock so it does not show a window and does not
    # trigger any sample-project or new-project action.
    from unittest.mock import MagicMock

    mock_dlg = MagicMock()
    mock_dlg.open_sample = False
    mock_dlg.new_project = False
    mock_dlg.exec.return_value = 0

    with (
        patch("app.gui.calib_tab.show_worker_error"),
        patch("app.gui.recon_tab.show_worker_error"),
        patch("app.gui.recon_tab.QMessageBox.question", return_value=0x4000),  # Yes
        patch("app.gui.calib_tab.QMessageBox.warning"),
        # "Save the sensor stream?" at panel shutdown → No
        patch("app.gui.movesense_panel.QMessageBox.question", return_value=0x10000),
        patch("app.gui.main_window.WelcomeDialog", return_value=mock_dlg),
    ):
        yield


@pytest.fixture(autouse=True)
def _isolated_board_settings(tmp_path, monkeypatch):
    """Keep board-library prefs and files out of the user's real settings / home.

    Each test gets its own INI-backed QSettings for app.gui.board_widget and an
    empty board library folder under tmp_path.
    """
    from PySide6.QtCore import QSettings

    import app.gui.board_widget as board_widget
    from app.calib import board_library

    ini = str(tmp_path / "board_settings.ini")
    monkeypatch.setattr(board_widget, "app_settings", lambda: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr(board_library, "default_library_dir", lambda: tmp_path / "boards")
    from app.calib import intrinsics

    monkeypatch.setattr(intrinsics, "default_library_dir", lambda: tmp_path / "intrinsics")
    import app.gui.movesense_panel as movesense_panel

    monkeypatch.setattr(
        movesense_panel, "app_settings", lambda: QSettings(ini, QSettings.IniFormat)
    )
    import app.gui.analysis_tab as analysis_tab

    monkeypatch.setattr(analysis_tab, "app_settings", lambda: QSettings(ini, QSettings.IniFormat))
    # Never restore/overwrite the developer's real ~/.config/BatPose/session.json
    # (it points at real projects; restoring them made MainWindow tests crash).
    import app.gui.main_window as main_window

    monkeypatch.setattr(main_window, "_SESSION_FILE", tmp_path / "session.json")
    yield
