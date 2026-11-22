"""Analysis tab: geometric ↔ anatomical angle convention switch."""

from __future__ import annotations

import csv
from unittest.mock import patch

import numpy as np
import pytest

from app.biomech import ANATOMICAL_DEFINITIONS, ANATOMICAL_PAIRS, ANGLE_DEFINITIONS
from app.gui import analysis_tab as at
from app.gui.analysis_tab import AnalysisTab
from tests.ui.test_biomech_scenarios import _make_standing_pose3d


@pytest.fixture
def tab(qtbot, tmp_path):
    w = AnalysisTab()
    qtbot.addWidget(w)
    w.load_pose3d(_make_standing_pose3d(tmp_path, T=30))
    return w


def test_default_is_geometric(tab):
    assert tab.convention == "geometric"
    assert tab._full_table.rowCount() == len(ANGLE_DEFINITIONS)
    assert len(tab._angle_checks) == len(tab._curves) == 9
    assert tab._angles.shape[-1] == 9
    assert np.nanmean(tab._angles[:, 0, 0]) == pytest.approx(180, abs=1)


def test_switch_to_anatomical_rebuilds(tab):
    tab._conv_combo.setCurrentIndex(tab._conv_combo.findData("anatomical"))
    assert tab.convention == "anatomical"
    n = len(ANATOMICAL_DEFINITIONS)
    assert tab._angles.shape[-1] == n
    assert len(tab._angle_checks) == len(tab._curves) == n
    assert tab._full_table.rowCount() == tab._seg_table.rowCount() == n
    assert tab._asym_table.rowCount() == len(ANATOMICAL_PAIRS)
    assert tab._full_table.verticalHeaderItem(0).text() == "L Knee Flexion"
    # standing → straight knee reads ~0 in the table
    assert float(tab._full_table.item(0, 2).text()) == pytest.approx(0.0, abs=1.0)
    # back again
    tab.set_convention("geometric")
    assert tab._full_table.rowCount() == 9 and len(tab._curves) == 9


def test_convention_is_remembered(tab, qtbot):
    tab.set_convention("anatomical")
    w2 = AnalysisTab()
    qtbot.addWidget(w2)
    assert w2.convention == "anatomical"
    assert w2._full_table.rowCount() == len(ANATOMICAL_DEFINITIONS)


def test_unchecked_angle_stays_unchecked_when_name_matches(tab):
    tab._angle_checks[0].setChecked(False)
    tab.set_convention("anatomical")
    tab.set_convention("geometric")
    # names differ between sets, so nothing carries over except identical names
    assert all(cb.isChecked() for cb in tab._angle_checks[1:])


def test_csv_headers_follow_convention(tab, tmp_path):
    tab.set_convention("anatomical")
    out = tmp_path / "a.csv"
    with patch.object(at.QFileDialog, "getSaveFileName", return_value=(str(out), "")):
        tab._on_export_full_csv()
    header = next(csv.reader(out.open()))
    assert header[3:] == [d.name for d in ANATOMICAL_DEFINITIONS]
