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


def _checked(tab) -> dict[str, bool]:
    return {cb.text(): cb.isChecked() for cb in tab._angle_checks}


def test_selection_is_kept_per_convention(tab, qtbot):
    tab._angle_checks[0].setChecked(False)  # L Knee (geometric)
    tab.set_convention("anatomical")
    tab._angle_checks[1].setChecked(False)  # R Knee Flexion
    tab.set_convention("geometric")
    assert not tab._angle_checks[0].isChecked()
    assert all(cb.isChecked() for cb in tab._angle_checks[1:])
    tab.set_convention("anatomical")
    assert not _checked(tab)["R Knee Flexion"]
    # and across restarts
    w2 = AnalysisTab()
    qtbot.addWidget(w2)
    assert not _checked(w2)["R Knee Flexion"]


def test_abduction_unchecked_by_default(tab):
    tab.set_convention("anatomical")
    for name, on in _checked(tab).items():
        assert on == ("Abduction" not in name), name
    k = [d.name for d in ANATOMICAL_DEFINITIONS].index("L Hip Abduction")
    x, _y = tab._curves[k].getData()
    assert x is None or len(x) == 0  # unchecked → not drawn


def test_all_and_none(tab):
    tab.set_convention("anatomical")
    tab._set_all_angles(True)
    assert all(_checked(tab).values())
    assert all(len(c.getData()[0]) for c in tab._curves)
    tab._set_all_angles(False)
    assert not any(_checked(tab).values())
    tab.set_convention("geometric")
    tab.set_convention("anatomical")
    assert not any(_checked(tab).values())


def test_legend_hidden_curve_sticks(tab, qtbot):
    tab._curves[3].setVisible(False)  # what a legend click does
    tab.set_convention("anatomical")
    assert all(c.isVisible() for c in tab._curves)
    tab.set_convention("geometric")
    assert not tab._curves[3].isVisible()
    assert all(c.isVisible() for k, c in enumerate(tab._curves) if k != 3)
    w2 = AnalysisTab()
    qtbot.addWidget(w2)
    assert not w2._curves[3].isVisible()


def test_csv_headers_follow_convention(tab, tmp_path):
    tab.set_convention("anatomical")
    tab._set_all_angles(True)  # the export writes the ticked angles
    out = tmp_path / "a.csv"
    with patch.object(at.QFileDialog, "getSaveFileName", return_value=(str(out), "")):
        tab._on_export_full_csv()
    header = next(csv.reader(out.open()))
    assert header[3:] == [d.name for d in ANATOMICAL_DEFINITIONS]
