import numpy as np 
import pytest

from xg.evaluate import brier_score, calibration_table, scores


def test_brier_score():
    y = np.array([1, 0, 0, 0])
    assert brier_score(y, np.array([1.0, 0.0, 0.0, 0.0])) == 0
    assert brier_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.25)
    assert brier_score(y, np.array([0.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)  # = the base rate


def test_scores_add_up_the_xg():
    assert scores(np.array([1, 0]), np.array([0.25, 0.25]))["xG"] == pytest.approx(0.5)


def test_calibration_table_groups_shots_by_their_xg():
    xg = np.repeat([0.1, 0.5], 10)
    y = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5)
    table = calibration_table(y, xg, groups=2)
    assert list(table["shots"]) == [10, 10]
    assert list(table["xg"]) == pytest.approx([0.1, 0.5])
    assert list(table["scored"]) == pytest.approx([0.1, 0.5])  # a perfectly calibrated "model"