import numpy as np
import pandas as pd
import pytest

from xg.evaluate import (
    brier_score,
    calibration_table,
    importance,
    improvement,
    mean_interval,
    scores,
    xg_by_situation,
)
from xg.logistic import log_loss
from xg.model import fit_model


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


def test_xg_by_situation_adds_up_the_chosen_shots():
    shots = pd.DataFrame(
        {"goal": [True, False, False], "header": [True, True, False], "ours": [0.5, 0.25, 0.1]}
    )
    everything = pd.Series(True, index=shots.index)
    table = xg_by_situation(shots, {"headers": shots["header"], "all": everything}, ["ours"])
    assert table.loc["headers", "shots"] == 2
    assert table.loc["headers", "goals"] == 1
    assert table.loc["headers", "ours"] == pytest.approx(0.75)
    assert table.loc["all", "ours"] == pytest.approx(0.85)


def test_improvement_is_the_difference_in_log_loss():
    rng = np.random.default_rng(1)
    xg = rng.uniform(0.02, 0.5, size=1000)
    y = rng.random(1000) < xg
    base_rate = np.full(1000, y.mean())
    gain, low, high = improvement(y, base_rate, xg, matches=np.repeat(np.arange(50), 20))
    assert gain == pytest.approx(log_loss(y, base_rate) - log_loss(y, xg))
    assert 0 < low < gain < high  # knowing the true chances beats the base rate, for certain


def test_improvement_isnt_sure_about_a_change_that_means_nothing():
    rng = np.random.default_rng(1)
    y = rng.random(1000) < 0.1
    noise = np.where(rng.random(1000) < 0.5, 0.09, 0.11)
    _, low, high = improvement(y, np.full(1000, 0.1), noise, matches=np.repeat(np.arange(50), 20))
    assert low < 0 < high


def test_importance_finds_the_column_that_matters():
    rng = np.random.default_rng(0)
    shots = pd.DataFrame(
        {
            "match_id": np.repeat(np.arange(100), 20),
            "distance": rng.uniform(0, 30, 2000),
            "shirt_number": rng.integers(1, 24, size=2000),
        }
    )
    shots["goal"] = rng.random(2000) < np.exp(-shots["distance"] / 10)
    features = ["distance", "shirt_number"]
    rises = importance(shots, features, fit_model, {name: [name] for name in features})
    assert rises["distance"] > 0.05
    assert abs(rises["shirt_number"]) < 0.005


def test_mean_interval_goes_around_the_mean():
    mean, low, high = mean_interval([1, 2, 3, 4])
    assert low < mean == 2.5 < high
    assert mean_interval([2, 2, 2]) == (2, 2, 2)
