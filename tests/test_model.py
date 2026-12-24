import numpy as np
import pandas as pd
import pytest

from xg.logistic import log_loss
from xg.model import cross_validated_xg, fit_boosting, fit_model, loss_by_trees, predict_xg, split_by_match


def test_split_by_match_keeps_each_match_on_one_side():
    shots = pd.DataFrame({"match_id": np.repeat(np.arange(100), 3)})
    train, test = split_by_match(shots, test_share=0.25, seed=0)
    assert test["match_id"].nunique() == 25
    assert set(train["match_id"]).isdisjoint(test["match_id"])
    assert len(train) + len(test) == len(shots)


def test_split_by_match_is_the_same_every_time():
    shots = pd.DataFrame({"match_id": np.repeat(np.arange(100), 3)})
    first, _ = split_by_match(shots, seed=0)
    second, _ = split_by_match(shots.sample(frac=1, random_state=5), seed=0)  # rows shuffled
    assert set(first["match_id"]) == set(second["match_id"])


def test_predict_xg_uses_the_features_the_model_learned():
    shots = pd.DataFrame(
        {"distance": [5.0, 10, 20, 30, 6, 25], "goal": [True, True, False, False, False, True]}
    )
    model = fit_model(shots, ["distance"])
    with_more_columns = shots.assign(angle=0.0, player="Someone")
    xg = predict_xg(model, with_more_columns)
    assert xg.shape == (6,)
    assert np.all((0 < xg) & (xg < 1))
    assert xg.sum() == pytest.approx(3, abs=0.001)  # a logistic regression's xG adds up to the goals


def test_fit_model_fills_in_missing_values():
    shots = pd.DataFrame(
        {"distance": [5.0, 10, 20, 30, 6, 25], "goal": [True, True, False, False, False, True]}
    )
    model = fit_model(shots, ["distance"])
    unknown, median = predict_xg(model, pd.DataFrame({"distance": [np.nan, 15.0]}))
    assert unknown == pytest.approx(median)  # 15 is halfway between 10 and 20


def test_cross_validated_xg_never_uses_a_shots_own_match():
    # Ten matches of ten shots, half of them goals. In match 0 distance means the opposite.
    distance = np.tile([5.0, 25.0], 50)
    goal = distance == 5
    goal[:10] = ~goal[:10]
    goal[10:12] = [False, True]  # one exception elsewhere, so the fit stays finite
    shots = pd.DataFrame({"match_id": np.repeat(np.arange(10), 10), "distance": distance, "goal": goal})
    xg = cross_validated_xg(shots, ["distance"], folds=10)
    assert xg.shape == (100,)
    assert xg[0] > 0.9 and xg[1] < 0.1  # trained on the other nine: close shots go in


def test_fit_model_takes_words_as_well_as_numbers():
    shots = pd.DataFrame(
        {
            "distance": [10.0, 12, 11, 13, 10, 12, 11, 13],
            "body_part": ["Foot", "Foot", "Foot", "Foot", "Head", "Head", "Head", "Head"],
            "goal": [True, True, True, False, True, False, False, False],
        }
    )
    model = fit_model(shots, ["distance", "body_part"])
    new = pd.DataFrame({"distance": [11.0, 11.0, 11.0], "body_part": ["Foot", "Head", "Elbow"]})
    foot, head, elbow = predict_xg(model, new)
    assert head < elbow < foot  # a word it has never seen: no opinion either way


def made_up_shots(chance) -> pd.DataFrame:
    """2000 shots in 100 matches, from 0 to 30 yards; 'chance' turns a distance into a probability."""
    rng = np.random.default_rng(0)
    distance = rng.uniform(0, 30, size=2000)
    return pd.DataFrame(
        {
            "match_id": np.repeat(np.arange(100), 20),
            "distance": distance,
            "goal": rng.random(2000) < chance(distance),
        }
    )


def test_boosting_can_learn_a_bend():
    shots = made_up_shots(lambda distance: np.where((distance > 10) & (distance < 20), 0.8, 0.1))
    new = pd.DataFrame({"distance": [5.0, 15, 25]})
    near, middle, far = predict_xg(fit_boosting(shots, ["distance"]), new)
    assert middle > 0.6 and near < 0.25 and far < 0.25
    straight = predict_xg(fit_model(shots, ["distance"]), new)
    assert straight.max() - straight.min() < 0.2  # one slope can't go up and then down


def test_loss_by_trees_ends_where_cross_validation_does():
    shots = made_up_shots(lambda distance: np.exp(-distance / 10))
    losses = loss_by_trees(shots, ["distance"], leaves=2, trees=30)
    assert list(losses.index) == list(range(1, 31))
    assert losses["training"].is_monotonic_decreasing
    xg = cross_validated_xg(shots, ["distance"], lambda *args: fit_boosting(*args, leaves=2, trees=30))
    assert losses["validation"].iloc[-1] == pytest.approx(log_loss(shots["goal"], xg))
