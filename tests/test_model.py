import numpy as np
import pandas as pd
import pytest

from xg.model import fit_model, predict_xg, split_by_match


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
    shots = pd.DataFrame({"distance": [5.0, 10, 20, 30, 6, 25], "goal": [True, True, False, False, False, True]})
    model = fit_model(shots, ["distance"])
    with_more_columns = shots.assign(angle=0.0, player="Someone")
    xg = predict_xg(model, with_more_columns)
    assert xg.shape == (6,)
    assert np.all((0 < xg) & (xg < 1))
    assert xg.sum() == pytest.approx(3)  # a logistic regression's xG adds up to the goals