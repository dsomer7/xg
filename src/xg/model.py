"""xG models with scikit-learn, trained and tested fairly."""

import numpy as np 
import pandas as pd 
from sklearn.linear_model import LogisticRegression


def split_by_match(
    shots: pd.DataFrame, 
    test_share: float = 0.25, 
    seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test shots. Whole matches go to one side or the other, chosen at random
    (but the same every time for the same seed)."""
    matches = np.sort(shots["match_id"].unique())
    rng = np.random.default_rng(seed)
    test_matches = rng.choice(matches, size=round(len(matches) * test_share), replace=False)
    in_test = shots["match_id"].isin(test_matches)
    return shots[~in_test], shots[in_test]


def fit_model(shots: pd.DataFrame, features: list[str]) -> LogisticRegression:
    """A logistic regression of 'goal' on the given feature columns."""
    model = LogisticRegression(alpha=0)
    model.fit(shots[features], shots["goal"])
    return model


def predict_xg(model: LogisticRegression, shots: pd.DataFrame) -> np.ndarray:
    """Each shot's chance of being a goal, from the features the model was trained on."""
    return model.predict_proba(shots[model.feature_names_in_])[:,1]


def match_xg(
    model: LogisticRegression, 
    shots: pd.DataFrame, 
    penalty_xg: float
) -> np.ndarray:
    """Xg for every shot of a match, penalties included: the model's for every shot, and 'penalty_xg' for each penalty."""
    return np.where(shots["shot_type"] == "Penalty", penalty_xg, predict_xg(model, shots))