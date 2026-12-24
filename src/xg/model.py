"""xG models with scikit-learn, trained and tested fairly."""

import numpy as np 
import pandas as pd 
from sklearn.compose import ColumnTransformer, make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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


def prepare_columns() -> ColumnTransformer:
    """Turns a table of features into numbers a model can use. Columns of numbers: missing values
    become the column's median, and each column is standardised. All other columns: one-hot."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    words = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return make_column_transformer(
        (numbers, make_column_selector(dtype_include="number")),
        (words, make_column_selector(dtype_exclude="number")),
        verbose_feature_names_out=False,
    )


def fit_model(shots: pd.DataFrame, features: list[str]) -> Pipeline:
    """A logistic regression of 'goal' on the given feature columns, numbers or words."""
    model = make_pipeline(prepare_columns(), LogisticRegression(alpha=1))
    model.fit(shots[features], shots["goal"])
    return model


def predict_xg(model: Pipeline, shots: pd.DataFrame) -> np.ndarray:
    """Each shot's chance of being a goal, from the features the model was trained on."""
    return model.predict_proba(shots[model.feature_names_in_])[:,1]


def match_xg(
    model: Pipeline, 
    shots: pd.DataFrame, 
    penalty_xg: float
) -> np.ndarray:
    """Xg for every shot of a match, penalties included: the model's for every shot, and 'penalty_xg' for each penalty."""
    return np.where(shots["shot_type"] == "Penalty", penalty_xg, predict_xg(model, shots))


def cross_validated_xg(shots: pd.DataFrame, features: list[str], folds: int = 5) -> np.ndarray:
    """Each shot's xG from a model that hasn't seen its match. The matches are dealt into 'folds'
    groups; each group is rated by a model trained on all the others."""
    xg = np.zeros(len(shots))
    dealer = GroupKFold(n_splits=folds, shuffle=True, random_state=0)
    for learn, judge in dealer.split(shots, groups=shots["match_id"]):
        model = fit_model(shots.iloc[learn], features)
        xg[judge] = predict_xg(model, shots.iloc[judge])
    return xg
