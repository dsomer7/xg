"""xG models with scikit-learn, trained and tested fairly."""

from collections.abc import Callable, Iterator

import numpy as np 
import pandas as pd 
from sklearn.compose import ColumnTransformer, make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xg.logistic import log_loss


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


def fit_boosting(shots: pd.DataFrame, features: list[str], leaves: int = 2, trees: int = 200) -> Pipeline:
    """Gradient boosting: 'trees' small decision trees of 'leaves' leaves, each one correcting the
    sum of those before it."""
    boosting = HistGradientBoostingClassifier(
        max_leaf_nodes=leaves, max_iter=trees, learning_rate=0.1, early_stopping=False, random_state=0
    )
    model = make_pipeline(prepare_columns(), boosting)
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


def match_folds(shots: pd.DataFrame, folds: int = 5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Deals the matches into 'folds' groups. For each group, the row positions of the shots to learn
    from (all the other groups) and of the shots to judge (this one)."""
    dealer = GroupKFold(n_splits=folds, shuffle=True, random_state=0)
    return dealer.split(shots, groups=shots["match_id"])


def cross_validated_xg(
    shots: pd.DataFrame,
    features: list[str],
    fit: Callable = fit_model,
    folds: int = 5
) -> np.ndarray:
    """Each shot's xG from a model that hasn't seen its match, trained by 'fit' on the other folds."""
    xg = np.zeros(len(shots))
    for learn, judge in match_folds(shots, folds):
        model = fit(shots.iloc[learn], features)
        xg[judge] = predict_xg(model, shots.iloc[judge])
    return xg


def loss_by_trees(shots: pd.DataFrame, features: list[str], leaves: int, trees: int) -> pd.DataFrame:
    """The log loss of fit_boosting after 1 tree, 2 trees, ... up to 'trees': on the shots it learned
    from ('training', averaged over the folds), and on the ones it didn't ('validation')."""
    goal = shots["goal"].to_numpy()
    training = []
    xg = np.zeros((trees, len(shots)))
    for learn, judge in match_folds(shots):
        model = fit_boosting(shots.iloc[learn], features, leaves, trees)
        prepare, boosting = model[:-1], model[-1]
        seen = boosting.staged_predict_proba(prepare.transform(shots.iloc[learn][features]))
        unseen = boosting.staged_predict_proba(prepare.transform(shots.iloc[judge][features]))
        training.append([log_loss(goal[learn], p[:, 1]) for p in seen])
        for tree, p in enumerate(unseen):
            xg[tree, judge] = p[:, 1]
    validation = [log_loss(goal, p) for p in xg]
    return pd.DataFrame({"training": np.mean(training, axis=0), "validation": validation},
                        index=range(1, trees + 1))
