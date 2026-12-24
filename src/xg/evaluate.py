"""How good is an xG model? Scores to compare models, and a calibration table."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from xg.logistic import log_loss
from xg.model import match_folds, predict_xg


def brier_score(y, p) -> float:
    """The average squared distance between each probability and what happened (1 or 0)."""
    return float(np.mean((p - y) ** 2))


def scores(y, p) -> dict[str, float]:
    """Log loss and Brier score (lower is better), and the xG added up, to set against the goals."""
    return {"log loss": log_loss(y, p), "Brier": brier_score(y, p), "xG": float(np.sum(p))}


def calibration_table(y, p, groups: int = 10) -> pd.DataFrame:
    """Shots sorted by their xG into groups of equal size: in each, the average xG
    (what the model expected) and the share that went in (what happened)."""
    shots = pd.DataFrame({"goal": np.asarray(y, dtype=float), "xg": np.asarray(p)})
    table = shots.groupby(pd.qcut(shots["xg"], q=groups), observed=True).agg(
        shots=("goal", "size"), xg=("xg", "mean"), scored=("goal", "mean")
    )
    table["error"] = np.sqrt(table["scored"] * (1 - table["scored"]) / table["shots"])
    return table


def xg_by_situation(
    shots: pd.DataFrame, situations: dict[str, pd.Series], columns: list[str]
) -> pd.DataFrame:
    """One row per situation (a True/False column choosing some of the shots): how many shots, how many
    went in, and each xG column added up."""
    rows = {}
    for name, chosen in situations.items():
        picked = shots[chosen]
        rows[name] = {"shots": len(picked), "goals": picked["goal"].sum()}
        for column in columns:
            rows[name][column] = picked[column].sum()
    return pd.DataFrame.from_dict(rows, orient="index")


def improvement(y, before, after, matches, samples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """How much lower the log loss of 'after' is than that of 'before', on the same shots, and a 95%
    interval for it: the range it falls in when we draw whole matches at random, again and again."""
    y = np.asarray(y, dtype=bool)
    before, after = np.asarray(before), np.asarray(after)
    gain = np.where(y, np.log(after / before), np.log((1 - after) / (1 - before)))
    by_match = pd.DataFrame({"match": np.asarray(matches), "gain": gain}).groupby("match")["gain"]
    gains, shots = by_match.sum().to_numpy(), by_match.size().to_numpy()
    rng = np.random.default_rng(seed)
    drawn = rng.integers(len(gains), size=(samples, len(gains)))
    resampled = gains[drawn].sum(axis=1) / shots[drawn].sum(axis=1)
    low, high = np.quantile(resampled, [0.025, 0.975])
    return float(gain.mean()), float(low), float(high)


def importance(
    shots: pd.DataFrame,
    features: list[str],
    fit: Callable,
    groups: dict[str, list[str]],
    repeats: int = 5,
    seed: int = 0,
) -> pd.Series:
    """How much the log loss rises when a group of columns is shuffled among the shots, so that it
    says nothing any more. Measured on shots the model hasn't seen, averaged over folds and repeats."""
    rng = np.random.default_rng(seed)
    rises = {name: [] for name in groups}
    for learn, judge in match_folds(shots):
        model = fit(shots.iloc[learn], features)
        unseen = shots.iloc[judge]
        intact = log_loss(unseen["goal"], predict_xg(model, unseen))
        for name, columns in groups.items():
            for _ in range(repeats):
                shuffled = unseen.copy()
                shuffled[columns] = unseen[columns].iloc[rng.permutation(len(unseen))].to_numpy()
                rises[name].append(log_loss(unseen["goal"], predict_xg(model, shuffled)) - intact)
    return pd.Series({name: float(np.mean(rise)) for name, rise in rises.items()})


def mean_interval(values, samples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """The mean of 'values' (one per match), and a 95% interval for it from drawing whole matches at
    random, again and again."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(samples, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)
