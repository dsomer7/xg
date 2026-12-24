"""Players over a season: what they did, for the time they had to do it."""

import numpy as np
import pandas as pd


def match_by_match(shots: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    """One row per player per match he played in: his minutes, and his shots, goals and xG (from the
    column 'our_xg'), penalties apart. A match without a shot counts: it has zeros. 'variance' is how
    uncertain the number of goals was, given the xG."""
    keys = ["match_id", "team", "player"]
    shots = shots.assign(variance=shots["our_xg"] * (1 - shots["our_xg"]))
    others = shots[shots["shot_type"] != "Penalty"].groupby(keys)
    made = others.agg(
        shots=("goal", "size"), goals=("goal", "sum"), xg=("our_xg", "sum"), variance=("variance", "sum")
    )
    penalties = shots[shots["shot_type"] == "Penalty"].groupby(keys)["goal"].sum().rename("penalty_goals")
    table = minutes.merge(made, on=keys, how="left").merge(penalties, on=keys, how="left")
    columns = ["shots", "goals", "xg", "variance", "penalty_goals"]
    table[columns] = table[columns].astype(float).fillna(0)
    return table


def per_90_interval(values, minutes, samples: int = 2000, seed: int = 0) -> tuple[float, float]:
    """A 95% interval for a player's 'values' per 90 minutes, from drawing whole matches again."""
    values, minutes = np.asarray(values, dtype=float), np.asarray(minutes, dtype=float)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(len(values), size=(samples, len(values)))
    low, high = np.quantile(90 * values[drawn].sum(axis=1) / minutes[drawn].sum(axis=1), [0.025, 0.975])
    return float(low), float(high)


def season_table(games: pd.DataFrame, least: int = 900) -> pd.DataFrame:
    """One row per player with at least 'least' minutes, from the rows of match_by_match: the season's
    totals, and per 90 minutes, most xG first."""
    totals = games.groupby("player")[["minutes", "shots", "goals", "xg", "penalty_goals"]].sum()
    totals.insert(0, "matches", games.groupby("player").size())
    totals = totals[totals["minutes"] >= least]
    for column in ["shots", "goals", "xg"]:
        totals[f"{column}_90"] = 90 * totals[column] / totals["minutes"]
    intervals = [
        per_90_interval(own["xg"], own["minutes"])
        for own in (games[games["player"] == player] for player in totals.index)
    ]
    totals["xg_90_low"], totals["xg_90_high"] = zip(*intervals)
    return totals.sort_values("xg_90", ascending=False)
