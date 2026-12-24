"""Passes: who gave the ball to whom, from where to where."""

import pandas as pd

from xg.shots import SHOOTOUT, flag


def passes_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """One row per pass, failed ones included. Every team attacks towards x = 120."""
    passes = events[(events["type_name"] == "Pass") & (events["period"] != SHOOTOUT)]
    return pd.DataFrame(
        {
            "match_id": passes["match_id"],
            "id": passes["id"],
            "period": passes["period"],
            "minute": passes["minute"],
            "clock": passes["clock"],
            "team": passes["team_name"],
            "player": passes["player_name"],
            "recipient": passes["pass_recipient_name"],
            "x": passes["location"].str[0],
            "y": passes["location"].str[1],
            "end_x": passes["pass_end_location"].str[0],
            "end_y": passes["pass_end_location"].str[1],
            "length": passes["pass_length"],
            "height": passes["pass_height_name"],
            "pass_type": passes["pass_type_name"].fillna("Open Play"),
            "cross": flag(passes, "pass_cross"),
            "under_pressure": flag(passes, "under_pressure"),
            "completed": passes["pass_outcome_name"].isna(),
        }
    ).reset_index(drop=True)


def completion(passes: pd.DataFrame, by) -> pd.DataFrame:
    """Passes, completed passes and the share completed, for each group."""
    table = passes.groupby(by, observed=True).agg(
        passes=("completed", "size"), completed=("completed", "sum")
    )
    table["share"] = table["completed"] / table["passes"]
    return table


def pass_pairs(passes: pd.DataFrame) -> pd.DataFrame:
    """How many completed passes each player gave to each teammate, the most frequent pair first."""
    completed = passes[passes["completed"]]
    pairs = completed.groupby(["team", "player", "recipient"]).size().reset_index(name="passes")
    return pairs.sort_values("passes", ascending=False, kind="stable", ignore_index=True)
