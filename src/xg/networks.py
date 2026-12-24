"""Passing networks: the players of a team, joined by the passes between them."""

import pandas as pd

from xg.shots import SHOOTOUT

RED_CARDS = ["Red Card", "Second Yellow"]


def first_changes(events: pd.DataFrame) -> dict[str, float]:
    """For each team, the minutes it played (on the match clock) before its first substitution or red
    card. A team that never changed gets the length of the match."""
    events = events[events["period"] != SHOOTOUT]
    changed = events["type_name"] == "Substitution"
    for column in ["foul_committed_card_name", "bad_behaviour_card_name"]:
        if column in events:   # no cards of this kind in the match: no column
            changed = changed | events[column].isin(RED_CARDS)
    first = events[changed].groupby("team_name")["clock"].min()
    return {team: float(first.get(team, events["clock"].max())) for team in events["team_name"].unique()}


def positions(passes: pd.DataFrame) -> pd.DataFrame:
    """Where each player was, on average, when giving or receiving one of these completed passes,
    and how many times they did ('touches')."""
    given = passes[["player", "x", "y"]]
    received = passes[["recipient", "end_x", "end_y"]].set_axis(["player", "x", "y"], axis="columns")
    table = pd.concat([given, received]).groupby("player")
    return table[["x", "y"]].mean().assign(touches=table.size())


def links(passes: pd.DataFrame) -> pd.DataFrame:
    """How many of these completed passes went between each two players, in either direction."""
    pairs = pd.DataFrame({
        "one": passes[["player", "recipient"]].min(axis=1),
        "other": passes[["player", "recipient"]].max(axis=1),
    })
    return pairs.groupby(["one", "other"]).size().reset_index(name="passes")
