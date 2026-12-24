"""Shots: the events an xG model learns from."""

from pathlib import Path

import pandas as pd

from xg.data import CACHE_DIR, cached_table, load_events, load_matches

SHOOTOUT = 5  # the period number of a penalty shoot-out
PERIOD_END = {1: 45, 2: 90, 3: 105, 4: 120}  # the official minute each period ends at
PITCH_LENGTH = 120  # StatsBomb's pitch, in its own units (about a yard)
PITCH_WIDTH = 80


def shots_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """One row per shot taken during the match (not in a penalty shoot-out)."""
    shots = events[(events["type_name"] == "Shot") & (events["period"] != SHOOTOUT)]
    return pd.DataFrame(
        {
            "match_id": shots["match_id"],
            "id": shots["id"],
            "period": shots["period"],
            "minute": shots["minute"],
            "clock": shots["clock"],
            "team": shots["team_name"],
            "player": shots["player_name"],
            "x": shots["location"].str[0],
            "y": shots["location"].str[1],
            "shot_type": shots["shot_type_name"],
            "body_part": shots["shot_body_part_name"],
            "outcome": shots["shot_outcome_name"],
            "goal": shots["shot_outcome_name"] == "Goal",
            "statsbomb_xg": shots["shot_statsbomb_xg"],
            "technique": shots["shot_technique_name"],
            "play_pattern": shots["play_pattern_name"],
            "first_time": flag(shots, "shot_first_time"),
            "one_on_one": flag(shots, "shot_one_on_one"),
            "open_goal": flag(shots, "shot_open_goal"),
            "under_pressure": flag(shots, "under_pressure"),
            "freeze_frame": shots["shot_freeze_frame"],
            "assist": assist_type(events, shots),
        }
    ).reset_index(drop=True)


def flag(events: pd.DataFrame, column: str) -> pd.Series:
    """A True/False column from one of StatsBomb's flags, which are only written when true:
    missing means false. If no event in the match has the flag, the columns isn't there at all."""
    if column not in events:
        return pd.Series(False, index=events.index)
    return events[column].eq(True)


def assist_type(events: pd.DataFrame, shots: pd.DataFrame) -> pd.Series:
    """The kind of pass that set up each shot: "through ball", "cut-back", "cross" or "other pass",
    and "none" for a shot that didn't come from a teammate's pass."""
    if "shot_key_pass_id" not in shots:
        return pd.Series("none", index=shots.index)
    passes = events[events["type_name"] == "Pass"].set_index("id")
    kind = pd.Series("other pass", index=passes.index)
    kind[flag(passes, "pass_cross")] = "cross"
    kind[flag(passes, "pass_cut_back")] = "cut-back"
    kind[flag(passes, "pass_through_ball")] = "through ball"
    return shots["shot_key_pass_id"].map(kind).fillna("none")


def goals_by_team(events: pd.DataFrame) -> dict[str, int]:
    """The score: goals from shots plus own goals, for each team. Shoot-outs don't count."""
    in_match = events[events["period"] != SHOOTOUT]
    scored = (in_match["type_name"] == "Shot") & (in_match["shot_outcome_name"] == "Goal")
    own_goal = in_match["type_name"] == "Own Goal For"
    goals = in_match.loc[scored | own_goal, "team_name"]
    return {team: int((goals == team).sum()) for team in events["team_name"].unique()}


def flip(shots: pd.DataFrame) -> pd.DataFrame:
    """The same shots seen from the other end of the pitch: attacking right to left."""
    return shots.assign(x=PITCH_LENGTH - shots["x"], y=PITCH_WIDTH - shots["y"])


def official_minute(period: int, minute: int) -> str:
    """The minute as a scoreboard shows it: 23' for the 23rd, 45+2' for the second of stoppage time."""
    end = PERIOD_END[period]
    return f"{minute + 1}'" if minute < end else f"{end}+{minute - end + 1}'"


def summarise(shots: pd.DataFrame, by) -> pd.DataFrame:
    """Shots, goals and StatsBomb xG for each group, and the share of shots that went in."""
    table = shots.groupby(by, observed=True).agg(
        shots=("goal", "size"), goals=("goal", "sum"), xg=("statsbomb_xg", "sum")
    )
    table["conversion"] = table["goals"] / table["shots"]
    table["xg_per_shot"] = table["xg"] / table["shots"]
    return table


def load_competition_shots(competition_id: int, season_id: int) -> pd.DataFrame:
    """Every shot of every match in one season of a competition.

    Check's each match's score, worked out from its events, against the official result.
    """
    matches = load_matches(competition_id, season_id)
    shots = []
    for number, match in enumerate(matches.itertuples(), start=1):
        print(f"\r  match {number} of {len(matches)}", end="", flush=True)
        events = load_events(match.match_id)
        score = goals_by_team(events)
        if (score[match.home_team], score[match.away_team]) != (match.home_score, match.away_score):
            raise ValueError(f"match {match.match_id}: the events give {score}")
        shots.append(shots_from_events(events))
    print()
    return pd.concat(shots, ignore_index=True)


# The six men's international tournaments with every match: name -> (competition_id, season_id)
MEN_TOURNAMENTS = {
    "World Cup 2018": (43, 3),
    "World Cup 2022": (43, 106),
    "Euro 2020": (55, 43),
    "Euro 2024": (55, 282),
    "Copa América 2024": (223, 282),
    "AFCON 2023": (1267, 107),
}

# Two competitions the model never learns from: a club season, and a women's tournament.
HELD_OUT = {
    "Premier League 2015/16": (2, 27),
    "Women's World Cup 2023": (72, 107),
}

SHOTS_VERSION = 4  # add one whenever shots_from_events changes, so old tables aren't used
SHOTS_DIR = CACHE_DIR / f"shots-v{SHOTS_VERSION}"


def load_shots(tournaments: dict[str, tuple[int, int]], cache_dir: Path = SHOTS_DIR) -> pd.DataFrame:
    """Every shot of several competition seasons, with a 'tournament' column naming each.

    Each season's shots are worked out from its events once, then kept in 'cache_dir'
    """
    tables = []
    for name, (competition_id, season_id) in tournaments.items():

        def make(name=name, competition_id=competition_id, season_id=season_id) -> pd.DataFrame:
            print(f"Loading every shot of {name}...")
            return load_competition_shots(competition_id, season_id)

        shots = cached_table(cache_dir / f"{competition_id}-{season_id}.pkl", make)
        tables.append(shots.assign(tournament=name))
    return pd.concat(tables, ignore_index=True)
