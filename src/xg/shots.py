"""Shots: the events an xG model learns from."""

import pandas as pd 

SHOOTOUT = 5   # the period number of a penalty shoot-out
PITCH_LENGTH = 120   # StatsBomb's pitch, in its own units (about a yard)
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
        }
    ).reset_index(drop=True)
    
    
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