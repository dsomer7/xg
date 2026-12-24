import pandas as pd
import pytest

from xg.report import scorers, shootout_score, team_numbers
from xg.shots import official_minute

NAMES = {"Ann Full Name": "Ann", "Bea Full Name": "Bea"}


def goal_events(rows: list[tuple]) -> pd.DataFrame:
    """Events with only what a list of scorers needs."""
    columns = [
        "period",
        "minute",
        "type_name",
        "team_name",
        "player_name",
        "shot_outcome_name",
        "shot_type_name",
    ]
    return pd.DataFrame(rows, columns=columns)


def test_official_minute_counts_from_one_and_marks_stoppage_time():
    assert official_minute(1, 0) == "1'"
    assert official_minute(1, 46) == "45+2'"
    assert official_minute(2, 46) == "47'"
    assert official_minute(4, 120) == "120+1'"


def test_scorers_groups_goals_and_gives_own_goals_to_the_other_team():
    events = goal_events(
        [
            (1, 9, "Shot", "A", "Ann Full Name", "Goal", "Penalty"),
            (1, 20, "Shot", "A", "Ann Full Name", "Saved", "Open Play"),
            (2, 60, "Shot", "A", "Ann Full Name", "Goal", "Open Play"),
            (2, 70, "Own Goal Against", "A", "Ann Full Name", None, None),
            (2, 70, "Own Goal For", "B", None, None, None),
            (5, 120, "Shot", "B", "Bea Full Name", "Goal", "Penalty"),
        ]
    )
    assert scorers(events, NAMES) == {"A": ["Ann 10' (pen), 61'"], "B": ["Ann 71' (own goal)"]}


def test_shootout_score():
    kicks = [
        (5, 120, "Shot", team, "Ann Full Name", outcome, "Penalty")
        for team, outcome in [("A", "Goal"), ("B", "Saved"), ("A", "Goal"), ("B", "Goal")]
    ]
    assert shootout_score(goal_events(kicks), "A", "B") == "2-1 on penalties"
    assert shootout_score(goal_events([(1, 5, "Pass", "A", "Ann Full Name", None, None)]), "A", "B") == ""


def test_team_numbers_copes_with_a_team_that_never_shot():
    shots = pd.DataFrame(
        {"team": ["A", "A"], "our_xg": [0.5, 0.1], "statsbomb_xg": [0.4, 0.1], "outcome": ["Goal", "Off T"]}
    )
    passes = pd.DataFrame(
        {"team": ["A", "B", "B"], "completed": [True, True, False], "end_x": [90.0, 20.0, 90.0]}
    )
    numbers = team_numbers(shots, passes, ["A", "B"])
    assert numbers.loc["xG (our model)", "A"] == pytest.approx(0.6)
    assert numbers.loc["On target"].tolist() == [1, 0]
    assert numbers.loc["Shots", "B"] == 0
    assert numbers.loc["Passes completed %", "B"] == 50
    assert numbers.loc["Passes in the final third"].tolist() == [1, 0]
