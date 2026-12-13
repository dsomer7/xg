import pandas as pd

from xg.shots import flip, goals_by_team, shots_from_events


def shot(team: str, outcome: str, period: int = 1, location=(108.0, 40.0)) -> dict:
    """A shot event shaped like StatsBomb's JSON, with only the fields we use."""
    return {
        "id": "a-shot",
        "period": period,
        "minute": 10,
        "type": {"name": "Shot"},
        "team": {"name": team},
        "player": {"name": "Someone"},
        "location": list(location),
        "shot": {
            "type": {"name": "Open Play"},
            "body_part": {"name": "Right Foot"},
            "outcome": {"name": outcome},
            "statsbomb_xg": 0.1,
        },
    }


def other(type_name: str, team: str) -> dict:
    """Any other event: a pass, an own goal..."""
    return {"id": "other", "period": 1, "minute": 10, "type": {"name": type_name}, "team": {"name": team}}


def events_table(raw: list[dict]) -> pd.DataFrame:
    """Flatten fake events the same way load_events does."""
    events = pd.json_normalize(raw, sep="_")
    events["match_id"] = 1
    events["clock"] = 10.0
    return events


def test_shots_from_events_keeps_only_shots_and_splits_the_location():
    events = events_table([other("Pass", "A"), shot("A", "Saved", location=(100.0, 30.0))])
    shots = shots_from_events(events)
    assert len(shots) == 1
    assert shots.loc[0, "x"] == 100.0
    assert shots.loc[0, "y"] == 30.0


def test_shots_from_events_leaves_out_the_shootout():
    events = events_table([shot("A", "Goal"), shot("A", "Goal", period=5), shot("B", "Saved", period=5)])
    assert len(shots_from_events(events)) == 1


def test_goal_is_true_only_for_goals():
    events = events_table([shot("A", "Goal"), shot("A", "Post"), shot("A", "Saved")])
    assert list(shots_from_events(events)["goal"]) == [True, False, False]


def test_goals_by_team_gives_own_goals_to_the_other_team():
    events = events_table([shot("A", "Goal"), other("Own Goal Against", "A"), other("Own Goal For", "B")])
    assert goals_by_team(events) == {"A": 1, "B": 1}


def test_goals_by_team_ignores_the_shootout():
    events = events_table([shot("A", "Goal"), shot("B", "Goal", period=5)])
    assert goals_by_team(events) == {"A": 1, "B": 0}
    
    
def test_flip_sends_a_shot_to_the_other_end_and_side():
    flipped = flip(pd.DataFrame({"x": [108.0, 100.0], "y": [40.0, 30.0]}))
    assert list(flipped["x"]) == [12.0, 20.0]
    assert list(flipped["y"]) == [40.0, 50.0]


def test_flip_twice_changes_nothing():
    shots = pd.DataFrame({"x": [100.0, 115.5], "y": [30.0, 62.0]})
    pd.testing.assert_frame_equal(flip(flip(shots)), shots)