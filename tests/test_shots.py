import pandas as pd
import pytest

from xg import shots as shots_module
from xg.shots import flip, goals_by_team, load_competition_shots, load_shots, shots_from_events, summarise


def shot(team: str, outcome: str, period: int = 1, location=(108.0, 40.0), **flags) -> dict:
    """A shot event shaped like StatsBomb's JSON, with only the fields we use.
    Flags such as one_on_one=True go into the shot's own block."""
    return {
        "id": "a-shot",
        "period": period,
        "minute": 10,
        "type": {"name": "Shot"},
        "team": {"name": team},
        "player": {"name": "Someone"},
        "location": list(location),
        "play_pattern": {"name": "Regular Play"},
        "shot": {
            "type": {"name": "Open Play"},
            "body_part": {"name": "Right Foot"},
            "outcome": {"name": outcome},
            "statsbomb_xg": 0.1,
            "technique": {"name": "Normal"},
            "freeze_frame": [],
            **flags,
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


def test_flags_are_false_when_missing():
    events = events_table([shot("A", "Goal", one_on_one=True), shot("A", "Saved")])
    shots = shots_from_events(events)
    assert list(shots["one_on_one"]) == [True, False]
    assert list(shots["open_goal"]) == [False, False]  # no shot has this flag: no column at all


def pass_event(pass_id: str, **flags) -> dict:
    """A pass, with StatsBomb's flags in the pass's own block."""
    return {**other("Pass", "A"), "id": pass_id, "pass": {"length": 20.0, **flags}}


def test_assist_type_looks_up_the_pass_before_the_shot():
    events = events_table(
        [
            pass_event("p1", cross=True),
            shot("A", "Saved", key_pass_id="p1"),
            pass_event("p2", cross=True, cut_back=True),
            shot("A", "Saved", key_pass_id="p2"),
            pass_event("p3", through_ball=True),
            shot("A", "Goal", key_pass_id="p3"),
            pass_event("p4"),
            shot("A", "Saved", key_pass_id="p4"),
            shot("A", "Saved"),
        ]
    )
    assists = ["cross", "cut-back", "through ball", "other pass", "none"]
    assert list(shots_from_events(events)["assist"]) == assists


def test_assist_is_none_when_no_shot_in_the_match_was_assisted():
    events = events_table([pass_event("p1"), shot("A", "Saved")])
    assert list(shots_from_events(events)["assist"]) == ["none"]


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


def test_summarise_adds_up_each_group():
    shots = pd.DataFrame(
        {
            "team": ["A", "A", "A", "B"],
            "goal": [True, False, False, True],
            "statsbomb_xg": [0.5, 0.1, 0.3, 0.2],
        }
    )
    table = summarise(shots, "team")
    assert list(table["shots"]) == [3, 1]
    assert list(table["goals"]) == [1, 1]
    assert table.loc["A", "xg"] == pytest.approx(0.9)
    assert table.loc["A", "conversion"] == pytest.approx(1 / 3)
    assert table.loc["A", "xg_per_shot"] == pytest.approx(0.3)


def fake_competition(monkeypatch, home_score: int) -> None:
    """One match, A v B, whose events hold one goal by A and whose official result is
    'home_score'-0. Replaces load_matches and load_events, so nothing is downloaded."""
    matches = pd.DataFrame(
        {
            "match_id": [7],
            "home_team": ["A"],
            "away_team": ["B"],
            "home_score": [home_score],
            "away_score": [0],
        }
    )
    events = events_table([shot("A", "Goal"), other("Pass", "B")])
    monkeypatch.setattr(shots_module, "load_matches", lambda competition_id, season_id: matches)
    monkeypatch.setattr(shots_module, "load_events", lambda match_id: events)


def test_load_competition_shots_collects_the_shots(monkeypatch):
    fake_competition(monkeypatch, home_score=1)
    assert len(load_competition_shots(1, 1)) == 1


def test_load_competition_shots_rejects_a_wrong_score(monkeypatch):
    fake_competition(monkeypatch, home_score=2)
    with pytest.raises(ValueError, match="match 7"):
        load_competition_shots(1, 1)


def test_load_shots_works_each_season_out_once(tmp_path, monkeypatch):
    calls = []

    def fake_load(competition_id, season_id):
        calls.append((competition_id, season_id))
        return pd.DataFrame({"match_id": [competition_id], "goal": [True]})

    monkeypatch.setattr(shots_module, "load_competition_shots", fake_load)
    tournaments = {"Cup A": (1, 10), "Cup B": (2, 20)}

    first = load_shots(tournaments, tmp_path)
    second = load_shots(tournaments, tmp_path)

    pd.testing.assert_frame_equal(first, second)
    assert calls == [(1, 10), (2, 20)]
    assert list(first["tournament"]) == ["Cup A", "Cup B"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1-10.pkl", "2-20.pkl"]
