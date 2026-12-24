import pandas as pd
import pytest

from xg import features as features_module
from xg.features import (
    FAR,
    FEATURES,
    add_player_features,
    distance_to_goal,
    goal_angle,
    in_cone,
    load_features,
)
from xg.freeze import players_in_frames


def test_penalty_spot():
    assert distance_to_goal(108, 40) == pytest.approx(12)
    assert goal_angle(108, 40) == pytest.approx(36.87, abs=0.01)  # 2 * atan(4 / 12)


def test_on_the_goal_line():
    assert goal_angle(120, 40) == pytest.approx(180)  # between the posts: the goal is all around you
    assert goal_angle(120, 30) == pytest.approx(0)  # beside the post: no goal to aim at


def test_both_sides_look_the_same():
    assert goal_angle(100, 30) == pytest.approx(goal_angle(100, 50))
    assert distance_to_goal(100, 30) == pytest.approx(distance_to_goal(100, 50))


def test_further_away_the_goal_looks_smaller():
    assert goal_angle(60, 40) == pytest.approx(7.63, abs=0.01)  # 2 * atan(4 / 60)
    assert goal_angle(60, 40) < goal_angle(90, 40) < goal_angle(108, 40)


def test_in_cone_from_the_penalty_spot():
    assert in_cone(108, 40, 114, 40)  # straight in front
    assert in_cone(108, 40, 114, 41.9)  # halfway to goal the triangle is 4 wide: y from 38 to 42
    assert not in_cone(108, 40, 114, 42.1)
    assert not in_cone(108, 40, 114, 37.9)
    assert not in_cone(108, 40, 102, 40)  # behind the shooter


def test_in_cone_from_the_side():
    assert in_cone(110, 20, 115, 30)  # on the line to the middle of the goal
    assert not in_cone(110, 20, 115, 40)  # in front of goal, but not in the way


def player(x: float, y: float, teammate: bool = False, position: str = "Center Back") -> dict:
    """One entry of a freeze frame."""
    return {
        "location": [x, y],
        "player": {"name": "Someone"},
        "position": {"name": position},
        "teammate": teammate,
    }


def with_player_features(*frames) -> pd.DataFrame:
    """One shot from the penalty spot for each freeze frame, with the opponents' features."""
    shots = pd.DataFrame(
        {"id": [f"shot-{n}" for n in range(len(frames))], "x": 108.0, "y": 40.0, "freeze_frame": list(frames)}
    )
    return add_player_features(shots, players_in_frames(shots))


def test_player_features_count_opponents_only():
    shot = with_player_features(
        [
            player(119, 40, position="Goalkeeper"),
            player(114, 41),  # in the way
            player(108, 43),  # level with the ball, 3 yards to the side
            player(110, 40, teammate=True),  # in the way, but a teammate
        ]
    ).iloc[0]
    assert shot["defenders_in_cone"] == 1
    assert shot["nearest_defender"] == pytest.approx(3)
    assert shot["keeper_in_cone"] == 1
    assert shot["keeper_off_line"] == pytest.approx(1)


def test_player_features_when_someone_is_missing():
    shots = with_player_features(
        [player(119, 40, position="Goalkeeper")],  # no defender anywhere
        [player(80, 40)],  # a defender too far away to matter, and no goalkeeper
        float("nan"),  # no freeze frame at all
    )
    assert list(shots["defenders_in_cone"][:2]) == [0, 0]
    assert list(shots["nearest_defender"][:2]) == [FAR, FAR]
    assert list(shots["keeper_off_line"].isna()) == [False, True, True]
    assert list(shots["defenders_in_cone"].isna()) == [False, False, True]


def test_load_features_leaves_out_penalties(monkeypatch):
    frame = [player(119, 40, position="Goalkeeper"), player(114, 41)]
    shots = pd.DataFrame(
        {
            "id": ["a", "b"],
            "x": [108.0, 108.0],
            "y": [40.0, 40.0],
            "shot_type": ["Penalty", "Open Play"],
            "freeze_frame": [float("nan"), frame],
            "body_part": "Head",
            "assist": "cross",
        }
    )
    monkeypatch.setattr(features_module, "load_shots", lambda tournaments: shots)
    loaded = load_features({"Any Cup": (1, 1)})
    assert list(loaded["id"]) == ["b"]
    assert loaded[FEATURES].notna().all(axis=None)
