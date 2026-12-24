import pandas as pd

from xg.freeze import players_in_frames


def player(name: str, x: float, y: float, teammate: bool = False, position: str = "Center Back") -> dict:
    """One entry of a freeze frame, shaped like StatsBomb's JSON."""
    return {
        "location": [x, y],
        "player": {"name": name},
        "position": {"name": position},
        "teammate": teammate,
    }


def test_players_in_frames_has_one_row_per_player():
    frame = [player("Keeper", 119, 40, position="Goalkeeper"), player("Friend", 100, 30, teammate=True)]
    shots = pd.DataFrame({"id": ["a", "b"], "freeze_frame": [frame, [player("Back", 110, 41)]]})
    players = players_in_frames(shots)
    assert list(players["id"]) == ["a", "a", "b"]
    assert list(players["player"]) == ["Keeper", "Friend", "Back"]
    assert list(players["x"]) == [119, 100, 110]
    assert list(players["y"]) == [40, 30, 41]
    assert list(players["teammate"]) == [False, True, False]
    assert list(players["goalkeeper"]) == [True, False, False]


def test_a_shot_without_a_freeze_frame_has_no_rows():
    shots = pd.DataFrame({"id": ["penalty", "b"], "freeze_frame": [float("nan"), [player("Back", 110, 41)]]})
    assert list(players_in_frames(shots)["id"]) == ["b"]
    assert len(players_in_frames(shots.head(1))) == 0
    assert "teammate" in players_in_frames(shots.head(1))  # no rows, but still the same columns
