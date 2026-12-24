"""Freeze frames: where the other players stood at the moment of each shot."""

import pandas as pd


def players_in_frames(shots: pd.DataFrame) -> pd.DataFrame:
    """One row per player in the shots' freeze frames. 'id' says which shot the row belongs to.
    A shot without a freeze frame (most penalties) has no rows."""
    rows = [
        {
            "id": shot_id,
            "player": player["player"]["name"],
            "x": player["location"][0],
            "y": player["location"][1],
            "teammate": player["teammate"],
            "goalkeeper": player["position"]["name"] == "Goalkeeper",
        }
        for shot_id, frame in zip(shots["id"], shots["freeze_frame"])
        if isinstance(frame, list)
        for player in frame
    ]
    return pd.DataFrame(rows, columns=["id", "player", "x", "y", "teammate", "goalkeeper"])
