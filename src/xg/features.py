"""What an xG model knows about a shot: where it was taken from, who stood in the way, and how the
ball got there."""

import numpy as np
import pandas as pd

from xg.freeze import players_in_frames
from xg.shots import load_shots

GOAL_X = 120.0  # the goal line
GOAL_Y = 40.0  # the middle of the goal
GOAL_WIDTH = 8.0  # between the posts, from y = 36 to y = 44
FAR = 10.0  # a defender further away than this makes no difference to the shooter

# The features of our best model, by where they come from.
LOCATION = ["distance", "angle"]
PLAYERS = ["defenders_in_cone", "nearest_defender", "keeper_in_cone", "keeper_off_line"]
CONTEXT = ["body_part", "assist"]
FEATURES = LOCATION + PLAYERS + CONTEXT


def distance_to_goal(x, y):
    """Straight-line distance from (x, y) to the middle of the goal, in StatsBomb units."""
    return np.hypot(GOAL_X - x, y - GOAL_Y)


def goal_angle(x, y):
    """The angle, in degrees, between the lines from (x, y) to the two posts:
    how wide the goal looks from where the shot is taken."""
    dx = GOAL_X - x
    dy = y - GOAL_Y
    radians = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2) ** 2)
    return np.degrees(radians)


def add_features(shots: pd.DataFrame) -> pd.DataFrame:
    """The shots with two more columns, 'distance' and 'angle'."""
    return shots.assign(
        distance=distance_to_goal(shots["x"], shots["y"]),
        angle=goal_angle(shots["x"], shots["y"]),
    )


def in_cone(x, y, player_x, player_y):
    """True where a player stands inside the triangle between a shot from (x, y) and the two posts."""

    def side(post_y):
        """Above 0 on one side of the line from the shot to a post, below 0 on the other."""
        return (GOAL_X - x) * (player_y - y) - (post_y - y) * (player_x - x)

    between = (side(GOAL_Y - GOAL_WIDTH / 2) >= 0) & (side(GOAL_Y + GOAL_WIDTH / 2) <= 0)
    return between & (player_x >= x)


def add_player_features(shots: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """The shots with four more columns about the opponents, from freeze.players_in_frames.
    What a freeze frame doesn't tell us is NaN."""
    opponents = players[~players["teammate"]].merge(shots[["id", "x", "y"]], on="id", suffixes=("", "_shot"))
    opponents = opponents.assign(
        in_cone=in_cone(opponents["x_shot"], opponents["y_shot"], opponents["x"], opponents["y"]),
        to_ball=np.hypot(opponents["x"] - opponents["x_shot"], opponents["y"] - opponents["y_shot"]),
    )
    defenders = opponents[~opponents["goalkeeper"]].groupby("id")
    keepers = opponents[opponents["goalkeeper"]].set_index("id")
    has_frame = shots["freeze_frame"].notna()
    return shots.assign(
        defenders_in_cone=shots["id"].map(defenders["in_cone"].sum()).fillna(0).where(has_frame),
        nearest_defender=shots["id"]
        .map(defenders["to_ball"].min())
        .fillna(FAR)
        .clip(upper=FAR)
        .where(has_frame),
        keeper_in_cone=shots["id"].map(keepers["in_cone"]).astype(float),
        keeper_off_line=GOAL_X - shots["id"].map(keepers["x"]),
    )


def load_features(tournaments: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Every shot of several competition seasons except penalties, with all our features."""
    shots = load_shots(tournaments)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    return add_player_features(shots, players_in_frames(shots))
