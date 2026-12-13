"""What an xG model knows about a shot. For now: how far from goal, and how much of it can be seen."""

import numpy as np 
import pandas as pd 

GOAL_X = 120.0  # the goal line
GOAL_Y = 40.0   # the middle of the goal
GOAL_WIDTH = 8.0   # between the posts, from y = 36 to y = 44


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
    