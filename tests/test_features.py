import pytest

from xg.features import distance_to_goal, goal_angle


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