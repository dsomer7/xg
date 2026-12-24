import pandas as pd
import pytest

from xg.simulate import result_chances, simulate_match


def test_certain_shots_give_the_same_score_every_time():
    shots = pd.DataFrame({"team": ["A", "A", "B"], "xg": [1.0, 0.0, 1.0]})
    goals = simulate_match(shots, ["A", "B", "C"], "xg", simulations=100)
    assert list(goals.columns) == ["A", "B", "C"]
    assert (goals["A"] == 1).all() and (goals["B"] == 1).all()
    assert (goals["C"] == 0).all()  # a team with no shots scores no goals


def test_two_even_chances():
    shots = pd.DataFrame({"team": ["A", "A"], "xg": [0.5, 0.5]})
    goals = simulate_match(shots, ["A"], "xg", simulations=100_000)
    shares = goals["A"].value_counts(normalize=True)
    assert shares[0] == pytest.approx(0.25, abs=0.01)
    assert shares[1] == pytest.approx(0.50, abs=0.01)
    assert shares[2] == pytest.approx(0.25, abs=0.01)


def test_result_chances_add_up_to_one():
    goals = pd.DataFrame({"A": [2, 1, 0, 1], "B": [0, 1, 1, 0]})
    assert result_chances(goals, "A", "B") == {"A": 0.5, "draw": 0.25, "B": 0.25}
