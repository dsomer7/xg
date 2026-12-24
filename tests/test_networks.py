import pandas as pd
import pytest

from xg.networks import first_changes, links, positions


def passes_table(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Completed passes, each from (60, 40) to (70, 30)."""
    return pd.DataFrame(pairs, columns=["player", "recipient"]).assign(x=60.0, y=40.0, end_x=70.0, end_y=30.0)


def events_table(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["team_name", "type_name", "period", "clock", "foul_committed_card_name"])


def test_first_changes_finds_each_teams_first_substitution_or_red_card():
    changes = first_changes(events_table([
        ("A", "Foul Committed", 1, 20.0, "Yellow Card"),
        ("A", "Substitution", 2, 60.0, None),
        ("A", "Substitution", 2, 70.0, None),
        ("B", "Foul Committed", 2, 55.0, "Second Yellow"),
        ("B", "Substitution", 2, 65.0, None),
    ]))
    assert changes == {"A": 60.0, "B": 55.0}


def test_a_team_without_changes_gets_the_whole_match():
    changes = first_changes(events_table([
        ("A", "Pass", 1, 1.0, None), ("B", "Substitution", 2, 80.0, None), ("B", "Pass", 2, 95.0, None),
        ("A", "Shot", 5, 99.0, None),
    ]))
    assert changes == {"A": 95.0, "B": 80.0}


def test_positions_average_giving_and_receiving():
    spots = positions(passes_table([("Ann", "Bea"), ("Bea", "Ann"), ("Ann", "Cat")]))
    assert spots.loc["Ann", "touches"] == 3
    assert spots.loc["Ann", "x"] == pytest.approx((60 + 70 + 60) / 3)
    assert spots.loc["Cat", "y"] == 30.0


def test_links_add_up_both_directions():
    pairs = links(passes_table([("Ann", "Bea"), ("Bea", "Ann"), ("Cat", "Ann")]))
    assert pairs.values.tolist() == [["Ann", "Bea", 2], ["Ann", "Cat", 1]]
