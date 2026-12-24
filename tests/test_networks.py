import numpy as np
import pandas as pd
import pytest

from xg.networks import (
    centralisation,
    centralities,
    compare_teams,
    density,
    first_changes,
    hub_chances,
    links,
    pass_graph,
    positions,
    team_share,
)


def passes_table(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Completed passes, each from (60, 40) to (70, 30)."""
    return pd.DataFrame(pairs, columns=["player", "recipient"]).assign(x=60.0, y=40.0, end_x=70.0, end_y=30.0)


def events_table(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["team_name", "type_name", "period", "clock", "foul_committed_card_name"]
    )


def test_first_changes_finds_each_teams_first_substitution_or_red_card():
    changes = first_changes(
        events_table(
            [
                ("A", "Foul Committed", 1, 20.0, "Yellow Card"),
                ("A", "Substitution", 2, 60.0, None),
                ("A", "Substitution", 2, 70.0, None),
                ("B", "Foul Committed", 2, 55.0, "Second Yellow"),
                ("B", "Substitution", 2, 65.0, None),
            ]
        )
    )
    assert changes == {"A": 60.0, "B": 55.0}


def test_a_team_without_changes_gets_the_whole_match():
    changes = first_changes(
        events_table(
            [
                ("A", "Pass", 1, 1.0, None),
                ("B", "Substitution", 2, 80.0, None),
                ("B", "Pass", 2, 95.0, None),
                ("A", "Shot", 5, 99.0, None),
            ]
        )
    )
    assert changes == {"A": 95.0, "B": 80.0}


def test_positions_average_giving_and_receiving():
    spots = positions(passes_table([("Ann", "Bea"), ("Bea", "Ann"), ("Ann", "Cat")]))
    assert spots.loc["Ann", "touches"] == 3
    assert spots.loc["Ann", "x"] == pytest.approx((60 + 70 + 60) / 3)
    assert spots.loc["Cat", "y"] == 30.0


def test_links_add_up_both_directions():
    pairs = links(passes_table([("Ann", "Bea"), ("Bea", "Ann"), ("Cat", "Ann")]))
    assert pairs.values.tolist() == [["Ann", "Bea", 2], ["Ann", "Cat", 1]]


def star(passes_each: int = 3) -> pd.DataFrame:
    """A team where every pass goes to or from Ann."""
    return passes_table(
        [("Ann", "Bea"), ("Bea", "Ann"), ("Ann", "Cat"), ("Cat", "Ann"), ("Ann", "Dee"), ("Dee", "Ann")]
        * passes_each
    )


def test_pass_graph_has_an_edge_for_each_direction():
    graph = pass_graph(passes_table([("Ann", "Bea"), ("Ann", "Bea"), ("Bea", "Ann"), ("Cat", "Ann")]))
    assert graph["Ann"]["Bea"] == {"passes": 2, "distance": 0.5}
    assert graph["Bea"]["Ann"]["passes"] == 1
    assert not graph.has_edge("Ann", "Cat")


def test_the_middle_of_a_star_is_first_in_everything():
    table = centralities(pass_graph(star()))
    assert (table.idxmax() == "Ann").all()
    assert table.loc["Ann", "betweenness"] == 1  # on every shortest path between two others
    assert table.loc["Bea", "betweenness"] == 0
    assert table["pagerank"].sum() == pytest.approx(1)


def test_a_clear_hub_stays_the_hub_when_the_passes_are_redrawn():
    chances = hub_chances(star(passes_each=10), samples=20)
    assert chances.loc["Ann", "betweenness"] == 1
    assert chances.sum().tolist() == pytest.approx([1] * 5)


def test_density_counts_the_directions_used():
    assert density(np.array([0, 0, 1]), np.array([1, 1, 0])) == pytest.approx(2 / 110)


def test_centralisation_goes_from_a_ring_to_a_star():
    everyone = np.arange(11)
    assert centralisation(everyone, (everyone + 1) % 11) == 0
    assert centralisation(np.zeros(10, dtype=int), np.arange(1, 11)) == pytest.approx(1)


def test_compare_teams_leaves_out_teams_with_too_few_passes():
    passes = pd.concat([star(passes_each=10).assign(team="A"), star(passes_each=1).assign(team="B")])
    table = compare_teams(passes.assign(match_id=1, minutes=45.0))
    assert list(table["team"]) == ["A"]
    assert table.loc[0, "per_90"] == 120
    assert table.loc[0, "fair_centralisation"] > 0.9


def test_team_share_is_one_when_teams_never_change():
    table = pd.DataFrame({"team": ["A", "A", "B", "B"], "same": [1, 1, 5, 5], "mixed": [1, 5, 1, 5]})
    assert team_share(table, "same") == 1
    assert team_share(table, "mixed") <= 0
