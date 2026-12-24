import pandas as pd
import pytest

from xg import minutes as minutes_module
from xg.minutes import load_minutes, minutes_played

ELEVEN = [{"player": {"name": name}} for name in ["Ann", "Bea"]]  # two are enough


def events_table(rows: list[tuple]) -> pd.DataFrame:
    """Team A's events: (period, minute, clock, type, player, substitute, card). Both teams start with
    Ann and Bea; the match has 48 minutes in the first half and 50 in the second."""
    start = [(1, 0, 0.0, "Starting XI", None, None, None)]
    end = [(1, 47, 48.0, "Half End", None, None, None), (2, 94, 98.0, "Half End", None, None, None)]
    columns = [
        "period",
        "minute",
        "clock",
        "type_name",
        "player_name",
        "substitution_replacement_name",
        "foul_committed_card_name",
    ]
    events = pd.DataFrame(start + rows + end, columns=columns).sort_values("clock", kind="stable")
    return events.assign(team_name="A", tactics_lineup=[ELEVEN] * len(events))


def played(rows: list[tuple]) -> dict[str, tuple[int, float]]:
    table = minutes_played(events_table(rows)).set_index("player")
    return {name: (row.minutes, pytest.approx(row.on_pitch)) for name, row in table.iterrows()}


def test_a_whole_match_is_90_official_minutes_and_more_real_ones():
    assert played([])["Ann"] == (90, 98.0)


def test_a_substitution_shares_the_match():
    table = played([(2, 60, 63.0, "Substitution", "Ann", "Cat", None)])
    assert table["Ann"] == (60, 63.0)
    assert table["Cat"] == (30, 35.0)


def test_coming_on_in_stoppage_time_is_no_official_minute():
    assert played([(2, 92, 95.0, "Substitution", "Ann", "Cat", None)])["Cat"] == (0, 3.0)


def test_a_red_card_ends_the_match_for_the_player():
    table = played(
        [
            (1, 30, 30.0, "Foul Committed", "Ann", None, "Second Yellow"),
            (1, 40, 40.0, "Foul Committed", "Bea", None, "Yellow Card"),
        ]
    )
    assert table == {"Ann": (30, 30.0), "Bea": (90, 98.0)}


def test_a_red_card_for_someone_on_the_bench_changes_nothing():
    assert "Zoe" not in played([(1, 30, 30.0, "Foul Committed", "Zoe", None, "Red Card")])


def test_treatment_counts_as_official_time_but_not_as_time_on_the_pitch():
    away = [(1, 20, 20.0, "Player Off", "Ann", None, None), (1, 24, 24.0, "Player On", "Ann", None, None)]
    assert played(away)["Ann"] == (90, 94.0)


def test_leaving_injured_without_coming_back():
    assert played([(2, 80, 83.0, "Player Off", "Ann", None, None)])["Ann"] == (80, 83.0)


def test_extra_time_counts_and_the_shootout_does_not():
    extra = [
        (3, 105, 114.0, "Half End", None, None, None),
        (4, 121, 131.0, "Half End", None, None, None),
        (5, 121, 140.0, "Shot", "Ann", None, None),
    ]
    assert played(extra)["Ann"] == (120, 131.0)


def test_load_minutes_puts_the_matches_together(tmp_path, monkeypatch):
    monkeypatch.setattr(minutes_module, "load_matches", lambda *ids: pd.DataFrame({"match_id": [7, 8]}))
    monkeypatch.setattr(minutes_module, "load_events", lambda match_id: events_table([]))
    table = load_minutes(1, 1, tmp_path)
    assert table.groupby("match_id")["minutes"].sum().to_dict() == {7: 180, 8: 180}
