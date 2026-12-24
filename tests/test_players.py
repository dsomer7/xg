import pandas as pd
import pytest

from xg.players import match_by_match, per_90_interval, season_table

MINUTES = pd.DataFrame(
    {"match_id": [1, 2, 1], "team": "A", "player": ["Ann", "Ann", "Bea"], "minutes": [90, 45, 90]}
)
SHOTS = pd.DataFrame(
    {
        "match_id": [1, 1, 1],
        "team": "A",
        "player": "Ann",
        "goal": [True, False, True],
        "shot_type": ["Open Play", "Free Kick", "Penalty"],
        "our_xg": [0.5, 0.1, 0.7],
    }
)


def test_match_by_match_keeps_matches_without_shots_and_penalties_apart():
    games = match_by_match(SHOTS, MINUTES)
    assert games["minutes"].tolist() == [90, 45, 90]
    assert games["shots"].tolist() == [2, 0, 0]
    assert games["goals"].tolist() == [1, 0, 0]
    assert games["penalty_goals"].tolist() == [1, 0, 0]
    assert games.loc[0, "xg"] == pytest.approx(0.6)
    assert games.loc[0, "variance"] == pytest.approx(0.5 * 0.5 + 0.1 * 0.9)


def test_season_table_divides_by_all_the_minutes():
    table = season_table(match_by_match(SHOTS, MINUTES), least=100)
    assert list(table.index) == ["Ann"]  # Bea has only 90 minutes
    assert table.loc["Ann", "matches"] == 2
    assert table.loc["Ann", "xg_90"] == pytest.approx(0.6 * 90 / 135)


def test_per_90_interval_has_no_width_when_every_match_is_the_same():
    assert per_90_interval([0.5, 0.5], [90, 90]) == pytest.approx((0.5, 0.5))
    low, high = per_90_interval([0, 1, 0, 1], [90, 90, 90, 90])
    assert low < 0.5 < high
