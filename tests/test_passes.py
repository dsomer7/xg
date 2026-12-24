import pandas as pd
import pytest

from xg.passes import completion, pass_pairs, passes_from_events


def pass_event(player: str, recipient: str | None, outcome: str | None = None, period: int = 1) -> dict:
    """One pass, shaped like StatsBomb's JSON: a completed pass has no outcome at all."""
    details = {
        "end_location": [70.0, 30.0],
        "length": 14.1,
        "height": {"name": "Ground Pass"},
        "type": {"name": "Corner"},
    }
    if recipient:
        details["recipient"] = {"name": recipient}
    if outcome:
        details["outcome"] = {"name": outcome}
    return {
        "id": "p",
        "period": period,
        "minute": 3,
        "type": {"name": "Pass"},
        "team": {"name": "A"},
        "player": {"name": player},
        "location": [60.0, 40.0],
        "pass": details,
    }


def passes_table(raw: list[dict]) -> pd.DataFrame:
    """Fake events, flattened the way load_events does, and turned into passes."""
    return passes_from_events(pd.json_normalize(raw, sep="_").assign(match_id=1, clock=3.0))


def test_a_pass_without_an_outcome_is_completed():
    passes = passes_table(
        [pass_event("Ann", "Bea"), pass_event("Ann", "Bea", "Incomplete"), pass_event("Ann", None, "Out")]
    )
    assert list(passes["completed"]) == [True, False, False]
    assert list(passes["x"]) == [60.0] * 3
    assert list(passes["end_y"]) == [30.0] * 3


def test_only_passes_from_the_match_itself():
    shot = pass_event("Ann", None, "Out") | {"type": {"name": "Shot"}}
    passes = passes_table([pass_event("Ann", "Bea", "Out"), shot, pass_event("Ann", "Bea", period=5)])
    assert len(passes) == 1


def test_completion_counts_each_group():
    passes = passes_table(
        [pass_event("Ann", "Bea"), pass_event("Ann", "Bea", "Out"), pass_event("Bea", "Ann")]
    )
    table = completion(passes, "player")
    assert list(table["passes"]) == [2, 1]
    assert table.loc["Ann", "share"] == pytest.approx(0.5)


def test_pass_pairs_counts_completed_passes_in_each_direction():
    passes = passes_table(
        [
            pass_event("Bea", "Ann"),
            pass_event("Ann", "Bea"),
            pass_event("Ann", "Bea"),
            pass_event("Ann", "Bea", "Incomplete"),
        ]
    )
    pairs = pass_pairs(passes)
    assert list(pairs["player"]) == ["Ann", "Bea"]
    assert list(pairs["passes"]) == [2, 1]
