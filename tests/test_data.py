import pandas as pd
import pytest
import requests

from xg import data
from xg.data import cached_table, find_match, load_json, load_nicknames, match_clock


class FakeResponse:
    """Stands in for what requests.get returns, without touching the network."""

    def __init__(self, content: bytes, status: int = 200) -> None:
        self.content = content
        self.status = status

    def raise_for_status(self) -> None:
        if self.status != 200:
            raise requests.HTTPError(f"{self.status} error")


def test_load_json_reads_the_cache(tmp_path):
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "1.json").write_text('[{"id": "a"}]')
    assert load_json("events/1.json", tmp_path) == [{"id": "a"}]


def test_load_json_downloads_only_once(tmp_path, monkeypatch):
    urls = []

    def fake_get(url, timeout):
        urls.append(url)
        return FakeResponse(b'[{"id": "b"}]')

    monkeypatch.setattr(requests, "get", fake_get)

    first = load_json("events/2.json", tmp_path)
    second = load_json("events/2.json", tmp_path)

    assert first == second == [{"id": "b"}]
    assert urls == [f"{data.DATA_URL}/events/2.json"]
    assert [p.name for p in (tmp_path / "events").iterdir()] == ["2.json"]


def test_load_json_caches_nothing_when_the_download_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "get", lambda url, timeout: FakeResponse(b"", status=404))

    with pytest.raises(requests.HTTPError):
        load_json("events/3.json", tmp_path)
    assert not (tmp_path / "events" / "3.json").exists()


def test_match_clock_carries_on_across_periods():
    events = pd.DataFrame(
        {
            "period": [1, 1, 2, 2],
            "timestamp": ["00:00:00.000", "00:47:30.000", "00:00:00.000", "00:10:00.000"],
        }
    )
    assert list(match_clock(events)) == pytest.approx([0, 47.5, 47.5, 57.5])


def test_load_nicknames_falls_back_to_the_full_name(monkeypatch):
    lineups = [
        {"lineup": [{"player_name": "Lionel Andrés Messi Cuccittini", "player_nickname": "Lionel Messi"}]},
        {"lineup": [{"player_name": "Hugo Lloris", "player_nickname": None}]},
    ]
    monkeypatch.setattr(data, "load_json", lambda path: lineups)
    assert load_nicknames(1) == {
        "Lionel Andrés Messi Cuccittini": "Lionel Messi",
        "Hugo Lloris": "Hugo Lloris",
    }


def test_cached_table_is_made_only_once(tmp_path):
    calls = []

    def make() -> pd.DataFrame:
        calls.append("made")
        return pd.DataFrame({"passes": [3, 4]})

    first = cached_table(tmp_path / "new" / "table.pkl", make)
    second = cached_table(tmp_path / "new" / "table.pkl", make)
    pd.testing.assert_frame_equal(first, second)
    assert calls == ["made"]


def test_find_match_looks_through_the_seasons(monkeypatch):
    files = {
        "competitions.json": [{"competition_id": 1, "season_id": 1}, {"competition_id": 2, "season_id": 5}],
        "matches/1/1.json": [{"match_id": 10, "match_date": "2020-01-01", "kick_off": "20:00"}],
        "matches/2/5.json": [
            {"match_id": 20, "match_date": "2020-01-02", "kick_off": "20:00"},
            {"match_id": 21, "match_date": "2020-01-03", "kick_off": "20:00"},
        ],
    }
    monkeypatch.setattr(data, "load_json", lambda path: files[path])
    assert find_match(21)["match_date"] == "2020-01-03"
    assert find_match(99) is None
