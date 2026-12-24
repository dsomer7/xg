"""Things every test can use: no network, and a small made-up season."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
import requests

HOME, AWAY = "Reds", "Blues"
SQUADS = {
    HOME: ["Ann", "Bea", "Cat", "Dee", "Eve", "Fay", "Gia", "Hal", "Ida", "Jo", "Kay"],
    AWAY: ["Lea", "Mia", "Nia", "Oda", "Pia", "Quy", "Ria", "Sue", "Tia", "Uma", "Val"],
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A test that tries to download something fails at once, on every computer."""

    def refuse(url, **options):
        raise AssertionError(f"a test tried to download {url}")

    monkeypatch.setattr(requests, "get", refuse)


def event(event_id: str, kind: str, team: str, player: str, seconds: float, **details) -> dict:
    """One event in the first half (the match has only one), shaped like StatsBomb's."""
    clock = f"00:{int(seconds) // 60:02}:{int(seconds) % 60:02}.000"
    return {
        "id": event_id,
        "period": 1,
        "timestamp": clock,
        "minute": int(seconds) // 60,
        "type": {"name": kind},
        "team": {"name": team},
        "player": {"name": player},
        "play_pattern": {"name": "Regular Play"},
        **details,
    }


def shot(rng: np.random.Generator, kind: str, outcome: str) -> dict:
    """What makes an event a shot. The closer it is, the higher its made-up xG."""
    x, y = (108.0, 40.0) if kind == "Penalty" else (float(rng.uniform(90, 118)), float(rng.uniform(25, 55)))
    keeper = {"location": [119.0, 40.0], "teammate": False, "position": {"name": "Goalkeeper"}}
    defender = {"location": [x + 1, 41.0], "teammate": False, "position": {"name": "Center Back"}}
    return {
        "location": [x, y],
        "shot": {
            "type": {"name": kind},
            "body_part": {"name": str(rng.choice(["Right Foot", "Left Foot", "Head"]))},
            "outcome": {"name": outcome},
            "technique": {"name": "Normal"},
            "statsbomb_xg": round(0.02 + (x - 90) / 60, 3),
            "freeze_frame": [player | {"player": {"name": "Someone"}} for player in [keeper, defender]],
        },
    }


def match_events(match_id: int) -> list[dict]:
    """A match of 45 minutes: 200 passes, 24 shots, a penalty and a substitution. The Reds win 3-1."""
    rng = np.random.default_rng(match_id)
    events = []

    def add(*what, **details) -> None:
        events.append(event(f"{match_id}-{len(events)}", *what, **details))

    for team, squad in SQUADS.items():
        lineup = {"lineup": [{"player": {"name": name}} for name in squad]}
        add("Starting XI", team, squad[0], 0, tactics=lineup)
    for number in range(200):
        team = HOME if number % 2 else AWAY
        passer, recipient = rng.choice(SQUADS[team], size=2, replace=False)
        start, end = rng.uniform([0, 0], [120, 80], size=(2, 2)).tolist()
        details = {
            "recipient": {"name": str(recipient)},
            "end_location": end,
            "length": 10.0,
            "height": {"name": "Ground Pass"},
        }
        if number == 0:
            details["type"] = {"name": "Kick Off"}
        if number % 5 == 0:
            details["outcome"] = {"name": "Incomplete"}
        details = {"location": start, "pass": details}
        add("Pass", team, str(passer), 5 + 10 * number, **details)
    goals = {(HOME, 0), (HOME, 1), (AWAY, 0)}
    for number in range(12):
        for team, squad in SQUADS.items():
            outcome = "Goal" if (team, number) in goals else "Saved"
            details = shot(rng, "Open Play", outcome)
            add("Shot", team, squad[number % 11], 60 + 150 * number, **details)
    add("Shot", HOME, "Ann", 2100, **shot(rng, "Penalty", "Goal"))
    change = {"replacement": {"name": "Zoe"}, "outcome": {"name": "Tactical"}}
    add("Substitution", HOME, "Bea", 2040, substitution=change)
    add("Half End", HOME, "Ann", 2700)
    return sorted(events, key=lambda one: one["timestamp"])


@pytest.fixture
def fake_season(tmp_path, monkeypatch):
    """Moves the test into an empty folder whose data/ holds season 99/1: six made-up matches, in
    files like StatsBomb's. Nothing in them is real."""
    monkeypatch.chdir(tmp_path)
    season = {"competition_id": 99, "season_id": 1, "competition_name": "Test Cup", "season_name": "2030"}
    matches = [
        {
            "match_id": number,
            "match_date": f"2030-01-0{number}",
            "kick_off": "20:00:00.000",
            "home_score": 3,
            "away_score": 1,
            "home_team": {"home_team_name": HOME},
            "away_team": {"away_team_name": AWAY},
            "competition": {"competition_name": "Test Cup"},
            "season": {"season_name": "2030"},
            "competition_stage": {"name": "Group"},
        }
        for number in range(1, 7)
    ]
    files = {"competitions.json": [season], "matches/99/1.json": matches}
    lineups = [
        {"lineup": [{"player_name": name, "player_nickname": None} for name in [*squad, "Zoe"]]}
        for squad in SQUADS.values()
    ]
    for number in range(1, 7):
        files[f"events/{number}.json"] = match_events(number)
        files[f"lineups/{number}.json"] = lineups
    for name, content in files.items():
        path = tmp_path / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content))
    plt.imsave(tmp_path / "data" / "statsbomb-logo.png", np.ones((32, 200)))  # a plain rectangle
    return tmp_path
