"""Reading StatsBomb open data, with a local cache so each file is downloaded only once."""

import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

# StatsBomb's open data on GitHub, frozen at one version (a commit) so the numbers never change.
DATA_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/data"
)
LOGO_URL = DATA_URL.removesuffix("data") + "img/SB - Icon Lockup - Colour positive.png"
CACHE_DIR = Path("data")


def download(url: str, local: Path) -> Path:
    """The file at 'url', saved as 'local' the first time. Afterwards it's only looked up."""
    if not local.exists():
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_suffix(".part")
        partial.write_bytes(response.content)
        partial.replace(local)
    return local


def load_json(path: str, cache_dir: Path = CACHE_DIR) -> list:
    """The open-data file at 'path' (e.g. "events/3869685.json"), downloaded on first use."""
    return json.loads(download(f"{DATA_URL}/{path}", cache_dir / path).read_bytes())


def logo_file(cache_dir: Path = CACHE_DIR) -> Path:
    """StatsBomb's logo, which has to be on everything published from their data."""
    return download(LOGO_URL, cache_dir / "statsbomb-logo.png")


def cached_table(local: Path, make: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """The table saved in the file 'local'. The first time there's no file yet: 'make' works the
    table out, and it's saved for the next time."""
    if not local.exists():
        table = make()
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_suffix(".part")
        table.to_pickle(partial)
        partial.replace(local)
    return pd.read_pickle(local)


def load_competitions() -> pd.DataFrame:
    """One row per competition and season in the open data."""
    return pd.json_normalize(load_json("competitions.json"), sep="_")


def load_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    """One row per match of a competition's season, oldest first."""
    matches = pd.json_normalize(load_json(f"matches/{competition_id}/{season_id}.json"), sep="_")
    matches = matches.rename(
        columns={
            "home_team_home_team_name": "home_team",
            "away_team_away_team_name": "away_team",
            "competition_stage_name": "stage",
        }
    )
    return matches.sort_values(["match_date", "kick_off"], ignore_index=True)


def find_match(match_id: int) -> pd.Series | None:
    """The row of load_matches for a match, whatever competition it's in. None if there's no such match."""
    for season in load_json("competitions.json"):
        ids = season["competition_id"], season["season_id"]
        if any(match["match_id"] == match_id for match in load_json(f"matches/{ids[0]}/{ids[1]}.json")):
            matches = load_matches(*ids)
            return matches[matches["match_id"] == match_id].iloc[0]
    return None


def load_events(match_id: int) -> pd.DataFrame:
    """One row per event of a match, in the order they happened, plus two columns of our own:
    'match_id', and 'clock', the minutes played since kick-off."""
    events = pd.json_normalize(load_json(f"events/{match_id}.json"), sep="_")
    events["match_id"] = match_id
    events["clock"] = match_clock(events)
    return events


def load_nicknames(match_id: int) -> dict[str, str]:
    """The name each player of a match is known by ("Lionel Messi"), from their full name, the one
    the events use ("Lionel Andrés Messi Cuccittini")."""
    return {
        player["player_name"]: player["player_nickname"] or player["player_name"]
        for team in load_json(f"lineups/{match_id}.json")
        for player in team["lineup"]
    }


def match_clock(events: pd.DataFrame) -> pd.Series:
    """Minutes played since kick-off, stoppage time included, half-time breaks left out.

    Each event's 'timestamp' starts again from zero in every period, so we add up how long the earlier
    periods lasted (until each one's last event).
    """
    in_period = pd.to_timedelta(events["timestamp"]).dt.total_seconds() / 60
    period_length = in_period.groupby(events["period"]).max()
    period_start = period_length.cumsum() - period_length
    return period_start[events["period"]].to_numpy() + in_period
