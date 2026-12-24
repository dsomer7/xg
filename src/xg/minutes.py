"""How long each player was on the pitch, worked out from a match's events."""

from pathlib import Path

import pandas as pd

from xg.data import CACHE_DIR, cached_table, load_events, load_matches
from xg.networks import RED_CARDS
from xg.shots import PERIOD_END, SHOOTOUT

MINUTES_DIR = CACHE_DIR / "minutes-v1"  # a new number whenever minutes_played changes


def stays(events: pd.DataFrame) -> pd.DataFrame:
    """One row for each time a player came onto the pitch and left it again, in official minutes
    (stoppage time not counted) and on our own clock (counted). The shoot-out isn't playing time."""
    events = events[events["period"] != SHOOTOUT]
    minute = events["minute"].clip(upper=events["period"].map(PERIOD_END))
    end = (PERIOD_END[events["period"].max()], events["clock"].max())
    on = {}  # who is on the pitch now: (team, player) -> since when
    rows = []

    def leave(player: tuple[str, str], now: tuple[float, float]) -> None:
        if player in on:  # a substitute can be sent off without having played
            since = on.pop(player)
            rows.append((*player, since[0], now[0], since[1], now[1]))

    for event, now in zip(events.to_dict("records"), zip(minute, events["clock"])):
        kind, team, player = event["type_name"], event["team_name"], event.get("player_name")
        if kind == "Starting XI":
            for starter in event["tactics_lineup"]:
                on[team, starter["player"]["name"]] = (0, 0.0)
        elif kind == "Substitution":
            leave((team, player), now)
            on[team, event["substitution_replacement_name"]] = now
        elif kind == "Player Off":
            leave((team, player), now)
        elif kind == "Player On":
            on[team, player] = now
        elif (
            event.get("foul_committed_card_name") in RED_CARDS
            or event.get("bad_behaviour_card_name") in RED_CARDS
        ):
            leave((team, player), now)
    for player in list(on):
        leave(player, end)
    columns = ["team", "player", "from_minute", "to_minute", "from_clock", "to_clock"]
    return pd.DataFrame(rows, columns=columns)


def minutes_played(events: pd.DataFrame) -> pd.DataFrame:
    """One row per player who took part. 'minutes': the official ones, from coming on to leaving for
    good. 'on_pitch': real time, with stoppage time and without the spells off for treatment."""
    table = stays(events)
    table["on_pitch"] = table["to_clock"] - table["from_clock"]
    table = table.groupby(["team", "player"], sort=False).agg(
        from_minute=("from_minute", "min"), to_minute=("to_minute", "max"), on_pitch=("on_pitch", "sum")
    )
    table["minutes"] = table["to_minute"] - table["from_minute"]
    return table[["minutes", "on_pitch"]].reset_index()


def load_minutes(competition_id: int, season_id: int, cache_dir: Path = MINUTES_DIR) -> pd.DataFrame:
    """minutes_played for every match of a season, in one table. Worked out once, then kept."""

    def make() -> pd.DataFrame:
        print(f"Working out the minutes of competition {competition_id}, season {season_id}...")
        matches = load_matches(competition_id, season_id)
        return pd.concat(
            [minutes_played(load_events(match)).assign(match_id=match) for match in matches["match_id"]],
            ignore_index=True,
        )

    return cached_table(cache_dir / f"{competition_id}-{season_id}.pkl", make)
