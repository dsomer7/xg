"""What each command of the program does."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xg.config import Config, UserError
from xg.data import find_match, load_competitions, load_events, load_matches, load_nicknames
from xg.evaluate import scores
from xg.features import FEATURES, load_features
from xg.minutes import load_minutes
from xg.model import cross_validated_xg, fit_boosting, fit_model
from xg.passes import passes_from_events
from xg.players import match_by_match, season_table
from xg.report import match_report, player_report, rate_match, rate_shots, scorers, team_numbers
from xg.shots import MEN_TOURNAMENTS, load_shots
from xg.store import SavedModel, load_model, save_model

MODELS = {"logistic": fit_model, "boosting": fit_boosting}
GROUPS = {"men-tournaments": MEN_TOURNAMENTS}


def season_name(ids: tuple[int, int]) -> str:
    """The name of a competition's season, such as "La Liga 2014/2015"."""
    table = load_competitions()
    found = table[(table["competition_id"] == ids[0]) & (table["season_id"] == ids[1])]
    if found.empty:
        raise UserError(f"the open data has no season {ids[0]}/{ids[1]}: 'xg matches' lists them all")
    return f"{found.iloc[0]['competition_name']} {found.iloc[0]['season_name']}"


def save_report(fig: plt.Figure, folder: str, name: str) -> None:
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved {path}")


def model_note(saved: SavedModel, match_ids) -> str:
    """One line on where the xG comes from, for the foot of a report. It says so if the model has
    learned from what it's rating."""
    seen = sum(saved.has_seen(match_id) for match_id in match_ids)
    training = f"{saved.info['kind']}, trained on {saved.info['shots']} shots"
    return f"xG by our own model ({training}, matches of this report among them: {seen})"


def train(args: argparse.Namespace, config: Config) -> None:
    seasons = {}
    for wanted in args.competitions:
        seasons |= GROUPS[wanted] if wanted in GROUPS else {season_name(wanted): wanted}
    shots, everything = load_features(seasons), load_shots(seasons)
    penalties = everything[everything["shot_type"] == "Penalty"]
    if penalties.empty:
        raise UserError("these seasons have no penalty to learn from: add another one")
    print(
        f"{', '.join(seasons)}: {shots['match_id'].nunique()} matches, {len(shots)} shots, "
        f"{shots['goal'].sum()} goals. {penalties['goal'].sum()} of {len(penalties)} penalties scored"
    )

    fit = MODELS[args.model]
    xg = {
        "base rate": np.full(len(shots), shots["goal"].mean()),
        f"our model ({args.model})": cross_validated_xg(shots, FEATURES, fit),
        "StatsBomb": shots["statsbomb_xg"],
    }
    print("On matches it didn't learn from (cross-validation):")
    print(pd.DataFrame({name: scores(shots["goal"], p) for name, p in xg.items()}).T.round(4).to_string())

    info = {
        "kind": args.model,
        "competitions": list(seasons),
        "shots": len(shots),
        "matches": sorted(int(match_id) for match_id in everything["match_id"].unique()),
    }
    path = Path(args.out or config.model)
    save_model(path, SavedModel(fit(shots, FEATURES), float(penalties["goal"].mean()), info))
    print(f"Trained on all of them and saved in {path}")


def match(args: argparse.Namespace, config: Config) -> None:
    saved = load_model(Path(args.use or config.model))
    game = find_match(args.match_id)
    if game is None:
        raise UserError(f"the open data has no match {args.match_id}: 'xg matches' helps you find one")
    events, names = load_events(args.match_id), load_nicknames(args.match_id)
    teams = [game["home_team"], game["away_team"]]
    print(
        f"{teams[0]} {game['home_score']}-{game['away_score']} {teams[1]}, "
        f"{game['competition_competition_name']} {game['season_season_name']}, {game['match_date']}"
    )
    goals = scorers(events, names)
    for team in teams:
        print(f"  {team}: {'; '.join(goals[team]) or 'no goals'}")
    shots = rate_match(events, saved.model, saved.penalty_xg)
    print(team_numbers(shots, passes_from_events(events), teams).round(2).to_string())
    note = model_note(saved, [args.match_id])
    print(note)
    if args.report is not None:
        colours = (config.colours.get(teams[0], config.home), config.colours.get(teams[1], config.away))
        fig = match_report(game, saved.model, saved.penalty_xg, colours, note)
        save_report(fig, args.report or config.reports, f"match-{args.match_id}.png")


def find_player(wanted: str, names: dict[str, str]) -> str:
    """The full name of the one player whose nickname or full name contains 'wanted'. A nickname that
    is exactly 'wanted' wins over longer ones."""
    exact = [full for full, nickname in names.items() if nickname.casefold() == wanted.casefold()]
    found = exact or [
        full for full, nickname in names.items() if wanted.casefold() in f"{nickname}\n{full}".casefold()
    ]
    if not found:
        raise UserError(f"no player called '{wanted}' in this season")
    if len(found) > 1:
        raise UserError(f"'{wanted}' could be {', '.join(sorted(names[full] for full in found))}")
    return found[0]


def player(args: argparse.Namespace, config: Config) -> None:
    saved = load_model(Path(args.use or config.model))
    season, matches = season_name(args.season), load_matches(*args.season)
    names = {}
    for match_id in matches["match_id"]:
        names |= load_nicknames(match_id)
    who = find_player(args.name, names)
    minutes = load_minutes(*args.season)
    own = minutes[minutes["player"] == who]
    if own.empty:
        raise UserError(f"{names[who]} never played in {season}")
    team = own.groupby("team")["minutes"].sum().idxmax()  # after a transfer: where he played more

    shots = rate_shots(load_shots({season: args.season}), saved.model, saved.penalty_xg)
    games = match_by_match(shots, minutes)
    print(f"{names[who]}, {team}, {season} ({len(matches)} matches in the open data), without penalties:")
    table = season_table(games[(games["player"] == who) & (games["team"] == team)], least=1)
    print(table.rename(names).round(2).to_string(index_names=False))
    note = model_note(saved, matches["match_id"])
    print(note)
    if args.report is not None:
        colour = config.colours.get(team, config.home)
        fig = player_report(who, team, season, shots, games, names, colour, note)
        file_name = names[who].lower().replace(" ", "-")
        save_report(fig, args.report or config.reports, f"{file_name}-{args.season[0]}-{args.season[1]}.png")


def matches(args: argparse.Namespace, config: Config) -> None:
    if args.season is None:
        for row in load_competitions().itertuples():
            print(f"{f'{row.competition_id}/{row.season_id}':>9}  {row.competition_name} {row.season_name}")
        return
    print(season_name(args.season))
    for row in load_matches(*args.season).itertuples():
        score = f"{row.home_team} {row.home_score}-{row.away_score} {row.away_team}"
        print(f"{row.match_id:>8}  {row.match_date}  {score}")
