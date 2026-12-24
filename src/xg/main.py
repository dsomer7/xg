"""The command line: which commands there are, and what you can say to them."""

import argparse

import requests

from xg import commands
from xg.config import UserError, load_config


def season_ids(text: str) -> tuple[int, int]:
    """ "43/106" as (43, 106): a competition's ID and a season's."""
    try:
        competition_id, season_id = text.split("/")
        return int(competition_id), int(season_id)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' isn't a season: write IDs such as 43/106") from None


def competitions(text: str) -> str | tuple[int, int]:
    """The name of a group of competitions, or the IDs of one season."""
    return text if text in commands.GROUPS else season_ids(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xg", description="Expected goals from StatsBomb's open data.")
    subparsers = parser.add_subparsers(required=True, metavar="command")

    train = subparsers.add_parser("train", help="train an xG model and save it")
    train.add_argument(
        "--competitions",
        type=competitions,
        nargs="+",
        default=["men-tournaments"],
        metavar="C",
        help="men-tournaments, or seasons as IDs such as 43/106 (default: men-tournaments)",
    )
    train.add_argument("--model", choices=commands.MODELS, default="logistic", help="default: logistic")
    train.add_argument("--out", metavar="FILE", help="where to save it (default: 'model' in xg.toml)")
    train.set_defaults(run=commands.train)

    match = subparsers.add_parser("match", help="a match in numbers, or as a one-page report")
    match.add_argument("match_id", type=int, help="see 'xg matches'")
    match.set_defaults(run=commands.match)

    player = subparsers.add_parser("player", help="a player's season in numbers, or as a one-page report")
    player.add_argument("name", help="all or part of the name, such as Messi")
    player.add_argument("season", type=season_ids, help="IDs such as 11/26; see 'xg matches'")
    player.set_defaults(run=commands.player)
    for command in [match, player]:
        command.add_argument("--use", metavar="FILE", help="a saved model (default: 'model' in xg.toml)")
        command.add_argument(
            "--report",
            nargs="?",
            const="",
            metavar="FOLDER",
            help="save a page, in FOLDER or in 'reports' from xg.toml",
        )

    matches = subparsers.add_parser("matches", help="list the seasons, or the matches of one")
    matches.add_argument("season", type=season_ids, nargs="?", help="IDs such as 43/106")
    matches.set_defaults(run=commands.matches)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.run(args, load_config())
    except UserError as error:
        raise SystemExit(f"xg: {error}") from None
    except requests.RequestException as error:
        raise SystemExit(f"xg: the download failed: {error}") from None
