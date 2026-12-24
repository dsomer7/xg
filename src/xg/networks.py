"""Passing networks: the players of a team, joined by the passes between them."""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from xg.data import CACHE_DIR, cached_table, load_events, load_matches
from xg.passes import passes_from_events
from xg.shots import SHOOTOUT

RED_CARDS = ["Red Card", "Second Yellow"]
ELEVEN = 11  # players in a team, so in a network
OPENINGS_DIR = CACHE_DIR / "openings-v1"  # a new number whenever opening_passes changes


def first_changes(events: pd.DataFrame) -> dict[str, float]:
    """For each team, the minutes it played (on the match clock) before its first substitution or red
    card. A team that never changed gets the length of the match."""
    events = events[events["period"] != SHOOTOUT]
    changed = events["type_name"] == "Substitution"
    for column in ["foul_committed_card_name", "bad_behaviour_card_name"]:
        if column in events:  # no cards of this kind in the match: no column
            changed = changed | events[column].isin(RED_CARDS)
    first = events[changed].groupby("team_name")["clock"].min()
    return {team: float(first.get(team, events["clock"].max())) for team in events["team_name"].unique()}


def positions(passes: pd.DataFrame) -> pd.DataFrame:
    """Where each player was, on average, when giving or receiving one of these completed passes,
    and how many times they did ('touches')."""
    given = passes[["player", "x", "y"]]
    received = passes[["recipient", "end_x", "end_y"]].set_axis(["player", "x", "y"], axis="columns")
    table = pd.concat([given, received]).groupby("player")
    return table[["x", "y"]].mean().assign(touches=table.size())


def links(passes: pd.DataFrame) -> pd.DataFrame:
    """How many of these completed passes went between each two players, in either direction."""
    pairs = pd.DataFrame(
        {
            "one": passes[["player", "recipient"]].min(axis=1),
            "other": passes[["player", "recipient"]].max(axis=1),
        }
    )
    return pairs.groupby(["one", "other"]).size().reset_index(name="passes")


def opening_passes(events: pd.DataFrame) -> pd.DataFrame:
    """Both teams' completed passes, each up to its own first change. 'minutes' says how long that was."""
    passes = passes_from_events(events)
    passes["minutes"] = passes["team"].map(first_changes(events))
    return passes[passes["completed"] & (passes["clock"] < passes["minutes"])].reset_index(drop=True)


def pass_graph(passes: pd.DataFrame) -> nx.DiGraph:
    """One team's completed passes as a directed graph: an edge from each passer to each recipient,
    with how many 'passes' went that way, and a 'distance' that is short when they were many."""
    graph = nx.DiGraph()
    for (player, recipient), number in passes.groupby(["player", "recipient"]).size().items():
        graph.add_edge(player, recipient, passes=int(number), distance=1 / number)
    return graph


def centralities(graph: nx.DiGraph) -> pd.DataFrame:
    """Five answers to "how central is this player?", one column each."""
    return pd.DataFrame(
        {
            "given": dict(graph.out_degree(weight="passes")),
            "received": dict(graph.in_degree(weight="passes")),
            "betweenness": nx.betweenness_centrality(graph, weight="distance"),
            "eigenvector": nx.eigenvector_centrality(graph, weight="passes", max_iter=1000),
            "pagerank": nx.pagerank(graph, weight="passes"),
        }
    )


def hub_chances(passes: pd.DataFrame, samples: int = 500, seed: int = 0) -> pd.DataFrame:
    """How often each player comes first in each measure when a team's passes are drawn again at
    random, as in a bootstrap. A real hub comes first nearly every time."""
    rng = np.random.default_rng(seed)
    firsts = []
    for _ in range(samples):
        drawn = passes.iloc[rng.integers(len(passes), size=len(passes))]
        firsts.append(centralities(pass_graph(drawn)).idxmax())
    return pd.DataFrame(firsts).apply(lambda column: column.value_counts(normalize=True)).fillna(0)


def load_openings(competition_id: int, season_id: int, cache_dir: Path = OPENINGS_DIR) -> pd.DataFrame:
    """opening_passes for every match of a season, in one table. Worked out once, then kept."""

    def make() -> pd.DataFrame:
        print(f"Working out the passes of competition {competition_id}, season {season_id}...")
        matches = load_matches(competition_id, season_id)
        return pd.concat(
            [opening_passes(load_events(match)) for match in matches["match_id"]], ignore_index=True
        )

    return cached_table(cache_dir / f"{competition_id}-{season_id}.pkl", make)


def density(passer: np.ndarray, recipient: np.ndarray) -> float:
    """The share of the 110 possible directions (11 passers x 10 recipients) used at least once.
    Players are numbers from 0 to 10."""
    used = np.unique(passer * ELEVEN + recipient)
    return len(used) / (ELEVEN * (ELEVEN - 1))


def centralisation(passer: np.ndarray, recipient: np.ndarray) -> float:
    """How far the passing runs through one player: 0 if everyone has the same number of touches,
    1 if every pass goes to or from the same player."""
    touches = np.bincount(np.concatenate([passer, recipient]), minlength=ELEVEN)
    return (touches.max() - touches).sum() / ((ELEVEN - 2) * len(passer))


def compare_teams(passes: pd.DataFrame, size: int = 50, draws: int = 100, seed: int = 0) -> pd.DataFrame:
    """One row per team per match: how much it passed, and its network's density and centralisation,
    from all its passes and from 'size' of them ("fair": the same number for everyone, the average of
    many random draws). Teams with fewer than 'size' passes are left out."""
    rng = np.random.default_rng(seed)
    rows = []
    for (match_id, team), own in passes.groupby(["match_id", "team"]):
        if len(own) < size:
            continue
        numbers, _ = pd.factorize(pd.concat([own["player"], own["recipient"]]))
        passer, recipient = numbers[: len(own)], numbers[len(own) :]
        samples = [rng.permutation(len(own))[:size] for _ in range(draws)]
        rows.append(
            {
                "match_id": match_id,
                "team": team,
                "passes": len(own),
                "per_90": 90 * len(own) / own["minutes"].iloc[0],
                "density": density(passer, recipient),
                "fair_density": np.mean([density(passer[some], recipient[some]) for some in samples]),
                "centralisation": centralisation(passer, recipient),
                "fair_centralisation": np.mean(
                    [centralisation(passer[some], recipient[some]) for some in samples]
                ),
            }
        )
    return pd.DataFrame(rows)


def team_share(table: pd.DataFrame, column: str) -> float:
    """How much of the variation in 'column' is between teams, and not between matches of the same
    team. 1: each team always gives the same number. 0: knowing the team tells you nothing."""
    groups = table.groupby("team")[column]
    teams, rows = groups.ngroups, len(table)
    between = (groups.size() * (groups.mean() - table[column].mean()) ** 2).sum() / (teams - 1)
    within = ((table[column] - groups.transform("mean")) ** 2).sum() / (rows - teams)
    return (between - within) / (between + (rows / teams - 1) * within)
