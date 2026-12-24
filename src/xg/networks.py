"""Passing networks: the players of a team, joined by the passes between them."""

import networkx as nx
import numpy as np
import pandas as pd

from xg.passes import passes_from_events
from xg.shots import SHOOTOUT

RED_CARDS = ["Red Card", "Second Yellow"]


def first_changes(events: pd.DataFrame) -> dict[str, float]:
    """For each team, the minutes it played (on the match clock) before its first substitution or red
    card. A team that never changed gets the length of the match."""
    events = events[events["period"] != SHOOTOUT]
    changed = events["type_name"] == "Substitution"
    for column in ["foul_committed_card_name", "bad_behaviour_card_name"]:
        if column in events:   # no cards of this kind in the match: no column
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
    pairs = pd.DataFrame({
        "one": passes[["player", "recipient"]].min(axis=1),
        "other": passes[["player", "recipient"]].max(axis=1),
    })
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
    return pd.DataFrame({
        "given": dict(graph.out_degree(weight="passes")),
        "received": dict(graph.in_degree(weight="passes")),
        "betweenness": nx.betweenness_centrality(graph, weight="distance"),
        "eigenvector": nx.eigenvector_centrality(graph, weight="passes", max_iter=1000),
        "pagerank": nx.pagerank(graph, weight="passes"),
    })


def hub_chances(passes: pd.DataFrame, samples: int = 500, seed: int = 0) -> pd.DataFrame:
    """How often each player comes first in each measure when a team's passes are drawn again at
    random, as in a bootstrap. A real hub comes first nearly every time."""
    rng = np.random.default_rng(seed)
    firsts = []
    for _ in range(samples):
        drawn = passes.iloc[rng.integers(len(passes), size=len(passes))]
        firsts.append(centralities(pass_graph(drawn)).idxmax())
    return pd.DataFrame(firsts).apply(lambda column: column.value_counts(normalize=True)).fillna(0)
