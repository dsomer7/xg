from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from xg.data import load_events, load_matches, load_nicknames
from xg.networks import centralities, hub_chances, opening_passes, pass_graph
from xg.plots import credit

FINAL = 3869685   # Argentina 3-3 France, 18 December 2022
COLOURS = {"Argentina": "deepskyblue", "France": "royalblue"}


def main() -> None:
    passes = opening_passes(load_events(FINAL))
    names = load_nicknames(FINAL)
    tables, chances = {}, {}
    for team in COLOURS:
        eleven = passes[passes["team"] == team]
        table = centralities(pass_graph(eleven)).rename(names)
        tables[team] = table.sort_values("pagerank", ascending=False)
        chances[team] = hub_chances(eleven).rename(names)
        print(f"\n{team}, {len(eleven)} passes:")
        print(tables[team].round(3).to_string())
        print("How often each player comes first when the passes are redrawn:")
        often = chances[team][chances[team].max(axis=1) >= 0.1]
        print(often.sort_values("pagerank", ascending=False).round(2).to_string())

    print("\nArgentina's first in each measure, match by match:")
    matches = load_matches(43, 106)
    rows = []
    for match in matches[(matches["home_team"] == "Argentina") | (matches["away_team"] == "Argentina")].itertuples():
        opening = opening_passes(load_events(match.match_id))
        eleven = opening[opening["team"] == "Argentina"]
        first = centralities(pass_graph(eleven)).idxmax().map(load_nicknames(match.match_id))
        opponent = match.away_team if match.home_team == "Argentina" else match.home_team
        rows.append({"against": opponent, "passes": len(eleven), **first[["received", "betweenness", "pagerank"]]})
    print(pd.DataFrame(rows).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), width_ratios=[1.2, 1, 1.2])
    argentina = tables["Argentina"]
    (argentina / argentina.sum()).iloc[::-1].drop(columns="given").plot.barh(ax=axes[0], width=0.8)
    axes[0].set_title("Argentina: each player's share of each measure")
    for team, colour in COLOURS.items():
        table = tables[team]
        axes[1].scatter(table["received"] / table["received"].sum(), table["pagerank"], color=colour,
                        edgecolors="black", s=60, label=team)
    axes[1].plot([0, 0.15], [0, 0.15], color="grey", linestyle="--")
    axes[1].set_xlabel("Share of the team's passes received")
    axes[1].set_ylabel("PageRank")
    axes[1].legend()
    axes[1].set_title("PageRank is nearly a count of passes received")
    order = [player for player in argentina.index if player in chances["Argentina"].index]
    chances["Argentina"].loc[order[::-1]].drop(columns="given").plot.barh(ax=axes[2], width=0.8, legend=False)
    axes[2].set_title("Argentina: how often each comes first, passes redrawn")
    for ax in axes:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.suptitle("Who was the hub? The 2022 World Cup final, up to each team's first change", fontsize=15)
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/19-centrality.png", dpi=150)
    print("Saved plots/19-centrality.png")
