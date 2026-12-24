from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter
from mplsoccer import Pitch

from xg.data import load_nicknames
from xg.evaluate import mean_interval
from xg.networks import compare_teams, links, load_openings, positions, team_share
from xg.plots import credit, passing_network

# Two networks to draw: title -> (match, team, colour)
NETWORKS = {
    "Spain, against Morocco, World Cup 2022": (3869220, "Spain", "firebrick"),
    "Barcelona, against Real Madrid (6-2), May 2009": (69249, "Barcelona", "mediumblue"),
}
LABELLED = ["Spain", "Ecuador", "Belgium", "Germany", "Argentina", "Morocco", "Iran"]


def main() -> None:
    openings = {"World Cup 2022": load_openings(43, 106), "La Liga 2008/09": load_openings(11, 41)}
    world_cup = compare_teams(openings["World Cup 2022"])
    print(f"World Cup 2022: {len(world_cup)} networks with at least 50 passes")
    columns = ["per_90", "density", "fair_density", "centralisation", "fair_centralisation"]
    print(pd.DataFrame({
        "correlation with passes": world_cup[columns].corrwith(world_cup["passes"], method="spearman"),
        "between teams": {column: team_share(world_cup, column) for column in columns},
    }).round(2).to_string())
    teams = world_cup.groupby("team")[columns].mean().assign(matches=world_cup.groupby("team").size())
    teams = teams.sort_values("per_90", ascending=False)
    print("\nThe teams that passed most, and least:")
    print(pd.concat([teams.head(6), teams.tail(4)]).round(3).to_string())
    print("\nThe most centralised:")
    print(teams.sort_values("fair_centralisation", ascending=False).head(5).round(3).to_string())

    la_liga = compare_teams(openings["La Liga 2008/09"])
    la_liga["side"] = (la_liga["team"] == "Barcelona").map({True: "Barcelona", False: "opponents"})
    print("\nBarcelona 2008/09 and their opponents:")
    print(la_liga.groupby("side")[["passes", *columns]].mean().round(3).to_string())
    for column in columns:
        both = la_liga.pivot(index="match_id", columns="side", values=column).dropna()
        mean, low, high = mean_interval(both["Barcelona"] - both["opponents"])
        print(f"  {column}: Barcelona {mean:+.3f} ({low:+.3f} to {high:+.3f}), {len(both)} matches")
    barcelona = openings["La Liga 2008/09"].query("team == 'Barcelona'")
    touches = pd.concat([barcelona[["match_id", "player"]],
                         barcelona[["match_id", "recipient"]].rename(columns={"recipient": "player"})])
    most = touches.groupby("match_id")["player"].agg(lambda players: players.value_counts().idxmax())
    print("Most touches in Barcelona's network, matches:")
    print(most.value_counts().head(4).to_string(header=False))

    fig, axes = plt.subplots(2, 2, figsize=(17, 13))
    for column, colour, label in [("density", "tab:grey", "all its passes"),
                                  ("fair_density", "tab:green", "50 of its passes")]:
        axes[0, 0].scatter(world_cup["passes"], world_cup[column], color=colour, s=25, label=label)
    axes[0, 0].set_xlabel("Completed passes before the first change")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0, 0].legend()
    axes[0, 0].set_title("World Cup 2022: density mostly counts passes")

    axes[0, 1].scatter(world_cup["per_90"], world_cup["fair_centralisation"], color="silver", s=20,
                       label="one match")
    axes[0, 1].scatter(teams["per_90"], teams["fair_centralisation"], color="tab:blue",
                       edgecolors="black", label="a team's average")
    for team in LABELLED:
        axes[0, 1].annotate(team, teams.loc[team, ["per_90", "fair_centralisation"]], xytext=(6, 4),
                            textcoords="offset points")
    axes[0, 1].set_xlabel("Completed passes per 90 minutes")
    axes[0, 1].set_ylabel("Centralisation (50 passes each)")
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].set_title("World Cup 2022, team by team")

    pitch = Pitch(pitch_type="statsbomb", line_zorder=1)
    everything = pd.concat(openings.values())
    for ax, (title, (match_id, team, colour)) in zip(axes[1], NETWORKS.items()):
        eleven = everything[(everything["match_id"] == match_id) & (everything["team"] == team)]
        minutes = eleven["minutes"].iloc[0]
        pitch.draw(ax=ax)
        passing_network(pitch, ax, positions(eleven), links(eleven), minutes,
                        load_nicknames(match_id), colour, fewest=10, width=0.25)
        ax.set_title(f"{title}: {len(eleven)} passes in {minutes:.0f} minutes")
    fig.suptitle("Comparing teams by their passing networks", fontsize=16)
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/20-teams.png", dpi=150)
    print("Saved plots/20-teams.png")
