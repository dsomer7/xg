from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch

from xg.data import load_events, load_nicknames
from xg.passes import completion, pass_pairs, passes_from_events
from xg.plots import credit, pass_map, pass_matrix

FINAL = 3869685   # Argentina 3-3 France, 18 December 2022
COLOURS = {"Argentina": "deepskyblue", "France": "navy"}
MESSI = "Lionel Andrés Messi Cuccittini"
MBAPPE = "Kylian Mbappé Lottin"


def main() -> None:
    passes = passes_from_events(load_events(FINAL))
    names = load_nicknames(FINAL)
    print(f"{len(passes)} passes, {passes['completed'].sum()} completed")
    groups = {
        "team": passes["team"],
        "height": passes["height"],
        "where the pass ended (x)": pd.cut(passes["end_x"], [0, 40, 80, 102, 121]),
        "length": pd.cut(passes["length"], [0, 10, 20, 30, 40, 120]),
        "type": passes["pass_type"],
    }
    for title, by in groups.items():
        print(f"\nBy {title}:")
        print(completion(passes, by.rename(None)).round(3).to_string())

    pairs = pass_pairs(passes)
    readable = pairs.assign(player=pairs["player"].map(names), recipient=pairs["recipient"].map(names))
    print(f"\n{len(pairs)} different pairs of passer and recipient. The most frequent:")
    print(readable.head(8).to_string(index=False))
    given = readable[readable["player"] == names[MESSI]].set_index("recipient")["passes"]
    received = readable[readable["recipient"] == names[MESSI]].set_index("player")["passes"]
    print("\nMessi's partners:")
    print(pd.DataFrame({"to": given, "from": received}).fillna(0).astype(int)
          .sort_values("to", ascending=False).head(6).to_string())

    pitch = Pitch(pitch_type="statsbomb", line_zorder=2)
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), height_ratios=[1, 1.4])
    for ax, player, team in zip(axes[0], [MESSI, MBAPPE], COLOURS):
        pitch.draw(ax=ax)
        pass_map(pitch, ax, passes[passes["player"] == player], COLOURS[team])
        ax.legend(loc="lower left")
        ax.set_title(f"{names[player]}'s passes, attacking to the right")
    for ax, team in zip(axes[1], COLOURS):
        of_team = passes[passes["team"] == team]
        most = of_team["player"].value_counts().head(11).index
        average_x = of_team.groupby("player")["x"].mean()
        players = list(average_x[most].sort_values().index)   # from the back of the team to the front
        pass_matrix(ax, of_team, players, [names[player] for player in players])
        ax.set_title(f"{team}: completed passes between the eleven who passed most")
    fig.suptitle("Passes in the 2022 World Cup final", fontsize=15)
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/17-passes.png", dpi=150)
    print("Saved plots/17-passes.png")
