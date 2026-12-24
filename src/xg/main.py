from pathlib import Path

import matplotlib.pyplot as plt
from mplsoccer import Pitch

from xg.data import load_events, load_nicknames
from xg.networks import first_changes, links, positions
from xg.passes import passes_from_events
from xg.plots import credit, passing_network

FINAL = 3869685   # Argentina 3-3 France, 18 December 2022
COLOURS = {"Argentina": "deepskyblue", "France": "royalblue"}


def main() -> None:
    events = load_events(FINAL)
    names = load_nicknames(FINAL)
    passes = passes_from_events(events)
    completed = passes[passes["completed"]]

    pitch = Pitch(pitch_type="statsbomb", line_zorder=1)
    fig, axes = pitch.draw(ncols=2, figsize=(18, 7))
    for ax, (team, minutes) in zip(axes, first_changes(events).items()):
        eleven = completed[(completed["team"] == team) & (completed["clock"] < minutes)]
        spots, pairs = positions(eleven), links(eleven)
        print(f"\n{team}: {len(eleven)} completed passes in {minutes:.1f} minutes before the first change "
              f"({90 * len(eleven) / minutes:.0f} per 90)")
        print(spots.rename(names).sort_values("x").round(1).to_string(index_names=False))
        most = pairs.sort_values("passes", ascending=False, kind="stable").head(5)
        for one, other, number in most.itertuples(index=False):
            print(f"  {names[one]} - {names[other]}: {number}")
        passing_network(pitch, ax, spots, pairs, minutes, names, COLOURS[team])
        ax.set_title(f"{team}, first {minutes:.0f} minutes played: {len(eleven)} completed passes", fontsize=14)
    fig.suptitle("The 2022 World Cup final, up to each team's first change. Both attack to the right", fontsize=16)
    credit(fig)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/18-networks.png", dpi=150)
    print("Saved plots/18-networks.png")
