from pathlib import Path

import matplotlib.pyplot as plt

from xg.data import load_events
from xg.plots import credit, xg_race
from xg.shots import goals_by_team, shots_from_events

FINAL = 3869685  # Argentina v France, FIFA World Cup final, 18 December 2022


def main() -> None:
    events = load_events(FINAL)
    print(f"{len(events)} events, {len(events.columns)} columns")
    columns = ["period", "minute", "second", "type_name", "team_name", "player_name"]
    print(events[columns].iloc[4:10].to_string())

    periods = events.groupby("period")["clock"].agg(["min", "max"])
    print("Periods (minutes played at their start and end):")
    print(periods.round(1).to_string())

    shots = shots_from_events(events)
    print(f"{len(shots)} shots during the match ({(events['type_name'] == 'Shot').sum()} with the shoot-out)")
    print(shots["shot_type"].value_counts().to_string())
    print(shots["outcome"].value_counts().to_string())

    per_team = shots.groupby("team").agg(
        shots=("goal", "size"), goals=("goal", "sum"), xg=("statsbomb_xg", "sum")
    )
    print(per_team.round(2).to_string())
    print(f"Score from the events: {goals_by_team(events)}")

    fig, ax = plt.subplots(figsize=(10, 5))
    xg_race(ax, shots, {"Argentina": "skyblue", "France": "darkblue"}, end=periods.loc[4, "max"])
    for start in periods.loc[2:4, "min"]:
        ax.axvline(start, color="grey", linestyle=":", linewidth=1)
    ax.set_title("Argentina 3–3 France, World Cup final 2022: the xG race")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/03-final-xg-race.png", dpi=150)
    print("Saved plots/03-final-xg-race.png")