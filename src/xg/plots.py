"""Drawing: every plot we make, in one place."""

import matplotlib.pyplot as plt 
import pandas as pd 
from mplsoccer import Pitch


def credit(fig: plt.Figure) -> None:
    """StatsBomb asks everyone who publishes their data to name them as the source."""
    fig.text(0.98, 0.01, "Data: StatsBomb open data", ha="right", fontsize=8)
    
    
def xg_race(ax: plt.Axes, shots: pd.DataFrame, colours: dict[str, str], end: float) -> None:
    """Each team's xG added up over the match: a staircase with one step per shot.
    Goals are marked with a dot and the minute they were scored in."""
    for team, colour in colours.items():
        team_shots = shots[shots["team"] == team].sort_values("clock")
        team_shots = team_shots.assign(total=team_shots["statsbomb_xg"].cumsum())
        final_total = team_shots["total"].iloc[-1]

        x = [0, *team_shots["clock"], end]
        y = [0, *team_shots["total"], final_total]
        ax.step(x, y, where="post", color=colour, linewidth=2, label=f"{team}: {final_total:.2f} xG")

        goals = team_shots[team_shots["goal"]]
        ax.scatter(goals["clock"], goals["total"], color=colour, s=60, zorder=3)
        for goal in goals.itertuples():
            ax.annotate(f"{goal.minute + 1}'", (goal.clock, goal.total), xytext=(-6, 8),
                        textcoords="offset points", ha="right", fontsize=9)

    ax.set_xlim(0, end)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Minutes played")
    ax.set_ylabel("Expected goals (StatsBomb)")
    ax.legend(loc="upper left")
    
    
def shot_map(pitch: Pitch, ax: plt.Axes, shots: pd.DataFrame, colour: str, team: str = "") -> None:
    """Each shot as a circle where it was taken: the bigger the cicle, the higher its xG.
    Goals are filled in; everything else is an empty ring."""
    goal = shots["goal"]
    size = 40 + 900 * shots["statsbomb_xg"]
    pitch.scatter(shots.loc[~goal, "x"], shots.loc[~goal, "y"], s=size[~goal], ax=ax,
                  facecolors="none", edgecolors=colour, linewidths=2, label=f"{team} no goal".strip())
    pitch.scatter(shots.loc[goal, "x"], shots.loc[goal, "y"], s=size[goal], ax=ax,
                  color=colour, edgecolors="black", zorder=3, label=f"{team} goal".strip())    