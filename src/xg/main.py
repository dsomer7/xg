from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from xg.features import add_features
from xg.plots import conversion_curve, credit
from xg.shots import load_competition_shots, summarise

WORLD_CUP = 43  # competition_id
SEASON_2022 = 106  # season_id
FINAL = 3869685


def main() -> None:
    print("Loading every shot of the 2022 World Cup...")
    shots = load_competition_shots(WORLD_CUP, SEASON_2022)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])

    columns = ["minute", "player", "x", "y", "distance", "angle", "statsbomb_xg"]
    final_goals = shots[(shots["match_id"] == FINAL) & shots["goal"]]
    print("Goals from open play in the final:")
    print(final_goals[columns].round(2).to_string(index=False))

    columns = ["shots", "goals", "conversion", "xg_per_shot"]
    by_distance = summarise(shots, pd.cut(shots["distance"], [0, 6, 12, 18, 24, 30, 40, 80]))
    print(by_distance[columns].round(3).to_string())
    by_angle = summarise(shots, pd.cut(shots["angle"], [0, 10, 15, 20, 30, 45, 180]))
    print(by_angle[columns].round(3).to_string())
    print(f"Correlation between distance and angle: {shots['distance'].corr(shots['angle']):.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    conversion_curve(axes[0], shots, "distance", "Distance to the middle of the goal")
    axes[0].set_ylabel("Share of shots")
    conversion_curve(axes[1], shots, "angle", "Angle of the goal mouth [degrees]")

    misses, goals = shots[~shots["goal"]], shots[shots["goal"]]
    axes[2].scatter(misses["distance"], misses["angle"], s=8, color="lightgrey", label="no goal")
    axes[2].scatter(goals["distance"], goals["angle"], s=12, color="tab:green", label="goal")
    axes[2].set_xlabel("Distance to the middle of the goal")
    axes[2].set_ylabel("Angle of the goal mouth [degrees]")
    axes[2].legend()

    fig.suptitle(f"World Cup 2022: what makes a shot go in? ({len(shots)} shots, no penalties)")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/06-distance-angle.png", dpi=150)
    print("Saved plots/06-distance-angle.png")