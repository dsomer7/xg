from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xg.features import add_features
from xg.logistic import fit_logistic, log_loss, predict_logistic
from xg.plots import conversion_curve, credit
from xg.shots import load_competition_shots, summarise

WORLD_CUP = 43  # competition_id
SEASON_2022 = 106  # season_id
FINAL = 3869685


def main() -> None:
    print("Loading every shot of the 2022 World Cup...")
    shots = load_competition_shots(WORLD_CUP, SEASON_2022)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    y = shots["goal"].to_numpy(dtype=float)
    base_rate = y.mean()
    print(f"{len(shots)} shots, {int(y.sum())} goals: base rate {base_rate:.1%}, "
          f"log-odds {np.log(base_rate / (1 - base_rate)):.2f}")

    X = shots[["distance"]].to_numpy()
    weights, losses = fit_logistic(X, y)
    print(f"Log loss: {losses[0]:.4f} at the start, {losses[-1]:.4f} at the end ({len(losses)} steps)")
    print(f"w0 = {weights[0]:.3f}, w1 = {weights[1]:.4f} per yard")
    print(f"Each yard further out multiplies the odds of a goal by {np.exp(weights[1]):.3f}")
    for distance in [3, 6, 12, 18, 24, 30]:
        p = predict_logistic(weights, np.array([[distance]]))[0]
        print(f"  from {distance:>2} yards: {p:6.1%}")

    shots["distance_xg"] = predict_logistic(weights, X)
    print(f"Log loss of the model:     {log_loss(y, shots['distance_xg']):.4f}")
    print(f"Log loss of the base rate: {log_loss(y, np.full(len(y), base_rate)):.4f}")
    print(f"The model's xG adds up to {shots['distance_xg'].sum():.1f}, for {int(y.sum())} goals")

    columns = ["minute", "player", "distance", "statsbomb_xg", "distance_xg"]
    final_goals = shots[(shots["match_id"] == FINAL) & shots["goal"]]
    print("Goals from open play in the final:")
    print(final_goals[columns].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    grid = np.linspace(0, 40, 200)
    curve = predict_logistic(weights, grid.reshape(-1, 1))
    conversion_curve(axes[0], shots, "distance", "Distance to the middle of the goal")
    axes[0].plot(grid, curve, color="tab:green", label="logistic fit")
    axes[0].axhline(base_rate, color="grey", linestyle="--", label="base rate")
    axes[0].set_ylabel("Share of shots")
    axes[0].legend()

    groups = pd.qcut(shots["distance"], q=10)
    table = summarise(shots, groups)
    middle = shots.groupby(groups, observed=True)["distance"].mean()
    axes[1].scatter(middle, np.log(table["conversion"] / (1 - table["conversion"])),
                    label="share scored, as log-odds")
    axes[1].plot(grid, weights[0] + weights[1] * grid, color="tab:green", label="w0 + w1 × distance")
    axes[1].set_xlabel("Distance to the middle of the goal")
    axes[1].set_ylabel("Log-odds of a goal")
    axes[1].legend()

    axes[2].plot(losses, color="tab:green", label="logistic fit")
    axes[2].axhline(log_loss(y, np.full(len(y), base_rate)), color="grey", linestyle="--",
                    label="base rate")
    axes[2].set_xlabel("Gradient descent step")
    axes[2].set_ylabel("Log loss")
    axes[2].set_ylim(0.28, 0.40)
    axes[2].legend()

    fig.suptitle(f"World Cup 2022: a logistic curve for distance ({len(shots)} shots, no penalties)")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/07-logistic-distance.png", dpi=150)
    print("Saved plots/07-logistic-distance.png")