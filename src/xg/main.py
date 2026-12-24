from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xg.evaluate import scores
from xg.features import add_features, add_player_features
from xg.freeze import players_in_frames
from xg.model import cross_validated_xg, fit_model, split_by_match
from xg.plots import credit, goals_and_xg
from xg.shots import MEN_TOURNAMENTS, load_shots

LOCATION = ["distance", "angle"]
PLAYERS = ["defenders_in_cone", "nearest_defender", "keeper_in_cone", "keeper_off_line"]


def main() -> None:
    shots = load_shots(MEN_TOURNAMENTS)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    shots = add_player_features(shots, players_in_frames(shots))
    print("Missing values:", shots[PLAYERS].isna().sum().to_dict())

    train, _ = split_by_match(shots)  # the test set stays shut until lesson 15
    print(f"Training: {train['match_id'].nunique()} matches, {len(train)} shots, "
          f"{train['goal'].sum()} goals")

    xg = {"base rate": np.full(len(train), train["goal"].mean())}
    for number in range(len(PLAYERS) + 1):
        features = LOCATION + PLAYERS[:number]
        name = f"+ {features[-1]}" if number else "distance + angle"
        xg[name] = cross_validated_xg(train, features)
    xg["StatsBomb"] = train["statsbomb_xg"].to_numpy()
    table = pd.DataFrame({name: scores(train["goal"], p) for name, p in xg.items()}).T
    table["better than base rate"] = 1 - table["log loss"] / table.loc["base rate", "log loss"]
    print("Cross-validated on the training matches:")
    print(table.round(4).to_string())

    model = fit_model(train, LOCATION + PLAYERS)
    print("Weights, per standard deviation of each feature:")
    for feature, weight in zip(model.feature_names_in_, model[-1].coef_[0]):
        print(f"  {feature:<18} {weight:+.2f}")

    train = train.assign(location=xg["distance + angle"], players=xg["+ keeper_off_line"])
    models = {"location": ("distance + angle", "tab:green"),
              "players": ("with the players", "tab:blue")}
    panels = [
        ("defenders_in_cone", train["defenders_in_cone"].clip(upper=4), "Defenders in the cone (4 = 4 or more)"),
        ("nearest_defender", pd.qcut(train["nearest_defender"], 8), "Yards to the nearest defender"),
        ("keeper_off_line", pd.cut(train["keeper_off_line"], [0, 1, 2, 3, 4, 6, 10, 20], include_lowest=True),
         "Goalkeeper's yards off the goal line"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, (column, groups, label) in zip(axes, panels):
        goals_and_xg(ax, train, column, groups, models)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Share of shots that went in, and average xG")
    axes[0].legend()
    fig.suptitle(f"What a location-only model misses: {len(train)} training shots, cross-validated")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/13-players.png", dpi=150)
    print("Saved plots/13-players.png")
