from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from xg.evaluate import improvement, scores, xg_by_situation
from xg.features import FEATURES, LOCATION, PLAYERS, add_features, add_player_features
from xg.freeze import players_in_frames
from xg.model import cross_validated_xg, fit_model, split_by_match
from xg.plots import credit, improvement_plot, situation_bars
from xg.shots import MEN_TOURNAMENTS, load_shots

CANDIDATES = ["body_part", "assist", "shot_type", "play_pattern", "first_time", "under_pressure"]


def main() -> None:
    shots = load_shots(MEN_TOURNAMENTS)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    shots = add_player_features(shots, players_in_frames(shots))
    train, _ = split_by_match(shots)  # the test set stays shut until lesson 15
    goal, matches = train["goal"], train["match_id"]

    assists = train.groupby("assist").agg(shots=("goal", "size"), goals=("goal", "sum"),
                                          conversion=("goal", "mean"), distance=("distance", "mean"))
    print(assists.sort_values("conversion", ascending=False).round(3).to_string())

    before = cross_validated_xg(train, LOCATION + PLAYERS)
    rows = {}
    for candidate in CANDIDATES:
        after = cross_validated_xg(train, LOCATION + PLAYERS + [candidate])
        rows[candidate] = improvement(goal, before, after, matches)
    ours = cross_validated_xg(train, FEATURES)
    rows["body_part + assist"] = improvement(goal, before, ours, matches)
    gains = pd.DataFrame.from_dict(rows, orient="index", columns=["gain", "low", "high"])
    print("Log loss saved by adding to distance, angle and the players:")
    print(gains.round(4).to_string())

    location = cross_validated_xg(train, LOCATION)
    xg = {"base rate": np.full(len(train), goal.mean()), "distance + angle": location,
          "+ players": before, "+ body part, assist": ours,
          "StatsBomb": train["statsbomb_xg"].to_numpy()}
    table = pd.DataFrame({name: scores(goal, p) for name, p in xg.items()}).T
    table["better than base rate"] = 1 - table["log loss"] / table.loc["base rate", "log loss"]
    print(table.round(4).to_string())
    gain, low, high = improvement(goal, ours, xg["StatsBomb"], matches)
    print(f"StatsBomb is still ahead by {gain:.4f} ({low:.4f} to {high:.4f})")

    model = fit_model(train, FEATURES)
    weights = pd.Series(model[-1].coef_[0], index=model[:-1].get_feature_names_out())
    print("Weights:")
    print(weights.round(2).to_string())

    train = train.assign(location=location, ours=ours)
    situations = {
        "with the feet": train["body_part"].isin(["Left Foot", "Right Foot"]),
        "headers": train["body_part"] == "Head",
        "from a corner": train["play_pattern"] == "From Corner",
        "direct free kicks": train["shot_type"] == "Free Kick",
        "under pressure": train["under_pressure"],
        "first time": train["first_time"],
        "one-on-one": train["one_on_one"],
        "open goal": train["open_goal"],
        "after a through ball": train["assist"] == "through ball",
        "after a cross": train["assist"] == "cross",
    }
    table = xg_by_situation(train, situations, ["location", "ours", "statsbomb_xg"])
    print(table.round(1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), width_ratios=[1, 1.2])
    improvement_plot(axes[0], gains)
    axes[0].set_title("What each fact adds to location and players")
    situation_bars(axes[1], table, {
        "goals": ("goals", "black"),
        "location": ("distance + angle", "tab:green"),
        "ours": ("our new model", "tab:blue"),
        "statsbomb_xg": ("StatsBomb", "tab:orange"),
    })
    axes[1].set_title("Goals against xG, situation by situation")
    fig.suptitle(f"How the shot came about: {len(train)} training shots, cross-validated")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/14-context.png", dpi=150)
    print("Saved plots/14-context.png")
