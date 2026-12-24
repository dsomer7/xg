from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from xg.evaluate import calibration_table, importance, improvement, scores
from xg.features import FEATURES, LOCATION, PLAYERS, add_features, add_player_features
from xg.freeze import players_in_frames
from xg.logistic import log_loss
from xg.model import (cross_validated_xg, fit_boosting, fit_model, loss_by_trees, predict_xg,
                      split_by_match)
from xg.plots import calibration_curve, credit, goals_and_xg
from xg.shots import MEN_TOURNAMENTS, load_shots


def main() -> None:
    shots = load_shots(MEN_TOURNAMENTS)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    shots = add_player_features(shots, players_in_frames(shots))
    train, test = split_by_match(shots)

    numbers = LOCATION + PLAYERS
    tree = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(train[numbers], train["goal"])
    print("One small tree (misses and goals in each leaf):")
    print(export_text(tree, feature_names=numbers, show_weights=True, decimals=1))

    print("Boosting: the best number of trees, and the log loss there")
    curves = {leaves: loss_by_trees(train, FEATURES, leaves, trees=400) for leaves in [2, 4, 8, 16]}
    for leaves, curve in curves.items():
        best = curve["validation"].idxmin()
        print(f"  {leaves:>2} leaves: {best:>3} trees, validation {curve.loc[best, 'validation']:.4f}, "
              f"training {curve.loc[best, 'training']:.4f}")

    train = train.assign(logistic=cross_validated_xg(train, FEATURES),
                         boosting=cross_validated_xg(train, FEATURES, fit_boosting))
    print(f"Cross-validated: logistic {log_loss(train['goal'], train['logistic']):.4f}, "
          f"boosting {log_loss(train['goal'], train['boosting']):.4f}")
    gain, low, high = improvement(train["goal"], train["logistic"], train["boosting"], train["match_id"])
    print(f"Boosting is better by {gain:.4f} ({low:.4f} to {high:.4f})")

    groups = {name: [name] for name in FEATURES}
    groups["distance and angle"] = LOCATION
    groups["both goalkeeper columns"] = ["keeper_in_cone", "keeper_off_line"]
    rises = pd.DataFrame({"logistic": importance(train, FEATURES, fit_model, groups),
                          "boosting": importance(train, FEATURES, fit_boosting, groups)})
    print("Importance: the rise in log loss when a column is shuffled")
    print(rises.round(4).to_string())

    # Everything is decided. Now, once, the test set.
    goal, matches = test["goal"], test["match_id"]
    xg = {
        "distance + angle": predict_xg(fit_model(train, LOCATION), test),
        "logistic": predict_xg(fit_model(train, FEATURES), test),
        "boosting": predict_xg(fit_boosting(train, FEATURES), test),
        "StatsBomb": test["statsbomb_xg"].to_numpy(),
    }
    base_rate = log_loss(goal, train["goal"].mean())
    table = pd.DataFrame({name: scores(goal, p) for name, p in xg.items()}).T
    table["better than base rate"] = 1 - table["log loss"] / base_rate
    print(f"The test set: {len(test)} shots, {goal.sum()} goals")
    print(table.round(4).to_string())
    for before, after in [("distance + angle", "logistic"), ("logistic", "boosting"),
                          ("logistic", "StatsBomb")]:
        gain, low, high = improvement(goal, xg[before], xg[after], matches)
        print(f"  from {before} to {after}: {gain:+.4f} ({low:+.4f} to {high:+.4f})")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for (leaves, curve), colour in zip(curves.items(), ["tab:blue", "tab:green", "tab:orange", "tab:red"]):
        axes[0, 0].plot(curve["validation"], color=colour, label=f"{leaves} leaves")
        axes[0, 0].plot(curve["training"], color=colour, linestyle="--")
    axes[0, 0].set_ylim(0.2, 0.3)
    axes[0, 0].set_xlabel("Number of trees")
    axes[0, 0].set_ylabel("Log loss")
    axes[0, 0].legend(title="solid: unseen shots, dashed: training", framealpha=1)
    axes[0, 0].set_title("More trees, more leaves: when learning turns into memorising")

    nearest = pd.qcut(train["nearest_defender"], 8)
    goals_and_xg(axes[0, 1], train, "nearest_defender", nearest,
                 {"logistic": ("logistic", "tab:green"), "boosting": ("boosting", "tab:blue")})
    axes[0, 1].set_xlabel("Yards to the nearest defender")
    axes[0, 1].legend()
    axes[0, 1].set_title("Trees can bend")

    rises.sort_values("boosting").plot.barh(ax=axes[1, 0], color=["tab:green", "tab:blue"], width=0.75)
    axes[1, 0].set_xlabel("Rise in log loss when shuffled")
    axes[1, 0].legend(loc="lower right")
    axes[1, 0].set_title("What each model relies on")

    axes[1, 1].plot([0, 0.45], [0, 0.45], color="grey", linestyle="--", label="perfect calibration")
    for name, colour in [("logistic", "tab:green"), ("boosting", "tab:blue")]:
        calibration_curve(axes[1, 1], calibration_table(goal, xg[name]), name, colour)
    axes[1, 1].legend()
    axes[1, 1].set_title(f"Calibration on the {len(test)} test shots")

    fig.suptitle("Gradient boosting against logistic regression", fontsize=14)
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/15-boosting.png", dpi=150)
    print("Saved plots/15-boosting.png")
