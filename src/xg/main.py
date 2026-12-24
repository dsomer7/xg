from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from xg.evaluate import calibration_table, improvement, scores, xg_by_situation
from xg.features import FEATURES, LOCATION, load_features
from xg.model import cross_validated_xg, fit_model, predict_xg
from xg.plots import calibration_curve, credit, situation_bars
from xg.shots import HELD_OUT, MEN_TOURNAMENTS

MODELS = {
    "distance + angle": "tab:green",
    "our model": "tab:blue",
    "trained at home": "tab:purple",
    "StatsBomb": "tab:orange",
}


def describe(shots: pd.DataFrame) -> dict[str, float]:
    """What the shots of a competition look like, on average."""
    return {
        "shots": len(shots),
        "goals": shots["goal"].mean(),
        "distance": shots["distance"].mean(),
        "defenders_in_cone": shots["defenders_in_cone"].mean(),
        "nearest_defender": shots["nearest_defender"].mean(),
        "keeper_off_line": shots["keeper_off_line"].mean(),
        "headers": (shots["body_part"] == "Head").mean(),
        "through balls": (shots["assist"] == "through ball").mean(),
        "under pressure": shots["under_pressure"].mean(),
    }


def main() -> None:
    men = load_features(MEN_TOURNAMENTS)
    new = {name: load_features({name: ids}) for name, ids in HELD_OUT.items()}
    print("What the shots look like:")
    looks = pd.DataFrame({name: describe(shots) for name, shots in {"six men's": men, **new}.items()})
    print(looks.round(3).to_string())

    location = fit_model(men, LOCATION)
    ours = fit_model(men, FEATURES)
    better = {}
    for name, shots in new.items():
        goal, matches = shots["goal"], shots["match_id"]
        xg = {
            "base rate": np.full(len(shots), men["goal"].mean()),
            "distance + angle": predict_xg(location, shots),
            "our model": predict_xg(ours, shots),
            "trained at home": cross_validated_xg(shots, FEATURES),
            "StatsBomb": shots["statsbomb_xg"].to_numpy(),
        }
        table = pd.DataFrame({model: scores(goal, p) for model, p in xg.items()}).T
        table["better than base rate"] = 1 - table["log loss"] / table.loc["base rate", "log loss"]
        better[name] = table["better than base rate"]
        spread = np.sqrt(np.sum(xg["our model"] * (1 - xg["our model"])))
        print(f"\n{name}: {matches.nunique()} matches, {len(shots)} shots, {goal.sum()} goals "
              f"(our xG {xg['our model'].sum():.0f} ± {spread:.0f})")
        print(table.round(4).to_string())
        for other in ["distance + angle", "trained at home", "StatsBomb"]:
            gain, low, high = improvement(goal, xg["our model"], xg[other], matches)
            print(f"  from our model to {other}: {gain:+.4f} ({low:+.4f} to {high:+.4f})")
        new[name] = shots.assign(**{model: xg[model] for model in MODELS})

    situations = {}
    for name, shots in new.items():
        table = xg_by_situation(shots, {
            "headers": shots["body_part"] == "Head",
            "from a corner": shots["play_pattern"] == "From Corner",
            "direct free kicks": shots["shot_type"] == "Free Kick",
            "under pressure": shots["under_pressure"],
            "one-on-one": shots["one_on_one"],
            "open goal": shots["open_goal"],
            "after a through ball": shots["assist"] == "through ball",
            "after a cross": shots["assist"] == "cross",
        }, list(MODELS))
        print(f"\n{name}, situation by situation:")
        print(table.round(1).to_string())
        situations[name] = table

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), width_ratios=[1, 1, 1.2])
    pd.DataFrame(better).T[list(MODELS)].plot.bar(ax=axes[0], color=list(MODELS.values()), rot=0, width=0.8)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].set_ylim(0, 0.25)
    axes[0].legend(ncols=2)
    axes[0].set_title("How much better than the base rate")

    axes[1].plot([0, 0.45], [0, 0.45], color="grey", linestyle="--", label="perfect calibration")
    for (name, shots), colour in zip(new.items(), ["tab:blue", "tab:red"]):
        calibration_curve(axes[1], calibration_table(shots["goal"], shots["our model"]), name, colour)
    axes[1].legend()
    axes[1].set_title("Our model's calibration, away from home")

    premier_league = "Premier League 2015/16"
    situation_bars(axes[2], situations[premier_league],
                   {"goals": ("goals", "black")} | {model: (model, MODELS[model]) for model in MODELS})
    axes[2].set_xlim(0, 380)  # room for the legend
    axes[2].set_title(f"{premier_league}, situation by situation")
    fig.suptitle(f"Trained on {len(men)} shots from men's international tournaments. Does the model travel?")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/16-held-out.png", dpi=150)
    print("Saved plots/16-held-out.png")
