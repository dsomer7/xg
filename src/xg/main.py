from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from xg.evaluate import calibration_table, scores
from xg.features import add_features
from xg.model import fit_model, predict_xg, split_by_match
from xg.plots import calibration_curve, credit
from xg.shots import MEN_TOURNAMENTS, load_shots


def main() -> None:
    shots = load_shots(MEN_TOURNAMENTS)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    train, test = split_by_match(shots)
    y = test["goal"]
    print(f"Test: {test['match_id'].nunique()} matches, {len(test)} shots, {y.sum()} goals")

    xg = {"base rate": np.full(len(test), train["goal"].mean())}
    for features in [["distance"], ["angle"], ["distance", "angle"]]:
        xg[" + ".join(features)] = predict_xg(fit_model(train, features), test)
    xg["StatsBomb"] = test["statsbomb_xg"].to_numpy()

    table = pd.DataFrame({name: scores(y, p) for name, p in xg.items()}).T
    table["better than base rate"] = 1 - table["log loss"] / table.loc["base rate", "log loss"]
    print(table.round(4).to_string())

    ours = calibration_table(y, xg["distance + angle"])
    statsbomb = calibration_table(y, xg["StatsBomb"])
    for name, calibration in [("distance + angle", ours), ("StatsBomb", statsbomb)]:
        print(f"Calibration of {name}:")
        print(calibration.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].plot([0, 0.5], [0, 0.5], color="grey", linestyle="--", label="perfect calibration")
    calibration_curve(axes[0], ours, "distance + angle", "tab:green")
    calibration_curve(axes[0], statsbomb, "StatsBomb", "tab:orange")
    axes[0].legend()
    axes[0].set_title("Calibration: ten groups of 182 or 183 shots")

    bins = np.linspace(0, 1, 51)
    axes[1].hist(xg["distance + angle"], bins=bins, histtype="step", linewidth=2, color="tab:green",
                 label="distance + angle")
    axes[1].hist(xg["StatsBomb"], bins=bins, histtype="step", linewidth=2, color="tab:orange",
                 label="StatsBomb")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("xG of a shot")
    axes[1].set_ylabel("Number of shots")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].legend()
    axes[1].set_title("How the xG of the test shots is spread")

    fig.suptitle(f"Is the model any good? {len(test)} test shots from {test['match_id'].nunique()} matches")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/09-calibration.png", dpi=150)
    print("Saved plots/09-calibration.png")