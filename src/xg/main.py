from pathlib import Path

from mplsoccer import VerticalPitch

from xg.features import add_features
from xg.logistic import fit_logistic, log_loss
from xg.model import fit_model, predict_xg, split_by_match
from xg.plots import credit, xg_map
from xg.shots import MEN_TOURNAMENTS, load_shots, summarise


def main() -> None:
    shots = load_shots(MEN_TOURNAMENTS)
    shots = add_features(shots[shots["shot_type"] != "Penalty"])
    table = summarise(shots, "tournament")
    table.insert(0, "matches", shots.groupby("tournament")["match_id"].nunique())
    print(table.round(3).to_string())
    print(f"All together: {len(shots)} shots, {shots['goal'].sum()} goals, "
          f"{shots['goal'].mean():.1%} went in")

    train, test = split_by_match(shots)
    for name, part in [("Training", train), ("Test", test)]:
        print(f"{name}: {part['match_id'].nunique()} matches, {len(part)} shots, "
              f"{part['goal'].sum()} goals ({part['goal'].mean():.1%})")

    features = ["distance", "angle"]
    weights, _ = fit_logistic(train[features].to_numpy(), train["goal"].to_numpy(dtype=float),
                              steps=2000)
    model = fit_model(train, features)
    print(f"By hand:      w0 = {weights[0]:.4f}, distance {weights[1]:.4f}, angle {weights[2]:.4f}")
    print(f"scikit-learn: w0 = {model.intercept_[0]:.4f}, distance {model.coef_[0, 0]:.4f}, "
          f"angle {model.coef_[0, 1]:.4f}")

    print("Log loss         training    test")
    models = {}
    for features in [["distance"], ["angle"], ["distance", "angle"]]:
        model = fit_model(train, features)
        models[" + ".join(features)] = model
        print(f"{' + '.join(features):<16} {log_loss(train['goal'], predict_xg(model, train)):.4f}"
              f"     {log_loss(test['goal'], predict_xg(model, test)):.4f}")

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_zorder=2)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(12, 7))
    for ax, name in zip(axes, ["distance", "distance + angle"]):
        xg_map(ax, models[name])
        ax.set_title(f"xG from {name}")
    fig.suptitle(f"Two logistic xG models, trained on {len(train)} shots from six tournaments",
                 fontsize=14)
    credit(fig)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/08-xg-maps.png", dpi=150)
    print("Saved plots/08-xg-maps.png")