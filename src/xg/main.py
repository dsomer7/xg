from pathlib import Path

import pandas as pd
from mplsoccer import VerticalPitch

from xg.features import add_features
from xg.freeze import players_in_frames
from xg.model import fit_model, predict_xg, split_by_match
from xg.plots import credit, freeze_frame
from xg.shots import MEN_TOURNAMENTS, load_shots

# Four shots worth looking at: the beginning of each shot's id -> what to call it
FOUR_SHOTS = {
    "973a3161": "Hazard, Belgium–Tunisia 2018, 51'",
    "9ed450ae": "Hanley, England–Scotland 2021, 62'",
    "54b889ec": "Messi, final 2022, 108'",
    "959edead": "Kolo Muani, final 2022, 123'",
}


def main() -> None:
    shots = add_features(load_shots(MEN_TOURNAMENTS))
    shots = shots.assign(has_frame=shots["freeze_frame"].notna())
    print("Shots with and without a freeze frame:")
    print(pd.crosstab(shots["shot_type"], shots["has_frame"]).to_string())

    players = players_in_frames(shots)
    per_shot = players.groupby("id").size()
    print(f"{len(players)} players in {len(per_shot)} freeze frames: "
          f"{per_shot.mean():.1f} each on average, from {per_shot.min()} to {per_shot.max()}")

    opponents = players[~players["teammate"]]
    keepers = opponents[opponents["goalkeeper"]]
    no_keeper = shots[shots["has_frame"] & ~shots["id"].isin(keepers["id"])]
    print(f"Freeze frames without the opponents' goalkeeper: {len(no_keeper)}")
    columns = ["tournament", "player", "minute", "x", "y", "outcome", "statsbomb_xg"]
    print(no_keeper[columns].round(2).to_string(index=False))

    no_penalties = shots[shots["shot_type"] != "Penalty"]
    train, _ = split_by_match(no_penalties)
    model = fit_model(train, ["distance", "angle"])
    shots = shots.assign(ours=predict_xg(model, shots))

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pad_bottom=-28, pad_left=-12,
                          pad_right=-12, line_zorder=2, goal_type="box")
    fig, axes = pitch.draw(nrows=2, ncols=2, figsize=(12, 9))
    for ax, (start, title) in zip(axes.flat, FOUR_SHOTS.items()):
        shot = shots[shots["id"].str.startswith(start)].iloc[0]
        freeze_frame(pitch, ax, shot, players)
        ax.set_title(f"{title}: {shot['outcome']}\n"
                     f"our xG {shot['ours']:.2f}, StatsBomb's {shot['statsbomb_xg']:.2f}")
        print(f"{title}: {shot['body_part']}, {shot['outcome']}, distance {shot['distance']:.1f}, "
              f"angle {shot['angle']:.0f}")
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Four shots, and where everybody stood", fontsize=15, y=0.99)
    credit(fig)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/12-freeze-frames.png", dpi=150)
    print("Saved plots/12-freeze-frames.png")
