from pathlib import Path

from mplsoccer import VerticalPitch

from xg.plots import credit, zone_map
from xg.shots import load_competition_shots, summarise

WORLD_CUP = 43  # competition_id
SEASON_2022 = 106  # season_id


def main() -> None:
    print("Loading every shot of the 2022 World Cup...")
    shots = load_competition_shots(WORLD_CUP, SEASON_2022)
    print(f"{len(shots)} shots, {shots['goal'].sum()} goals: {shots['goal'].mean():.1%} went in")
    print(summarise(shots, "shot_type").round(3).to_string())

    no_penalties = shots[shots["shot_type"] != "Penalty"]
    print(
        f"Without penalties: {len(no_penalties)} shots, {no_penalties['goal'].sum()} goals, "
        f"{no_penalties['goal'].mean():.1%} went in, {no_penalties['statsbomb_xg'].sum():.1f} xG"
    )

    in_box = (no_penalties["x"] >= 102) & (no_penalties["y"] >= 18) & (no_penalties["y"] <= 62)
    goals = no_penalties["goal"]
    print(
        f"Inside the penalty area: {in_box.mean():.0%} of shots, "
        f"{goals[in_box].sum() / goals.sum():.0%} of goals"
    )
    print(summarise(no_penalties, "body_part").round(3).to_string())

    teams = summarise(no_penalties, "team")
    teams["goals_minus_xg"] = teams["goals"] - teams["xg"]
    teams = teams.sort_values("goals_minus_xg")
    columns = ["shots", "goals", "xg", "goals_minus_xg"]
    print("Furthest below and above their xG (no penalties):")
    print(teams[columns].head(3).round(2).to_string())
    print(teams[columns].tail(3).round(2).to_string(header=False))

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_zorder=2)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(12, 7))
    zone_map(pitch, axes[0], no_penalties, "count")
    axes[0].set_title("Where the shots came from (number of shots)")
    zone_map(pitch, axes[1], no_penalties, "conversion")
    axes[1].set_title("How many of them went in")
    fig.suptitle(f"World Cup 2022: {len(no_penalties)} shots, penalties left out", fontsize=14)
    credit(fig)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/05-world-cup-zones.png", dpi=150)
    print("Saved plots/05-world-cup-zones.png")