from pathlib import Path

from mplsoccer import Pitch, VerticalPitch

from xg.data import load_events
from xg.plots import credit, shot_map
from xg.shots import flip, shots_from_events

FINAL = 3869685  # Argentina v France, FIFA World Cup final, 18 December 2022
CLASICO = 69249  # Real Madrid v Barcelona, La Liga, 2 May 2009
MESSI = "Lionel Andrés Messi Cuccittini"
MBAPPE = "Kylian Mbappé Lottin"


def main() -> None:
    final = shots_from_events(load_events(FINAL))
    penalties = final[final["shot_type"] == "Penalty"]
    print("Penalties in the final, taken from:")
    print(penalties[["minute", "player", "x", "y", "statsbomb_xg"]].to_string(index=False))

    argentina = final[final["team"] == "Argentina"]
    france = flip(final[final["team"] == "France"])
    print(f"Argentina's shots: x from {argentina['x'].min()} to {argentina['x'].max()}")
    print(f"France's shots, flipped: x from {france['x'].min():.1f} to {france['x'].max():.1f}")

    pitch = Pitch(pitch_type="statsbomb", line_zorder=1)
    fig, ax = pitch.draw(figsize=(12, 8))
    shot_map(pitch, ax, france, "darkblue", "France")
    shot_map(pitch, ax, argentina, "skyblue", "Argentina")
    ax.legend(loc="upper center", ncols=4, labelspacing=1.5, borderpad=1)
    ax.set_title("World Cup final 2022: France attack left, Argentina attack right")
    credit(fig)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/04-final-shot-map.png", dpi=150)
    print("Saved plots/04-final-shot-map.png")

    clasico = shots_from_events(load_events(CLASICO))
    performances = [
        ("Messi, Real Madrid 2–6 Barcelona", clasico[clasico["player"] == MESSI], "crimson"),
        ("Mbappé, Argentina 3–3 France", final[final["player"] == MBAPPE], "darkblue"),
    ]

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_zorder=1)
    fig, axes = pitch.draw(nrows=1, ncols=2, figsize=(12, 7))
    for ax, (title, shots, colour) in zip(axes, performances):
        goals, xg = shots["goal"].sum(), shots["statsbomb_xg"].sum()
        print(f"{title}: {len(shots)} shots, {goals} goals, {xg:.2f} xG")
        shot_map(pitch, ax, shots, colour)
        ax.set_title(f"{title}\n{len(shots)} shots, {goals} goals, {xg:.2f} xG")
    axes[0].legend(loc="lower left")
    credit(fig)

    fig.savefig("plots/04-two-performances.png", dpi=150)
    print("Saved plots/04-two-performances.png")