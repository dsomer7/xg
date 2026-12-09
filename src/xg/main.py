from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import requests
from mplsoccer import Pitch

# StatsBomb's open data on Github, frozen at one version (a commit) so the numbers never change
DATA_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/"
    "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb/data"
)
FINAL = 3869685  # Argentina v France, FIFA World Cup final, 18 December 2022


def main() -> None:
    url = f"{DATA_URL}/events/{FINAL}.json"
    print(f"Downloading {url}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    events = response.json()
    print(f"{len(events)} events, {len(response.content) / 1e6:.1f} MB")

    types = Counter(event["type"]["name"] for event in events)
    print("Most common event types:")
    for name, count in types.most_common(8):
        print(f"  {name:<15} {count:>5}")

    shots = [event for event in events if event["type"]["name"] == "Shot"]
    print(f"{len(shots)} shots. The ones that went in:")
    for shot in shots:
        if shot["shot"]["outcome"]["name"] == "Goal":
            minute = shot["minute"] + 1
            team = shot["team"]["name"]
            player = shot["player"]["name"]
            print(f"  period {shot['period']}  {minute:>3}'  {team:<10} {player}")

    pitch = Pitch(pitch_type="statsbomb")
    fig, ax = pitch.draw(figsize=(10, 7))
    for team, colour in [("Argentina", "skyblue"), ("France", "darkblue")]:
        x = [shot["location"][0] for shot in shots if shot["team"]["name"] == team]
        y = [shot["location"][1] for shot in shots if shot["team"]["name"] == team]
        pitch.scatter(x, y, ax=ax, s=80, color=colour, edgecolors="black", label=team)
    ax.legend(loc="upper left")
    ax.set_title("Every shot in the 2022 World Cup final")
    fig.text(0.98, 0.02, "Data: StatsBomb open data", ha="right", fontsize=8)

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/01-final-shots.png", dpi=150)
    print("Saved plots/01-final-shots.png")