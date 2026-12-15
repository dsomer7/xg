from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from xg.data import load_events, load_matches
from xg.evaluate import xg_by_situation
from xg.features import add_features
from xg.model import fit_model, match_xg
from xg.plots import credit, scoreline_grid, xg_race
from xg.shots import MEN_TOURNAMENTS, load_shots
from xg.simulate import result_chances, simulate_match

WORLD_CUP = 43  # competition_id
SEASON_2022 = 106  # season_id
FINAL = 3869685


def main() -> None:
    shots = add_features(load_shots(MEN_TOURNAMENTS))
    in_2022 = shots["tournament"] == "World Cup 2022"
    train, world_cup = shots[~in_2022], shots[in_2022]

    penalty = train["shot_type"] == "Penalty"
    penalty_xg = train.loc[penalty, "goal"].mean()
    model = fit_model(train[~penalty], ["distance", "angle"])
    print(f"Trained on {(~penalty).sum()} shots from the other five tournaments; "
          f"{penalty.sum()} penalties, {penalty_xg:.0%} scored")

    world_cup = world_cup.assign(ours=match_xg(model, world_cup, penalty_xg))
    print(f"World Cup 2022: {world_cup['goal'].sum()} goals, our xG {world_cup['ours'].sum():.1f}, "
          f"StatsBomb's {world_cup['statsbomb_xg'].sum():.1f}")

    final = world_cup[world_cup["match_id"] == FINAL]
    teams = {team: final["team"] == team for team in ["Argentina", "France"]}
    print(xg_by_situation(final, teams, ["ours", "statsbomb_xg"]).round(2).to_string())

    goals = simulate_match(final, ["Argentina", "France"], "ours")
    print("10,000 finals, played again from the same shots:")
    for result, chance in result_chances(goals, "Argentina", "France").items():
        print(f"  {result:<10} {chance:.1%}")
    print("The most common scores:")
    print(goals.value_counts(normalize=True).head(5).to_string())
    print(f"Exactly 3-3: {((goals['Argentina'] == 3) & (goals['France'] == 3)).mean():.1%}")

    rows = []
    for match in load_matches(WORLD_CUP, SEASON_2022).itertuples():
        match_shots = world_cup[world_cup["match_id"] == match.match_id]
        simulated = simulate_match(match_shots, [match.home_team, match.away_team], "ours")
        chances = result_chances(simulated, match.home_team, match.away_team)
        if match.home_score > match.away_score:
            winner = match.home_team
        elif match.home_score < match.away_score:
            winner = match.away_team
        else:
            winner = "draw"
        rows.append({
            "match": f"{match.home_team} {match.home_score}-{match.away_score} {match.away_team}",
            "home_xg": match_shots.loc[match_shots["team"] == match.home_team, "ours"].sum(),
            "away_xg": match_shots.loc[match_shots["team"] == match.away_team, "ours"].sum(),
            "chance_of_result": chances[winner],
        })
    results = pd.DataFrame(rows).sort_values("chance_of_result")
    print("The five least likely results of the World Cup, by our xG:")
    print(results.head(5).round(3).to_string(index=False))

    events = load_events(FINAL)
    end = events.loc[events["period"] == 4, "clock"].max()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), width_ratios=[1.6, 1])
    xg_race(axes[0], final, {"Argentina": "skyblue", "France": "darkblue"}, end, column="ours")
    axes[0].set_title("The xG race, by our model (penalties at 70%)")
    scoreline_grid(axes[1], goals, "Argentina", "France", actual=(3, 3))
    axes[1].set_title("The final played 10,000 times: how often each score")
    fig.suptitle("Argentina 3–3 France, World Cup final 2022: what the shots were worth")
    credit(fig)
    fig.tight_layout()

    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/11-final-simulated.png", dpi=150)
    print("Saved plots/11-final-simulated.png")