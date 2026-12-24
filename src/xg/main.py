from pathlib import Path

from xg.data import load_matches, load_nicknames
from xg.features import FEATURES, load_features
from xg.minutes import load_minutes
from xg.model import fit_model
from xg.players import match_by_match, season_table
from xg.report import player_report, rate_shots
from xg.shots import MEN_TOURNAMENTS, load_shots

SEASON = "La Liga 2014/15"
IDS = (11, 26)
TEAM = "Barcelona"
MESSI = "Lionel Andrés Messi Cuccittini"


def main() -> None:
    men, shots = load_features(MEN_TOURNAMENTS), load_shots(MEN_TOURNAMENTS)
    model = fit_model(men, FEATURES)
    penalty_xg = shots.loc[shots["shot_type"] == "Penalty", "goal"].mean()

    season = rate_shots(load_shots({SEASON: IDS}), model, penalty_xg)
    matches = load_matches(*IDS)
    minutes = load_minutes(*IDS)
    names = {}
    for match_id in matches["match_id"]:
        names |= load_nicknames(match_id)

    per_team = minutes.groupby(["match_id", "team"])["minutes"].sum()
    print(f"{len(matches)} matches. Minutes per team per match: {(per_team == 990).sum()} times 990, "
          f"{(per_team < 990).sum()} times fewer, {(per_team > 990).sum()} times more")
    games = match_by_match(season, minutes)
    print(f"\n{TEAM}, {SEASON}, players with at least 900 minutes, without penalties:")
    table = season_table(games[games["team"] == TEAM])
    print(table.drop(columns="penalty_goals").rename(names).round(2).to_string(index_names=False))

    messi = games[games["player"] == MESSI]
    total = messi[["minutes", "on_pitch", "goals", "xg", "variance", "penalty_goals"]].sum()
    print(f"\nMessi: {total['minutes']:.0f} official minutes, {total['on_pitch']:.0f} on the pitch")
    print(f"{total['goals']:.0f} goals from {total['xg']:.1f} ± {total['variance'] ** 0.5:.1f} xG, "
          f"and {total['penalty_goals']:.0f} penalties")
    taken = season[(season["player"] == MESSI) & (season["shot_type"] != "Penalty")]
    kinds = taken.groupby("shot_type")[["goal", "our_xg", "statsbomb_xg"]].sum()
    print(kinds.round(1).to_string(index_names=False))

    fig = player_report(MESSI, TEAM, SEASON, season, games, names, "mediumblue",
                        note="xG by our own model, trained on six men's international tournaments")
    Path("reports").mkdir(exist_ok=True)
    fig.savefig("reports/messi-2014-15.png", dpi=110)
    print("Saved reports/messi-2014-15.png")
