from pathlib import Path

import matplotlib.pyplot as plt

from xg.data import load_events, load_matches
from xg.features import FEATURES, load_features
from xg.model import fit_model
from xg.passes import passes_from_events
from xg.report import match_report, rate_match, team_numbers
from xg.shots import MEN_TOURNAMENTS, load_shots

WORLD_CUP = (43, 106)
# The matches to report on: match ID -> the home team's colour and the away team's
REPORTS = {
    3869685: ("deepskyblue", "darkblue"),   # Argentina - France, the final
    3857291: ("firebrick", "darkblue"),   # Spain - Costa Rica
}


def main() -> None:
    men, shots = load_features(MEN_TOURNAMENTS), load_shots(MEN_TOURNAMENTS)
    penalties = shots[shots["shot_type"] == "Penalty"]
    matches = load_matches(*WORLD_CUP).set_index("match_id", drop=False)
    Path("reports").mkdir(exist_ok=True)
    for match_id, colours in REPORTS.items():
        match = matches.loc[match_id]
        others = men[men["match_id"] != match_id]
        model = fit_model(others, FEATURES)
        penalty_xg = penalties.loc[penalties["match_id"] != match_id, "goal"].mean()

        events = load_events(match_id)
        teams = [match["home_team"], match["away_team"]]
        print(f"\n{teams[0]} {match['home_score']}-{match['away_score']} {teams[1]}, "
              f"rated by a model of {len(others)} other shots (a penalty: {penalty_xg:.2f})")
        numbers = team_numbers(rate_match(events, model, penalty_xg), passes_from_events(events), teams)
        print(numbers.round(2).to_string())

        fig = match_report(match, model, penalty_xg, colours,
                           note="xG by our own model, trained on six tournaments without this match")
        fig.savefig(f"reports/match-{match_id}.png", dpi=110)
        plt.close(fig)
        print(f"Saved reports/match-{match_id}.png")
