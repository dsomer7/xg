"""One-page reports."""

import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch, VerticalPitch
from sklearn.pipeline import Pipeline

from xg.data import load_events, load_nicknames
from xg.features import add_features, add_player_features
from xg.freeze import players_in_frames
from xg.model import match_xg
from xg.networks import first_changes, links, positions
from xg.passes import passes_from_events
from xg.players import season_table
from xg.plots import credit, goals_against_xg, passing_network, per_90_bars, shot_map, team_bars, xg_race
from xg.shots import SHOOTOUT, flip, official_minute, shots_from_events

ON_TARGET = ["Goal", "Saved", "Saved to Post"]


def rate_match(events: pd.DataFrame, model: Pipeline, penalty_xg: float) -> pd.DataFrame:
    """A match's shots with our model's xG in a column 'our_xg', penalties included."""
    return rate_shots(shots_from_events(events), model, penalty_xg)


def rate_shots(shots: pd.DataFrame, model: Pipeline, penalty_xg: float) -> pd.DataFrame:
    """Shots from anywhere with our model's xG in a column 'our_xg', penalties included."""
    shots = add_features(shots)
    shots = add_player_features(shots, players_in_frames(shots))
    return shots.assign(our_xg=match_xg(model, shots, penalty_xg))


def scorers(events: pd.DataFrame, names: dict[str, str]) -> dict[str, list[str]]:
    """For each team, who scored its goals and when, one line per player. An own goal is listed under
    the team it counts for, with the name of the unlucky player."""
    lines = {team: {} for team in events["team_name"].unique()}
    one, other = lines
    in_match = events[events["period"] != SHOOTOUT]
    for event in in_match.to_dict("records"):
        team, note = event["team_name"], ""
        if event["type_name"] == "Own Goal Against":
            team, note = (other if team == one else one), " (own goal)"
        elif event["type_name"] != "Shot" or event["shot_outcome_name"] != "Goal":
            continue
        elif event["shot_type_name"] == "Penalty":
            note = " (pen)"
        when = official_minute(event["period"], event["minute"]) + note
        lines[team].setdefault(names[event["player_name"]], []).append(when)
    return {
        team: [f"{player} {', '.join(times)}" for player, times in goals.items()]
        for team, goals in lines.items()
    }


def shootout_score(events: pd.DataFrame, home: str, away: str) -> str:
    """ "4-2 on penalties", or nothing if there was no shoot-out."""
    kicks = events[(events["period"] == SHOOTOUT) & (events["type_name"] == "Shot")]
    if kicks.empty:
        return ""
    scored = kicks[kicks["shot_outcome_name"] == "Goal"]["team_name"]
    return f"{(scored == home).sum()}-{(scored == away).sum()} on penalties"


def team_numbers(shots: pd.DataFrame, passes: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """The numbers of the match: one row for each, one column per team."""
    numbers = {}
    for team in teams:
        own, given = shots[shots["team"] == team], passes[passes["team"] == team]
        numbers[team] = {
            "xG (our model)": own["our_xg"].sum(),
            "xG (StatsBomb)": own["statsbomb_xg"].sum(),
            "Shots": len(own),
            "On target": own["outcome"].isin(ON_TARGET).sum(),
            "Passes": len(given),
            "Passes completed %": 100 * given["completed"].mean(),
            "Passes in the final third": (given["completed"] & (given["end_x"] >= 80)).sum(),
        }
    return pd.DataFrame(numbers)


def match_report(
    match: pd.Series, model: Pipeline, penalty_xg: float, colours: tuple[str, str], note: str = ""
) -> plt.Figure:
    """A page about one match, a row of data.load_matches. 'colours': the home team's and the away
    team's. 'note' goes at the bottom: what a reader should know about the model."""
    events, names = load_events(match["match_id"]), load_nicknames(match["match_id"])
    home, away = teams = [match["home_team"], match["away_team"]]
    colour = dict(zip(teams, colours))
    shots, passes = rate_match(events, model, penalty_xg), passes_from_events(events)
    playing = events[events["period"] != SHOOTOUT]

    fig = plt.figure(figsize=(14, 19))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[1, 1.4, 0.85],
        hspace=0.16,
        wspace=0.12,
        left=0.06,
        right=0.96,
        bottom=0.03,
        top=0.86,
    )

    score = f"{home}  {match['home_score']} - {match['away_score']}  {away}"
    fig.text(0.5, 0.965, score, ha="center", fontsize=28, weight="bold")
    details = [
        match["competition_competition_name"] + " " + match["season_season_name"],
        match["stage"],
        match["match_date"],
        shootout_score(events, home, away),
    ]
    fig.text(0.5, 0.945, "  |  ".join(filter(None, details)), ha="center", fontsize=13)
    goals = scorers(events, names)
    fig.text(0.48, 0.935, "\n".join(goals[home]), ha="right", va="top", fontsize=10.5, color=colour[home])
    fig.text(0.52, 0.935, "\n".join(goals[away]), ha="left", va="top", fontsize=10.5, color=colour[away])

    ax = fig.add_subplot(grid[0, 0])
    xg_race(ax, shots, colour, playing["clock"].max(), "our_xg")
    ax.set_title("Expected goals during the match", fontsize=14)
    ax = fig.add_subplot(grid[0, 1])
    team_bars(ax, team_numbers(shots, passes, teams), colour)
    ax.set_title("In numbers", fontsize=14)

    pitch = Pitch(pitch_type="statsbomb", line_zorder=1)
    ax = fig.add_subplot(grid[1, :])
    pitch.draw(ax=ax)
    for team, own in [(home, flip(shots[shots["team"] == home])), (away, shots[shots["team"] == away])]:
        shot_map(pitch, ax, own, colour[team], team, "our_xg")
    ax.set_title(
        f"The shots: {home} to the left, {away} to the right. Bigger: a better chance. Filled: a goal",
        fontsize=14,
    )

    completed = passes[passes["completed"]]
    changes = first_changes(events)
    for column, team in enumerate(teams):
        ax = fig.add_subplot(grid[2, column])
        pitch.draw(ax=ax)
        eleven = completed[(completed["team"] == team) & (completed["clock"] < changes[team])]
        passing_network(
            pitch,
            ax,
            positions(eleven),
            links(eleven),
            changes[team],
            names,
            colour[team],
            fewest=8,
            width=0.3,
        )
        ax.set_title(
            f"{team} (to the right): {len(eleven)} passes in the {changes[team]:.0f} minutes\n"
            "before its first change",
            fontsize=13,
        )
    fig.text(0.02, 0.01, note, fontsize=8)
    credit(fig)
    return fig


def player_report(
    player: str,
    team: str,
    season: str,
    shots: pd.DataFrame,
    games: pd.DataFrame,
    names: dict[str, str],
    colour: str,
    note: str = "",
) -> plt.Figure:
    """A page about one player's season: 'shots' with 'our_xg', and 'games' from players.match_by_match
    in the order they were played, both of the whole team."""
    squad = games[games["team"] == team]
    own = squad[squad["player"] == player]
    taken = shots[(shots["team"] == team) & (shots["player"] == player) & (shots["shot_type"] != "Penalty")]
    total = own[["minutes", "shots", "goals", "xg", "penalty_goals"]].sum()

    fig = plt.figure(figsize=(16, 15))
    grid = fig.add_gridspec(
        1, 2, width_ratios=[1.1, 1], wspace=0.12, left=0.05, right=0.97, bottom=0.52, top=0.88
    )
    fig.text(0.5, 0.955, names[player], ha="center", fontsize=28, weight="bold")
    fig.text(
        0.5,
        0.93,
        f"{team}, {season}: {len(own)} matches, {total['minutes']:.0f} minutes, "
        f"{total['goals'] + total['penalty_goals']:.0f} goals ({total['penalty_goals']:.0f} penalties)",
        ha="center",
        fontsize=14,
    )

    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_zorder=1)
    ax = fig.add_subplot(grid[0])
    pitch.draw(ax=ax)
    shot_map(pitch, ax, taken, colour, column="our_xg")
    ax.set_title(
        f"{len(taken)} shots without penalties. Bigger: a better chance. Filled: a goal", fontsize=13
    )
    ax = fig.add_subplot(grid[1])
    goals_against_xg(ax, own, colour)
    ax.set_title("Goals and xG, match by match, without penalties", fontsize=13)

    ax = fig.add_axes((0.2, 0.06, 0.77, 0.38))
    most = squad.groupby("player")["minutes"].sum().max()
    least = min(900, int(most / 2))  # nobody plays 900 minutes in a tournament
    per_90_bars(ax, season_table(squad, least), names, player, colour)
    ax.set_title(
        f"{team}'s players with at least {least} minutes: xG (bars) and goals (diamonds) per 90", fontsize=13
    )
    fig.text(0.02, 0.01, note, fontsize=8)
    credit(fig)
    return fig
