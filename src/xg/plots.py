"""Drawing: every plot we make, in one place."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from mplsoccer import Pitch, VerticalPitch

from xg.data import logo_file
from xg.features import add_features
from xg.model import predict_xg
from xg.shots import official_minute, summarise


def credit(fig: plt.Figure) -> None:
    """The source of the data, in words and with StatsBomb's logo: their terms ask for both."""
    logo = plt.imread(logo_file())[::8, ::8]  # it's nearly 6000 pixels wide: every eighth will do
    page_width, page_height = fig.get_size_inches()
    width = 1.3 / page_width  # 1.3 inches on any page
    height = width * page_width / page_height * logo.shape[0] / logo.shape[1]
    ax = fig.add_axes((0.98 - width, 0.006, width, height))
    ax.imshow(logo)
    ax.axis("off")
    fig.text(0.975 - width, 0.01, "Data: StatsBomb open data", ha="right", fontsize=8)


def xg_race(
    ax: plt.Axes, shots: pd.DataFrame, colours: dict[str, str], end: float, column: str = "statsbomb_xg"
) -> None:
    """Each team's xG (from 'column') added up over the match: a staircase with one step per shot.
    Goals are marked with a dot and the minute they were scored in."""
    for team, colour in colours.items():
        team_shots = shots[shots["team"] == team].sort_values("clock")
        team_shots = team_shots.assign(total=team_shots[column].cumsum())
        final_total = team_shots[column].sum()  # 0 for a team without a shot

        x = [0, *team_shots["clock"], end]
        y = [0, *team_shots["total"], final_total]
        ax.step(x, y, where="post", color=colour, linewidth=2, label=f"{team}: {final_total:.2f} xG")

        goals = team_shots[team_shots["goal"]]
        ax.scatter(goals["clock"], goals["total"], color=colour, s=60, zorder=3)
        for goal in goals.itertuples():
            ax.annotate(
                official_minute(goal.period, goal.minute),
                (goal.clock, goal.total),
                xytext=(-6, 8),
                textcoords="offset points",
                ha="right",
                fontsize=9,
            )

    ax.margins(y=0.1)  # room above the last goal's minute
    ax.set_xlim(0, end)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Minutes played")
    ax.set_ylabel("Expected goals")
    ax.legend(loc="upper left")


def shot_map(
    pitch: Pitch, ax: plt.Axes, shots: pd.DataFrame, colour: str, team: str = "", column: str = "statsbomb_xg"
) -> None:
    """Each shot as a circle where it was taken: the bigger the circle, the higher its xG (from 'column').
    Goals are filled in; everything else is an empty ring."""
    goal = shots["goal"]
    size = 40 + 900 * shots[column]
    pitch.scatter(
        shots.loc[~goal, "x"],
        shots.loc[~goal, "y"],
        s=size[~goal],
        ax=ax,
        facecolors="none",
        edgecolors=colour,
        linewidths=2,
        label=f"{team} no goal".strip(),
    )
    pitch.scatter(
        shots.loc[goal, "x"],
        shots.loc[goal, "y"],
        s=size[goal],
        ax=ax,
        color=colour,
        edgecolors="black",
        zorder=3,
        label=f"{team} goal".strip(),
    )


# Zone edges that follow the lines of the penalty area and the six-yard box.
ZONES_X = [60, 90, 102, 108, 114, 120]
ZONES_Y = [0, 18, 30, 36, 44, 50, 62, 80]


def zone_map(
    pitch: VerticalPitch, ax: plt.Axes, shots: pd.DataFrame, statistic: str, min_shots: int = 10
) -> None:
    """Split the attacking half into zones and colour each by its shots: statistic "count"
    (how many) or "conversion" (the share that went in, for zones with at least 'min_shots')."""
    bins = (ZONES_X, ZONES_Y)
    counts = pitch.bin_statistic(shots["x"], shots["y"], statistic="count", bins=bins)
    if statistic == "count":
        stats, label = counts, "{:.0f}"
    else:
        stats = pitch.bin_statistic(
            shots["x"], shots["y"], values=shots["goal"].astype(float), statistic="mean", bins=bins
        )
        stats["statistic"][counts["statistic"] < min_shots] = np.nan
        label = "{:.0%}"
    pitch.heatmap(stats, ax=ax, cmap="Greens", edgecolors="white")
    pitch.label_heatmap(
        stats, ax=ax, str_format=label, fontsize=10, ha="center", va="center", exclude_nan=True
    )


def conversion_curve(ax: plt.Axes, shots: pd.DataFrame, column: str, label: str) -> None:
    """The share of shots that went in against 'column', in ten groups of equal size.
    Dots with error bars: what happened. Line: StatsBomb's average xG for the same shots."""
    groups = pd.qcut(shots[column], q=10)
    table = summarise(shots, groups)
    middle = shots.groupby(groups, observed=True)[column].mean()
    error = np.sqrt(table["conversion"] * (1 - table["conversion"]) / table["shots"])

    ax.errorbar(middle, table["conversion"], yerr=error, fmt="o", capsize=3, label="share scored")
    ax.plot(middle, table["xg_per_shot"], color="tab:orange", label="StatsBomb xG per shot")
    ax.set_xlabel(label)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend()


XG_LEVELS = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1]


def xg_map(ax: plt.Axes, model) -> None:
    """The model's xG for a shot from every point of the attacking half, on a VerticalPitch:
    coloured bands, with a contour line at the edge of each."""
    x, y = np.meshgrid(np.linspace(60, 120, 241), np.linspace(0, 80, 321))
    grid = add_features(pd.DataFrame({"x": x.ravel(), "y": y.ravel()}))
    xg = predict_xg(model, grid).reshape(x.shape)
    # On a VerticalPitch the horizontal axis is y and the vertical is x
    ax.contourf(y, x, xg, levels=XG_LEVELS, cmap="Greens", zorder=1)
    lines = ax.contour(y, x, xg, levels=XG_LEVELS[1:-1], colors="black", linewidths=0.8, zorder=1)
    ax.clabel(lines, fmt=lambda level: f"{level:.0%}", fontsize=9)


def calibration_curve(ax: plt.Axes, table: pd.DataFrame, label: str, colour: str) -> None:
    """A calibration table from evaluate.calibration_table: the share scored against the average
    xG, group by group. A well-calibrated model's dots lie on the diagonal."""
    ax.errorbar(
        table["xg"], table["scored"], yerr=table["error"], fmt="o-", capsize=3, color=colour, label=label
    )
    ax.set_xlabel("Average xG of the group")
    ax.set_ylabel("Share of the group's shots that went in")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def scoreline_grid(
    ax: plt.Axes, goals: pd.DataFrame, home: str, away: str, actual: tuple[int, int], most: int = 5
) -> None:
    """How often each scoreline came up in a match's simulations, up to 'most' goals a side.
    The real score is outlined."""
    chances = pd.crosstab(goals[home], goals[away], normalize=True)
    chances = chances.reindex(index=range(most + 1), columns=range(most + 1), fill_value=0)
    ax.imshow(chances, cmap="Greens", origin="lower")
    for (home_goals, away_goals), chance in np.ndenumerate(chances.to_numpy()):
        ax.text(
            away_goals,
            home_goals,
            f"{chance:.1%}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if chance > 0.1 else "black",
        )
    ax.add_patch(
        plt.Rectangle((actual[1] - 0.5, actual[0] - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=2)
    )
    ax.set_xlabel(f"{away} goals")
    ax.set_ylabel(f"{home} goals")


def freeze_frame(pitch: Pitch, ax: plt.Axes, shot: pd.Series, players: pd.DataFrame) -> None:
    """One shot at the moment it was struck: the ball, the triangle from it to the two posts, and
    everyone in 'players' (rows of freeze.players_in_frames) who belongs to this shot."""
    frame = players[players["id"] == shot["id"]]
    keeper = frame["goalkeeper"] & ~frame["teammate"]
    groups = [
        ("teammates", frame["teammate"], "tab:blue", "o"),
        ("opponents", ~frame["teammate"] & ~keeper, "tab:red", "o"),
        ("goalkeeper", keeper, "tab:orange", "s"),
    ]
    pitch.goal_angle(shot["x"], shot["y"], ax=ax, color="gold", alpha=0.4, zorder=1)
    for label, chosen, colour, marker in groups:
        pitch.scatter(
            frame.loc[chosen, "x"],
            frame.loc[chosen, "y"],
            ax=ax,
            s=110,
            color=colour,
            marker=marker,
            edgecolors="black",
            zorder=3,
            label=label,
        )
    pitch.scatter(
        shot["x"],
        shot["y"],
        ax=ax,
        s=170,
        marker="*",
        color="white",
        edgecolors="black",
        zorder=4,
        label="the shot",
    )


def goals_and_xg(
    ax: plt.Axes, shots: pd.DataFrame, column: str, groups: pd.Series, models: dict[str, tuple[str, str]]
) -> None:
    """What happened against what models expected, group by group along 'column'. Dots with error
    bars: the share of shots that went in. Lines: the average xG in each of the 'models', a dict of
    xG column -> (label, colour)."""
    table = summarise(shots, groups)
    middle = shots.groupby(groups, observed=True)[column].mean()
    error = np.sqrt(table["conversion"] * (1 - table["conversion"]) / table["shots"])
    ax.errorbar(
        middle, table["conversion"], yerr=error, fmt="o", color="black", capsize=3, label="share scored"
    )
    for xg_column, (label, colour) in models.items():
        expected = shots.groupby(groups, observed=True)[xg_column].mean()
        ax.plot(middle, expected, color=colour, marker=".", label=label)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def improvement_plot(ax: plt.Axes, gains: pd.DataFrame) -> None:
    """One row per change to a model, from evaluate.improvement (columns 'gain', 'low', 'high'): a dot
    for how much it lowered the log loss, a bar for the 95% interval. Blue if the bar is clear of zero."""
    clear = (gains["low"] > 0) | (gains["high"] < 0)
    for row, (name, gain, low, high) in enumerate(gains[["gain", "low", "high"]].itertuples()):
        colour = "tab:blue" if clear[name] else "grey"
        ax.plot([low, high], [row, row], color=colour, linewidth=3, alpha=0.5)
        ax.scatter(gain, row, color=colour, s=60, zorder=3)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(gains)), gains.index)
    ax.invert_yaxis()
    ax.set_xlabel("Log loss saved (more is better), with a 95% interval")


def situation_bars(ax: plt.Axes, table: pd.DataFrame, columns: dict[str, tuple[str, str]]) -> None:
    """A table from evaluate.xg_by_situation as groups of horizontal bars, one bar for each of the
    'columns', a dict of column -> (label, colour)."""
    y = np.arange(len(table))
    height = 0.8 / len(columns)
    for number, (column, (label, colour)) in enumerate(columns.items()):
        ax.barh(y + (number + 0.5) * height - 0.4, table[column], height=height, color=colour, label=label)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_xlabel("Goals, and xG added up")
    ax.legend()


def pass_map(pitch: Pitch, ax: plt.Axes, passes: pd.DataFrame, colour: str) -> None:
    """Each pass as an arrow from where it was played to where it ended: completed ones in 'colour',
    failed ones in light grey underneath."""
    groups = [("failed", ~passes["completed"], "silver", 1), ("completed", passes["completed"], colour, 3)]
    for label, chosen, arrow_colour, layer in groups:
        some = passes[chosen]
        pitch.arrows(
            some["x"],
            some["y"],
            some["end_x"],
            some["end_y"],
            ax=ax,
            color=arrow_colour,
            width=1.5,
            headwidth=5,
            headlength=5,
            zorder=layer,
            label=f"{label} ({len(some)})",
        )


def pass_matrix(ax: plt.Axes, passes: pd.DataFrame, players: list[str], labels: list[str]) -> None:
    """Completed passes between 'players' as a grid: a row for each passer, a column for each
    recipient, a darker square for more passes."""
    completed = passes[passes["completed"]]
    counts = pd.crosstab(completed["player"], completed["recipient"])
    counts = counts.reindex(index=players, columns=players, fill_value=0)
    ax.imshow(counts, cmap="Greens", vmin=0, vmax=18)
    for (row, column), number in np.ndenumerate(counts.to_numpy()):
        if number > 0:
            ax.text(
                column,
                row,
                number,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if number > 10 else "black",
            )
    ax.set_xticks(range(len(players)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(players)), labels)
    ax.set_xlabel("to")
    ax.set_ylabel("from")


def passing_network(
    pitch: Pitch,
    ax: plt.Axes,
    spots: pd.DataFrame,
    pairs: pd.DataFrame,
    minutes: float,
    names: dict[str, str],
    colour: str,
    fewest: float = 5,
    width: float = 0.5,
) -> None:
    """A team as a network: a dot at each player's average position (from networks.positions), bigger
    for more touches, and a line for each pair (from networks.links), thicker for more passes
    ('width' points for each). Both are per 90 minutes, and pairs with fewer than 'fewest' passes
    per 90 aren't drawn."""
    per_90 = 90 / minutes
    drawn = pairs[pairs["passes"] * per_90 >= fewest]
    one, other = spots.loc[drawn["one"]], spots.loc[drawn["other"]]
    pitch.lines(
        one["x"],
        one["y"],
        other["x"],
        other["y"],
        ax=ax,
        color=colour,
        alpha=0.5,
        lw=width * drawn["passes"] * per_90,
        zorder=2,
    )
    pitch.scatter(
        spots["x"],
        spots["y"],
        ax=ax,
        s=8 * spots["touches"] * per_90,
        color=colour,
        edgecolors="black",
        zorder=3,
    )
    for player, x, y in spots[["x", "y"]].itertuples():
        surname = names[player].split(" ", 1)[-1]
        pitch.annotate(
            surname,
            (x, y),
            xytext=(0, -20),
            textcoords="offset points",
            ax=ax,
            ha="center",
            va="center",
            fontsize=11,
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1},
        )


def team_bars(ax: plt.Axes, numbers: pd.DataFrame, colours: dict[str, str]) -> None:
    """Two teams' numbers (from report.team_numbers) as bars growing left and right from the middle.
    Each row is scaled by itself: the two bars together are always equally long."""
    (home, home_colour), (away, away_colour) = colours.items()
    total = (numbers[home] + numbers[away]).replace(0, 1)
    rows = range(len(numbers))
    ax.barh(rows, -0.75 * numbers[home] / total, height=0.35, color=home_colour)
    ax.barh(rows, 0.75 * numbers[away] / total, height=0.35, color=away_colour)
    for row, (name, left, right) in enumerate(numbers[[home, away]].itertuples()):
        digits = ".2f" if name.startswith("xG") else ".0f"
        ax.text(0, row - 0.32, name, ha="center", fontsize=11)
        ax.text(-1, row, f"{left:{digits}}", ha="left", va="center", fontsize=13)
        ax.text(1, row, f"{right:{digits}}", ha="right", va="center", fontsize=13)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(len(numbers) - 0.5, -0.7)
    ax.axis("off")


def goals_against_xg(ax: plt.Axes, games: pd.DataFrame, colour: str) -> None:
    """A player's season, from rows of players.match_by_match in order: goals and xG added up match by
    match, without penalties. The band is how far goals stray from xG by luck alone, two times in three."""
    number = range(1, len(games) + 1)
    goals, xg, spread = games["goals"].cumsum(), games["xg"].cumsum(), np.sqrt(games["variance"].cumsum())
    ax.step(number, goals, where="post", color=colour, linewidth=2.5, label=f"goals: {goals.iloc[-1]:.0f}")
    ax.plot(number, xg, color="black", linewidth=2, label=f"xG: {xg.iloc[-1]:.1f}")
    ax.fill_between(number, xg - spread, xg + spread, color="grey", alpha=0.25)
    ax.set_xlim(1, len(games))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Match")
    ax.legend(loc="upper left", fontsize=12)


def per_90_bars(ax: plt.Axes, table: pd.DataFrame, names: dict[str, str], player: str, colour: str) -> None:
    """A squad's xG per 90 minutes, from players.season_table: a bar with its 95% interval, a diamond
    for the goals. 'player' stands out in 'colour'."""
    rows = np.arange(len(table))
    colours = [colour if name == player else "silver" for name in table.index]
    ax.barh(rows, table["xg_90"], height=0.6, color=colours)
    ax.hlines(
        rows, table["xg_90_low"], table["xg_90_high"], color="black", linewidth=1.5, label="95% interval"
    )
    ax.scatter(
        table["goals_90"], rows, marker="D", s=35, color="white", edgecolors="black", zorder=3, label="goals"
    )
    ax.set_yticks(rows, [f"{names[name]} ({minutes:.0f} min)" for name, minutes in table["minutes"].items()])
    ax.invert_yaxis()
    ax.set_xlim(left=-0.01)
    ax.set_xlabel("Per 90 minutes, without penalties")
    ax.legend(loc="lower right", fontsize=11)
