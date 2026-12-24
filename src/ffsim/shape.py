"""How a set of lineups is built, and limits on how much of a portfolio may take one shape.

A lineup's shape is what it stacks: how many of the quarterback's own receivers and tight
ends, whether his own running back or an opposing player joins them, and the most players
it takes from one game and from one team (the defence left out, as it scores against the
game's offences). `shape_report` lays several sets of lineups side by side (the portfolio,
the simulated field, another builder's lineups) beside how real lineups were built.

`shape_groups` turns the `shape_limits` setting into limits the portfolio pick keeps: at
most a share of the portfolio with five or more players from one game, or with exactly four.
The simulator's best lineups are mostly big game stacks. Its walk-forward test supports their
top end (real stacks of five and six players, an opposing back included, beat its 99th
percentile 0.7-1.0% of the time, 2019-2025), and real top-1% lineups do take five or more
from a game nearly twice as often as the field. But a portfolio that is half big game stacks
wins or loses on a few games going off, and the replays of real contests have not shown the
simulator ranking lineups finely enough to earn that. The limits keep the portfolio's mix
near the real top 1%'s; by the simulator's own grading that cost about a tenth of the
portfolio's expected ROI on 13 December 2026.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OFFENCE = ["QB", "RB", "WR", "TE"]

# The three $5 Flea Flickers with final standings (22 November, 6 and 13 December 2026:
# 354,141 lineups), each lineup placed with that week's projections: every lineup, and the
# 3,569 that finished in the top 1%. Shares in percent; the last two rows are the top 1%'s
# average over the field's in points.
REAL_CONTESTS = pd.DataFrame(
    {"real field": [11.4, 50.4, 35.4, 2.8, 20.5, 40.4, 19.5, 23.3, 38.8, 28.0, 10.0, 8.0],
     "real top 1%": [5.3, 41.1, 49.3, 4.3, 17.6, 50.0, 19.9, 15.3, 33.5, 32.8, 18.4, 10.8]},
    index=["QB with none of his pass catchers (%)", "QB with one (%)", "QB with two (%)", "QB with three or more (%)",
           "QB with his own running back (%)", "With an opposing pass catcher (%)", "With an opposing running back (%)",
           "Most from one game: 1 or 2 (%)", "Most from one game: 3 (%)", "Most from one game: 4 (%)",
           "Most from one game: 5 or more (%)", "Four or more from one team (%)"])
REAL_TOP_OVER_FIELD = {"Average projection": 3.5, "Average total ownership (%)": 22.4}

# The limits a `shape_limits` setting may name, as tests on lineup_shapes' columns.
LIMITS = {
    "five_from_game": ("five or more players from one game", lambda s: s["max_game"] >= 5),
    "four_from_game": ("exactly four players from one game", lambda s: s["max_game"] == 4),
    "four_from_team": ("four or more players from one team", lambda s: s["max_team"] >= 4),
    "opposing_back": ("a running back facing the quarterback", lambda s: s["opp_backs"] >= 1),
    "own_back": ("a quarterback with his own running back", lambda s: s["own_backs"] >= 1),
    # The construction past games flag: when a quarterback and two of his pass catchers all have
    # top-10% days, his lead back has one 3-6% of the time, against 10% for a back from another
    # game (2016-2025), so the four can rarely all hit together.
    "own_back_with_two_catchers": ("a quarterback with two or more of his pass catchers and his own running back",
                                   lambda s: (s["own_backs"] >= 1) & (s["own_catchers"] >= 2)),
}


def lineup_shapes(lineups: np.ndarray, players: pd.DataFrame) -> pd.DataFrame:
    """One row per lineup (rows of player numbers into `players`): the quarterback, how many
    of his own pass catchers (WR, TE) and running backs it holds, how many of the opposing
    team's, and the most players (QB, RB, WR, TE) it takes from one game and from one team."""
    lineups = np.atleast_2d(np.asarray(lineups, dtype=int))
    pos = players["position"].to_numpy()
    codes = {t: i for i, t in enumerate(sorted(set(players["team"]) | set(players["opponent"])))}
    team = players["team"].map(codes).to_numpy()
    opp = players["opponent"].map(codes).to_numpy()
    game = np.minimum(team, opp) * len(codes) + np.maximum(team, opp)
    offence, catcher, back = np.isin(pos, OFFENCE), np.isin(pos, ["WR", "TE"]), pos == "RB"
    is_qb = pos[lineups] == "QB"
    qb = lineups[np.arange(len(lineups)), is_qb.argmax(axis=1)]
    has_qb = is_qb.any(axis=1)
    q_team = np.where(has_qb, team[qb], -1)[:, None]
    q_opp = np.where(has_qb, opp[qb], -1)[:, None]
    t, on = team[lineups], offence[lineups]

    def most(values: np.ndarray) -> np.ndarray:
        v = np.where(on, values, -1)
        same = (v[:, :, None] == v[:, None, :]) & on[:, :, None]
        return same.sum(axis=2).max(axis=1) if len(lineups) else np.zeros(0, dtype=int)

    return pd.DataFrame({
        "qb": np.where(has_qb, qb, -1),
        "own_catchers": (catcher[lineups] & (t == q_team)).sum(axis=1),
        "own_backs": (back[lineups] & (t == q_team)).sum(axis=1),
        "opp_catchers": (catcher[lineups] & (t == q_opp)).sum(axis=1),
        "opp_backs": (back[lineups] & (t == q_opp)).sum(axis=1),
        "max_game": most(game[lineups]),
        "max_team": most(t),
    })


def shape_groups(shapes: pd.DataFrame, limits: dict | None, n: int) -> list[tuple[np.ndarray, int, str]]:
    """The portfolio's shape limits as (which lineups, the most of them in a set of n, what
    they are): one per entry of `limits` (a LIMITS name -> the largest share of the portfolio;
    None or 1 for no limit)."""
    groups = []
    for name, share in (limits or {}).items():
        if name not in LIMITS:
            raise ValueError(f"shape_limits: unknown limit '{name}' (use {', '.join(LIMITS)})")
        if share is None or share >= 1:
            continue
        text, test = LIMITS[name]
        groups.append((np.asarray(test(shapes), dtype=bool), int(np.floor(share * n + 1e-9)), text))
    return groups


def free_of(groups: list, n_lineups: int) -> np.ndarray:
    """Which lineups no shape limit covers."""
    free = np.ones(n_lineups, dtype=bool)
    for mask, _, _ in groups:
        free &= ~mask
    return free


def game_kind(shapes: pd.DataFrame) -> np.ndarray:
    """Each lineup's kind by the most players it takes from one game: 3 (or fewer), 4, or 5 (or more)."""
    return np.clip(shapes["max_game"].to_numpy(), 3, 5)


def spread_order(kinds: np.ndarray) -> np.ndarray:
    """The order in which a ranked set (each lineup's kind, best lineup first) goes into
    entries, so that a contest with room for only the first few still gets the set's mix:
    the best lineup first, then at each place the best lineup left whose kind is not yet
    over its share of the whole set. Returns positions in the ranking."""
    kinds = np.asarray(kinds)
    n = len(kinds)
    waiting = {k: list(np.flatnonzero(kinds == k)) for k in np.unique(kinds)}
    share = {k: len(rows) / n for k, rows in waiting.items()}
    used = dict.fromkeys(waiting, 0)
    order = []
    for place in range(1, n + 1):
        due = [k for k in waiting if waiting[k] and used[k] < np.ceil(share[k] * place - 1e-9)]
        kind = min(due or [k for k in waiting if waiting[k]], key=lambda k: waiting[k][0])
        order.append(waiting[kind].pop(0))
        used[kind] += 1
    return np.array(order, dtype=int)


def shape_summary(lineups: np.ndarray, players: pd.DataFrame, ownership: np.ndarray | None = None) -> pd.Series:
    """One set of lineups in the rows of REAL_CONTESTS, then its size, average projection,
    total ownership (`ownership` per player as a fraction; default the players' own column)
    and salary, and how it spreads over quarterbacks."""
    lineups = np.atleast_2d(np.asarray(lineups, dtype=int))
    s = lineup_shapes(lineups, players)
    if ownership is None:
        own = players["ownership"].to_numpy(float) if "ownership" in players else np.full(len(players), np.nan)
        ownership = own / 100 if np.nanmax(own, initial=0) > 1.5 else own
    pct = lambda mask: 100 * float(np.mean(mask))
    rows = [pct(s["own_catchers"] == 0), pct(s["own_catchers"] == 1), pct(s["own_catchers"] == 2), pct(s["own_catchers"] >= 3),
            pct(s["own_backs"] >= 1), pct(s["opp_catchers"] >= 1), pct(s["opp_backs"] >= 1),
            pct(s["max_game"] <= 2), pct(s["max_game"] == 3), pct(s["max_game"] == 4), pct(s["max_game"] >= 5),
            pct(s["max_team"] >= 4)]
    out = pd.Series(rows, index=REAL_CONTESTS.index)
    used = s["qb"][s["qb"] >= 0].value_counts()
    out["Average projection"] = float(players["mean"].to_numpy(float)[lineups].sum(axis=1).mean())
    out["Average total ownership (%)"] = 100 * float(np.asarray(ownership, dtype=float)[lineups].sum(axis=1).mean())
    out["Average salary"] = float(players["salary"].to_numpy(float)[lineups].sum(axis=1).mean())
    out["Lineups"] = len(lineups)
    out["Different quarterbacks"] = len(used)
    out["Most-used quarterback (% of lineups)"] = 100 * float(used.iloc[0]) / len(lineups) if len(used) else 0.0
    return out


def shape_report(sets: dict, players: pd.DataFrame, ownership: np.ndarray | None = None) -> pd.DataFrame:
    """Sets of lineups side by side (name -> lineups), then the real field and the real top
    1% of REAL_CONTESTS where they were measured."""
    table = pd.DataFrame({name: shape_summary(lineups, players, ownership) for name, lineups in sets.items()})
    return table.join(REAL_CONTESTS)


def format_report(table: pd.DataFrame) -> str:
    """The report as text: shares to a whole percent, points to one decimal, blanks where the
    real contests have no figure."""
    def cell(row: str, value) -> str:
        if pd.isna(value):
            return ""
        if row in ("Lineups", "Different quarterbacks"):
            return f"{value:,.0f}"
        if row == "Average salary":
            return f"${value:,.0f}"
        if row.startswith("Average"):
            return f"{value:.1f}"
        return f"{value:.0f}"

    text = pd.DataFrame({c: [cell(r, v) for r, v in table[c].items()] for c in table.columns}, index=table.index)
    return text.to_string()


def pairing_by_chance(lineups: np.ndarray, players: pd.DataFrame) -> pd.DataFrame:
    """For a quarterback with his own running back and with a back he faces: the share of the
    lineups that pair them, and the share the same quarterbacks and backs would be paired in
    if the set had no leaning either way (each quarterback meeting his own, or the opposing,
    team's backs as often as the whole set holds them). A back in most of the lineups lands
    beside his quarterback often with no preference at all; the gap between the two columns
    is the set's leaning."""
    lineups = np.atleast_2d(np.asarray(lineups, dtype=int))
    s = lineup_shapes(lineups, players)
    pos, team, opp = players["position"].to_numpy(), players["team"].to_numpy(), players["opponent"].to_numpy()
    held = pd.Series({t: float(((pos[lineups] == "RB") & (team[lineups] == t)).any(axis=1).mean()) for t in set(team)})
    qbs = s["qb"][s["qb"] >= 0].to_numpy()
    own = float(held.reindex(team[qbs]).fillna(0).sum()) / len(lineups)
    faced = float(held.reindex(opp[qbs]).fillna(0).sum()) / len(lineups)
    return pd.DataFrame({"paired_pct": [100 * float((s["own_backs"] >= 1).mean()), 100 * float((s["opp_backs"] >= 1).mean())],
                         "by_chance_pct": [100 * own, 100 * faced]},
                        index=["Quarterback with his own running back", "Quarterback with a running back he faces"])


def exposure_table(lineups: np.ndarray, players: pd.DataFrame, ownership: np.ndarray | None = None, top: int = 25) -> pd.DataFrame:
    """The players a set uses most: share of its lineups beside the field's projected
    ownership, and the difference (leverage: above 0, the set holds more of him than the
    field is expected to)."""
    lineups = np.atleast_2d(np.asarray(lineups, dtype=int))
    if ownership is None:
        own = players["ownership"].to_numpy(float)
        ownership = own / 100 if np.nanmax(own, initial=0) > 1.5 else own
    share = np.bincount(lineups.ravel(), minlength=len(players)) / len(lineups)
    table = pd.DataFrame({"name": players["name"].str.strip(), "position": players["position"], "team": players["team"],
                          "salary": players["salary"], "projection": players["mean"].round(1),
                          "our_pct": (100 * share).round(1), "field_pct": (100 * np.asarray(ownership, dtype=float)).round(1)})
    table["leverage"] = (table["our_pct"] - table["field_pct"]).round(1)
    return table[table["our_pct"] > 0].sort_values("our_pct", ascending=False).head(top).reset_index(drop=True)


def game_table(lineups: np.ndarray, players: pd.DataFrame) -> pd.DataFrame:
    """Each game's share of the set's quarterbacks, and of its lineups with four or more of
    the game's players."""
    lineups = np.atleast_2d(np.asarray(lineups, dtype=int))
    pos = players["position"].to_numpy()
    label = np.array([" v ".join(sorted(pair)) for pair in zip(players["team"], players["opponent"])])
    offence = np.isin(pos, OFFENCE)
    rows = {}
    for game in pd.unique(label):
        in_game = (label == game)[lineups] & offence[lineups]
        qb_here = ((label == game) & (pos == "QB"))[lineups].any(axis=1)
        rows[game] = {"qb_pct": 100 * qb_here.mean(), "four_or_more_pct": 100 * (in_game.sum(axis=1) >= 4).mean(),
                      "players_per_lineup": in_game.sum(axis=1).mean()}
    return pd.DataFrame(rows).T.sort_values("qb_pct", ascending=False).round(1)
