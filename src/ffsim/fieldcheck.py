"""The simulated opponent field against real contests (the Scrimmage plan, phase 6).

A contest's standings (standings.py) list every real lineup, with each player's real ownership
and points. `load_week` puts a contest's real field on its week's slate: the projections as they
stood at lock and, where it is kept, the DraftKings entries export of the week, whose player pool
covers players the projections leave out and whose entry IDs mark the user's own lineups.
`check_week` then builds the fields the weekly run grades against and compares them with the
real one:

- how lineups are built, by kind of entrant (lineup_table, construction);
- which players lineups put together: how much more often each kind of pair shares a lineup
  than its players' ownership alone would give, by kind of entrant and pair by pair, stack
  shapes by quarterback, and the most players from one game (pair_report);
- how well each kind of entrant builds: its lineups' projections and their distance from the
  slate's best lineup, how its ownership leans from the field's (toward value, and its own
  taste), its weakest lineups, and the lineups other entrants hold too (build_report);
- each entrant's lineups as a set: the lineups it entered more than once, its exposures and
  quarterbacks, the cores its lineups share and how many players two of them share, against
  the same lineups dealt at random among the entrants and the simulated fields dealt alike,
  since the builder draws each lineup alone (entrant_report);
- ETR's projected ownership against the real one, and whether the real misses look like one
  more of the shaken versions the weekly run grades against (ownership_misses); fitted over
  weeks, how big the misses are and how a game's two sides split the field (fit_ownership_error);
- whether a classifier can tell a real lineup from a simulated one (classify);
- the payout lines each field gives on the same slates, the week's real points among them
  (payout_lines, compare_lines);
- what a fixed set of lineups, the user's entries and a sample of real ones, wins against the
  real field and against the simulated ones (grade_both).

Three simulated fields are compared: the field from the projected ownership (the weekly run's
main field), the four built from shaken versions of it that the weekly run grades against, and
one from the real ownership, which tells the builder's misses from the projection's.
"""
from __future__ import annotations

import glob
import os
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .candidates import LineupOptimizer
from .contest import Contest
from .draftkings import normalise_name, read_dk_entries
from .field import (SPLIT_POSITIONS, FieldScenarios, entrant_groups, sample_field_by_group, shaken_ownership,
                    target_ownership)
from .grading import grade_lineups
from .projections import load_projections
from .roi import evaluate
from .simulate import simulate_slate
from .standings import SLOTS, read_standings

KINDS = ("1 entry", "2-19", "20-149", "150")
# The field's kinds of entrant (settings: field.groups) by the first part of their names.
_GROUP_KIND = {"single entry": "1 entry", "2-19 entries": "2-19", "20-149 entries": "20-149", "150 entries": "150"}
# The projection columns a simulated field is built from (the rest of a week's player table is
# what the real contest showed, which the weekly run can't know).
_SLATE_COLUMNS = ["name", "position", "team", "opponent", "salary", "mean", "floor", "ceiling", "ownership",
                  "rush_share", "dk_id", "kickoff", "game"]


@dataclass
class Week:
    """A contest's real field on its week's slate.

    `players` holds the slate's players first (the projections at lock, `on_slate`), then any
    player only the standings name, with their position, team and salary from the entries
    export where it is kept. Each has the projected ownership (`ownership`), the real one
    (`real_own`, percent) and what they scored (`points`). Each real lineup is a row of player
    numbers in `real` (sorted), and `entries` says whose it is: the entrant, how many entries
    they have, their kind and whether it is one of the user's entries (`mine`).

    Read from standings downloaded before the last game (load_week's `partial`), only the
    ownership of the games that had started is known: the other games' players have none
    (NaN), and `real` holds no lineups."""

    name: str
    players: pd.DataFrame
    real: np.ndarray
    entries: pd.DataFrame

    @property
    def slate(self) -> pd.DataFrame:
        """The players a simulated field is drawn from, with the projection's columns only."""
        on = self.players[self.players["on_slate"]]
        return on[[c for c in _SLATE_COLUMNS if c in on.columns]].reset_index(drop=True)


def contest_id(path: str) -> str | None:
    """The contest's ID in a standings file's name (DraftKings names them contest-standings-ID)."""
    found = re.findall(r"(?<!\d)(\d{8,10})(?!\d)", os.path.basename(path))
    return found[-1] if found else None


def week_files(standings: str, projections_dir: str, entries_dir: str | None) -> tuple[str, str | None]:
    """The projections at lock for a standings file named DATE_CONTESTID.csv (the latest version
    of that date's projections, DATE_vN.csv, as `ffsim week` keeps them) and the entries export
    that holds entries in the contest (None if none does)."""
    date = re.match(r"(\d{4}-\d{2}-\d{2})", os.path.basename(standings))
    if not date:
        raise ValueError(f"{standings}: name it DATE_CONTESTID.csv (e.g. 2026-12-06_198386147.csv), or give "
                         "--projections")
    versions = glob.glob(os.path.join(projections_dir, f"{date.group(1)}_v*.csv"))
    if not versions:
        raise ValueError(f"no projections for {date.group(1)} in {projections_dir}")
    latest = max(versions, key=lambda f: int(re.search(r"_v(\d+)\.csv$", f).group(1)))
    return latest, entries_export(entries_dir, contest_id(standings))


def entries_export(entries_dir: str | None, contest: str | None) -> str | None:
    """The latest DraftKings entries export in `entries_dir` with entries in the contest."""
    if not entries_dir or not contest:
        return None
    for path in sorted(glob.glob(os.path.join(entries_dir, "*.csv")), reverse=True):
        try:
            entries, _ = read_dk_entries(path)
        except (ValueError, OSError):
            continue
        if (entries["contest_id"] == contest).any():
            return path
    return None


def load_week(standings: str, projections: str, dk_entries: str | None = None, name: str | None = None,
              partial: bool = False) -> Week:
    """A contest's real field on its week's slate (see Week). Standings downloaded before the
    last game are refused unless `partial`."""
    entries, listed = read_standings(standings)
    if entries.attrs.get("format") != "classic":
        raise ValueError(f"{standings}: a captain-mode contest; the field check is for classic contests")
    hidden = (entries[SLOTS] == "LOCKED").any(axis=1)
    if hidden.any() and not partial:
        raise ValueError(f"{standings}: {hidden.mean():.0%} of lineups hold players that read LOCKED (their games "
                         "hadn't started when the standings were downloaded); download them after the last game, "
                         "or measure the ownership of the games that had started (--ownership-only)")
    pool, mine = None, set()
    if dk_entries:
        dk_rows, pool = read_dk_entries(dk_entries)
        contest = contest_id(standings)
        mine = set(dk_rows.loc[dk_rows["contest_id"] == contest, "entry_id"] if contest else dk_rows["entry_id"])
    slate = load_projections(projections, pool).assign(on_slate=True)
    key = slate["name"].map(normalise_name)
    slate = slate[~key.duplicated()].reset_index(drop=True)
    key = slate["name"].map(normalise_name)

    listed = listed.assign(key=listed["name"].map(normalise_name))
    real_own = listed.groupby("key")["ownership"].sum()
    points = listed.groupby("key")["points"].first()
    known = set(key)
    used = [n for n in pd.unique(entries[SLOTS].to_numpy().ravel()) if n != "LOCKED"]
    extra = pd.DataFrame({"name": [n for n in used if normalise_name(n) not in known]})
    extra["key"] = extra["name"].map(normalise_name)
    extra = extra.drop_duplicates("key")
    position = listed.drop_duplicates("key").set_index("key")["position"]
    extra["position"] = extra["key"].map(position)
    if pool is not None and len(extra):
        dk = pool.assign(key=pool["name"].map(normalise_name)).drop_duplicates("key").set_index("key")
        for col in ("position", "team", "opponent", "salary"):
            extra[col] = extra["key"].map(dk[col]).where(extra["key"].isin(dk.index), extra.get(col))
    for col in ("team", "opponent", "salary"):
        if col not in extra:
            extra[col] = np.nan
    extra = extra.assign(mean=0.0, ownership=0.0, on_slate=False)
    extra["game"] = [" v ".join(sorted((t, o))) if pd.notna(t) and pd.notna(o) else np.nan
                     for t, o in zip(extra["team"], extra["opponent"])]
    players = pd.concat([slate, extra.drop(columns="key")], ignore_index=True)
    all_keys = players["name"].map(normalise_name)
    players["real_own"] = all_keys.map(real_own).fillna(0.0)
    players["points"] = all_keys.map(points)
    players["ownership"] = players["ownership"].fillna(0.0)
    if hidden.any():
        # A game none of whose players is listed hadn't started: its players' ownership isn't known.
        started = set(players.loc[all_keys.isin(real_own.index).to_numpy(), "game"].dropna())
        players.loc[~players["game"].isin(started), "real_own"] = np.nan
        real = np.zeros((0, len(SLOTS)), dtype=np.int64)
    else:
        row = {k: i for i, k in enumerate(all_keys)}
        real = entries[SLOTS].apply(lambda c: c.map(normalise_name).map(row)).to_numpy(dtype=np.int64)
    kind = pd.cut(entries["user_entries"], [0, 1, 19, 149, np.inf], labels=KINDS).astype(str)
    out = entries[["rank", "entry_id", "user", "user_entries", "points"]].assign(
        kind=kind, mine=entries["entry_id"].isin(mine))
    return Week(name or os.path.splitext(os.path.basename(standings))[0], players, np.sort(real, axis=1),
                out.reset_index(drop=True))


def group_kinds(labels: np.ndarray, settings: dict) -> np.ndarray:
    """The kind of entrant (KINDS) of each simulated lineup, from its group in the field."""
    names = [g["name"].split(",")[0].strip() for g in entrant_groups(settings)]
    kinds = np.array([_GROUP_KIND.get(n, "all") for n in names], dtype=object)
    return kinds[np.asarray(labels, dtype=int)]


def _team_codes(players: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer codes for each player's team, opponent and game, the same team the same code in
    both. A missing one gets a code of its own, which matches nothing."""
    teams = pd.Index(sorted(set(players["team"].dropna()) | set(players["opponent"].dropna())))
    rows = np.arange(len(players))
    team, opp = teams.get_indexer(players["team"]), teams.get_indexer(players["opponent"])
    game = np.minimum(team, opp) * len(teams) + np.maximum(team, opp)
    unknown = (team < 0) | (opp < 0)
    return (np.where(team < 0, -1 - rows, team), np.where(opp < 0, -1 - len(rows) - rows, opp),
            np.where(unknown, -1 - 2 * len(rows) - rows, game))


def copies(lineups: np.ndarray) -> np.ndarray:
    """How many lineups of the field are each one's (itself included)."""
    _, inverse, counts = np.unique(np.sort(lineups, axis=1), axis=0, return_inverse=True, return_counts=True)
    return counts[inverse.ravel()]


def lineup_table(lineups: np.ndarray, players: pd.DataFrame, cap: int = 50000) -> pd.DataFrame:
    """How each lineup (a row of player numbers) is built, measured alike for real and simulated
    lineups: the quarterback's own pass catchers and the opposing ones, running backs with their
    quarterback and defense, players facing the defense, the defense with its quarterback, running
    backs with their own pass catchers, the most players from one team and from one game (the
    defense left out), and from a game other than the quarterback's and the pairs facing each other
    there, the games it spans, the flex, salary left, its projection, its ownership (sums of log
    percent, projected and real), players the projections leave out, its real points and its copies
    in the field."""
    lineups = np.asarray(lineups)
    n = len(lineups)
    pos = players["position"].fillna("?").to_numpy(object)[lineups]
    team_code, opp_code, game_code = _team_codes(players)
    team, opp, game = team_code[lineups], opp_code[lineups], game_code[lineups]
    rows = np.arange(n)
    is_qb, is_dst, is_rb = pos == "QB", pos == "DST", pos == "RB"
    catcher = (pos == "WR") | (pos == "TE")
    qb, dst = is_qb.argmax(axis=1), is_dst.argmax(axis=1)
    q_team, q_opp = team[rows, qb][:, None], opp[rows, qb][:, None]
    d_team, d_opp = team[rows, dst][:, None], opp[rows, dst][:, None]
    off = ~is_dst
    same_team = (team[:, :, None] == team[:, None, :]) & off[:, :, None] & off[:, None, :]
    same_game = (game[:, :, None] == game[:, None, :]) & off[:, :, None] & off[:, None, :]
    # Away from the quarterback's game: a second game built around.
    away = off & (game != game[rows, qb][:, None])
    away_pair = away[:, :, None] & away[:, None, :]
    facing = (opp[:, :, None] == team[:, None, :]) & off[:, :, None] & off[:, None, :]
    spread = np.sort(np.where(off, game, np.iinfo(np.int64).max), axis=1)
    n_games = 1 + ((np.diff(spread, axis=1) != 0) & (spread[:, 1:] != np.iinfo(np.int64).max)).sum(axis=1)

    def count(mask: np.ndarray) -> np.ndarray:
        return mask.sum(axis=1)

    def log_own(col: str) -> np.ndarray:
        return np.log(np.maximum(players[col].fillna(0.0).to_numpy(float), 0.1))[lineups]

    flex = np.select([count(is_rb) >= 3, count(pos == "WR") >= 4, count(pos == "TE") >= 2], ["RB", "WR", "TE"], "?")
    salary = players["salary"].to_numpy(float)[lineups].sum(axis=1)
    table = pd.DataFrame({
        "qb_mates": count(catcher & (team == q_team)),
        "qb_foes": count(catcher & (team == q_opp)),
        "rb_with_qb": (is_rb & (team == q_team)).any(axis=1),
        "rb_vs_qb": (is_rb & (team == q_opp)).any(axis=1),
        "rb_with_dst": (is_rb & (team == d_team)).any(axis=1),
        "facing_dst": (off & (opp == d_team)).any(axis=1),
        "dst_vs_qb": d_opp[:, 0] == q_team[:, 0],
        "dst_with_qb": d_team[:, 0] == q_team[:, 0],
        "rb_catchers": (is_rb[:, :, None] & catcher[:, None, :] & same_team).sum(axis=(1, 2)),
        "max_team": same_team.sum(axis=2).max(axis=1),
        "max_game": same_game.sum(axis=2).max(axis=1),
        "max_other_game": (same_game & away_pair).sum(axis=2).max(axis=1),
        "other_facing": (facing & away_pair).sum(axis=(1, 2)) // 2,
        "n_games": n_games,
        "flex": flex,
        "salary_left": cap - salary,
        "projection": players["mean"].fillna(0.0).to_numpy(float)[lineups].sum(axis=1),
        "own_proj": log_own("ownership").sum(axis=1),
        "own_real": log_own("real_own").sum(axis=1),
        "own_min": players["ownership"].fillna(0.0).to_numpy(float)[lineups].min(axis=1),
        "off_slate": count(~players["on_slate"].to_numpy(bool)[lineups]),
        "points": players["points"].fillna(0.0).to_numpy(float)[lineups].sum(axis=1),
        "copies": copies(lineups),
    })
    return table


def _pct(mask) -> float:
    return 100.0 * float(np.mean(mask)) if len(mask) else np.nan


# What `construction` reports of a field's lineups: (label, measure of a lineup_table).
MEASURES = [
    ("QB with no pass catcher (%)", lambda t: _pct(t["qb_mates"] == 0)),
    ("QB with exactly 1 (%)", lambda t: _pct(t["qb_mates"] == 1)),
    ("QB with exactly 2 (%)", lambda t: _pct(t["qb_mates"] == 2)),
    ("QB with 3 or more (%)", lambda t: _pct(t["qb_mates"] >= 3)),
    ("Stacks with an opposing pass catcher (%)", lambda t: _pct(t.loc[t["qb_mates"] >= 1, "qb_foes"] > 0)),
    ("Stacks with 2 or more opposing pass catchers (%)", lambda t: _pct(t.loc[t["qb_mates"] >= 1, "qb_foes"] >= 2)),
    ("QB alone with an opposing pass catcher (% of those alone)",
     lambda t: _pct(t.loc[t["qb_mates"] == 0, "qb_foes"] > 0)),
    ("QB with his own RB (%)", lambda t: _pct(t["rb_with_qb"])),
    ("QB with the opposing RB (%)", lambda t: _pct(t["rb_vs_qb"])),
    ("RB with his own defense (%)", lambda t: _pct(t["rb_with_dst"])),
    ("RB with his own pass catcher (%)", lambda t: _pct(t["rb_catchers"] > 0)),
    ("A player facing the defense (%)", lambda t: _pct(t["facing_dst"])),
    ("Defense facing the QB (%)", lambda t: _pct(t["dst_vs_qb"])),
    ("Defense with its QB (%)", lambda t: _pct(t["dst_with_qb"])),
    ("4 or more from one team (%)", lambda t: _pct(t["max_team"] >= 4)),
    ("5 or more from one team (%)", lambda t: _pct(t["max_team"] >= 5)),
    ("4 or more from one game (%)", lambda t: _pct(t["max_game"] >= 4)),
    ("5 or more from one game (%)", lambda t: _pct(t["max_game"] >= 5)),
    ("3 or more from a game other than the QB's (%)", lambda t: _pct(t["max_other_game"] >= 3)),
    ("Both sides of a game other than the QB's (%)", lambda t: _pct(t["other_facing"] > 0)),
    ("Games in the lineup", lambda t: float(t["n_games"].mean())),
    ("Flex is a RB (%)", lambda t: _pct(t["flex"] == "RB")),
    ("Flex is a WR (%)", lambda t: _pct(t["flex"] == "WR")),
    ("Flex is a TE (%)", lambda t: _pct(t["flex"] == "TE")),
    ("Salary left: none (%)", lambda t: _pct(t["salary_left"] == 0)),
    ("Salary left: $100 (%)", lambda t: _pct(t["salary_left"] == 100)),
    ("Salary left: $200-400 (%)", lambda t: _pct(t["salary_left"].between(200, 400))),
    ("Salary left: $500 or more (%)", lambda t: _pct(t["salary_left"] >= 500)),
    ("Average salary left ($)", lambda t: float(t["salary_left"].mean())),
    ("Projection: average", lambda t: float(t["projection"].mean())),
    ("Projection: sd", lambda t: float(t["projection"].std())),
    ("Projection: 1st percentile", lambda t: float(t["projection"].quantile(0.01))),
    ("Projection: 99th percentile", lambda t: float(t["projection"].quantile(0.99))),
    ("Projected ownership, sum of logs: average", lambda t: float(t["own_proj"].mean())),
    ("Projected ownership, sum of logs: sd", lambda t: float(t["own_proj"].std())),
    ("Real ownership, sum of logs: average", lambda t: float(t["own_real"].mean())),
    ("Real ownership, sum of logs: sd", lambda t: float(t["own_real"].std())),
    ("Shares its lineup with another entry (%)", lambda t: _pct(t["copies"] > 1)),
    ("In a group of 5 or more (%)", lambda t: _pct(t["copies"] >= 5)),
    ("Average copies of each lineup", lambda t: float(t["copies"].mean())),
    ("Has a player the projections leave out (%)", lambda t: _pct(t["off_slate"] > 0)),
    ("Real points: average", lambda t: float(t["points"].mean())),
    ("Real points: 99th percentile", lambda t: float(t["points"].quantile(0.99))),
]


def construction(table: pd.DataFrame, kinds: np.ndarray | None = None) -> pd.DataFrame:
    """MEASURES for a field's lineups (a lineup_table): a column for the whole field, and one
    for each kind of entrant when `kinds` gives each lineup's."""
    parts = {"all": np.ones(len(table), bool)}
    if kinds is not None:
        parts.update({k: np.asarray(kinds) == k for k in KINDS})
    out = {}
    for label, mask in parts.items():
        part = table[mask]
        column = {"Share of the field (%)": _pct(mask)}
        column.update({name: (measure(part) if len(part) else np.nan) for name, measure in MEASURES})
        out[label] = column
    return pd.DataFrame(out)


def best_lineup(slate: pd.DataFrame, settings: dict) -> tuple[float, np.ndarray]:
    """The slate's highest-projected legal lineup, stacked or not and at any salary up to the cap,
    with its projection."""
    free = {**settings["candidates"], "min_salary": 0, "min_stack": 0, "allow_dst_vs_qb": True, "max_per_team": None}
    mean = slate["mean"].fillna(0.0).to_numpy(float)
    lineup = LineupOptimizer(slate, {**settings, "candidates": free}).solve(mean)
    if lineup is None:
        raise ValueError("No legal lineup exists on this slate.")
    return float(mean[lineup].sum()), lineup


def kind_leans(lineups: np.ndarray, kinds: np.ndarray, players: pd.DataFrame, n_slate: int,
               at_least: float = 0.005) -> pd.DataFrame:
    """How each kind of entrant's ownership leans from its whole field's, over the slate players in
    `at_least` of the field's lineups or more: log(kind's ownership / field's) regressed on the
    field's log ownership and each player's projected points per $1,000, with salary and position
    held. Returns each kind's two slopes and the sd left over, its own taste."""
    lineups = np.asarray(lineups)
    kinds = np.asarray(kinds)
    slate = players.iloc[:n_slate]

    def share(x):
        return np.bincount(x.ravel(), minlength=len(players))[:n_slate] / max(len(x), 1)

    field = share(lineups)
    salary = slate["salary"].to_numpy(float)
    value = np.divide(slate["mean"].to_numpy(float), salary / 1000, out=np.full(n_slate, np.nan), where=salary > 0)
    keep = (field >= at_least) & np.isfinite(value)
    pos = slate["position"].to_numpy()[keep]
    x = np.column_stack([np.log(field[keep]), value[keep], salary[keep] / 1000]
                        + [(pos == p).astype(float) for p in ("RB", "WR", "TE", "DST")] + [np.ones(keep.sum())])
    out = {}
    for kind in KINDS:
        mine = kinds == kind
        if not mine.any():
            continue
        lean = np.log((share(lineups[mine])[keep] + 0.001) / (field[keep] + 0.001))
        beta, *_ = np.linalg.lstsq(x, lean, rcond=None)
        out[kind] = {"on log ownership": beta[0], "on points per $1,000": beta[1],
                     "left over (sd)": float((lean - x @ beta).std())}
    return pd.DataFrame(out).T


# Distance from the slate's best lineup (projected points), the bands build_report counts.
BEST_BANDS = (2, 4, 6, 8, 10, 12, 15, 20)


def build_report(week: Week, fields: dict, settings: dict) -> dict:
    """How well each kind of entrant builds, the real field against simulated ones (`fields`:
    label -> (lineups, kind of each lineup)):
    - "quality": by kind, each field's lineup projections (percentiles), how many sit within a few
      points of the slate's best lineup (best_lineup), hold a player projected under 0.5% or leave
      $1,000 or more of salary;
    - "best": the whole field's lineups by their distance from the best lineup, and how many of
      each band another entrant also holds (in a simulated field, any copy);
    - "leans": how each kind's ownership leans from its field's (kind_leans);
    - "copies": by kind, lineups another entrant also holds, held by 5 or more, and (real only)
      entered more than once by one entrant;
    - "weakest": by kind, real lineups holding a player the projections leave out (ruled out,
      mostly), with their real points and the rest's."""
    players = week.players
    n_slate = len(week.slate)
    best, _ = best_lineup(week.slate, settings)
    key = pd.Series([tuple(r) for r in week.real])
    held = pd.DataFrame({"key": key, "user": week.entries["user"].to_numpy()})
    entrants = held.groupby("key")["user"].transform("nunique").to_numpy()
    within = held.groupby(["key", "user"])["user"].transform("size").to_numpy()
    real_t = lineup_table(week.real, players)
    tables = {"real": (real_t, week.entries["kind"].to_numpy(), entrants)}
    for name, (lineups, kinds) in fields.items():
        t = lineup_table(np.asarray(lineups), players)
        tables[name] = (t, np.asarray(kinds), t["copies"].to_numpy())
    quality, bands, copies_by_kind = {}, {}, {}
    edges = [-np.inf, *BEST_BANDS, np.inf]
    labels = [f"{a}-{b}" for a, b in zip((0,) + BEST_BANDS[:-1], BEST_BANDS)] + [f"{BEST_BANDS[-1]}+"]
    for name, (t, kinds, holders) in tables.items():
        gap = best - t["projection"].to_numpy()
        for kind in ("all",) + KINDS:
            m = np.ones(len(t), bool) if kind == "all" else kinds == kind
            p = t["projection"][m]
            col = {f"Projection: {q}": float(p.quantile(v)) for q, v in
                   (("1st percentile", 0.01), ("5th", 0.05), ("25th", 0.25), ("median", 0.5), ("75th", 0.75),
                    ("95th", 0.95), ("99th", 0.99))}
            col.update({f"Within {d} points of the best (%)": _pct(gap[m] <= d) for d in (4, 6, 10, 15)})
            col["A player projected under 0.5% (%)"] = _pct(t["own_min"][m] < 0.5)
            col["Salary left $1,000 or more (%)"] = _pct(t["salary_left"][m] >= 1000)
            quality[(kind, name)] = col
            copies_by_kind[(kind, name)] = {"Another entrant holds it too (%)": _pct(holders[m] > 1),
                                            "Held by 5 or more (%)": _pct(holders[m] >= 5)}
        band = pd.cut(gap, edges, labels=labels)
        bands[(name, "lineups (%)")] = 100 * pd.Series(band).value_counts(normalize=True).reindex(labels)
        bands[(name, "held by another (%)")] = 100 * pd.Series(holders > 1).groupby(band, observed=False).mean()
    real_kinds = week.entries["kind"].to_numpy()
    for kind in ("all",) + KINDS:
        m = np.ones(len(real_t), bool) if kind == "all" else real_kinds == kind
        copies_by_kind[(kind, "real")]["Entered more than once by one entrant (%)"] = _pct(within[m] > 1)
    leans = pd.concat({name: kind_leans(lineups, kinds, players, n_slate)
                       for name, (lineups, kinds) in {"real": (week.real, real_kinds), **fields}.items()}, axis=1)
    off = real_t["off_slate"].to_numpy() > 0
    weakest = {}
    for kind in ("all",) + KINDS:
        m = np.ones(len(real_t), bool) if kind == "all" else real_kinds == kind
        weakest[kind] = {"Holds a player the projections leave out (%)": _pct(off[m]),
                         "Their real points": float(real_t["points"][m & off].mean()) if (m & off).any() else np.nan,
                         "Everyone else's": float(real_t["points"][m & ~off].mean())}
    order = [(kind, name) for kind in ("all",) + KINDS for name in tables]
    return {"best": best, "quality": pd.DataFrame(quality)[order], "bands": pd.DataFrame(bands),
            "leans": leans, "copies": pd.DataFrame(copies_by_kind)[order], "weakest": pd.DataFrame(weakest)}


# The kinds of entrant that enter more than once, whose lineups entrant_sets measures as sets.
SET_KINDS = KINDS[1:]


def entrant_sets(lineups: np.ndarray, owner: np.ndarray, kinds: np.ndarray, players: pd.DataFrame) -> pd.DataFrame:
    """Each entrant's lineups as a set (`owner`: each lineup's entrant), averaged over the entrants
    of each kind that enters more than once (SET_KINDS): the lineups it had already entered, its
    players per lineup, its quarterbacks, its most-used player's, quarterback's, pair's and trio's
    shares of its lineups (the trio is the core its lineups share most), and the players two of
    its lineups share, how often 5 or 7 or more, and how often their quarterback."""
    n_p, width = len(players), lineups.shape[1]
    is_qb = (players["position"] == "QB").to_numpy()
    pairs = np.array([(a, b) for a in range(width) for b in range(a + 1, width)]).T
    trios = np.array([(a, b, c) for a in range(width) for b in range(a + 1, width) for c in range(b + 1, width)]).T
    out = {}
    for kind in SET_KINDS:
        rows = np.flatnonzero(kinds == kind)
        if len(rows) == 0:
            continue
        rows = rows[np.argsort(owner[rows], kind="stable")]
        own = owner[rows]
        starts = np.flatnonzero(np.r_[True, own[1:] != own[:-1]])
        stats = []
        for a, b in zip(starts, np.r_[starts[1:], len(own)]):
            sets = np.sort(lineups[rows[a:b]], axis=1)
            n = len(sets)
            held = np.bincount(sets.ravel(), minlength=n_p)
            qb = sets[np.arange(n), np.argmax(is_qb[sets], axis=1)]
            qbs = np.bincount(qb, minlength=n_p)
            pair = sets[:, pairs[0]] * n_p + sets[:, pairs[1]]
            trio = (sets[:, trios[0]] * n_p + sets[:, trios[1]]) * n_p + sets[:, trios[2]]
            row = [n, n - len(np.unique(sets, axis=0)), (held > 0).sum() / n, (qbs > 0).sum(), held.max() / n,
                   qbs.max() / n, np.unique(pair, return_counts=True)[1].max() / n,
                   np.unique(trio, return_counts=True)[1].max() / n]
            if n > 1:
                x = np.zeros((n, n_p), dtype=np.int16)
                x[np.arange(n)[:, None], sets] = 1
                i, j = np.triu_indices(n, 1)
                shared = (x @ x.T)[i, j]
                row += [shared.mean(), (shared >= 5).mean(), (shared >= 7).mean(), (qb[i] == qb[j]).mean()]
            else:
                row += [np.nan] * 4
            stats.append(row)
        s = np.array(stats, dtype=float)
        # Pairs of lineups need entrants of two or more: none of them, no average.
        mean = np.array([np.nanmean(c) if np.isfinite(c).any() else np.nan for c in s.T])
        out[kind] = {"Entrants": len(s), "Lineups": int(s[:, 0].sum()),
                     "A lineup it had entered already (% of lineups)": 100 * s[:, 1].sum() / s[:, 0].sum(),
                     "Players per lineup": mean[2], "Quarterbacks": mean[3],
                     "Most-used player (% of its lineups)": 100 * mean[4],
                     "Most-used quarterback (% of its lineups)": 100 * mean[5],
                     "Most-used pair of players (% of its lineups)": 100 * mean[6],
                     "Most-used trio of players (% of its lineups)": 100 * mean[7],
                     "Players two of its lineups share": mean[8],
                     "Two of its lineups sharing 5 or more (%)": 100 * mean[9],
                     "Two of its lineups sharing 7 or more (%)": 100 * mean[10],
                     "Two of its lineups with one quarterback (%)": 100 * mean[11]}
    return pd.DataFrame(out)


def deal_entrants(kinds: np.ndarray, sizes: dict, rng: np.random.Generator) -> np.ndarray:
    """An entrant for each lineup: each kind's lineups dealt at random into entrants of that kind's
    sizes (`sizes`: kind -> its entrants' numbers of lineups), the sizes taken in random order (and
    over again while lineups are left), the last entrant cut short. Lineups of a kind not in
    `sizes` are each their own entrant."""
    owner = np.zeros(len(kinds), dtype=np.int64)
    first = 0
    for kind in pd.unique(np.asarray(kinds)):
        rows = rng.permutation(np.flatnonzero(kinds == kind))
        pool = np.asarray(sizes.get(kind, ()), dtype=int)
        if pool.sum() > 0:
            order = np.concatenate([rng.permutation(pool) for _ in range(-(-len(rows) // pool.sum()))])
            each = np.repeat(np.arange(len(order)), order)[:len(rows)]
        else:
            each = np.arange(len(rows))
        owner[rows] = first + each
        first += int(each.max()) + 1
    return owner


def entrant_report(week: Week, fields: dict, seed: int = 0) -> pd.DataFrame:
    """Each entrant's lineups as a set (entrant_sets), by kind: the real field's; the same lineups
    dealt at random among each kind's entrants, as lineups drawn one by one fall (the builder
    draws each lineup alone); and each simulated field's (`fields`: label -> (lineups, kind of
    each lineup)) dealt into entrants of the real sizes."""
    rng = np.random.default_rng(seed)
    kinds = week.entries["kind"].to_numpy()
    owner = pd.factorize(week.entries["user"])[0]
    sizes = {k: pd.Series(owner[kinds == k]).value_counts().to_numpy() for k in SET_KINDS}
    sets = {"real": entrant_sets(week.real, owner, kinds, week.players),
            "dealt at random": entrant_sets(week.real, deal_entrants(kinds, sizes, rng), kinds, week.players)}
    for name, (lineups, field_kinds) in fields.items():
        field_kinds = np.asarray(field_kinds)
        sets[name] = entrant_sets(np.asarray(lineups), deal_entrants(field_kinds, sizes, rng), field_kinds,
                                  week.players)
    return pd.concat({k: pd.DataFrame({name: t[k] for name, t in sets.items() if k in t})
                      for k in SET_KINDS if k in sets["real"]}, axis=1)


# How two players can sit in one lineup, by their positions (pass catchers are WRs and TEs) and
# whether they're on one team, the two sides of a game, or in different games: pair_types.
_GROUPS = {"QB": 0, "RB": 1, "WR": 2, "TE": 2, "DST": 3}
_RELATIONS = {
    (0, 1, 1): "QB + own RB", (0, 2, 1): "QB + own pass catcher", (0, 3, 1): "QB + own defense",
    (1, 1, 1): "two RBs, one team", (1, 2, 1): "RB + own pass catcher", (1, 3, 1): "RB + own defense",
    (2, 2, 1): "two pass catchers, one team", (2, 3, 1): "pass catcher + own defense",
    (0, 1, 2): "QB + opposing RB", (0, 2, 2): "QB + opposing pass catcher", (0, 3, 2): "QB facing the defense",
    (1, 1, 2): "RBs on both sides", (1, 2, 2): "RB + opposing pass catcher", (1, 3, 2): "player facing the defense",
    (2, 2, 2): "pass catchers on both sides", (2, 3, 2): "player facing the defense",
}
# Relationships also measured away from the quarterback's game (building around a second game).
AWAY = ("two pass catchers, one team", "pass catchers on both sides", "RB + opposing pass catcher", "RBs on both sides")


def pair_types(players: pd.DataFrame) -> pd.DataFrame:
    """Every pair of players who can share a lineup (i < j): its relationship (_RELATIONS, or
    "different games") and its game."""
    group = players["position"].map(_GROUPS).fillna(-1).astype(int).to_numpy()
    team, _, game = _team_codes(players)
    i, j = np.triu_indices(len(players), 1)
    a, b = np.minimum(group[i], group[j]), np.maximum(group[i], group[j])
    relation = np.where(game[i] != game[j], 0, np.where(team[i] == team[j], 1, 2))
    names = np.array([_RELATIONS.get((x, y, r), "different games" if r == 0 else "")
                      for x, y, r in zip(a, b, relation)], dtype=object) if len(i) else np.array([], dtype=object)
    keep = (a >= 0) & (names != "") & ~((relation == 0) & ((a == b) & ((a == 0) | (a == 3))))
    return pd.DataFrame({"i": i[keep], "j": j[keep], "type": names[keep], "game": game[i[keep]]})


def _cooccurrence(lineups: np.ndarray, n_players: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Share of lineups holding each two players (the diagonal: each player's share), counting
    only the players `mask` marks where given."""
    from scipy import sparse

    rows = np.repeat(np.arange(len(lineups)), lineups.shape[1])
    values = np.ones(lineups.size) if mask is None else np.asarray(mask, dtype=float).ravel()
    x = sparse.csr_matrix((values, (rows, np.asarray(lineups).ravel())), shape=(len(lineups), n_players))
    return (x.T @ x).toarray() / max(len(lineups), 1)


def pair_lifts(lineups: np.ndarray, players: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """How much more often each relationship's pairs share a lineup than their two players'
    ownership alone would give (1: as often): over all its pairs, the share of lineups holding
    both against the product of the two shares. The relationships of AWAY are also measured away
    from the lineup's quarterback's game (", another game"): lineups holding both while their
    quarterback plays elsewhere, against the product times the share of lineups whose
    quarterback does. Returns the lift and the pairs per lineup of each."""
    lineups = np.asarray(lineups)
    together = _cooccurrence(lineups, len(players))
    own = np.diag(together)
    i, j, kind = pairs["i"].to_numpy(), pairs["j"].to_numpy(), pairs["type"].to_numpy()
    both, alone = together[i, j], own[i] * own[j]
    rows = [pd.DataFrame({"type": kind, "both": both, "alone": alone})]
    if len(lineups):
        _, _, game = _team_codes(players)
        qb = lineups[np.arange(len(lineups)), (players["position"].to_numpy()[lineups] == "QB").argmax(axis=1)]
        games, at = np.unique(game, return_inverse=True)
        q_share = np.bincount(at[qb], minlength=len(games)) / len(lineups)
        away = _cooccurrence(lineups, len(players), game[lineups] != game[qb][:, None])
        far = np.isin(kind, AWAY)
        elsewhere = 1.0 - q_share[np.searchsorted(games, pairs["game"].to_numpy()[far])]
        rows.append(pd.DataFrame({"type": kind[far] + ", another game", "both": away[i[far], j[far]],
                                  "alone": alone[far] * elsewhere}))
    sums = pd.concat(rows).groupby("type")[["both", "alone"]].sum()
    return pd.DataFrame({"lift": sums["both"] / sums["alone"].where(sums["alone"] > 0), "per lineup": sums["both"]})


def pair_report(week: Week, fields: dict, show: int = 10, at_least: float = 0.002) -> dict:
    """Which players lineups put together, the real field against simulated ones (`fields`:
    label -> (lineups, kind of each lineup)):
    - "types": each relationship's lift (pair_lifts), the whole field; "by_kind": by kind;
    - "pairs": pair by pair, over pairs whose players' ownership alone puts them together in
      `at_least` of lineups or more, the correlation of their log lifts, real against each field;
    - "over" and "under": the pairs the last field puts together most too often and too rarely;
    - "qb": each quarterback in 1% or more of real lineups, his share and how many of his pass
      catchers he's stacked with, real against the last field (percent of his lineups; the
      bring-back is the share of his stacks with an opposing pass catcher);
    - "games": the most players from one game and from a game other than the quarterback's
      (percent of lineups)."""
    players = week.players
    pairs = pair_types(players)
    kinds = {"real": week.entries["kind"].to_numpy(), **{k: np.asarray(v[1]) for k, v in fields.items()}}
    lineups = {"real": week.real, **{k: np.asarray(v[0]) for k, v in fields.items()}}
    lifts = {name: pair_lifts(x, players, pairs) for name, x in lineups.items()}
    types = pd.DataFrame({"real pairs per lineup": lifts["real"]["per lineup"],
                          **{name: lift["lift"] for name, lift in lifts.items()}})
    types = types.sort_values("real pairs per lineup", ascending=False)
    by_kind = pd.concat({kind: pd.DataFrame({name: pair_lifts(x[kinds[name] == kind], players, pairs)["lift"]
                                             for name, x in lineups.items()}) for kind in KINDS}, axis=1)
    by_kind = by_kind.reindex(types.index)

    def each_pair(x):
        together = _cooccurrence(x, len(players))
        own = np.diag(together)
        return together[pairs["i"], pairs["j"]], own[pairs["i"]] * own[pairs["j"]]

    both = {name: each_pair(x) for name, x in lineups.items()}
    alone = both["real"][1]
    big = alone >= at_least
    log_lift = {name: np.log(np.maximum(b[big] / np.maximum(a[big], 1e-9), 0.01)) for name, (b, a) in both.items()}
    corr = pd.Series({name: float(np.corrcoef(log_lift["real"], log_lift[name])[0, 1]) for name in fields},
                     name="correlation of log lifts")
    last = list(fields)[-1]
    names = players["name"].to_numpy()
    table = pd.DataFrame({"player": names[pairs["i"][big]], "with": names[pairs["j"][big]],
                          "type": pairs["type"][big].to_numpy(), "ownership alone (%)": 100 * alone[big],
                          "real (%)": 100 * both["real"][0][big], f"{last} (%)": 100 * both[last][0][big]})
    table["gap"] = table[f"{last} (%)"] - table["real (%)"]
    over = table.sort_values("gap", ascending=False).head(show).reset_index(drop=True)
    under = table.sort_values("gap").head(show).reset_index(drop=True)

    def shapes(x):
        t = lineup_table(x, players)
        qb = x[np.arange(len(x)), (players["position"].to_numpy()[x] == "QB").argmax(axis=1)]
        m = t["qb_mates"].to_numpy()
        out = pd.DataFrame({"qb": qb, "alone": m == 0, "1": m == 1, "2": m == 2, "3+": m >= 3,
                            "bring": np.where(m >= 1, t["qb_foes"].to_numpy() > 0, np.nan)}).groupby("qb").mean()
        out.insert(0, "share", pd.Series(qb).value_counts(normalize=True))
        return 100 * out, t

    (real_qb, real_t), (sim_qb, sim_t) = shapes(week.real), shapes(lineups[last])
    qb = real_qb.join(sim_qb, lsuffix=" real", rsuffix=f" {last}")
    qb = qb[qb["share real"] >= 1.0].sort_values("share real", ascending=False)
    qb.index = names[qb.index]
    qb = qb[[f"{c} {s}" for c in ("share", "alone", "1", "2", "3+", "bring") for s in ("real", last)]]
    games = {}
    buckets = (("max_game", "most from one game", range(1, 7)), ("max_other_game", "most from another game", range(5)))
    for name, x in lineups.items():
        t = real_t if name == "real" else sim_t if name == last else lineup_table(x, players)
        games[name] = pd.concat([100 * t[col].clip(upper=most[-1]).value_counts(normalize=True)
                                 .reindex(most, fill_value=0.0)
                                 .rename(lambda v, label=label, top=most[-1]: f"{label}: {v}{'+' if v == top else ''}")
                                 for col, label, most in buckets])
    return {"types": types, "by_kind": by_kind, "pairs": corr, "over": over, "under": under, "qb": qb,
            "games": pd.DataFrame(games)}


def ownership_gaps(players: pd.DataFrame, fields: dict, show: int = 12) -> pd.DataFrame:
    """Each player's share of lineups in each field (percent) beside their projected and real
    ownership, the players furthest from the real field's first."""
    out = players[["name", "position", "salary", "ownership", "real_own"]].copy()
    for label, lineups in fields.items():
        out[label] = 100.0 * np.bincount(np.asarray(lineups).ravel(), minlength=len(players)) / len(lineups)
    real = next(iter(fields))
    others = [c for c in fields if c != real]
    out["gap"] = out[others[0]] - out[real] if others else 0.0
    return out.reindex(out["gap"].abs().sort_values(ascending=False).index).head(show).round(2)


# Projected ownership levels (percent) the misses are told apart by, and those the fitted
# spread is given at (field.ownership_error's at_pct).
LEVELS = (0.5, 1.7, 4.3, 8.5, 16.0, 35.0)
FIT_AT = (0.7, 1.7, 4.3, 8.5, 16.0, 35.0)
# Added to real and projected ownership (percent) before taking the log of their ratio, so the miss
# of a player nobody picked is finite.
_EPS = 0.1
CROWDING = {
    "team": "A team's players together: log(real / projected), sd over teams",
    "game": "A game's players together: log(real / projected), sd over games",
    "split": "A game's two sides: change in the log-odds of one side's share, sd over games",
    "lean": "Lean: slope of the miss on log projected ownership (players at 1% or more)",
}


def ownership_table(week: Week, settings: dict) -> pd.DataFrame:
    """Each slate player whose real ownership is known, with their projected ownership as given
    (`given`) and as the field builder aims at it (`projected`: rescaled so each position fills
    its roster slots), the real one, and the miss, log(real / projected)."""
    slate = week.slate
    out = slate[["name", "position", "team", "opponent", "game", "salary", "mean"]].copy()
    out["given"] = slate["ownership"].to_numpy(float)
    out["projected"] = 100.0 * target_ownership(slate, settings)
    out["real"] = week.players.loc[week.players["on_slate"], "real_own"].to_numpy(float)
    out["miss"] = np.log((out["real"] + _EPS) / (out["projected"] + _EPS))
    out["week"] = week.name
    return out[out["real"].notna()].reset_index(drop=True)


def _level_labels() -> list[str]:
    return [f"{a:g}% to {b:g}%" for a, b in zip(LEVELS[:-1], LEVELS[1:])] + [f"{LEVELS[-1]:g}% or more"]


def _by_level(projected: np.ndarray, real: np.ndarray) -> tuple[pd.Series, pd.Series, pd.Series]:
    """The misses' count, mean and sd at each level of projected ownership (below the first, none)."""
    miss = pd.Series(np.log((real + _EPS) / (projected + _EPS)))
    level = pd.cut(projected, list(LEVELS) + [np.inf], right=False, labels=_level_labels())
    group = miss.groupby(level, observed=False)
    return group.count(), group.mean(), group.std()


def _crowding(table: pd.DataFrame, projected: np.ndarray, real: np.ndarray) -> dict:
    """How a week's misses go together (see CROWDING)."""
    x = pd.DataFrame({"team": table["team"].to_numpy(), "game": table["game"].to_numpy(),
                      "p": projected + _EPS, "r": real + _EPS})
    teams, games = x.groupby("team")[["p", "r"]].sum(), x.groupby("game")[["p", "r"]].sum()
    sides = x.groupby(["game", "team"])[["p", "r"]].sum()
    share = sides / sides.groupby(level=0).transform("sum")
    odds = np.log(share / (1.0 - share)).replace([np.inf, -np.inf], np.nan)
    split = (odds["r"] - odds["p"]).groupby(level=0).first()
    big = projected >= 1.0
    lean = np.polyfit(np.log(projected[big]), np.log((real[big] + _EPS) / (projected[big] + _EPS)), 1)[0] \
        if big.sum() > 2 else np.nan
    return {"team": float(np.log(teams["r"] / teams["p"]).std()), "game": float(np.log(games["r"] / games["p"]).std()),
            "split": float(split.std()), "lean": float(lean)}


def ownership_misses(week: Week, settings: dict, versions: int = 300, seed: int = 0, show: int = 12) -> dict:
    """ETR's projected ownership against the real one for a week, beside `versions` shaken
    versions of it as the weekly run draws them (field.shaken_ownership). Where the real misses
    sit among the versions' says whether they look like one more version: by level of projected
    ownership, by position, salary and projected points per $1,000, and in how a team's or a
    game's players miss together. Returns the tables `field-check` prints."""
    table = ownership_table(week, settings)
    slate = week.slate
    known = week.players.loc[week.players["on_slate"], "real_own"].notna().to_numpy()
    rng = np.random.default_rng(seed)
    shaken = np.array([100.0 * target_ownership(slate.assign(ownership=shaken_ownership(slate, settings, rng)),
                                                settings)[known] for _ in range(versions)])
    projected, real = table["projected"].to_numpy(), table["real"].to_numpy()

    count, lean, spread = _by_level(projected, real)
    sd = np.array([_by_level(projected, v)[2].to_numpy() for v in shaken])
    with warnings.catch_warnings():  # a level without two players has no spread
        warnings.simplefilter("ignore", RuntimeWarning)
        levels = pd.DataFrame({"players": count, "real lean": lean, "real spread": spread,
                               "shaken spread": np.nanmean(sd, axis=0),
                               "shaken 5%": np.nanpercentile(sd, 5, axis=0),
                               "shaken 95%": np.nanpercentile(sd, 95, axis=0),
                               "real's percentile": 100.0 * (sd < spread.to_numpy()).mean(axis=0)})
    levels.loc[levels["players"] < 2, "real's percentile"] = np.nan

    on = projected >= LEVELS[0]
    value = table["mean"] / (table["salary"] / 1000.0)
    parts = {"position": table["position"],
             "salary": pd.cut(table["salary"], [0, 4000, 5500, 7000, np.inf], right=False,
                              labels=["under $4,000", "$4,000-5,400", "$5,500-6,900", "$7,000 or more"]),
             "points per $1,000": pd.qcut(value[on], 4, labels=["lowest quarter", "second", "third",
                                                                "highest quarter"]).reindex(table.index)}
    misses = np.log((shaken[:, on] + _EPS) / (projected[on] + _EPS))
    real_miss = table["miss"].to_numpy()[on]
    rows = []
    for by, key in parts.items():
        key = key[on].astype(str).to_numpy()
        for group in pd.unique(key):
            here = key == group
            rows.append({"by": by, "group": group, "players": int(here.sum()), "real lean": real_miss[here].mean(),
                         "real spread": real_miss[here].std(ddof=1) if here.sum() > 1 else np.nan,
                         "shaken spread": misses[:, here].std(axis=1, ddof=1).mean() if here.sum() > 1 else np.nan})
    groups = pd.DataFrame(rows).set_index(["by", "group"])

    real_stats = _crowding(table, projected, real)
    stats = pd.DataFrame([_crowding(table, projected, v) for v in shaken])
    crowding = pd.DataFrame({"real": pd.Series(real_stats), "shaken": stats.mean(), "shaken 5%": stats.quantile(0.05),
                             "shaken 95%": stats.quantile(0.95),
                             "real's percentile": 100.0 * (stats < pd.Series(real_stats)).mean()})
    crowding.index = [CROWDING[k] for k in crowding.index]

    either = (table["projected"] >= 2.0) | (table["real"] >= 2.0)
    biggest = table[either].reindex(table.loc[either, "miss"].abs().sort_values(ascending=False).index).head(show)
    biggest = biggest[["name", "position", "team", "salary", "projected", "real", "miss"]]
    low = table["projected"] < LEVELS[0]
    tail = pd.Series({"players": int(low.sum()), "projected (%)": float(table.loc[low, "projected"].sum()),
                      "real (%)": float(table.loc[low, "real"].sum())})
    return {"table": table, "levels": levels, "groups": groups, "crowding": crowding, "biggest": biggest,
            "tail": tail}


def fit_ownership_error(tables: list[pd.DataFrame], floor: float = LEVELS[0],
                        split_positions: tuple = SPLIT_POSITIONS) -> dict:
    """Fit ETR's ownership misses over one or more weeks (ownership_table's tables), players
    projected at `floor`% or more. Each player's miss is their own, with an sd that narrows with
    their projected ownership (log-linear in it), plus their side's part of a split of each game
    between its two sides: the players of `split_positions` on one side move by a draw of the
    game's own and those on the other side by as much the other way. Each week's mean miss and
    a lean with the projected ownership are fitted too. Maximum likelihood. Returns the
    settings for field.ownership_error, the lean, and the fit with and without the split."""
    from scipy.optimize import minimize

    x = pd.concat(tables, ignore_index=True)
    x = x[x["projected"] >= floor].reset_index(drop=True)
    y = x["miss"].to_numpy(float)
    level = np.log(x["projected"].to_numpy(float)) - np.log(5.0)
    first = np.array([min(t, o) for t, o in zip(x["team"], x["opponent"])])
    side = np.where(x["team"].to_numpy() == first, 1.0, -1.0) * x["position"].isin(split_positions).to_numpy()
    codes = pd.factorize(x["week"].astype(str) + "|" + x["game"].astype(str))[0]
    Z = np.zeros((len(x), codes.max() + 1))
    Z[np.arange(len(x)), codes] = side
    X = np.column_stack([pd.get_dummies(x["week"]).to_numpy(float), level])

    def nll(params: np.ndarray, split: bool) -> tuple[float, np.ndarray]:
        inv = np.exp(-2.0 * (params[0] + params[1] * level))  # 1 / each player's own variance
        logdet = -np.log(inv).sum()
        if split:
            var = np.exp(2.0 * params[2])
            dz = Z * inv[:, None]
            k = np.eye(Z.shape[1]) / var + Z.T @ dz
            logdet += Z.shape[1] * np.log(var) + np.linalg.slogdet(k)[1]

            def solve(m):  # V^-1 m (Woodbury)
                dm = m * (inv[:, None] if m.ndim == 2 else inv)
                return dm - dz @ np.linalg.solve(k, Z.T @ dm)
        else:
            def solve(m):
                return m * (inv[:, None] if m.ndim == 2 else inv)
        beta = np.linalg.solve(X.T @ solve(X), X.T @ solve(y))
        r = y - X @ beta
        return 0.5 * (logdet + r @ solve(r)), beta

    fits = {}
    for split in (False, True):
        start = np.array([np.log(0.3), -0.2] + ([np.log(0.1)] if split else []))
        best = minimize(lambda p: nll(p, split)[0], start, method="Nelder-Mead",
                        options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-7})
        fits[split] = (best.x, *nll(best.x, split))
    params, value, beta = fits[True]
    at = np.log(np.array(FIT_AT)) - np.log(5.0)
    return {"at_pct": list(FIT_AT), "log_sd": [round(float(v), 3) for v in np.exp(params[0] + params[1] * at)],
            "game_split_sd": round(float(np.exp(params[2])), 3), "split_positions": list(split_positions),
            "lean": float(beta[-1]), "players": len(x), "games": int(Z.shape[1]), "weeks": int(x["week"].nunique()),
            "log-likelihood": -value, "without the split": -fits[False][1]}


def payout_lines(lineups: np.ndarray, scores: np.ndarray, contest: Contest, chunk: int = 200) -> pd.DataFrame:
    """In each slate (a column of `scores`, the points of each player), the field's winning score,
    the lines of its top 0.1% and 1% and its cash line, the field standing for the contest's
    entries in proportion."""
    lineups = np.asarray(lineups)
    n, sims = len(lineups), scores.shape[1]
    tops = {"first": 1, "top 0.1%": 0.001 * n, "top 1%": 0.01 * n,
            "cash line": len(contest.payouts) / contest.entries * n}
    at = {k: n - max(1, int(round(v))) for k, v in tops.items()}
    kth = sorted(set(at.values()))
    rows = []
    for start in range(0, sims, chunk):
        block = np.asarray(scores[:, start: start + chunk], dtype=np.float32)
        totals = np.zeros((n, block.shape[1]), dtype=np.float32)
        for c in range(lineups.shape[1]):
            totals += block[lineups[:, c]]
        part = np.partition(totals, kth, axis=0)
        rows.append(pd.DataFrame({k: part[i] for k, i in at.items()}))
    return pd.concat(rows, ignore_index=True)


def compare_lines(real: pd.DataFrame, sims: dict) -> pd.DataFrame:
    """Each simulated field's payout lines against the real field's on the same slates: the
    average gap (simulated minus real), its spread over slates, and how closely they follow
    each other (correlation)."""
    out = {}
    for label, lines in sims.items():
        for col in real.columns:
            gap = lines[col].to_numpy() - real[col].to_numpy()
            out[(label, col)] = {"real": float(real[col].mean()), "simulated": float(lines[col].mean()),
                                 "gap": float(gap.mean()), "gap sd": float(gap.std()),
                                 "correlation": float(np.corrcoef(lines[col], real[col])[0, 1])
                                 if len(real) > 1 else np.nan}
    return pd.DataFrame(out).T


SHAPE = ["qb_mates", "qb_foes", "rb_with_qb", "rb_vs_qb", "rb_with_dst", "facing_dst", "dst_vs_qb", "dst_with_qb",
         "rb_catchers", "max_team", "max_game", "max_other_game", "other_facing", "n_games", "flex", "salary_left",
         "projection", "own_proj", "own_real", "own_min"]


def _features(table: pd.DataFrame) -> pd.DataFrame:
    x = table[SHAPE].copy()
    x["flex"] = x["flex"].map({"RB": 0, "WR": 1, "TE": 2}).astype(float)
    return x.astype(float)


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def classify(real: pd.DataFrame, sim: pd.DataFrame, real_lineups: np.ndarray, sim_lineups: np.ndarray,
             real_groups: np.ndarray, real_kinds: np.ndarray, sim_kinds: np.ndarray | None, n: int = 25000,
             seed: int = 0, folds: int = 5) -> dict:
    """Train gradient-boosted trees to tell real lineups from simulated ones, each real entrant's
    lineups kept in one fold: on each lineup's shape (SHAPE), and with its players named too.
    Returns the AUC of each (overall, by kind of entrant, and its spread over folds) and each
    shape feature's AUC alone (what gives the simulated lineups away)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    rng = np.random.default_rng(seed)
    r = np.sort(rng.choice(len(real), min(n, len(real)), replace=False))
    s = np.sort(rng.choice(len(sim), min(n, len(sim)), replace=False))
    x = pd.concat([_features(real.iloc[r]), _features(sim.iloc[s])], ignore_index=True)
    y = np.r_[np.ones(len(r)), np.zeros(len(s))]
    _, user = np.unique(np.asarray(real_groups)[r], return_inverse=True)
    groups = np.r_[user, user.max() + 1 + np.arange(len(s))]
    kinds = np.r_[np.asarray(real_kinds, dtype=object)[r],
                  (np.asarray(sim_kinds, dtype=object)[s] if sim_kinds is not None else np.full(len(s), "all"))]
    lineups = np.vstack([np.asarray(real_lineups)[r], np.asarray(sim_lineups)[s]])
    width = int(lineups.max()) + 1
    named = np.zeros((len(lineups), width), dtype=np.uint8)
    named[np.arange(len(lineups))[:, None], lineups] = 1
    named = named[:, named.mean(axis=0) >= 0.002]
    out = {"rows each": int(min(len(r), len(s)))}
    for label, data in (("shape", x.to_numpy()), ("named", np.hstack([x.to_numpy(), named]))):
        score, per_fold = np.zeros(len(y)), []
        for train, test in GroupKFold(folds).split(data, y, groups):
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                                   random_state=seed)
            model.fit(data[train], y[train])
            score[test] = model.predict_proba(data[test])[:, 1]
            per_fold.append(_auc(y[test], score[test]))
        out[label] = {"auc": _auc(y, score), "auc sd": float(np.std(per_fold)),
                      **{k: _auc(y[kinds == k], score[kinds == k]) for k in KINDS if (kinds == k).any()}}
    out["features"] = pd.Series({f: _auc(y, x[f].fillna(x[f].median()).to_numpy()) for f in x.columns})
    return out


def grade_both(week: Week, fields: dict, scores: np.ndarray, contest: Contest, settings: dict, field_size: int,
               seed: int, sample: int = 500, cache_dir: str | None = None,
               log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grade a fixed set of lineups on the same simulated slates against the real field and
    against the simulated ones: the user's entries and `sample` real lineups of each kind,
    all on the slate (none holding a player the projections leave out). The real field is the
    other entries (the graded ones taken out); the weekly run's grading is grade_lineups (the
    shaken fields, prizes calibrated to the rake), and each field in `fields` (lineups on the
    slate's players) is graded against as it stands. Returns each lineup's grades and a
    summary by set. A real lineup's copies in the real field count those its own entrant entered
    (own_copies), which no other lineup faces."""
    rng = np.random.default_rng(seed)
    n_slate = int(week.players["on_slate"].sum())
    whole = (week.real < n_slate).all(axis=1)
    sets = {"your entries": np.flatnonzero(week.entries["mine"].to_numpy() & whole)}
    for k in KINDS:
        pool = np.flatnonzero((week.entries["kind"] == k).to_numpy() & ~week.entries["mine"].to_numpy() & whole)
        sets[f"real, {k}"] = np.sort(rng.choice(pool, min(sample, len(pool)), replace=False))
    rows = np.concatenate(list(sets.values()))
    label = np.concatenate([[name] * len(idx) for name, idx in sets.items()])
    candidates = week.real[rows]
    others = np.ones(len(week.real), bool)
    others[rows] = False
    extended = np.vstack([scores, np.zeros((len(week.players) - n_slate, scores.shape[1]), dtype=scores.dtype)])
    log(f"Grading {len(candidates):,} lineups against the real field and the simulated ones...")
    grades = {"real field": evaluate(candidates, week.real[others], extended, contest)}
    weekly = grade_lineups(candidates, week.slate, scores, contest, settings, field_size, seed, cache_dir,
                           log=lambda m: None)
    grades["weekly grading"] = weekly.results
    for name, lineups in fields.items():
        grades[name] = evaluate(candidates, lineups, scores, contest)
    real_copies = copies(week.real)[rows] - 1
    held = pd.DataFrame({"key": [tuple(r) for r in week.real], "user": week.entries["user"].to_numpy()})
    own_copies = held.groupby(["key", "user"])["user"].transform("size").to_numpy()[rows] - 1
    table = pd.DataFrame({"set": label, "entry_id": week.entries["entry_id"].to_numpy()[rows],
                          "real_copies": real_copies, "own_copies": own_copies})
    for name, g in grades.items():
        table[f"roi {name}"] = g["roi_pct"].to_numpy()
        table[f"top1 {name}"] = g["top1_pct"].to_numpy()
        table[f"dupes {name}"] = g["expected_dupes"].to_numpy()
    summary = {}
    for name in list(sets) + ["all real"]:
        part = table[table["set"].str.startswith("real")] if name == "all real" else table[table["set"] == name]
        if part.empty:
            continue
        row = {"lineups": len(part), "real copies": float(part["real_copies"].mean()),
               "real copies, the entrant's own": float(part["own_copies"].mean())}
        for g in grades:
            row[f"ROI {g}"] = float(part[f"roi {g}"].mean())
            row[f"top 1% {g}"] = float(part[f"top1 {g}"].mean())
            row[f"dupes {g}"] = float(part[f"dupes {g}"].mean())
            if g != "real field" and len(part) > 2:
                row[f"rank corr {g}"] = float(part[f"roi {g}"].rank().corr(part["roi real field"].rank()))
        summary[name] = row
    return table, pd.DataFrame(summary).T


def check_week(week: Week, settings: dict, contest: Contest, sims: int = 10000, sample: int = 500, seed: int = 1,
               cache_dir: str | None = None, classify_rows: int = 25000, log=print) -> dict:
    """Build the simulated fields for a week and compare them with its real field (see the
    module's notes). Returns the tables the `field-check` command prints and saves."""
    slate = week.slate
    size = contest.entries - 1
    n_slate = len(slate)
    log(f"{week.name}: {len(week.real):,} real lineups from {week.entries['user'].nunique():,} entrants; "
        f"{int(week.entries['mine'].sum())} of them yours. Building the simulated fields...")
    pending = FieldScenarios(slate, settings, size, seed, cache_dir=cache_dir, calibration=True)
    try:
        ownership = ownership_misses(week, settings, seed=seed)
        projected, _, proj_groups = sample_field_by_group(slate, settings, size, seed)
        real_own = slate.assign(ownership=week.players["real_own"].to_numpy()[:n_slate])
        actual, _, act_groups = sample_field_by_group(real_own, settings, size, seed)
        shaken = pending.fields()
    except BaseException:
        pending.cancel()
        raise
    log(f"Fields built: projected ownership, real ownership, and {len(shaken)} shaken versions. Simulating "
        f"{sims:,} slates...")
    scores, _ = simulate_slate(slate, settings, sims, seed)
    players = week.players
    real_table = lineup_table(week.real, players)
    proj_table, act_table = lineup_table(projected, players), lineup_table(actual, players)
    tables = {"real": construction(real_table, week.entries["kind"].to_numpy()),
              "projected": construction(proj_table, group_kinds(proj_groups, settings)),
              "real ownership": construction(act_table, group_kinds(act_groups, settings))}
    shaken_all = pd.concat([construction(lineup_table(f, players))["all"] for f in shaken], axis=1).mean(axis=1)
    overall = pd.DataFrame({"real": tables["real"]["all"], "projected": tables["projected"]["all"],
                            "shaken (4)": shaken_all, "real ownership": tables["real ownership"]["all"]})
    by_kind = pd.concat({k: pd.DataFrame({"real": tables["real"][k], "projected": tables["projected"][k],
                                          "real ownership": tables["real ownership"][k]}) for k in KINDS}, axis=1)
    gaps = ownership_gaps(players, {"real field": week.real, "projected": projected, "real ownership": actual})
    pairs = pair_report(week, {"projected": (projected, group_kinds(proj_groups, settings)),
                               "real ownership": (actual, group_kinds(act_groups, settings))})
    builds = build_report(week, {"projected": (projected, group_kinds(proj_groups, settings)),
                                 "real ownership": (actual, group_kinds(act_groups, settings))}, settings)
    entrants = entrant_report(week, {"projected": (projected, group_kinds(proj_groups, settings)),
                                     "real ownership": (actual, group_kinds(act_groups, settings))}, seed)
    log("Lineups compared. Classifying...")
    kinds = week.entries["kind"].to_numpy()
    users = week.entries["user"].to_numpy()
    classes = {name: classify(real_table, table, week.real, lineups, users, kinds, group_kinds(groups, settings),
                              n=classify_rows, seed=seed)
               for name, table, lineups, groups in (("projected", proj_table, projected, proj_groups),
                                                    ("real ownership", act_table, actual, act_groups))}
    log("Payout lines...")
    extended = np.vstack([scores, np.zeros((len(players) - n_slate, sims), dtype=scores.dtype)])
    points = players["points"].fillna(0.0).to_numpy(np.float32)[:, None]
    fields = {"projected": projected, "real ownership": actual, **{f"shaken {k + 1}": f for k, f in enumerate(shaken)}}
    real_lines = payout_lines(week.real, extended, contest)
    lines = compare_lines(real_lines, {name: payout_lines(f, scores, contest) for name, f in fields.items()})
    on_points = pd.DataFrame({name: payout_lines(f, points, contest).iloc[0]
                              for name, f in {"real field": week.real, **fields}.items()}).T
    graded, grades = grade_both(week, {"projected": projected, "real ownership": actual}, scores, contest, settings,
                                size, seed, sample, cache_dir, log)
    return {"ownership": ownership, "overall": overall, "by_kind": by_kind, "gaps": gaps, "pairs": pairs,
            "builds": builds, "entrants": entrants, "classify": classes, "lines": lines, "on_points": on_points,
            "grades": grades, "graded": graded}
