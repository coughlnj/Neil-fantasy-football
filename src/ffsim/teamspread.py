"""How much a whole team's output varies, by how much the team is expected to score.

Both copula simulators (default and hybrid) build each player's range from his own
projection and tie teammates together by role, so a team's simulated total varies in
proportion to what it is projected to score: a strong offence gets as much upside, relative
to its projection, as a weak one. Real teams do not work that way. Across every regular-season
game from 2016 on, a team's DraftKings total (its quarterbacks, backs, receivers and tight ends
together) varied by nearly the same amount whatever the betting line expected it to score: a
spread (sd) of about 22 points for teams expected to total 72, about 24 for teams expected to
total 107. Every season shows it. So a strong offence's best games are smaller, as a multiple
of its projection, than a weak offence's, and a stack of five players from a strong offence
needs a game that real teams rarely have.

`fit` measures this from past games: how a team's total varies around what the betting line
implied, as a power of the expected total (sd = level x (expected / REFERENCE) ** power).
`apply` then shares the slate's spread between its teams the way real teams' is shared. Each
team's spread is set in proportion to the fitted curve at its expected total, scaled so the
slate's teams keep their simulated spread on average (geometric mean): how widely a slate's
teams vary overall depends on how sharp the projections are, which past betting lines cannot
say, and the walk-forward test found the simulators' overall spread already right. In every
simulated slate the team's distance from its average total is scaled, the change is shared
among the team's players in proportion to what each scored in that slate, and each player's
average is put back on his projection. Which slates are good or bad for a team, and how its
players share them, are left as simulated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCE = 90.0      # a typical team's expected DraftKings total, where `level` is read
BANDS = 8             # past team-games are grouped into this many bands by expected total
OFFENCE = ["QB", "RB", "WR", "TE"]


def team_games(games: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: its implied points (betting line) and its DraftKings total.
    `games` is player games (season, week, team, position, dk_points); `schedule` has one
    row per team per game with its implied points (history.load_schedule)."""
    total = (games[games["position"].isin(OFFENCE)].groupby(["season", "week", "team"])["dk_points"]
             .sum().rename("total").reset_index())
    return schedule[["season", "week", "team", "implied"]].merge(total, on=["season", "week", "team"])


def fit(teams: pd.DataFrame) -> dict:
    """How a team's total varies with what it is expected to score, from past team-games
    (implied, total): sd = level x (expected / REFERENCE) ** power."""
    slope, intercept = np.polyfit(teams["implied"], teams["total"], 1)
    expected = intercept + slope * teams["implied"].to_numpy(float)
    bands = pd.DataFrame({"expected": expected, "miss": teams["total"].to_numpy(float) - expected,
                          "band": pd.qcut(expected, BANDS, labels=False, duplicates="drop")}).groupby("band")
    mean, sd, n = bands["expected"].mean(), bands["miss"].std(), bands.size()
    # A band's sd is uncertain by about sd / sqrt(2n): weight each band by sqrt(n) on the log scale.
    power, log_level = np.polyfit(np.log(mean / REFERENCE), np.log(sd), 1, w=np.sqrt(n))
    return {"level": float(np.exp(log_level)), "power": float(power), "games": int(len(teams)),
            "expected_range": (float(mean.min()), float(mean.max()))}


def target_sd(expected, spread: dict):
    return spread["level"] * (np.asarray(expected, float) / REFERENCE) ** spread["power"]


def apply(scores: np.ndarray, players: pd.DataFrame, spread: dict | None) -> tuple[np.ndarray, dict]:
    """Scores (players x slates) with the slate's spread shared between its teams as `spread`
    has it, and each team's factor (above 1: its slates spread further apart; below 1: drawn in)."""
    if not spread:
        return scores, {}
    out = np.array(scores, dtype=np.float64)
    pos, team = players["position"].to_numpy(), players["team"].to_numpy()
    offence = np.isin(pos, OFFENCE)
    teams, raw = {}, {}
    for name in pd.unique(team[offence]):
        rows = np.flatnonzero(offence & (team == name))
        total = out[rows].sum(axis=0)
        mean, sd = total.mean(), total.std()
        if mean > 0 and sd > 0:
            teams[name], raw[name] = (rows, total, mean), float(target_sd(mean, spread) / sd)
    if not raw:
        return scores, {}
    level = np.exp(np.mean(np.log(list(raw.values()))))       # the slate keeps its spread on average
    factors = {}
    for name, (rows, total, mean) in teams.items():
        x = out[rows]
        k = raw[name] / level
        wanted = np.maximum(mean + k * (total - mean), 0.0)
        y = x * np.divide(wanted, total, out=np.ones_like(total), where=total > 1e-9)
        before, after = x.mean(axis=1), y.mean(axis=1)
        y *= np.divide(before, after, out=np.ones_like(before), where=np.abs(after) > 1e-9)[:, None]
        out[rows] = y
        factors[name] = k
    return out.astype(np.float32), factors


def from_nflverse(nflverse_dir: str = "data/raw/nflverse", before_season: int | None = None,
                  log=lambda m: None) -> dict | None:
    """The fitted spread from every downloaded season (or those before `before_season`),
    or None without the data."""
    import glob
    import os

    from .history import load_player_games, load_schedule

    files = sorted(glob.glob(os.path.join(nflverse_dir, "stats_player_week_*.csv")))
    seasons = [int(f[-8:-4]) for f in files]
    if before_season is not None:
        seasons = [s for s in seasons if s < before_season]
    if not seasons or not os.path.exists(os.path.join(nflverse_dir, "games.csv")):
        log("No nflverse data: each team's spread is left as simulated.")
        return None
    teams = team_games(load_player_games(nflverse_dir, seasons), load_schedule(os.path.join(nflverse_dir, "games.csv"), seasons))
    spread = fit(teams)
    log(f"Team totals from {spread['games']:,} past team-games ({seasons[0]}-{seasons[-1]}): spread "
        f"{spread['level']:.1f} points for a team expected to total {REFERENCE:.0f}, growing as the "
        f"{spread['power']:.2f} power of the expected total.")
    return spread


def describe(factors: dict, players: pd.DataFrame) -> str:
    """One line on the teams drawn in and spread out the most."""
    if not factors:
        return "Team spreads left as simulated."
    f = pd.Series(factors).sort_values()
    show = lambda s: ", ".join(f"{t} x{v:.2f}" for t, v in s.items())
    return (f"The slate's spread shared between teams as in past games: drawn in most {show(f.head(4))}; "
            f"spread out most {show(f.tail(4)[::-1])}.")
