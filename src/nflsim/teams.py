"""Team tendencies and strengths: how a team differs from the league.

  lean     how much more (or less) a team passes than the league in the same situations
  pace     seconds a team lets run between plays over the league, at normal tempo
  quality  how much better (or worse) an offence's plays turn out, set so the simulated
           scoring matches what the betting line expects
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .engine import simulate
from .log import RUNNING

TEAM_ALIASES = {"LA": "LAR", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LAR"}


def with_teams(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Add the offence's and defence's team names to an event log of real games."""
    g = games.set_index("game")[["home_team", "away_team"]]
    home = log["game"].map(g["home_team"]).replace(TEAM_ALIASES)
    away = log["game"].map(g["away_team"]).replace(TEAM_ALIASES)
    off = np.where(log["home_off"] == 1, home, away)
    return log.assign(offence=off, defence=np.where(log["home_off"] == 1, away, home))


def team_lean(log: pd.DataFrame, model: M.GameModel, shrink: float = 250.0) -> pd.Series:
    """Pass-or-run log-odds shift per team (log must have an `offence` column)."""
    p = log[log["event"].isin(["pass", "sack", "scramble", "run"]) & log["down"].between(1, 4) & log["yl"].between(1, 99)]
    sit = M.situation(p["down"], p["togo"], p["yl"], p["off_score"] - p["def_score"], p["game_sec"], p["half_sec"])
    over = (p["event"] != "run").to_numpy(float) - M.predict(M.pass_features(sit), model.pass_w)
    lean = pd.Series(over).groupby(p["offence"].to_numpy()).agg(["mean", "size"])
    return (lean["mean"] * lean["size"] / (lean["size"] + shrink) / 0.24).rename("lean")


def team_pace(log: pd.DataFrame, shrink: float = 150.0) -> pd.Series:
    """Seconds per play a team lets run over the league average, at normal tempo, after
    plays that leave the clock running."""
    e = log.copy()
    nxt = e.groupby("game")
    e["next_clock_before"] = nxt["clock_before"].shift(-1)
    e["next_event"] = nxt["event"].shift(-1)
    e["next_home_off"] = nxt["home_off"].shift(-1)
    normal = (M.tempo_window(e["qtr"], e["half_sec"], e["game_sec"]) == 0) & ((e["off_score"] - e["def_score"]).abs() <= 14)
    ok = (e["event"].isin(["pass", "sack", "scramble", "run"]) & normal & (e["next_clock_before"] == RUNNING)
          & e["next_event"].isin(["pass", "sack", "scramble", "run", "punt", "field_goal", "penalty"])
          & (e["next_home_off"] == e["home_off"]) & e["elapsed"].notna())
    e = e[ok]
    runoff = e["elapsed"] - M.play_duration(e["event"], e["yards"], e["complete"])
    resid = runoff - runoff.mean()
    stats = resid.groupby(e["offence"].to_numpy()).agg(["mean", "size"])
    return (stats["mean"] * stats["size"] / (stats["size"] + shrink)).rename("pace")


class QualityMap:
    """Turns the points a betting line expects of each side into the two offences' quality,
    from how scoring moves with quality in simulated games.

    A line already prices in how a team plays: a pass-happy or fast team needs less quality
    to score what its line expects. So the map is fitted on simulated games with random
    qualities, pass leans and paces. Each side's points are regressed on its own and its
    opponent's quality, lean and pace, with the bend when the offences are far from neutral
    (two good offences score more together than their separate edges add up to). Each
    game's two qualities are then solved for together, by Newton's method."""

    LEAN_SD, PACE_SD = 0.2, 1.2         # a little wider than real teams' (0.15 and 0.9)
    TERMS = ["base", "own quality", "opponent's quality", "own x opponent's", "own squared", "opponent's squared",
             "own lean", "opponent's lean", "own pace", "opponent's pace"]

    def __init__(self, model: M.GameModel, n: int = 40000, seed: int = 0, run_quality: float = 0.5):
        rng = np.random.default_rng(seed)
        q = rng.uniform(-0.8, 0.8, (2, n))
        lean, pace = self.LEAN_SD * rng.standard_normal((2, n)), self.PACE_SD * rng.standard_normal((2, n))
        stats, _ = simulate(model, n, rng, quality=q, pass_lean=lean, pace=pace, run_quality=run_quality)
        x = np.vstack([_terms(q, lean, pace, 0), _terms(q, lean, pace, 1)])
        y = np.r_[stats["points"][0], stats["points"][1]]
        self.coef = np.linalg.lstsq(x, y, rcond=None)[0]
        # Both offences neutral, and how a side's points move with each quality near there.
        self.base, self.a, self.b = (float(v) for v in self.coef[:3])

    def __call__(self, implied_home, implied_away, lean=None, pace=None) -> np.ndarray:
        """Shape (2, len) array of qualities for home (row 0) and away (row 1). lean, pace:
        each team's, shape (2, len); None for the league's."""
        i = np.vstack([np.asarray(implied_home, float), np.asarray(implied_away, float)])
        lean = np.zeros_like(i) if lean is None else np.asarray(lean, float)
        pace = np.zeros_like(i) if pace is None else np.asarray(pace, float)
        c = self.coef
        # What each side needs from quality: its line, less what both teams' styles give it.
        r = i - (c[0] + c[6] * lean + c[7] * lean[::-1] + c[8] * pace + c[9] * pace[::-1])
        det = self.a * self.a - self.b * self.b
        q = np.vstack([self.a * r[0] - self.b * r[1], self.a * r[1] - self.b * r[0]]) / det
        for _ in range(8):
            q0, q1 = q
            f0 = c[1] * q0 + c[2] * q1 + c[3] * q0 * q1 + c[4] * q0 ** 2 + c[5] * q1 ** 2 - r[0]
            f1 = c[1] * q1 + c[2] * q0 + c[3] * q0 * q1 + c[4] * q1 ** 2 + c[5] * q0 ** 2 - r[1]
            d00, d01 = c[1] + c[3] * q1 + 2 * c[4] * q0, c[2] + c[3] * q0 + 2 * c[5] * q1
            d10, d11 = c[2] + c[3] * q1 + 2 * c[5] * q0, c[1] + c[3] * q0 + 2 * c[4] * q1
            det = d00 * d11 - d01 * d10
            q = np.clip(q - np.vstack([d11 * f0 - d01 * f1, d00 * f1 - d10 * f0]) / det, -0.95, 0.95)
        return q


def _terms(q, lean, pace, side) -> np.ndarray:
    """The QualityMap's regression terms for one side of each game (shape (n, 10))."""
    o, p = side, 1 - side
    return np.column_stack([np.ones(q.shape[1]), q[o], q[p], q[o] * q[p], q[o] ** 2, q[p] ** 2,
                            lean[o], lean[p], pace[o], pace[p]])


def implied_points(games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Home and away points the spread and total imply (spread_line: home favoured by)."""
    total, spread = games["total_line"].to_numpy(float), games["spread_line"].to_numpy(float)
    return total / 2 + spread / 2, total / 2 - spread / 2


def replay(model: M.GameModel, games: pd.DataFrame, lean: pd.Series | None = None, pace: pd.Series | None = None,
           reps: int = 2, seed: int = 0, qmap: QualityMap | None = None, run_quality: float = 0.5,
           log_games: bool = True):
    """Simulate real games again, each `reps` times, with their betting lines and the
    teams' tendencies. Returns (stats, log); log games are named '<game id>#<rep>'."""
    games = games.dropna(subset=["spread_line", "total_line"]).reset_index(drop=True)
    qmap = qmap or QualityMap(model, seed=seed, run_quality=run_quality)
    ih, ia = implied_points(games)
    home = games["home_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy()
    away = games["away_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy()
    per_team = lambda s: np.zeros((2, len(home))) if s is None else np.vstack(
        [pd.Series(home).map(s).fillna(0.0).to_numpy(), pd.Series(away).map(s).fillna(0.0).to_numpy()])
    lean, pace = per_team(lean), per_team(pace)
    quality = qmap(np.repeat(ih, reps), np.repeat(ia, reps), lean, pace)
    n = len(home)
    stats, log = simulate(model, n, np.random.default_rng(seed), quality=quality, pass_lean=lean,
                          pace=pace, run_quality=run_quality, log_games=n if log_games else 0)
    names = np.char.add(np.char.add(games["game"].repeat(reps).to_numpy().astype(str), "#"),
                        np.tile(np.arange(reps), len(games)).astype(str))
    if len(log):
        log["game"] = names[log["game"].to_numpy(int)]
    return stats, log
