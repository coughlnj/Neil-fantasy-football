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
    """Turns the points a betting line expects of each side into the two offences'
    quality, from how scoring moves with quality in simulated games."""

    def __init__(self, model: M.GameModel, n: int = 4000, seed: int = 0, run_quality: float = 0.5):
        rng = np.random.default_rng(seed)
        grid = np.linspace(-0.8, 0.8, 5)
        own, other = [], []
        for q in grid:
            stats, _ = simulate(model, n, rng, quality=(q, 0.0), run_quality=run_quality)
            own.append(stats["points"][0].mean())
            other.append(stats["points"][1].mean())
            if abs(q) < 1e-9:
                # Both offences are neutral here, so both sides' points estimate the base: to
                # about 0.1 points over 4,000 games, against 0.15 from one side alone.
                self.base = float(stats["points"].mean())
        self.a = float(np.polyfit(grid, own, 1)[0])
        self.b = float(np.polyfit(grid, other, 1)[0])

    def __call__(self, implied_home, implied_away) -> np.ndarray:
        """Shape (2, len) array of qualities for home (row 0) and away (row 1)."""
        i0, i1 = np.asarray(implied_home, float), np.asarray(implied_away, float)
        det = self.a * self.a - self.b * self.b
        q = np.vstack([self.a * (i0 - self.base) - self.b * (i1 - self.base),
                       self.a * (i1 - self.base) - self.b * (i0 - self.base)]) / det
        return np.clip(q, -0.95, 0.95)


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
    quality = qmap(np.repeat(ih, reps), np.repeat(ia, reps))
    home = games["home_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy()
    away = games["away_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy()
    per_team = lambda s: np.zeros((2, len(home))) if s is None else np.vstack(
        [pd.Series(home).map(s).fillna(0.0).to_numpy(), pd.Series(away).map(s).fillna(0.0).to_numpy()])
    n = len(home)
    stats, log = simulate(model, n, np.random.default_rng(seed), quality=quality, pass_lean=per_team(lean),
                          pace=per_team(pace), run_quality=run_quality, log_games=n if log_games else 0)
    names = np.char.add(np.char.add(games["game"].repeat(reps).to_numpy().astype(str), "#"),
                        np.tile(np.arange(reps), len(games)).astype(str))
    if len(log):
        log["game"] = names[log["game"].to_numpy(int)]
    return stats, log
