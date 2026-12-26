"""Scrimmage, the snap-by-snap game simulator (src/scrimmage), as one of `ffsim simulate`'s engines.

A projections file's slate is played as the walk-forward test plays a real one
(walkforward.real_slate; the Scrimmage plan, phase 7):

- its week is the regular-season week whose games hold the slate's (slate_week);
- each player is matched to their NFL player ID on the week's roster, each defence by its team
  (slate_ids); a player the rosters don't have yet plays as one with no games behind them;
- Scrimmage plays the slate's games from games before the week (scrimmage.slates.Season), in
  batches on every core. Each player's share of the ball is fitted to their projection, and their
  points are what the games' plays give them (the Scrimmage plan, phase 9 step 6), then scaled
  so each player's average is their projection (level_on_projections; `scrimmage_level` in the
  settings, "games" to leave each team's total where the games put it). The slate lists who plays: a back, receiver or tight end
  it leaves off is out, whatever the week's roster says. Each game is played PLAYS times at most
  and its plays dealt out into the slates (scrimmage.slates.deal): on 13 December's slate, 50,000
  slates dealt from 25,000 plays graded lineups as 50,000 slates of their own did, in three
  fifths of the time;
- a season readied once is kept for the process's later runs (season_for), and with it each
  slate's share fit (by its fit seed): the weekly run's second run reuses both;
- a player the projections put at 0 is out: left out of the games, scoring 0;
- a player whose team isn't in the week's games (a game with no line yet) takes the default
  simulator's draws, and the run names them.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .simulate import simulate_slate

PLAYS = 25000           # plays of each game a run deals out into its slates, at most (Scrimmage plan, phase 7 step 2)
PLAYED_AT_ALL = 0.05    # a player whose points average less than this in the games is not scaled to their projection


def level_on_projections(scores: np.ndarray, mean: np.ndarray, placed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each placed player's points scaled so their average is their projection, and the factor
    used for each player (1 where nothing moved).

    The games put each team's points on its betting line, and a projections file can put the
    same team's players well above or below that (27 December 2026: from 8 points above the
    file for one team's players together to 8 below for another's). Left there, a portfolio
    picked on Scrimmage's slates is picked for those gaps: that slate's graded +149% on fresh
    Scrimmage slates and +4% on the same slates once every average was the file's, where the
    hybrid simulator, which keeps the file's averages, had it at +2%. Scaling a player's points
    keeps who scores with whom, and each player's range in proportion to their average.
    """
    own = scores.mean(axis=1)
    mean = np.asarray(mean, dtype=float)
    move = np.asarray(placed, dtype=bool) & (own > PLAYED_AT_ALL) & (mean > 0)
    factor = np.ones(len(mean))
    factor[move] = mean[move] / own[move]
    return scores * factor[:, None].astype(scores.dtype), factor


def describe_levels(slate: pd.DataFrame, own: np.ndarray, factor: np.ndarray, placed: np.ndarray) -> str:
    """One line for the run: where the games' own averages sat against the projections, team
    by team, and how many players were moved by more than a tenth."""
    table = pd.DataFrame({"team": slate["team"].to_numpy(), "projected": slate["mean"].fillna(0.0).to_numpy(),
                          "own": own})[placed].groupby("team").sum()
    gap = (table["own"] - table["projected"]).sort_values(ascending=False)
    pct = 100 * gap / table["projected"].reindex(gap.index).clip(lower=1e-9)
    name = lambda team: f"{team} {gap[team]:+.1f} ({pct[team]:+.0f}%)"
    top, bottom = list(gap.index[:3]), list(gap.index[::-1][:3])
    moved = int((np.abs(factor[placed] - 1) > 0.10).sum())
    return ("Scrimmage's own averages against the projections, each team's listed players together: highest "
            + ", ".join(name(t) for t in top) + "; lowest " + ", ".join(name(t) for t in bottom)
            + f". Every player's points are scaled onto their projection ({moved} of {int(placed.sum())} by more "
            "than a tenth); the games' own averages are in simulation_report.csv (scrimmage_own).")


def parse_week(text: str) -> tuple[int, int]:
    """A week given as SEASON-WEEK (2026-15)."""
    season, _, week = str(text).partition("-")
    if not (season.isdigit() and week.isdigit()):
        raise ValueError(f"give the week as SEASON-WEEK (e.g. 2026-15), not {text!r}")
    return int(season), int(week)


def kickoff_day(players: pd.DataFrame) -> pd.Timestamp | None:
    """The day most of the slate's games kick off, from the DraftKings entries export's kickoff
    times (MM/DD/YYYY HH:MMxx ET), if the players have them."""
    if "kickoff" not in players or players["kickoff"].isna().all():
        return None
    days = pd.to_datetime(players["kickoff"].dropna().astype(str).str.split().str[0], format="%m/%d/%Y",
                          errors="coerce").dropna()
    return days.mode().iloc[0] if len(days) else None


def slate_week(players: pd.DataFrame, schedule_path: str, when: pd.Timestamp | None = None) -> tuple[int, int]:
    """The regular-season (season, week) whose games hold most of the slate's games (its teams
    and opponents) in the nflverse schedule; between weeks holding as many, the one nearest
    `when` (by default today)."""
    from scrimmage.slates import canon

    g = pd.read_csv(schedule_path, usecols=["season", "week", "game_type", "gameday", "home_team", "away_team"])
    g = g[g["game_type"] == "REG"].reset_index(drop=True)
    pair = [frozenset(p) for p in zip(canon(g["home_team"]), canon(g["away_team"]))]
    has = players.dropna(subset=["team", "opponent"])
    wanted = {frozenset(p) for p in zip(canon(has["team"]), canon(has["opponent"]))}
    hits = g[[p in wanted for p in pair]]
    if hits.empty:
        raise ValueError(f"none of the slate's games is a regular-season game in {schedule_path}")
    count = hits.groupby(["season", "week"])["gameday"].agg(["size", "min"])
    best = count[count["size"] == count["size"].max()]
    when = pd.Timestamp.today().normalize() if when is None else pd.Timestamp(when)
    gap = (pd.to_datetime(best["min"]) - when).abs()
    season, week = gap.idxmin()
    return int(season), int(week)


def slate_ids(players: pd.DataFrame, season: int, week: int, nflverse_dir: str = "data/raw/nflverse") -> pd.DataFrame:
    """The players with their NFL player IDs (gsis_id) from the week's roster (pbp.slate.attach_ids;
    each team's latest, for a week whose roster isn't out yet), and each defence's as nflverse
    names its team (LAR is LA) with "_DST"."""
    from .history import DK_CODES
    from .pbp.slate import attach_ids

    slate = attach_ids(players, season, nflverse_dir, week=week)
    if "gsis_id" not in slate:
        slate = slate.assign(gsis_id=np.nan)
    nflverse_code = {dk: code for code, dk in DK_CODES.items()}
    slate["gsis_id"] = slate["gsis_id"].where(slate["position"] != "DST",
                                              slate["team"].replace(nflverse_code) + "_DST")
    return slate


_SEASON: dict = {}      # the scrimmage.slates.Season readied in this process (season_for)


def season_for(season: int, pbp_dir: str, nflverse_dir: str, seed: int, log=print):
    """The season's scrimmage.slates.Season, readied with `seed` (its quality map's) the first
    time a run in this process asks for it, and kept for the later ones. One season at a time:
    a Season holds about a gigabyte."""
    from scrimmage.slates import Season

    key = (season, os.path.abspath(pbp_dir), os.path.abspath(nflverse_dir))
    if key in _SEASON:
        log(f"Scrimmage: {season} as readied earlier in this run.")
    else:
        _SEASON.clear()
        _SEASON[key] = Season(season, pbp_dir, nflverse_dir, seed=seed, log=log)
    return _SEASON[key]


def forget_season() -> None:
    """Let go of the season kept by season_for, and with it its share fits."""
    import gc

    _SEASON.clear()
    gc.collect()


def simulate_scrimmage(players: pd.DataFrame, settings: dict, n_sims: int, seed: int | None = None,
                       pbp_dir: str = "data/raw/pbp", nflverse_dir: str = "data/raw/nflverse",
                       week: tuple[int, int] | None = None, workers: int | None = None, batch: int | None = None,
                       season_sim=None, plays: int | None = None, fit_seed: int | None = None,
                       log=print) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Play the slate's games n_sims times with Scrimmage (see the module's docstring). Returns
    each player's DraftKings points in each (players by n_sims, in the players' order), a
    report (simulation_report.csv: each player's projection, simulated mean and range, Scrimmage's
    own average before the share fit and as the games played, and what drew them) and the games
    (each game's line, simulated points and chance of a home win beside the moneyline's).
    `season_sim`, a scrimmage.slates.Season for the week's season, is used instead of the
    process's (season_for). Each game is played `plays` times (by default PLAYS), or n_sims if
    fewer, and its plays dealt out into the n_sims slates. The share fit is seeded by fit_seed
    (by default the run's seed); a run of the same slate with the same fit seed reuses it."""
    from scrimmage.slates import BATCH

    seed = int(np.random.default_rng().integers(1 << 31)) if seed is None else int(seed)
    season, wk = week or slate_week(players, os.path.join(nflverse_dir, "games.csv"), kickoff_day(players))
    log(f"Scrimmage: the slate is week {wk} of {season} (seed {seed}).")
    slate = slate_ids(players.reset_index(drop=True), season, wk, nflverse_dir)
    skill = (slate["position"] != "DST").to_numpy()
    new = skill & slate["gsis_id"].isna().to_numpy()
    if new.any():
        log("Not on a roster yet, so played as players with no games behind them: "
            + ", ".join(f"{n} ({t})" for n, t in zip(slate.loc[new, "name"], slate.loc[new, "team"])))
        slate.loc[new, "gsis_id"] = [f"slate:{i}" for i in np.flatnonzero(new)]
    out = skill & (slate["mean"].fillna(0.0).to_numpy() <= 0)
    if out.any():
        log("Projected at 0, so out: " + ", ".join(slate.loc[out, "name"]))
    sim = season_sim if season_sim is not None else season_for(season, pbp_dir, nflverse_dir, seed, log)
    scores, games = sim.play(wk, slate, n_sims, seed=seed, log=log, workers=workers or os.cpu_count() or 1,
                             batch=batch or BATCH, out=set(slate.loc[out, "gsis_id"]),
                             plays=PLAYS if plays is None else plays, fit_seed=fit_seed, listed=True)
    scores[out] = 0.0
    unplaced = sim.unplaced & ~out
    drawn_by = np.where(out, "out (projected 0)", "scrimmage")
    if unplaced.any():
        default, _ = simulate_slate(players.reset_index(drop=True), settings, n_sims, seed)
        scores[unplaced] = default[unplaced]
        drawn_by = np.where(unplaced, "default simulator (not in the week's games)", drawn_by)
        log("Not in the week's games, so drawn by the default simulator: "
            + ", ".join(f"{n} ({t})" for n, t in zip(slate.loc[unplaced, "name"], slate.loc[unplaced, "team"])))
    placed = ~out & ~unplaced
    own = scores.mean(axis=1)
    if settings.get("scrimmage_level", "projections") == "projections" and placed.any():
        scores, factor = level_on_projections(scores, slate["mean"].fillna(0.0).to_numpy(), placed)
        log(describe_levels(slate, own, factor, placed))
    lo, hi = 100 * settings["floor_percentile"], 100 * settings["ceiling_percentile"]
    report = slate[["name", "position", "team", "salary", "mean", "floor", "ceiling", "gsis_id"]].assign(
        sim_mean=scores.mean(axis=1), sim_floor=np.percentile(scores, lo, axis=1),
        sim_ceiling=np.percentile(scores, hi, axis=1), sim_p99=np.percentile(scores, 99, axis=1))
    if sim.report is not None:
        report["scrimmage_start"] = sim.report.set_index(slate.index)["start"].where(drawn_by == "scrimmage")
    report["scrimmage_own"] = pd.Series(own, index=slate.index).where(drawn_by == "scrimmage")
    report["drawn_by"] = drawn_by
    return scores, report.round(2), games
