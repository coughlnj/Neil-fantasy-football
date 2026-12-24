"""Walk-forward test of the simulators on past NFL weeks.

Each past week is rebuilt as a slate from earlier games only (history.py), simulated by
each simulator, and compared with what happened. Three things are measured:

- each player's outcome against his simulated range (how wide, how heavy the tails);
- how pairs of players move together (quarterback and receivers, opponents, defences),
  against how they really moved across hundreds of games;
- stacks (a quarterback and his receivers, with or without a bring-back), whose tails are
  what tournaments pay for.

Results are written per week, so a long run can be stopped and resumed, and summarised
with report().
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from scipy.special import ndtri

from . import qblinks, rblinks, teamspread
from .history import History
from .simulate import simulate_slate

ENGINES = ("default", "pbp", "hybrid", "scrimmage")
FIRST_TRAINING_SEASON = 2017     # the first season with an earlier one to calibrate its projections
# Pairs of roles in one game; a leading "o" means the opposing team.
PAIRS = [("QB", "WR1"), ("QB", "WR2"), ("QB", "TE1"), ("QB", "RB1"), ("WR1", "WR2"), ("WR1", "TE1"),
         ("RB1", "WR1"), ("RB1", "RB2"), ("QB", "DST"), ("RB1", "DST"),
         ("QB", "oQB"), ("QB", "oWR1"), ("WR1", "oWR1"), ("RB1", "oRB1"), ("QB", "oDST"), ("RB1", "oDST"), ("WR1", "oDST"),
         # a back with the other side's passing game
         ("QB", "oRB1"), ("WR1", "oRB1"), ("TE1", "oRB1")]
STACKS = [("QB", "WR1"), ("QB", "WR1", "WR2"), ("QB", "WR1", "TE1"), ("QB", "WR1", "WR2", "TE1"), ("QB", "WR1", "WR2", "WR3"),
          ("QB", "WR1", "oWR1"), ("QB", "WR1", "WR2", "oWR1"),
          # with the quarterback's own lead back: the whole offence has to score
          ("QB", "RB1"), ("QB", "RB1", "WR1"), ("QB", "RB1", "WR1", "WR2"), ("QB", "RB1", "WR1", "TE1"),
          ("QB", "RB1", "WR1", "WR2", "TE1"), ("QB", "RB1", "WR1", "WR2", "WR3"),
          # game stacks as lineups hold them: four to six players from both sides, with or
          # without a back
          ("QB", "WR1", "oRB1"), ("QB", "WR1", "WR2", "oRB1"), ("QB", "WR1", "oWR1", "oRB1"),
          ("QB", "WR1", "WR2", "oWR1", "oWR2"), ("QB", "WR1", "WR2", "TE1", "oWR1"),
          ("QB", "WR1", "WR2", "oWR1", "oRB1"), ("QB", "RB1", "WR1", "WR2", "oWR1"),
          ("QB", "RB1", "WR1", "oWR1", "oRB1"), ("QB", "WR1", "WR2", "TE1", "oWR1", "oRB1"),
          ("QB", "RB1", "WR1", "WR2", "oWR1", "oRB1")]
LEVELS = (0.10, 0.50, 0.90, 0.99)     # the percentiles of each player's range kept and scored


def quantile_score(q: np.ndarray, actual: np.ndarray, level: float) -> np.ndarray:
    """The quantile (pinball) score of a simulated percentile q at `level` against the actual
    value: lower is better, and on average it is lowest at the true percentile. For the 99th,
    a real score above q costs 0.99 a point and one below it 0.01."""
    q, actual = np.asarray(q, dtype=float), np.asarray(actual, dtype=float)
    return np.where(actual >= q, level * (actual - q), (1 - level) * (q - actual))


def roles(slate: pd.DataFrame) -> pd.Series:
    """QB, RB1, RB2, WR1..., TE1, DST: each player's rank by projection within his team and position
    (a real slate's other quarterbacks QB2, QB3...)."""
    rank = slate.groupby(["team", "position"])["mean"].rank(ascending=False, method="first").astype(int)
    first = slate["position"].eq("DST") | (slate["position"].eq("QB") & rank.eq(1))
    return np.where(first, slate["position"], slate["position"] + rank.astype(str))


def crps(samples: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score of each row's samples against its actual value
    (lower is better; in points, like an average miss that also rewards a sharp range)."""
    x = np.sort(samples, axis=1)
    n = x.shape[1]
    weights = (2 * np.arange(1, n + 1) - n - 1) / (n * n)
    return np.abs(x - actual[:, None]).mean(axis=1) - (x * weights).sum(axis=1)


def pit(samples: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Where each actual value falls in its simulated range, 0 to 1 (ties count half)."""
    below = (samples < actual[:, None]).mean(axis=1)
    equal = (samples == actual[:, None]).mean(axis=1)
    return below + 0.5 * equal


def normal_scores(samples: np.ndarray) -> np.ndarray:
    """Each row's samples replaced by their rank on a standard normal scale."""
    n = samples.shape[1]
    ranks = samples.argsort(axis=1).argsort(axis=1)
    return ndtri((ranks + 0.5) / n)


def score_week(slate: pd.DataFrame, actual: pd.Series, scores: np.ndarray, engine: str, season: int, week: int):
    """Rows of results for one simulated week: players, pairs and stacks."""
    role = roles(slate)
    played = actual.notna().to_numpy()
    y = actual.fillna(0).to_numpy(float)
    n = scores.shape[1]
    base = {"engine": engine, "season": season, "week": week}
    p = pit(scores, y)
    extra = [c for c in ("qb_link", "rb_link", "rb_catch_share") if c in slate]
    levels = np.quantile(scores, LEVELS, axis=1)
    players = slate[["gsis_id", "name", "position", "team", "game", "mean", *extra]].assign(
        role=role, actual=y, crps=crps(scores, y), pit=p, sim_mean=scores.mean(axis=1), sim_sd=scores.std(axis=1),
        **{f"q{round(100 * level)}": levels[k] for k, level in enumerate(LEVELS)}, **base)[played]

    z = normal_scores(scores)
    z_actual = ndtri(np.clip(p, 0.5 / n, 1 - 0.5 / n))
    index = {(t, r): i for i, (t, r) in enumerate(zip(slate["team"], role))}
    pairs, stacks = [], []
    for game, part in slate.groupby("game", sort=False):
        teams = list(part["team"].unique())
        if len(teams) != 2:
            continue
        for team, opp in ((teams[0], teams[1]), (teams[1], teams[0])):
            find = lambda r: index.get((opp, r[1:])) if r.startswith("o") else index.get((team, r))
            for a, b in PAIRS:
                i, j = find(a), find(b)
                if i is None or j is None or not (played[i] and played[j]):
                    continue
                pairs.append({**base, "game": game, "team": team, "pair": f"{a}-{b}",
                              "sim_corr": float((z[i] * z[j]).mean()), "z_a": z_actual[i], "z_b": z_actual[j]})
            for stack in STACKS:
                rows = [find(r) for r in stack]
                if any(r is None or not played[r] for r in rows):
                    continue
                total = scores[rows].sum(axis=0)[None, :]
                value = np.array([y[rows].sum()])
                stacks.append({**base, "game": game, "team": team, "stack": "+".join(stack), "actual": float(value[0]),
                               "crps": float(crps(total, value)[0]), "pit": float(pit(total, value)[0])})
    return players, pd.DataFrame(pairs), pd.DataFrame(stacks)


def projection_files(folder: str, schedule_path: str) -> dict:
    """The projections files in `folder` named by their slate's date as `ffsim week` keeps them
    (YYYY-MM-DD_vN.csv), the latest version of each, by the (season, week) with games that day."""
    import glob
    import re

    g = pd.read_csv(schedule_path, usecols=["season", "week", "game_type", "gameday"])
    days = g[g["game_type"] == "REG"].groupby("gameday")[["season", "week"]].first()
    found = {}
    for path in glob.glob(os.path.join(folder, "*_v*.csv")):
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})_v(\d+)\.csv", os.path.basename(path))
        if m and m.group(1) in days.index:
            key = tuple(int(x) for x in days.loc[m.group(1)])
            if key not in found or int(m.group(2)) > found[key][0]:
                found[key] = (int(m.group(2)), path)
    return {key: path for key, (_, path) in found.items()}


def real_slate(path, history: History, season: int, week: int, nflverse_dir: str = "data/raw/nflverse",
               qb_links: bool = False, rb_links: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """A projections file (or its players, already read) as the week's slate (load_projections),
    each player matched to their NFL player ID on the week's roster (scrimmage_engine.slate_ids),
    and what each one who played scored (indexed like the slate; NaN for those who did not play).
    With qb_links, each quarterback's link to his pass catchers from his starts before the week,
    as History.slate gives it; with rb_links, each lead back's link to his quarterback."""
    from .projections import load_projections
    from .scrimmage_engine import slate_ids

    players = load_projections(path) if isinstance(path, str) else path.reset_index(drop=True)
    slate = slate_ids(players, season, week, nflverse_dir)
    t = season * 100 + week
    if qb_links:
        slate["qb_link"] = slate["gsis_id"].map(qblinks.factors(history.qb_starts, t)).where(slate["position"] == "QB")
    if rb_links:
        slate = rblinks.assign(slate, *rblinks.links(history.rb_pairs, history.rb_shares, t))
    return slate, slate["gsis_id"].map(history.points(t))


def past_slates(history: History, seasons: list[int], log=lambda m: None) -> pd.DataFrame:
    """Every week of the given seasons rebuilt as a slate, with what each player scored:
    the rows the hybrid simulator's profile is fitted to."""
    frames = []
    for season in seasons:
        calib = history.calibration(season)
        for week in range(1, 19):
            slate, actual = history.slate(season, week, calib)
            if slate.empty:
                continue
            frames.append(slate.assign(actual=actual.to_numpy(), season=season, week=week,
                                       game=f"{season}-{week:02d} " + slate["game"]))
        log(f"{season}: rebuilt as past slates for fitting.")
    return pd.concat(frames, ignore_index=True)


def run(seasons: list[int], weeks: tuple[int, int], out_dir: str, settings: dict, n_sims: int = 3000,
        nflverse_dir: str = "data/raw/nflverse", pbp_dir: str = "data/raw/pbp", engines=("default", "hybrid"), seed: int = 1,
        qb_links: bool = False, team_spread: bool = False, projections: str | None = None, log=print,
        rb_links: bool = False) -> None:
    """Simulate every week in the range with each engine and write results to out_dir.
    Weeks already in out_dir are skipped. Each test season's simulators see only data from
    before the week being simulated. With qb_links, each quarterback's links to his pass
    catchers are his own (qblinks.py), measured from his starts before the week. With
    team_spread, each team's total in the default and hybrid simulators gets the spread past
    teams showed (teamspread.py), fitted on seasons before the one simulated. The scrimmage
    engine plays each week's games snap by snap (scrimmage.slates), with a game model fitted on
    the seasons before and habits and shares from earlier games, each player's shares fitted to
    their projection and their points the games' plays; it also writes games.csv, each game's
    simulated points and chance of a home win beside the moneyline's, and fit.csv, each slate
    player's projection beside Scrimmage's averages before (`start`) and after (`own`) the fit.
    With projections, a folder of real projections files (projection_files), each week with one
    is played as its slate (real_slate) instead of rebuilt, and weeks without one are skipped; a
    real slate lists who plays (Season.play's `listed`)."""
    from .pbp.data import load_pbp
    from .pbp.models import fit_game_model
    from .pbp.slate import simulate_slate_pbp

    os.makedirs(out_dir, exist_ok=True)
    done_path = os.path.join(out_dir, "weeks_done.csv")
    done = set(map(tuple, pd.read_csv(done_path)[["season", "week"]].to_numpy())) if os.path.exists(done_path) else set()
    first = min(seasons) - 1 - 8          # the play-by-play model learns from up to eight earlier seasons
    earliest = min(seasons) - 4 if "hybrid" not in engines else min(FIRST_TRAINING_SEASON - 1, min(seasons) - 4)
    plays = load_pbp(pbp_dir, list(range(min(first, earliest), max(seasons) + 1)))
    available = sorted(plays["season"].unique())
    history = History(nflverse_dir, plays, [s for s in available if s >= earliest])
    files = projection_files(projections, os.path.join(nflverse_dir, "games.csv")) if projections else None
    training = None
    if "hybrid" in engines:
        from .hybrid import fit_profile
        training = past_slates(history, list(range(FIRST_TRAINING_SEASON, max(seasons))), log)
    for season in seasons:
        calib = history.calibration(season)
        log(f"{season}: projections follow the implied total with elasticity {calib['elasticity']:.1f}, "
            f"level {calib['level']:.2f}.")
        model, profile, season_sim = None, None, None
        spread = teamspread.from_nflverse(nflverse_dir, before_season=season, log=log) if team_spread else None
        if "scrimmage" in engines:
            from scrimmage.slates import Season
            season_sim = Season(season, pbp_dir, nflverse_dir, seed=seed, log=log)
        if training is not None:
            profile = fit_profile(training[training["season"] < season], source=f"seasons before {season}")
            log(f"{season}: hybrid profile fitted on {training[training['season'] < season]['game'].nunique()} earlier games.")
        for week in range(weeks[0], weeks[1] + 1):
            if (season, week) in done or (files is not None and (season, week) not in files):
                continue
            started = time.time()
            if files is not None:
                slate, actual = real_slate(files[(season, week)], history, season, week, nflverse_dir, qb_links, rb_links)
                log(f"{season} week {week}: {files[(season, week)]}")
            else:
                slate, actual = history.slate(season, week, calib, qb_links=qb_links, rb_links=rb_links)
            if slate.empty:
                continue
            results = {}
            if "default" in engines:
                scores, _ = simulate_slate(slate, settings, n_sims, seed=seed + week)
                results["default"] = teamspread.apply(scores, slate, spread)[0]
            if "hybrid" in engines:
                from .hybrid import simulate_hybrid
                results["hybrid"] = teamspread.apply(simulate_hybrid(slate, profile, settings, n_sims, seed=seed + week), slate, spread)[0]
            if "pbp" in engines:
                if model is None:
                    model = fit_game_model(plays[plays["season"] < season])
                before = plays[(plays["season"] < season) | ((plays["season"] == season) & (plays["week"] < week))]
                scores, _ = simulate_slate_pbp(slate, before, settings, n_sims, seed=seed + week, model=model)
                results["pbp"] = scores
            if season_sim is not None:
                results["scrimmage"], games = season_sim.play(week, slate, n_sims, seed=seed + week,
                                                              listed=files is not None)
                path = os.path.join(out_dir, "games.csv")
                games.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                if season_sim.report is not None:
                    fit = season_sim.report.assign(season=season, week=week, actual=actual.to_numpy())
                    path = os.path.join(out_dir, "fit.csv")
                    fit.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            for engine, scores in results.items():
                for name, frame in zip(("players", "pairs", "stacks"), score_week(slate, actual, scores, engine, season, week)):
                    path = os.path.join(out_dir, f"{name}.csv")
                    frame.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            pd.DataFrame([{"season": season, "week": week}]).to_csv(done_path, mode="a", header=not os.path.exists(done_path), index=False)
            log(f"{season} week {week}: {len(slate)} players, {int(actual.notna().sum())} played, "
                f"{time.time() - started:.0f}s")


def report(out_dirs) -> dict:
    """Summaries of a walk-forward run (one or more output folders), one table per question."""
    out_dirs = [out_dirs] if isinstance(out_dirs, str) else list(out_dirs)
    read = lambda name: pd.concat([pd.read_csv(os.path.join(d, f"{name}.csv")) for d in out_dirs
                                   if os.path.exists(os.path.join(d, f"{name}.csv"))], ignore_index=True)
    players, pairs, stacks = read("players"), read("pairs"), read("stacks")

    def coverage(frame: pd.DataFrame) -> pd.Series:
        q = frame["pit"]
        out = {"n": len(frame), "crps": frame["crps"].mean(),
               "below 10th %": 100 * (q < 0.10).mean(), "below median %": 100 * (q < 0.50).mean(),
               "above 90th %": 100 * (q > 0.90).mean(), "above 99th %": 100 * (q > 0.99).mean()}
        for level in LEVELS:        # the players' own percentiles, kept since phase 7 step 4
            column = f"q{round(100 * level)}"
            kept = frame[column].notna() if column in frame else None
            if kept is not None and kept.any():
                out[f"quantile score {column}"] = quantile_score(frame.loc[kept, column], frame.loc[kept, "actual"],
                                                                 level).mean()
        return pd.Series(out)

    by_position = players.groupby(["position", "engine"]).apply(coverage).unstack("engine")
    overall = players.groupby("engine").apply(coverage)

    def together(frame: pd.DataFrame) -> pd.Series:
        n = len(frame)
        actual = float(np.corrcoef(frame["z_a"], frame["z_b"])[0, 1]) if n > 2 else np.nan
        return pd.Series({"games": n, "simulated": frame["sim_corr"].mean(), "actual": actual,
                          "actual ± (2 se)": 2 * (1 - actual ** 2) / np.sqrt(max(n - 3, 1))})

    order = {f"{a}-{b}": i for i, (a, b) in enumerate(PAIRS)}
    corr = pairs.groupby(["pair", "engine"]).apply(together).unstack("engine")
    corr = corr.iloc[np.argsort([order.get(p, 99) for p in corr.index])]
    stack = stacks.groupby(["stack", "engine"]).apply(coverage).unstack("engine")
    out = {"overall": overall, "by_position": by_position, "pairs": corr, "stacks": stack}
    games = [os.path.join(d, "games.csv") for d in out_dirs if os.path.exists(os.path.join(d, "games.csv"))]
    if games:
        out["games"] = moneyline_check(pd.concat([pd.read_csv(p) for p in games], ignore_index=True))
    return out


def moneyline_check(games: pd.DataFrame) -> pd.DataFrame:
    """Scrimmage's chance of a home win against the moneyline's (the bookmaker's margin taken
    out), by the moneyline's chance: how many games, the two chances, how often the home side
    won (a tie counts half), and each side's points over what the line implied."""
    g = games.dropna(subset=["ml_home_win", "home_score"])
    won = (g["home_score"] > g["away_score"]) + 0.5 * (g["home_score"] == g["away_score"])
    edges = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
    band = pd.cut(g["ml_home_win"], edges, include_lowest=True)
    implied_home = g["total_line"] / 2 + g["spread_line"] / 2
    implied_away = g["total_line"] / 2 - g["spread_line"] / 2

    def row(part: pd.DataFrame) -> pd.Series:
        i = part.index
        return pd.Series({"games": len(part), "moneyline": part["ml_home_win"].mean(),
                          "simulated": part["sim_home_win"].mean(), "home won": won[i].mean(),
                          "sim home pts over line": (part["sim_home_pts"] - implied_home[i]).mean(),
                          "sim away pts over line": (part["sim_away_pts"] - implied_away[i]).mean(),
                          "brier, moneyline": ((part["ml_home_win"] - won[i]) ** 2).mean(),
                          "brier, simulated": ((part["sim_home_win"] - won[i]) ** 2).mean()})

    table = g.groupby(band, observed=True).apply(row)
    table.loc["all"] = row(g)
    return table
