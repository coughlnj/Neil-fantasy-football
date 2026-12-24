"""Contest replays: which simulator ranks lineups best by how they really finished (the Scrimmage
plan, phase 7).

For each played week with ETR's projections, every simulator simulates the slate from the
projections at lock, seeing only what was known before the week, as in the walk-forward test
(walkforward.py):
- the default and hybrid simulators with each quarterback's links from their starts before the
  week and team spreads from earlier seasons, the hybrid with its profile fitted on earlier
  seasons;
- Scrimmage from games before the week (scrimmage_engine.py).

Each simulator then grades sets of lineups as `ffsim grade` does, against the weekly run's field
(the four shaken versions of the projected ownership, prizes calibrated to the rake). Each
lineup's real finish then says how well the simulators ranked them. There are two sets:

- "real": a sample of the contest's real lineups, where its final standings are kept, each
  finishing where its real points place it among the other entries. The user's own entries are
  left out, since the simulators picked them;
- "drawn": lineups drawn from the weekly run's field, each finishing where its real points place
  it among another field drawn the same way, scored on the same points. This is a proxy: the
  real field is built otherwise (the plan's phase 6).

`summary` measures each simulator's ranking over the weeks replayed:
- its top fifth and top 2% of lineups by adjusted ROI: how often they finished in the top 1%,
  and their real ROI;
- the log score of its chance of a top-1% finish and of cashing over every lineup, against the
  best constant chance;
- where two simulators disagree: the lineups only one of them rates in its top fifth.
"""
from __future__ import annotations

import glob
import os
import re
import time

import numpy as np
import pandas as pd

from .contest import Contest

ENGINES = ("default", "hybrid", "scrimmage")
SETS = ("real", "drawn")
CUTS = {"top fifth": 0.2, "top 2%": 0.02}


def finish(points: np.ndarray, field: np.ndarray, contest: Contest, in_field: bool = False) -> pd.DataFrame:
    """Each lineup's real finish with `points` among a field scoring `field`: its prize (ties
    sharing the places they cover), whether it finished in the top 1% and whether it cashed.
    A drawn field stands in for the contest's other entries as in roi.evaluate (each lineup
    with k of them ahead finishes in the k-th of len(field) + 1 equal slices of the contest).
    With in_field, the field is the contest's own entries, each lineup one of them, and each
    finishes in its own place."""
    field = np.sort(np.round(np.asarray(field, dtype=float), 2))
    points = np.round(np.asarray(points, dtype=float), 2)
    right = np.searchsorted(field, points, side="right")
    above = len(field) - right
    tied = right - np.searchsorted(field, points, side="left")
    if in_field:
        tied = tied - 1
        scale = (contest.entries - 1) / max(len(field) - 1, 1)
        rank = above * scale + 1
    else:
        scale = (contest.entries - 1) / (len(field) + 1)
        rank = (above + 0.5) * scale + 1
    cum = np.concatenate([[0.0], np.cumsum(contest.payouts)])
    places = np.arange(len(cum), dtype=float)
    first, last = above * scale, (above + tied + 1) * scale
    prize = (np.interp(last, places, cum) - np.interp(first, places, cum)) / (last - first)
    return pd.DataFrame({"prize": prize, "top1": rank <= 0.01 * contest.entries,
                         "cash": rank <= len(contest.payouts)})


def week_of(date: str, schedule_path: str) -> tuple[int, int] | None:
    """The regular-season (season, week) with games on a date (YYYY-MM-DD)."""
    g = pd.read_csv(schedule_path, usecols=["season", "week", "game_type", "gameday"])
    hit = g[(g["game_type"] == "REG") & (g["gameday"] == date)]
    return (int(hit["season"].iloc[0]), int(hit["week"].iloc[0])) if len(hit) else None


def standings_files(folder: str, schedule_path: str) -> dict:
    """The contest standings in `folder` named DATE_CONTESTID.csv (as field-check takes them), by
    the (season, week) with games that day."""
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_\d+\.csv$", os.path.basename(path))
        key = week_of(m.group(1), schedule_path) if m else None
        if key:
            found[key] = path
    return found


def log_score(p: np.ndarray, y: np.ndarray, floor: float) -> float:
    """The average log likelihood of outcomes y (0 or 1) under chances p, each kept within
    [floor, 1 - floor]."""
    p = np.clip(np.asarray(p, dtype=float), floor, 1 - floor)
    y = np.asarray(y, dtype=float)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class Replay:
    """Replays weeks one at a time (run_week), keeping what each needs across weeks: the play-by-
    play and players' games (History), and for each season the team spreads, the hybrid's profile
    and Scrimmage's Season, fitted on what came before."""

    def __init__(self, seasons: list[int], settings: dict, contest: Contest, engines=ENGINES, n_sims: int = 20000,
                 sample: int = 20000, seed: int = 1, nflverse_dir: str = "data/raw/nflverse",
                 pbp_dir: str = "data/raw/pbp", workers: int | None = None, cache_dir: str | None = None, log=print):
        from .history import History
        from .pbp.data import load_pbp
        from .walkforward import FIRST_TRAINING_SEASON

        self.settings, self.contest, self.engines = settings, contest, list(engines)
        self.n_sims, self.sample, self.seed = n_sims, sample, seed
        self.nflverse_dir, self.pbp_dir, self.workers, self.cache_dir, self.log = (
            nflverse_dir, pbp_dir, workers, cache_dir, log)
        first = FIRST_TRAINING_SEASON - 1 if "hybrid" in self.engines else min(seasons) - 4
        plays = load_pbp(pbp_dir, list(range(first, max(seasons) + 1)))
        self.history = History(nflverse_dir, plays, sorted(plays["season"].unique()))
        self.fitted: dict = {}

    def season(self, season: int) -> dict:
        """What the simulators take from before a season: team spreads, the hybrid's profile and
        Scrimmage's Season."""
        if season in self.fitted:
            return self.fitted[season]
        from . import teamspread
        from .walkforward import FIRST_TRAINING_SEASON, past_slates

        out = {"spread": teamspread.from_nflverse(self.nflverse_dir, before_season=season, log=self.log)}
        if "hybrid" in self.engines:
            from .hybrid import fit_profile

            rows = past_slates(self.history, list(range(FIRST_TRAINING_SEASON, season)), self.log)
            out["profile"] = fit_profile(rows, source=f"seasons before {season}")
        if "scrimmage" in self.engines:
            from scrimmage.slates import Season

            out["scrimmage"] = Season(season, self.pbp_dir, self.nflverse_dir, seed=self.seed, log=self.log)
        self.fitted = {season: out}         # one season at a time: a Season holds a lot
        return out

    def draws(self, slate: pd.DataFrame, season: int, week: int) -> dict:
        """Each simulator's points for the slate's players (players by n_sims)."""
        from . import teamspread
        from .simulate import simulate_slate

        fitted, seed, out = self.season(season), self.seed + week, {}
        for engine in self.engines:
            started = time.time()
            if engine == "default":
                scores, _ = simulate_slate(slate, self.settings, self.n_sims, seed=seed)
                out[engine] = teamspread.apply(scores, slate, fitted["spread"])[0]
            elif engine == "hybrid":
                from .hybrid import simulate_hybrid

                scores = simulate_hybrid(slate, fitted["profile"], self.settings, self.n_sims, seed=seed)
                out[engine] = teamspread.apply(scores, slate, fitted["spread"])[0]
            elif engine == "scrimmage":
                from .scrimmage_engine import simulate_scrimmage

                out[engine], _, _ = simulate_scrimmage(slate, self.settings, self.n_sims, seed, self.pbp_dir,
                                                       self.nflverse_dir, week=(season, week), workers=self.workers,
                                                       season_sim=fitted["scrimmage"], log=self.log)
            else:
                raise ValueError(f"unknown engine {engine!r}")
            self.log(f"{season} week {week}: {engine} simulator, {self.n_sims:,} slates ({time.time() - started:.0f}s)")
        return out

    def run_week(self, season: int, week: int, projections: str, standings: str | None = None,
                 entries_dir: str | None = None) -> dict:
        """Replay one week (see the module's docstring). Returns a table for each set of lineups:
        each lineup's players (slate rows), projection, ownership and real points and finish, and
        each simulator's grades (adjusted ROI, ROI, top-1% and cash rates)."""
        from .field import sample_field
        from .fieldcheck import entries_export, contest_id, load_week
        from .grading import grade_lineups
        from .walkforward import real_slate

        real_week = None
        if standings:
            try:
                real_week = load_week(standings, projections, entries_export(entries_dir, contest_id(standings)))
            except ValueError as e:
                self.log(f"{season} week {week}: {e}; replaying drawn lineups only")
        base = real_week.slate if real_week is not None else None
        slate, actual = real_slate(base if base is not None else projections, self.history, season, week,
                                   self.nflverse_dir, qb_links=True, rb_links=True)
        points = actual.fillna(0.0).to_numpy(float)
        if real_week is not None:
            # The contest's own points, where it lists them (every player someone entered).
            listed = real_week.players["points"].to_numpy(float)[: len(slate)]
            points = np.where(np.isnan(listed), points, listed)
        draws = self.draws(slate, season, week)
        size = self.contest.entries - 1
        grade_seed = self.seed * 1000 + week
        sets = {}
        rng = np.random.default_rng([self.seed, season, week])
        if real_week is not None:
            n_slate = len(slate)
            whole = (real_week.real < n_slate).all(axis=1) & ~real_week.entries["mine"].to_numpy()
            rows = np.sort(rng.choice(np.flatnonzero(whole), min(self.sample, int(whole.sum())), replace=False))
            field_points = real_week.entries["points"].to_numpy(float)
            sets["real"] = (real_week.real[rows], finish(field_points[rows], field_points, self.contest,
                                                         in_field=True))
        # The drawn lineups and the field they finish among come from one draw of the weekly run's
        # field: fitting a field to its ownership takes minutes however many lineups it then has.
        both, _ = sample_field(slate, self.settings, self.sample + size, seed=grade_seed + 1)
        drawn, opponents = both[: self.sample], both[self.sample:]
        sets["drawn"] = (drawn, finish(points[drawn].sum(axis=1), points[opponents].sum(axis=1), self.contest))
        tables = {}
        for name, (lineups, real) in sets.items():
            table = pd.DataFrame(np.sort(lineups, axis=1), columns=[f"p{i}" for i in range(lineups.shape[1])])
            table.insert(0, "set", name)
            table.insert(0, "week", week)
            table.insert(0, "season", season)
            table["real_points"] = points[lineups].sum(axis=1).round(2)
            table[["real_prize", "real_top1", "real_cash"]] = real[["prize", "top1", "cash"]].to_numpy()
            for engine, scores in draws.items():
                graded = grade_lineups(lineups, slate, scores, self.contest, self.settings, size, grade_seed,
                                       self.cache_dir, log=lambda m: None)
                if "projection" not in table:
                    table["projection"] = graded.table["projection"].to_numpy()
                    table["ownership"] = graded.table["total_ownership_pct"].to_numpy()
                for col in ("adj_roi_pct", "roi_pct", "top1_pct", "cash_pct"):
                    table[f"{engine}_{col}"] = graded.table[col].to_numpy()
            tables[name] = table
            self.log(f"{season} week {week}: {len(table):,} {name} lineups graded by {', '.join(draws)}")
        return tables


def summary(tables: pd.DataFrame, engines, contest: Contest, n_sims: int) -> dict:
    """How each simulator ranked the replayed lineups (see the module's docstring), by week and
    over the weeks, for each set of lineups. Standard errors over the weeks come from how the
    weeks differ, since lineups in one week win or lose together."""
    fee = contest.entry_fee
    floor = 0.5 / n_sims
    rows = []
    for (season, week, name), part in tables.groupby(["season", "week", "set"], sort=True):
        base = {"season": season, "week": week, "set": name, "lineups": len(part),
                "all: top 1% (%)": 100 * part["real_top1"].mean(),
                "all: ROI (%)": 100 * (part["real_prize"].mean() / fee - 1)}
        const = {k: part[f"real_{k}"].mean() for k in ("top1", "cash")}
        for engine in engines:
            row = dict(base, engine=engine)
            order = part[f"{engine}_adj_roi_pct"].rank(ascending=False, method="first")
            for cut, share in CUTS.items():
                top = part[order <= max(1, round(share * len(part)))]
                row[f"{cut}: top 1% (%)"] = 100 * top["real_top1"].mean()
                row[f"{cut}: ROI (%)"] = 100 * (top["real_prize"].mean() / fee - 1)
            for k, col in (("top1", "top1_pct"), ("cash", "cash_pct")):
                p = part[f"{engine}_{col}"].to_numpy(float) / 100
                y = part[f"real_{k}"].to_numpy(float)
                c = np.full(len(y), const[k])
                row[f"log score gain, {'top 1%' if k == 'top1' else 'cash'} (x1000)"] = 1000 * (
                    log_score(p, y, floor) - log_score(c, y, floor))
                row[f"predicted {'top 1%' if k == 'top1' else 'cash'} (%)"] = 100 * p.mean()
            rows.append(row)
    by_week = pd.DataFrame(rows)
    measures = [c for c in by_week.columns if c not in ("season", "week", "set", "lineups", "engine")]
    overall = []
    for (name, engine), part in by_week.groupby(["set", "engine"], sort=False):
        row = {"set": name, "engine": engine, "weeks": len(part), "lineups": int(part["lineups"].sum())}
        for m in measures:
            row[m] = part[m].mean()
            row[m + " se"] = part[m].std(ddof=1) / np.sqrt(len(part)) if len(part) > 1 else np.nan
        overall.append(row)
    overall = pd.DataFrame(overall)
    # Each simulator against the default, week by week (paired).
    paired = []
    for name, part in by_week.groupby("set", sort=False):
        wide = part.pivot_table(index=["season", "week"], columns="engine", values=measures)
        for engine in engines:
            if engine == engines[0]:
                continue
            row = {"set": name, "engine": f"{engine} - {engines[0]}", "weeks": len(wide)}
            for m in measures:
                d = (wide[(m, engine)] - wide[(m, engines[0])]).dropna()
                row[m] = d.mean()
                row[m + " se"] = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            paired.append(row)
    return {"by_week": by_week, "overall": overall, "paired": pd.DataFrame(paired),
            "disagree": disagreements(tables, engines, fee)}


def disagreements(tables: pd.DataFrame, engines, fee: float) -> pd.DataFrame:
    """For each two simulators, the lineups only one of them rates in its top fifth, over every
    week: how many, their projection and ownership, and how they really finished."""
    rows = []
    for name, part in tables.groupby("set", sort=False):
        top = {}
        for engine in engines:
            rank = part.groupby(["season", "week"])[f"{engine}_adj_roi_pct"].rank(ascending=False, pct=True)
            top[engine] = (rank <= 0.2).to_numpy()
        for i, a in enumerate(engines):
            for b in engines[i + 1:]:
                for only, other in ((a, b), (b, a)):
                    pick = part[top[only] & ~top[other]]
                    rows.append({"set": name, "pair": f"{a} / {b}", "only": only, "lineups": len(pick),
                                 "projection": pick["projection"].mean(), "ownership (%)": pick["ownership"].mean(),
                                 "top 1% (%)": 100 * pick["real_top1"].mean(),
                                 "ROI (%)": 100 * (pick["real_prize"].mean() / fee - 1)})
                both = part[top[a] & top[b]]
                rows.append({"set": name, "pair": f"{a} / {b}", "only": "both", "lineups": len(both),
                             "projection": both["projection"].mean(), "ownership (%)": both["ownership"].mean(),
                             "top 1% (%)": 100 * both["real_top1"].mean(),
                             "ROI (%)": 100 * (both["real_prize"].mean() / fee - 1)})
    return pd.DataFrame(rows)


CURRENT = ("default", "hybrid")     # the weekly run's usual simulators when phase 7's rule was fixed
TOP1 = "log score gain, top 1% (x1000)"
NAMES = {"default": "the default simulator", "hybrid": "the hybrid simulator", "scrimmage": "Scrimmage"}


def week_scores(by_week: pd.DataFrame, column: str = TOP1) -> pd.DataFrame:
    """Each simulator's score by week (rows: season and week; columns: simulators), from
    summary()'s by_week table. A week replayed with both sets of lineups, real and drawn, counts
    once, as their average: its lineups win or lose on the same points."""
    return by_week.groupby(["season", "week", "engine"])[column].mean().unstack("engine")


def clustered(d: pd.Series, groups=None) -> tuple[float, float, int]:
    """The mean of d, its standard error with the rows of one group moving together (by default
    each row its own), and how many groups."""
    d = pd.Series(d).dropna()
    g = pd.Series(np.arange(len(d)) if groups is None else np.asarray(pd.Series(groups).loc[d.index]), index=d.index)
    mean = float(d.mean())
    per = (d - mean).groupby(g).sum()
    k = len(per)
    se = float(np.sqrt(k / (k - 1) * (per ** 2).sum()) / len(d)) if k > 1 else np.nan
    return mean, se, k


def verdict(by_week: pd.DataFrame, players: pd.DataFrame, new: str = "scrimmage", current=CURRENT) -> dict:
    """Phase 7 step 4's rule (the Scrimmage plan), fixed before it was first taken:
    - `new` joins the weekly run's usual simulators if its top-1% log score, averaged over the
      replayed weeks, is no more than one standard error below the better current simulator's,
      and its 99th percentiles score best in the walk-forward (the quantile score);
    - a current simulator leaves the usual run if `new` beats its score by more than two
      standard errors;
    - otherwise `new` stays an option (`ffsim week --engine all`).
    `by_week` is summary()'s table, `players` the walk-forward's (walkforward.score_week, with
    each player's percentiles). Each standard error is of a difference: week by week for the
    replays, and for the walk-forward with a game's players moving together. Returns the scores
    (`table`), the differences (`gaps`), the weeks' scores (`weekly`), whether `new` joins, who
    leaves, and the verdict in words (`lines`)."""
    from .walkforward import quantile_score

    weekly = week_scores(by_week)
    engines = [*current, new]
    missing = [e for e in engines if e not in weekly]
    if missing:
        raise ValueError(f"no replays of {', '.join(missing)}")
    if "q99" not in players or players["q99"].isna().all():
        raise ValueError("the walk-forward kept no percentiles (q99): run it again")
    kept = players.dropna(subset=["q99"])
    kept = kept.assign(qs=quantile_score(kept["q99"], kept["actual"], 0.99))
    wide = kept.pivot_table(index=["season", "week", "game", "gsis_id"], columns="engine", values="qs")
    missing = [e for e in engines if e not in wide]
    if missing:
        raise ValueError(f"no walk-forward of {', '.join(missing)}")
    games = wide.index.to_frame(index=False)[["season", "week", "game"]].astype(str).agg(" ".join, axis=1)
    games.index = wide.index
    score, tops = weekly[engines].mean(), wide[engines].mean()
    table = pd.DataFrame({"top-1% log score (x1000)": score, "replayed weeks": weekly[engines].notna().sum(),
                          "99th percentile's quantile score": tops, "player-games": wide[engines].notna().sum()})
    gaps, rows = {}, []
    for engine in current:
        log_gap = clustered(weekly[new] - weekly[engine])
        top_gap = clustered(wide[new] - wide[engine], games)
        gaps[engine] = log_gap
        rows.append({"against": engine, "log score, new over it": log_gap[0], "se": log_gap[1], "weeks": log_gap[2],
                     "quantile score, new over it": top_gap[0], "quantile se": top_gap[1], "games": top_gap[2]})
    best = max(current, key=lambda e: score[e])
    lead, se, weeks = gaps[best]
    near = bool(lead >= -se)
    best_tops = bool(all(tops[new] < tops[e] for e in current))
    joins = near and best_tops
    leaves = [e for e in current if gaps[e][0] > 2 * gaps[e][1]]
    name = NAMES.get(new, new)
    first = name[0].upper() + name[1:]
    lines = [f"Top-1% log score over {weeks} replayed weeks (x1000, against a constant chance): "
             + ", ".join(f"{NAMES.get(e, e)} {score[e]:+.2f}" for e in engines) + ".",
             f"{first} is {abs(lead):.2f} ± {se:.2f} {'above' if lead >= 0 else 'below'} {NAMES.get(best, best)}, "
             f"the better current one: {'no more' if near else 'more'} than one standard error below it.",
             f"Its 99th percentiles in the walk-forward score {tops[new]:.3f}, against "
             + " and ".join(f"{tops[e]:.3f} for {NAMES.get(e, e)}" for e in current)
             + (": the best." if best_tops else ": not the best."),
             f"So {name} {'joins the usual run' if joins else 'stays an option (ffsim week --engine all)'}."]
    for engine in current:
        d, s, _ = gaps[engine]
        lines.append(f"{NAMES.get(engine, engine)[0].upper() + NAMES.get(engine, engine)[1:]} "
                     f"{'leaves the usual run' if engine in leaves else 'stays'}: {name} "
                     f"{'beats' if d >= 0 else 'trails'} it by {abs(d):.2f} ± {s:.2f}, "
                     f"{abs(d) / s:.1f} standard errors" + (" (more than two)." if engine in leaves else "."))
    return {"table": table, "gaps": pd.DataFrame(rows), "weekly": weekly, "joins": joins, "leaves": leaves,
            "lines": lines}


def run(projections_dir: str, out_dir: str, settings: dict, contest: Contest, engines=ENGINES,
        weeks: list[tuple[int, int]] | None = None, contests_dir: str | None = "data/raw/contests",
        entries_dir: str | None = "data/raw/dkentries", n_sims: int = 20000, sample: int = 20000, seed: int = 1,
        nflverse_dir: str = "data/raw/nflverse", pbp_dir: str = "data/raw/pbp", workers: int | None = None,
        cache_dir: str | None = None, log=print) -> dict:
    """Replay every played week with a projections file in `projections_dir` (or the given weeks),
    writing each week's lineups to out_dir as it goes (weeks already there are skipped), then the
    summary over all of them."""
    from .walkforward import projection_files

    schedule = os.path.join(nflverse_dir, "games.csv")
    files = projection_files(projections_dir, schedule)
    standings = standings_files(contests_dir, schedule) if contests_dir else {}
    os.makedirs(out_dir, exist_ok=True)
    todo = sorted(files) if weeks is None else [w for w in sorted(files) if w in set(weeks)]
    scores = pd.read_csv(schedule, usecols=["season", "week", "game_type", "home_score"])
    played = scores[scores["game_type"] == "REG"].groupby(["season", "week"])["home_score"].apply(
        lambda s: s.notna().all())
    replay = None
    for season, week in todo:
        path = os.path.join(out_dir, f"{season}-{week:02d}.csv.gz")
        if os.path.exists(path):
            continue
        if not played.get((season, week), False):
            log(f"{season} week {week}: not played yet; skipped")
            continue
        if replay is None:
            replay = Replay(sorted({s for s, _ in todo}), settings, contest, engines, n_sims, sample, seed,
                            nflverse_dir, pbp_dir, workers, cache_dir, log)
        started = time.time()
        tables = replay.run_week(season, week, files[(season, week)], standings.get((season, week)), entries_dir)
        pd.concat(tables.values(), ignore_index=True).to_csv(path, index=False)
        log(f"{season} week {week}: replayed in {time.time() - started:.0f}s; {path}")
    done = sorted(glob.glob(os.path.join(out_dir, "*-*.csv.gz")))
    if not done:
        raise SystemExit("No week replayed: none has both a projections file and real points yet.")
    tables = pd.concat([pd.read_csv(p) for p in done], ignore_index=True)
    engines = [e for e in engines if f"{e}_adj_roi_pct" in tables]
    result = summary(tables, engines, contest, n_sims)
    for name, frame in result.items():
        frame.round(4).to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return result
