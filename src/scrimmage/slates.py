"""Slates in Scrimmage (phase 4): a week's games played with the players on a slate, from
earlier games only.

A slate is a week's players in ffsim's format: one row each, with gsis_id, position and team
(a team's defence has position DST). `Season` holds what playing the weeks of a season takes,
and for each week uses nothing from that week or after it:

- the game model, fitted on the FIT_SEASONS seasons before, and the map from lines to quality;
- each team's habits from its games before the week: the season so far and, while that is
  fewer than WINDOW weeks, last season's last weeks to make them up (teams.team_style); its head
  coach's fourth-down and two-point habits from all their earlier games with the team;
- the players: each team's active roster for the week (the weekly roster, less those listed Out
  or Doubtful; for a week whose roster isn't out yet, each team's latest) who played in the last
  two seasons, the slate's players, and every active quarterback, the slate's starter throwing
  (on a real slate, which lists backups too, each team's highest-projected). Each has the targets, designed carries and
  dropbacks a game of their earlier games, each game counting half as much every HALF_LIFE games
  back, with PRIOR_GAMES of their position's usual (roles.DEFAULT_USAGE) as games before all of
  them; times their chance of playing (chance_to_play; a quarterback who has not played gets
  nothing: he only takes over). Where the active players at a position are short of what the
  team has given it (a regular out), FILL_IN of the shortfall goes to them, more to those with
  more of the ball, as roles.expected_usage does. Their lifts in each situation come from the
  plays before the week (roles.situational_lifts), and the passer's own sack and scramble rates
  move his team's habits (as roles.passer_shifts does).

`Season.play(week, slate, n)` plays each of the slate's games n times (the week's games with a
slate team in them, with their lines: from the play-by-play once played, else from the
schedule) and returns each slate player's DraftKings points in each game (an array of len(slate)
by n: the players of one game share its draws) and one row per game with each side's simulated
points and the home side's chance of winning, beside the moneyline's. Since the games are played
independently, fewer plays of each can be dealt out into the n slates (`plays`; deal).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from . import models as M
from . import players as P
from . import roles as Ro
from . import teams as T
from . import tendencies as H
from .realdata import latest_rosters, load_events, schedule_games

FIT_SEASONS = 4          # seasons the game model is fitted on: the ones before the season played
WINDOW = 8               # weeks of games a team's habits are measured on, at the least
HALF_LIFE = 4.0          # games: a player's game this many back counts half as much in their usage
USAGE_SEASONS = 2        # earlier seasons a player's usage, lifts and record are taken from
CHUNK = 4                # games played at once, to bound memory
SKILL = ("QB", "RB", "FB", "WR", "TE")
OUT = ("Out", "Doubtful")
# Fitting each slate player's shares to their projection (phase 4 step 2; Season.fit).
FIT_ROUNDS = 4           # rounds of simulated games that move the shares
FIT_SIMS = 500           # plays of each game in a round
FIT_POWER = 0.7          # a round moves a player's shares by their gap to this power
QB_POWER = 0.3           # the starting quarterback's share is only his designed runs
FIT_CLIP = 5.0           # the most a round moves a player's shares, either way
SEED_SHARE = 0.25        # of their position's usual, for a slate player the games give no ball
DST_FLOOR = -4.0         # the fewest DraftKings points a defence can score
TEAM_SD = 0.10           # each team's shared draw on its players' centred points (phase 4 step 3; team_draw)
BATCH = 2500             # plays of each game at once when a week is played in batches (play's batch)
DEAL_PARTS = 10          # runs of slates dealt from plays of their own (deal)


def canon(teams) -> pd.Series:
    """Team codes as the engine names teams (teams.TEAM_ALIASES: LA is LAR, OAK is LV...)."""
    return pd.Series(teams).replace(T.TEAM_ALIASES)


def no_vig(home_ml, away_ml) -> np.ndarray:
    """The home side's chance of winning that the two American moneylines give, with the
    bookmaker's margin taken out (each side's implied chance over their sum)."""
    def implied(ml):
        ml = np.asarray(ml, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):         # both sides are worked out
            return np.where(ml < 0, -ml / (100.0 - ml), 100.0 / (ml + 100.0))
    home, away = implied(home_ml), implied(away_ml)
    return home / (home + away)


def team_draw(points: np.ndarray, teams, positions, rng: np.random.Generator, sd: float = TEAM_SD) -> np.ndarray:
    """points (players by simulated games) with each team's quarterbacks, backs, receivers and tight
    ends times one draw a game that they share (lognormal with sd `sd`, mean 1), each player's then
    scaled back onto their average. Part of a projection's miss is its team's, all its players over
    or under together, which a game's randomness doesn't hold once points are centred on
    projections; defences are left as they are."""
    if sd <= 0:
        return points
    teams = np.asarray(teams)
    skill = np.isin(np.asarray(positions), SKILL)
    out = points.astype(np.float64)
    for team in np.unique(teams[skill]):
        out[skill & (teams == team)] *= np.exp(sd * rng.standard_normal(points.shape[1]) - sd * sd / 2)
    before, after = points.mean(axis=1, dtype=np.float64), out.mean(axis=1)
    out *= np.where(after > 0, before / np.where(after > 0, after, 1.0), 1.0)[:, None]
    return out.astype(points.dtype)


def recent_usage(history: pd.DataFrame, t: int, half_life: float = HALF_LIFE) -> pd.DataFrame:
    """Each player's targets, carries and dropbacks over their games before t (season * 100 +
    week), each game counting half as much every half_life games back: one row per player with
    the weighted sums, the sum of the weights (`weight`), the number of games (`n`) and the
    weight a game before all of them would have (`older`), which their position's usual gets.
    history: one row per game and player, with t, player and the counts."""
    h = history[history["t"] < t].sort_values("t", ascending=False, kind="stable")
    back = h.groupby("player").cumcount().to_numpy()
    w = 0.5 ** (back / half_life)
    cols = Ro.USAGE + ["db"]
    out = h[["player"]].assign(**{c: h[c].to_numpy(float) * w for c in cols}, weight=w, n=1).groupby("player").sum()
    return out.assign(older=0.5 ** (out["n"] / half_life))


def chance_to_play(weeks: pd.DataFrame, t: int, half_life: float = HALF_LIFE) -> pd.Series:
    """Each player's chance of taking a snap when on an active roster and not listed Out or
    Doubtful: the share of such weeks before t in which they did, each week counting half as much
    every half_life such weeks back. weeks: one row per player and such week (with their team
    playing), with t and played (1 or 0)."""
    h = weeks[weeks["t"] < t].sort_values("t", ascending=False, kind="stable")
    w = 0.5 ** (h.groupby("player").cumcount().to_numpy() / half_life)
    who = h["player"].to_numpy()
    return pd.Series(h["played"].to_numpy(float) * w).groupby(who).sum() / pd.Series(w).groupby(who).sum()


def play_chunk(model: M.GameModel, qmap: T.QualityMap, season: int, week: int, keys: list, part: pd.DataFrame,
               style: pd.DataFrame, frame: pd.DataFrame, shifts: dict, n: int, seed: int, start: int):
    """Up to CHUNK of a week's games (`part`, the `start`-th game on) played n times each with
    their players (`frame`), from the seeds Season._play gives them. Returns the slate rows found
    in them (each slate row's (team, player) in `keys`, a defence's player "DST"), those rows'
    points (rows by n), and each game's simulated points summed over the plays: (home points,
    away points, home wins with ties counting half, plays)."""
    index: dict = {}
    for i, key in enumerate(keys):
        index.setdefault(key, []).append(i)
    order = pd.Series(np.arange(len(part)), index=part["game"].to_numpy())
    home = canon(frame["team"]).to_numpy() == canon(part.set_index("game").loc[frame["game"], "home_team"]).to_numpy()
    lifts = [c for c in P.lift_columns("targets") + P.lift_columns("carries") if c in frame]
    rf = pd.DataFrame({"game": frame["game"].map(order).to_numpy(), "side": np.where(home, 0, 1),
                       "player": frame["player"].to_numpy(), "position": frame["position"].to_numpy(),
                       "passer": frame["passer"].to_numpy(bool),
                       **{c: frame[c].to_numpy(float) for c in Ro.USAGE + ["db"] + lifts}})
    rosters = P.Rosters.from_frame(rf, len(part)).repeat(n)
    box = P.Box(rosters, np.random.default_rng([seed, season, week, start]))
    stats, _ = T.replay(model, part, style, reps=n, seed=seed * 1000 + week * 10 + start // CHUNK, qmap=qmap,
                        log_games=False, on_play=box.on_play, on_try=box.on_try, shifts=shifts)
    dk = P.draftkings({k: box.stats[k] for k in P.STATS})
    dst = [P.defence_points(stats, 0), P.defence_points(stats, 1)]
    found: dict = {}
    totals = {}
    for g, row in part.iterrows():
        at = slice(g * n, (g + 1) * n)
        for side, team in ((0, row["home_team"]), (1, row["away_team"])):
            key = canon([team])[0]
            for slot, pid in enumerate(rosters.player[g * n, side]):
                for i in index.get((key, pid), []):
                    found[i] = dk[at, side, slot]
            for i in index.get((key, "DST"), []):
                found[i] = dst[side][at]
        pts = stats["points"][:, at]
        totals[row["game"]] = np.array([pts[0].sum(), pts[1].sum(),
                                        (pts[0] > pts[1]).sum() + 0.5 * (pts[0] == pts[1]).sum(), n], dtype=float)
    rows = np.fromiter(found, dtype=np.int64, count=len(found))
    values = np.array([found[i] for i in rows], dtype=np.float32).reshape(len(rows), n)
    return rows, values, totals


_WORKER: dict = {}       # in a worker process: the season's game model and quality map (play_pool)


def game_rows(slate: pd.DataFrame, games: pd.DataFrame) -> np.ndarray:
    """Each slate row's game: its team's row in `games`, or -1 for a team without one."""
    at = {}
    for i, (home, away) in enumerate(zip(canon(games["home_team"]), canon(games["away_team"]))):
        at[home] = at[away] = i
    return np.array([at.get(team, -1) for team in canon(slate["team"])], dtype=np.int64)


def deal(scores: np.ndarray, game: np.ndarray, n: int, rng: np.random.Generator, parts: int = DEAL_PARTS) -> np.ndarray:
    """n slates from k plays of each game (`scores`: the slate's rows by k; `game`, each row's
    game as game_rows gives it). Each game's plays are dealt out in an order of its own, each
    play to about n / k slates, so a slate's games come from different plays while each game's
    players still share every play. A slate's games are played independently, so the slates
    hold the games as playing them n times would; only slates sharing a play of a game aren't
    independent. The slates are dealt in `parts` runs, each from its own share of the plays,
    so slates far apart share none (ffsim lineups searches for lineups on the last fifth of
    the slates and grades them on the rest). Rows without a game are left at 0."""
    k = scores.shape[1]
    parts = max(1, min(parts, k, n))
    cut_slates, cut_plays = n * np.arange(parts + 1) // parts, k * np.arange(parts + 1) // parts
    out = np.zeros((len(scores), n), dtype=scores.dtype)
    for g in np.unique(game[game >= 0]):
        rows = np.flatnonzero(game == g)
        order = np.empty(n, dtype=np.int64)
        for p in range(parts):
            size, first, m = cut_slates[p + 1] - cut_slates[p], cut_plays[p], cut_plays[p + 1] - cut_plays[p]
            order[cut_slates[p]:cut_slates[p + 1]] = first + np.concatenate(
                [rng.permutation(m) for _ in range(-(-size // m))])[:size]
        out[rows] = scores[rows][:, order]
    return out


def slate_key(slate: pd.DataFrame, out=()) -> str:
    """What a slate's share fit depends on, as a key: its players, teams, positions and
    projections, and the players held out."""
    import hashlib

    cols = [c for c in ("gsis_id", "team", "position", "mean") if c in slate]
    text = slate[cols].to_csv(index=False) + "|" + ",".join(sorted(map(str, out)))
    return hashlib.sha1(text.encode()).hexdigest()


def _start_worker(blob: bytes) -> None:
    import pickle

    _WORKER.update(pickle.loads(blob))


def _play_job(job: tuple):
    return play_chunk(_WORKER["model"], _WORKER["qmap"], *job)


def play_pool(model: M.GameModel, qmap: T.QualityMap, workers: int):
    """Worker processes that play chunks of games (play_chunk), each given the game model and
    quality map once. They are started fresh, not copied from this process, which works the
    same on Linux, macOS and Windows."""
    import multiprocessing
    import pickle
    from concurrent.futures import ProcessPoolExecutor

    blob = pickle.dumps({"model": model, "qmap": qmap}, protocol=pickle.HIGHEST_PROTOCOL)
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker,
                               initargs=(blob,))


class Season:
    """What playing the weeks of one season takes (see the module's docstring)."""

    def __init__(self, season: int, pbp_dir: str = "data/raw/pbp", nflverse_dir: str = "data/raw/nflverse",
                 model: M.GameModel | None = None, qmap: T.QualityMap | None = None, seed: int = 0,
                 fit_seasons: int = FIT_SEASONS, log=lambda msg: None):
        self.fit_rounds, self.fit_sims = FIT_ROUNDS, FIT_SIMS          # the share fit's (fit)
        self.team_sd = TEAM_SD                                          # the team draw's (team_draw)
        self.batch, self.pool, self.unplaced = None, None, None          # play's
        self.fits: dict = {}            # share fits kept for later runs of the same slate (play)
        started = time.time()
        self.season, self.seed = season, seed
        back = max(fit_seasons, USAGE_SEASONS)
        fit_seasons = list(range(season - fit_seasons, season))
        events, games = load_events(pbp_dir, list(range(season - back, season + 1)))
        events = events[events["season_type"] == "REG"].reset_index(drop=True)
        self.games = games[games["season_type"] == "REG"].reset_index(drop=True)
        if model is None:
            earlier = events[events["season"].isin(fit_seasons)].reset_index(drop=True)
            model = M.fit(T.with_line_offsets(earlier, self.games), recent_seasons=fit_seasons[-2:])
            log(f"{season}: game model fitted on {fit_seasons[0]}-{fit_seasons[-1]} ({time.time() - started:.0f}s)")
        self.model = model
        self.qmap = qmap or T.QualityMap(model, seed=seed)
        self.named = H.name_teams(events, self.games)
        self.load_players(pbp_dir, nflverse_dir)
        schedule = pd.read_csv(os.path.join(nflverse_dir, "games.csv"), low_memory=False)
        self.schedule = schedule.set_index("game_id")
        log(f"{season}: ready to play its weeks ({time.time() - started:.0f}s)")

    def load_players(self, pbp_dir: str, nflverse_dir: str) -> None:
        """The players' side: their plays, games, usage, rosters and injury reports, from
        USAGE_SEASONS seasons back (self.games must hold those seasons' games)."""
        season = self.season
        seasons = list(range(season - USAGE_SEASONS, season + 1))
        self.pp = Ro.read_player_plays(pbp_dir, seasons, nflverse_dir)
        self.pp["t"] = self.pp["season"] * 100 + self.pp["week"]
        played = Ro.who_played(nflverse_dir, seasons)
        played = played[played["game"].isin(self.games["game"])]
        self.played = played.assign(t=played["season"] * 100 + played["week"])
        counts = Ro.usage_counts(self.pp)
        self.history = self.played.merge(counts, on=["game", "team", "player"], how="left")
        self.history[Ro.USAGE + ["db"]] = self.history[Ro.USAGE + ["db"]].fillna(0.0)
        rosters, injuries = [], []
        for s in (season - 1, season):
            path = os.path.join(nflverse_dir, f"roster_weekly_{s}.csv")
            if os.path.exists(path):
                rosters.append(pd.read_csv(path, low_memory=False,
                                           usecols=["season", "week", "team", "position", "status", "gsis_id"]))
            path = os.path.join(nflverse_dir, f"injuries_{s}.csv")
            if os.path.exists(path):
                injuries.append(pd.read_csv(path, usecols=["season", "week", "gsis_id", "report_status"]))
        roster = pd.concat(rosters, ignore_index=True)
        self.roster = roster[(roster["status"] == "ACT") & roster["position"].isin(SKILL) & roster["gsis_id"].notna()]
        injuries = pd.concat(injuries, ignore_index=True) if injuries else \
            pd.DataFrame(columns=["season", "week", "gsis_id", "report_status"])
        self.out = injuries[injuries["report_status"].isin(OUT)]
        # Each active, healthy player's weeks with their team playing, and whether they took a snap.
        sides = pd.concat([self.games[["season", "week", f"{side}_team"]].set_axis(["season", "week", "team"], axis=1)
                           for side in ("home", "away")], ignore_index=True)
        sides = sides.assign(key=canon(sides["team"]).to_numpy())[["season", "week", "key"]].drop_duplicates()
        weeks = self.roster.assign(key=canon(self.roster["team"]).to_numpy()).merge(sides, on=["season", "week", "key"])
        listed = self.out[["season", "week", "gsis_id"]].drop_duplicates().assign(listed=True)
        weeks = weeks.merge(listed, on=["season", "week", "gsis_id"], how="left")
        weeks = weeks[weeks["listed"].isna()].drop_duplicates(["season", "week", "gsis_id"])
        snapped = self.played[["season", "week", "player"]].drop_duplicates().assign(played=1.0)
        weeks = weeks.rename(columns={"gsis_id": "player"}).merge(snapped, on=["season", "week", "player"], how="left")
        self.weeks = weeks.assign(played=weeks["played"].fillna(0.0), t=weeks["season"] * 100 + weeks["week"])[
            ["player", "t", "played"]]

    # ------------------------------------------------------------------------------- the week
    def week_games(self, week: int, slate: pd.DataFrame | None = None) -> pd.DataFrame:
        """The week's games with their lines: from the play-by-play once played, else from the
        schedule (a week still to come). With a slate, only the games of its teams."""
        g = self.games[(self.games["season"] == self.season) & (self.games["week"] == week)]
        if g.empty:
            g = schedule_games(self.schedule.reset_index(), self.season, week)
        if slate is not None:
            teams = set(canon(slate["team"]))
            g = g[canon(g["home_team"]).isin(teams).to_numpy() | canon(g["away_team"]).isin(teams).to_numpy()]
        return g.dropna(subset=["spread_line", "total_line"]).reset_index(drop=True)

    def window(self, week: int) -> pd.DataFrame:
        """The real games a week's team habits are measured on: the season's before the week
        and, while those are fewer than WINDOW weeks, last season's last weeks to make them up."""
        n = self.named
        keep = (n["season"] == self.season) & (n["week"] < week)
        short = WINDOW - (week - 1)
        last = n.loc[n["season"] == self.season - 1, "week"]
        if short > 0 and len(last):
            keep |= (n["season"] == self.season - 1) & (n["week"] > last.max() - short)
        return n[keep]

    def style(self, week: int, games: pd.DataFrame) -> pd.DataFrame:
        n = self.named
        before = n[(n["season"] < self.season) | ((n["season"] == self.season) & (n["week"] < week))]
        coaches = T.head_coaches(games) if "home_coach" in games else None
        return T.team_style(self.window(week), self.model, history=before, coaches=coaches, games=self.games,
                            qmap=self.qmap)

    def players(self, week: int, slate: pd.DataFrame | None = None, games: pd.DataFrame | None = None,
                out=()) -> pd.DataFrame:
        """The players of the week's games (see the module's docstring): one row per game, team and
        player, as roles.situational_lifts takes them (lifts adds theirs), with their chance of
        playing (`plays`). Players in `out` (NFL player IDs) are left out, as those listed Out or
        Doubtful are unless the slate has them."""
        t = self.season * 100 + week
        games = self.week_games(week) if games is None else games
        sides = pd.concat([games[["game", "home_team"]].set_axis(["game", "team"], axis=1),
                           games[["game", "away_team"]].set_axis(["game", "team"], axis=1)], ignore_index=True)
        sides["key"] = canon(sides["team"]).to_numpy()
        active = latest_rosters(self.roster[(self.roster["season"] == self.season) & (self.roster["week"] <= week)])
        out_ids = set(self.out.loc[(self.out["season"] == self.season) & (self.out["week"] == week), "gsis_id"])
        out_ids |= set(out)
        active = active[~active["gsis_id"].isin(out_ids)]
        people = active[["gsis_id", "team", "position"]].set_axis(["player", "team", "position"], axis=1)
        starters = set()
        if slate is not None:
            # A slate player listed Out or Doubtful plays all the same (the slate is the later word);
            # one in `out` doesn't.
            s = slate[(slate["position"] != "DST") & ~slate["gsis_id"].isin(set(out))]
            extra = s[~s["gsis_id"].isin(people["player"])][["gsis_id", "team", "position"]]
            people = pd.concat([people, extra.set_axis(["player", "team", "position"], axis=1)], ignore_index=True)
            qbs = s[s["position"] == "QB"]
            if "mean" in qbs:       # a real slate lists backups too: a team's starter is its highest projected
                qbs = qbs.sort_values("mean", ascending=False, kind="stable").drop_duplicates("team")
            starters = set(qbs["gsis_id"])
        people["key"] = canon(people["team"]).to_numpy()
        people = people.merge(sides[["game", "key", "team"]].rename(columns={"team": "code"}), on="key")
        usage = recent_usage(self.history, t)
        people = people.join(usage, on="player")
        seen = people["n"].fillna(0) > 0
        on_slate = people["player"].isin(slate["gsis_id"]) if slate is not None else False
        people = people[seen | on_slate | (people["position"] == "QB")].reset_index(drop=True)
        position = people["position"].replace({"FB": "RB", "HB": "RB"})
        has_games = people["n"].fillna(0).to_numpy() > 0
        prior = np.zeros((len(people), len(Ro.USAGE)))
        for pos, values in Ro.DEFAULT_USAGE.items():
            # a quarterback who has not played gets none: he only takes over
            m = (position == pos).to_numpy() & (has_games | (pos != "QB"))
            prior[m] = np.asarray(values) * Ro.DEFAULT_SCALE.get(pos, 0.25)
        weight = people["weight"].fillna(0.0).to_numpy()
        older = Ro.PRIOR_GAMES * people["older"].fillna(1.0).to_numpy()
        # Usage when they play, times their chance of playing (the starting quarterback plays).
        plays = chance_to_play(self.weeks, t).reindex(people["player"]).fillna(1.0).to_numpy()
        plays = np.where(people["player"].isin(starters).to_numpy(), 1.0, plays)
        frame = pd.DataFrame({"game": people["game"], "season": self.season, "week": week, "team": people["code"],
                              "player": people["player"], "position": position, "snaps": np.nan})
        for i, col in enumerate(Ro.USAGE):
            frame[col] = plays * (people[col].fillna(0.0).to_numpy() + older * prior[:, i]) / (weight + older)
        frame["db"] = people["db"].fillna(0.0).to_numpy() / np.maximum(weight, 1e-9) * (weight > 0)
        frame["plays"] = plays
        frame["games"] = people["n"].fillna(0).astype(int).to_numpy()
        for col in Ro.USAGE:
            frame[col] = frame[col] + self._fill_in(frame, col, t)
        return Ro.assign_roles(frame, starts=frame["player"].isin(starters).to_numpy())

    def _fill_in(self, frame: pd.DataFrame, col: str, t: int) -> np.ndarray:
        """FILL_IN of what each position is short of the team's usual (a game, over its games in
        the habit window), shared by the square root of the players' shares."""
        h = self.history
        h = h[(h["t"] < t) & (h["t"] >= self.window_start(t % 100))]
        h = h.assign(key=canon(h["team"]).to_numpy(), pos=h["position"].replace({"FB": "RB", "HB": "RB"}).to_numpy())
        total = h.groupby(["key", "pos"])[col].sum()
        n_games = h.groupby("key")["game"].nunique()
        usual = total / n_games.reindex(total.index.get_level_values("key")).to_numpy()
        f = frame.reset_index(drop=True)
        group = [f["game"].to_numpy(), f["team"].to_numpy(), f["position"].to_numpy()]
        key = pd.MultiIndex.from_arrays([canon(f["team"]).to_numpy(), f["position"].to_numpy()])
        have = f[col].groupby(group).transform("sum").to_numpy()
        short = np.clip(usual.reindex(key).fillna(0.0).to_numpy() - have, 0.0, None)
        root = pd.Series(np.sqrt(np.clip(f[col].to_numpy(float), 0.0, None)))
        denom = root.groupby(group).transform("sum").to_numpy()
        add = np.where(denom > 0, Ro.FILL_IN * short * root.to_numpy() / np.where(denom > 0, denom, 1.0), 0.0)
        return np.where(f["position"].isin(Ro.FILL_IN_POSITIONS), add, 0.0)

    def window_start(self, week: int) -> int:
        """The first season * 100 + week of a week's habit window (window)."""
        short = WINDOW - (week - 1)
        if short <= 0:
            return self.season * 100 + 1
        last = self.named.loc[self.named["season"] == self.season - 1, "week"]
        if not len(last):
            return self.season * 100 + 1
        return (self.season - 1) * 100 + int(last.max()) - short + 1

    def lifts(self, week: int, frame: pd.DataFrame) -> pd.DataFrame:
        """frame (the week's players) with their lifts in each situation, from the plays before
        the week: each earlier game's players are given their shares as in the players measure."""
        t = self.season * 100 + week
        pp = self.pp[self.pp["t"] < t]
        earlier = self.played[self.played["t"] < t]
        exp = Ro.assign_roles(Ro.expected_usage(earlier.drop(columns="t"), Ro.usage_counts(pp)))
        both = pd.concat([exp, frame], ignore_index=True)
        out = Ro.situational_lifts(pp.drop(columns="t"), both)
        return out.iloc[len(exp):].reset_index(drop=True)

    def shifts(self, week: int, games: pd.DataFrame, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        """How far each game's passer moves his side's sack and scramble habits (log-odds; shape
        (2, games): home and away), as roles.passer_shifts: PASSER_WEIGHT times his own rate over
        his dropbacks before the week less his team's over the habit window, each shrunk toward
        the league's."""
        t = self.season * 100 + week
        pp = self.pp[(self.pp["t"] < t) & self.pp["event"].isin(["pass", "sack", "scramble"])
                     & self.pp["passer"].notna()]
        db = pd.DataFrame({"team": canon(pp["team"]).to_numpy(), "passer": pp["passer"].to_numpy(),
                           "t": pp["t"].to_numpy(), "dropbacks": 1.0, "sack": (pp["event"] == "sack").to_numpy(float),
                           "scramble": (pp["event"] == "scramble").to_numpy(float)})
        cols = ["dropbacks", "sack", "scramble"]
        total = db[cols].sum()
        own = db.groupby("passer")[cols].sum()
        team = db[db["t"] >= self.window_start(week)].groupby("team")[cols].sum()
        who = frame[frame["passer"]].drop_duplicates(["game", "team"])
        who = who.set_index([who["game"], canon(who["team"]).to_numpy()])["player"]
        out = {k: np.zeros((2, len(games))) for k in ("sack", "scramble")}
        for i, side in enumerate(("home_team", "away_team")):
            key = canon(games[side]).to_numpy()
            passer = who.reindex(pd.MultiIndex.from_arrays([games["game"].to_numpy(), key])).to_numpy()
            q, tm = own.reindex(passer).fillna(0.0), team.reindex(key).fillna(0.0)
            for k, shift in out.items():
                league = total[k] / total["dropbacks"]
                prior = 1.0 / (M.ENDING_SD[M.ENDING_HABITS[k]] ** 2 * league * (1.0 - league))
                mine = (q[k] + Ro.PASSER_PRIOR[k] * league) / (q["dropbacks"] + Ro.PASSER_PRIOR[k])
                theirs = (tm[k] + prior * league) / (tm["dropbacks"] + prior)
                shift[i] = Ro.PASSER_WEIGHT * (Ro._logit(mine.to_numpy()) - Ro._logit(theirs.to_numpy()))
        return out

    # ------------------------------------------------------------------------------- playing
    def play(self, week: int, slate: pd.DataFrame, n: int, seed: int = 0, log=lambda msg: None,
             centre: bool | None = None, workers: int = 1, batch: int | None = None, out=(),
             plays: int | None = None, fit_seed: int | None = None):
        """Each slate player's DraftKings points in n plays of each of the slate's games
        (len(slate) by n), and one row per game (see the module's docstring). With centre (by
        default, when the slate has projections: a `mean` column), each slate player's shares are
        first fitted to their projection (fit), their points then centred on it (centre_points)
        and each team's drawn together (team_draw, with self.team_sd); self.report then holds each
        player's projection and simulated averages. With `batch`, the games are played that many
        times at once (bounding memory), each batch with a seed of its own; with `workers` above 1,
        in as many worker processes (play_pool). Players in `out` (NFL player IDs) don't play.
        self.unplaced marks the slate players the week's games don't have (left at 0).

        With `plays` below n, each game is played only that many times and its plays are dealt
        out to the n slates (deal), before the centring and the team draw, which every slate
        draws afresh. The share fit is seeded by fit_seed (by default the run's seed) and kept
        (self.fits): a later run of the same slate with the same fit seed uses it again."""
        started = time.time()
        self.batch = batch
        k = n if not plays or plays >= n else int(plays)
        self.pool = play_pool(self.model, self.qmap, workers) if workers > 1 else None
        try:
            games = self.week_games(week, slate)
            style = self.style(week, games)
            frame = self.lifts(week, self.players(week, slate, games, out=out))
            shifts = self.shifts(week, games, frame)
            log(f"{self.season} week {week}: habits, players and lifts ({time.time() - started:.0f}s)")
            centre = "mean" in slate if centre is None else centre
            self.report = None
            if centre:
                fit_seed = seed if fit_seed is None else int(fit_seed)
                key = (week, slate_key(slate, out), self.fit_rounds, self.fit_sims, fit_seed)
                if key in self.fits:
                    log(f"{self.season} week {week}: shares as fitted for an earlier run (fit seed {fit_seed})")
                else:
                    self.fits[key] = self.fit(week, slate, games, style, frame, shifts, rounds=self.fit_rounds,
                                              n=self.fit_sims, seed=fit_seed)
                    log(f"{self.season} week {week}: shares fitted ({time.time() - started:.0f}s)")
                frame, report = self.fits[key]
                self.report = report.copy()
            scores, rows = self._play(week, slate, games, style, frame, shifts, k, seed, log=log)
        finally:
            if self.pool is not None:
                self.pool.shutdown()
            self.pool = None
        if k < n:
            scores = deal(scores, game_rows(slate, games), n, np.random.default_rng([seed, self.season, week, 4]))
        if centre:
            scores = self.centre_points(scores, slate)
            scores = team_draw(scores, canon(slate["team"]).to_numpy(), slate["position"].to_numpy(),
                               np.random.default_rng([seed, self.season, week, 3]), self.team_sd)
        dealt = f", dealt into {n} slates" if k < n else ""
        log(f"{self.season} week {week}: {len(games)} games played {k} times{dealt} ({time.time() - started:.0f}s)")
        return scores, rows

    def fit(self, week: int, slate: pd.DataFrame, games: pd.DataFrame, style: pd.DataFrame, frame: pd.DataFrame,
            shifts: dict, rounds: int = FIT_ROUNDS, n: int = FIT_SIMS, seed: int = 0):
        """frame with each slate player's targets and designed carries a game scaled toward their
        projection (slate["mean"]), over `rounds` rounds of n plays of each game. A round moves a
        back's, receiver's or tight end's shares by their gap (projection over simulated average)
        over their team's (its backs', receivers' and tight ends' projections over their simulated
        points), to the power FIT_POWER, so a team's points stay where its line puts them and only
        its ball moves between its players; the starting quarterback's designed runs move by
        QB_POWER. What the shares can't close is left to centre_points. A slate player the games
        give no ball starts from SEED_SHARE of their position's usual. Also returns a report: each
        slate player's projection and simulated average before the rounds (`start`)."""
        f = frame.reset_index(drop=True).copy()
        s = slate.reset_index(drop=True)
        fkey = pd.MultiIndex.from_arrays([canon(f["team"]).to_numpy(), f["player"].to_numpy()])
        rows = pd.Series(np.arange(len(f)), index=fkey)
        rows = rows[~rows.index.duplicated()]
        at = rows.reindex(pd.MultiIndex.from_arrays([canon(s["team"]).to_numpy(), s["gsis_id"].to_numpy()]))
        found = at.notna().to_numpy()
        at = at.fillna(-1).to_numpy(int)
        proj = s["mean"].to_numpy(float)
        position = s["position"].replace({"FB": "RB", "HB": "RB"}).to_numpy()
        moves = found & np.isin(position, ("RB", "WR", "TE"))
        starter = found & (position == "QB") & np.where(found, f["passer"].to_numpy(bool)[at], False)
        empty = moves & (proj > 0) & np.where(found, (f["targets"] + f["carries"]).to_numpy()[at] <= 0, False)
        for pos in ("RB", "WR", "TE"):
            m = empty & (position == pos)
            for col, usual in zip(Ro.USAGE, Ro.DEFAULT_USAGE[pos]):
                f.loc[at[m], col] = SEED_SHARE * usual
        team = canon(s["team"]).to_numpy()
        start = None
        for r in range(rounds):
            scores, _ = self._play(week, s, games, style, f, shifts, n, seed=seed * 7919 + 101 + r)
            sim = scores.mean(axis=1)
            start = sim if start is None else start
            own = pd.Series(proj[moves]).groupby(team[moves]).sum() / \
                pd.Series(np.maximum(sim[moves], 0.0)).groupby(team[moves]).sum()
            gap = proj / np.maximum(sim, 0.05) / own.reindex(team).fillna(1.0).to_numpy()
            gap = np.clip(gap, 1.0 / FIT_CLIP, FIT_CLIP)
            both = np.where(moves, gap ** FIT_POWER, 1.0)
            f.loc[at[moves], "targets"] *= both[moves]
            f.loc[at[moves | starter], "carries"] *= np.where(starter, gap ** QB_POWER, both)[moves | starter]
        report = s[[c for c in ("gsis_id", "name", "position", "team", "mean") if c in s]].copy()
        report["start"] = start if start is not None else np.nan
        return f, report

    def centre_points(self, scores: np.ndarray, slate: pd.DataFrame) -> np.ndarray:
        """Each slate player's points centred on their projection (slate["mean"]): a player's
        scaled by their projection over their simulated average; a defence's, which can be
        negative, moved by the difference (and held at DST_FLOOR). A player the games give less
        than a quarter of their projection is scaled by 4 at most. Adds each player's simulated
        average (`own`) and the scale or move to self.report."""
        proj = slate["mean"].to_numpy(float)
        own = scores.mean(axis=1).astype(float)
        dst = (slate["position"] == "DST").to_numpy()
        scale = np.where(dst, 1.0, np.where(own > 0, proj / np.maximum(own, 1e-9), 1.0))
        scale = np.clip(scale, 0.0, 4.0)
        move = np.where(dst, proj - own, 0.0)
        out = scores * scale[:, None].astype(np.float32) + move[:, None].astype(np.float32)
        out[dst] = np.maximum(out[dst], DST_FLOOR)
        if self.report is not None:
            self.report["own"], self.report["scale"], self.report["move"] = own, scale, move
        return out

    def _play(self, week: int, slate: pd.DataFrame, games: pd.DataFrame, style: pd.DataFrame, frame: pd.DataFrame,
              shifts: dict, n: int, seed: int, log=lambda msg: None):
        """The week's games played n times each with these players: each slate player's points
        and the games' rows (play). The games are played CHUNK at a time, n times each, or in
        batches of self.batch plays (each batch with a seed of its own) where n is larger; with
        self.pool, the chunks and batches are played in its worker processes."""
        keys = [(team, "DST" if pos == "DST" else pid)
                for team, pid, pos in zip(canon(slate["team"]), slate["gsis_id"], slate["position"])]
        sizes = [n] if not self.batch or n <= self.batch else [self.batch] * (n // self.batch) + (
            [n % self.batch] if n % self.batch else [])
        jobs = []
        for b, size in enumerate(sizes):
            # The first batch keeps the run's seed, so a run in one batch plays as it always has.
            batch_seed = seed if b == 0 else int(np.random.SeedSequence([seed, b]).generate_state(1)[0])
            for start in range(0, len(games), CHUNK):
                part = games.iloc[start:start + CHUNK].reset_index(drop=True)
                jobs.append((b, start, (self.season, week, keys, part, style, frame[frame["game"].isin(part["game"])],
                                        {k: v[:, start:start + len(part)] for k, v in shifts.items()}, size,
                                        batch_seed, start)))
        if self.pool is not None:
            done = list(self.pool.map(_play_job, [job for _, _, job in jobs]))
        else:
            done = [play_chunk(self.model, self.qmap, *job) for _, _, job in jobs]
        scores = np.full((len(slate), n), np.nan, dtype=np.float32)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        sums: dict = {}
        for (b, start, _), (rows, values, totals) in zip(jobs, done):
            scores[rows, offsets[b]:offsets[b + 1]] = values
            for game, total in totals.items():
                sums[game] = sums.get(game, 0.0) + total
        rows = []
        for _, row in games.iterrows():
            home_pts, away_pts, home_win, plays = sums[row["game"]]
            info = self.schedule.loc[row["game"]] if row["game"] in self.schedule.index else None
            rows.append({"game": row["game"], "season": self.season, "week": week, "home": row["home_team"],
                         "away": row["away_team"], "spread_line": row["spread_line"],
                         "total_line": row["total_line"], "sim_home_pts": float(home_pts / plays),
                         "sim_away_pts": float(away_pts / plays), "sim_home_win": float(home_win / plays),
                         "ml_home_win": float(no_vig(info["home_moneyline"], info["away_moneyline"]))
                         if info is not None else np.nan,
                         "home_score": info["home_score"] if info is not None else np.nan,
                         "away_score": info["away_score"] if info is not None else np.nan})
        self.unplaced = np.isnan(scores[:, 0])
        missing = int(self.unplaced.sum())
        if missing:
            log(f"{self.season} week {week}: {missing} slate players not in the week's games (left at 0)")
            scores[self.unplaced] = 0.0
        return scores, pd.DataFrame(rows)
