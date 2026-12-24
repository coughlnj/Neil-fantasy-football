"""Each lead running back's link to his own quarterback, by how much of his scoring is catches.

The simulators link a quarterback to his lead back by role: one link for every back. Real
backs differ in a way known before kickoff. A back who scores by catching passes shares his
quarterback's big days; one who scores on the ground barely does: his rushing points do not
move with his quarterback's passing points at all (correlation 0.00, 2016-2025), and his big
rushing days come less often when his quarterback has a big passing day (a top-15% rushing
day 10% of the time on the quarterback's top-15% passing days, 17% on his middling ones).
What a back gains on those days he gains through the air.

Over the 5,558 team-games of 2015 to week 15 of 2026, a lead back's link to his quarterback
(the correlation of their scores, each placed among players of the same position with a
similar expectation) was 0.00 + 0.22 x the share of his DraftKings points that came from
catches over his previous twelve games (the slope's standard error 0.08): +0.04 for a back
at 15%, +0.09 for the typical back at 39%, +0.16 for one at 70%. No kind of back has a link
below zero, and none comes near a top receiver's (+0.36).

So each slate's lead backs (the highest-projected back of each team) get their own link:
the role's link plus the fitted slope times how far the back's catch share is from the
typical lead back's. The slope is fitted from every earlier game on hand and shrunk for how
uncertain it is, so nothing is set by hand and a short history changes little.

Tested on 2019-2025 with only earlier games fitted (3,652 team-games): the real links of
backs under 25%, 25-40%, 40-55% and over 55% from catches were +0.02, +0.09, +0.13 and
+0.15. One link for every back simulated +0.09 for all four; these links simulated +0.05,
+0.07, +0.10 and +0.14. The gain in how well the real pairs of scores were predicted is in
the right direction and small (not beyond what chance could give in seven seasons).

All of that is the pair alone, over all games. Beside the quarterback's pass catchers the
back fares worse: when a quarterback and two of his pass catchers all have top-10% days his
lead back has one 3-5.5% of the time, against 10% for a back from another game, and a
quarterback, his two top receivers and his own lead back reach a top-1% combined score
about 0.83 times as often as with an unconnected back (2016-2025). The hybrid's own links
between a lead back and his pass catchers in the upper tail carry part of that (hybrid.py);
this module only moves the back's link to his quarterback.

Scrimmage needs none of this: it plays each back's targets and carries, and across its
simulated slates of 20 and 27 December 2026 its own links rose with catch share the same
way (0.02 + 0.17 x catch share over 38 lead backs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

WINDOW = 12            # a back's most recent games used for his catch share and his expectation
MIN_GAMES = 4          # fewer than this and he is treated as typical
MIN_ATTEMPTS = 15      # a start where the quarterback threw fewer passes ended early and says little
BUCKETS = 10           # players are compared with others of similar expectation, in this many groups
MIN_PAIRS = 400        # fewer earlier team-games than this and every back stays typical


def catch_shares(games: pd.DataFrame) -> pd.DataFrame:
    """Each running back's share of his DraftKings points that came from catches over his last
    WINDOW games: `before` each of his games (known before kickoff) and `after` it.
    `games` is player games (gsis_id, t, position, dk_points, rec_points)."""
    b = games[games["position"] == "RB"].sort_values(["gsis_id", "t"])
    b = b.assign(rec=b["rec_points"].fillna(0).clip(lower=0), pts=b["dk_points"].fillna(0).clip(lower=0))
    g = b.groupby("gsis_id", sort=False)
    total = g["pts"].rolling(WINDOW, min_periods=MIN_GAMES).sum().reset_index(level=0, drop=True)
    rec = g["rec"].rolling(WINDOW, min_periods=MIN_GAMES).sum().reset_index(level=0, drop=True)
    after = (rec / total).where(total > 0).clip(0, 1).reindex(b.index)
    out = b[["gsis_id", "t"]].assign(after=after)
    out["before"] = out.groupby("gsis_id", sort=False)["after"].shift()
    return out.reset_index(drop=True)


def _normal_scores(points: pd.Series, expected: pd.Series) -> np.ndarray:
    """Each score as a normal score among scores of players with a similar expectation."""
    bucket = pd.qcut(expected, BUCKETS, labels=False, duplicates="drop")
    u = points.groupby(bucket).rank(pct=True).clip(0.0005, 0.9995)
    return ndtri(u.to_numpy(float))


def pairs(games: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game: the quarterback who started and the team's lead back (the
    back with the highest expectation going in), their scores as normal scores among players
    of similar expectation (zq, zr), and the back's catch share before the game (share)."""
    g = games.sort_values(["gsis_id", "t"]).copy()
    g["expected"] = g.groupby("gsis_id", sort=False)["dk_points"].transform(
        lambda s: s.shift().rolling(WINDOW, min_periods=MIN_GAMES).mean())
    g = g.dropna(subset=["expected"])
    qb = g[g["position"] == "QB"]
    qb = qb[qb["attempts"].fillna(0) >= MIN_ATTEMPTS].copy()
    rb = g[g["position"] == "RB"]
    rb = rb.loc[rb.groupby(["t", "team"])["expected"].idxmax()].copy()
    if qb.empty or rb.empty:
        return pd.DataFrame(columns=["t", "team", "qb_id", "rb_id", "zq", "zr", "share"])
    qb["zq"] = _normal_scores(qb["dk_points"], qb["expected"])
    rb["zr"] = _normal_scores(rb["dk_points"], rb["expected"])
    shares = catch_shares(games)[["gsis_id", "t", "before"]].rename(columns={"before": "share"})
    rb = rb.merge(shares, on=["gsis_id", "t"], how="left").rename(columns={"gsis_id": "rb_id"})
    s = schedule[["t", "team", "qb_id"]].dropna(subset=["qb_id"])
    out = s.merge(qb[["gsis_id", "t", "zq"]], left_on=["qb_id", "t"], right_on=["gsis_id", "t"])
    out = out.merge(rb[["t", "team", "rb_id", "zr", "share"]], on=["t", "team"])
    return out[["t", "team", "qb_id", "rb_id", "zq", "zr", "share"]].sort_values("t").reset_index(drop=True)


def relation(table: pd.DataFrame, t: int) -> dict | None:
    """How a lead back's link to his quarterback rose with his catch share in the team-games
    before week t (season * 100 + week): the fitted line (intercept, slope, the slope's
    standard error), the slope as used (shrunk toward none by how uncertain it is), and the
    typical lead back's catch share. None with too few games to tell."""
    rows = table[(table["t"] < t) & table["share"].notna()]
    if len(rows) < MIN_PAIRS:
        return None
    x, y = rows["share"].to_numpy(float), (rows["zq"] * rows["zr"]).to_numpy(float)
    design = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    se = float(np.sqrt(np.linalg.inv(design.T @ design)[1, 1] * resid.var(ddof=2)))
    slope = float(beta[1])
    used = slope * max(0.0, 1.0 - (se / slope) ** 2) if slope else 0.0
    return {"intercept": float(beta[0]), "slope": slope, "se": se, "used": used, "typical": float(x.mean()), "games": len(rows)}


def links(table: pd.DataFrame, shares: pd.DataFrame, t: int) -> tuple[dict, dict]:
    """For a slate in week t: each back's catch share from his games before t, and what that
    adds to (or takes from) his link to his own quarterback. Backs not listed are typical."""
    fit = relation(table, t)
    if fit is None:
        return {}, {}
    latest = shares[(shares["t"] < t) & shares["after"].notna()].groupby("gsis_id", sort=False)["after"].last()
    return (fit["used"] * (latest - fit["typical"])).to_dict(), latest.to_dict()


def assign(slate: pd.DataFrame, shift: dict, share: dict) -> pd.DataFrame:
    """The slate with rb_link (the change to the link with his quarterback) and rb_catch_share
    for each team's lead back, its highest-projected running back. Others stay typical."""
    lead = (slate["position"] == "RB") & (slate.groupby(["team", "position"])["mean"].rank(ascending=False, method="first") == 1)
    return slate.assign(rb_link=slate["gsis_id"].map(shift).where(lead), rb_catch_share=slate["gsis_id"].map(share).where(lead))


def apply(m: np.ndarray, game: pd.DataFrame) -> np.ndarray:
    """Add each lead back's own change (an rb_link column; missing or NaN means typical) to
    his link with his team's quarterback, the highest-projected one."""
    if "rb_link" not in game:
        return m
    f = game["rb_link"].to_numpy(float)
    pos, team, mean = game["position"].to_numpy(), game["team"].to_numpy(), game["mean"].to_numpy(float)
    m = m.copy()
    for j in np.flatnonzero((pos == "RB") & np.isfinite(f) & (f != 0.0)):
        qbs = np.flatnonzero((team == team[j]) & (pos == "QB"))
        if len(qbs):
            i = qbs[np.argmax(mean[qbs])]
            m[i, j] = m[j, i] = float(np.clip(m[i, j] + f[j], -0.95, 0.95))
    return m


def for_slate(players: pd.DataFrame, nflverse_dir: str = "data/raw/nflverse", log=lambda m: None) -> pd.DataFrame:
    """The slate with each lead back's link to his quarterback (rb_link, rb_catch_share),
    measured from every game in the downloaded nflverse data (scripts/fetch_nflverse.py).
    Without the data, or for a back it cannot match, links stay typical."""
    import glob
    import os

    from .history import load_player_games, load_schedule

    files = sorted(glob.glob(os.path.join(nflverse_dir, "stats_player_week_*.csv")))
    if not files or not os.path.exists(os.path.join(nflverse_dir, "games.csv")):
        log("No nflverse data: every lead back keeps the typical link to his quarterback.")
        return players
    seasons = [int(f[-8:-4]) for f in files]
    games = load_player_games(nflverse_dir, seasons)
    table = pairs(games, load_schedule(os.path.join(nflverse_dir, "games.csv"), seasons))
    t = int(games["t"].max()) + 1
    fit = relation(table, t)
    if fit is None:
        log("Too few past games to tell lead backs apart: each keeps the typical link to his quarterback.")
        return players
    shift, share = links(table, catch_shares(games), t)
    if "gsis_id" not in players or players["gsis_id"].isna().all():
        roster_path = os.path.join(nflverse_dir, f"roster_weekly_{seasons[-1]}.csv")
        if not os.path.exists(roster_path):
            log(f"No roster file {roster_path}: every lead back keeps the typical link.")
            return players
        from .ids import match_players

        roster = pd.read_csv(roster_path, low_memory=False)
        ids = match_players(players, roster[roster["week"] == roster["week"].max()])["gsis_id"]
        out = assign(players.assign(gsis_id=ids.to_numpy()), shift, share).drop(columns="gsis_id")
    else:
        out = assign(players, shift, share)
    shown = out[out["rb_link"].notna() & (out["mean"] >= 8)].sort_values("rb_link", ascending=False)
    log(f"Each lead back's link to his own quarterback by how much of his scoring is catches (from {fit['games']:,} past "
        f"team-games: {fit['intercept']:+.2f} {fit['slope']:+.2f} x catch share, the slope used at {fit['used']:.2f}; the typical "
        f"lead back, {100 * fit['typical']:.0f}% from catches, is at {fit['intercept'] + fit['slope'] * fit['typical']:+.2f}): "
        + ", ".join(f"{n.strip()} {v:+.2f} ({100 * s:.0f}%)" for n, v, s in zip(shown["name"], shown["rb_link"], shown["rb_catch_share"])))
    return out
