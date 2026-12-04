"""Each quarterback's own link to his pass catchers, measured from his recent starts.

The simulators link a quarterback to his receivers by role: one link for every quarterback
and top receiver. Real quarterbacks differ. Some offences put a big quarterback game
through the passing game; others (a quarterback who scores on the ground, targets spread
over five receivers) produce big quarterback games their receivers barely share.

For each quarterback this measures how his DraftKings points moved with his top pass
catchers' combined points over his last WINDOW starts, then pulls that toward the typical
quarterback by how little the starts can tell. How far real quarterbacks differ beyond
chance is measured from all of them at once, so nothing is set by hand. The result is a
factor on his links to his own wide receivers and tight ends: 1 for a typical quarterback,
below 1 for one whose receivers share less of his big games.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

WINDOW = 40            # a quarterback's most recent starts used
MIN_STARTS = 10        # fewer than this and he is treated as typical
RECENT_SEASONS = 2     # quarterbacks without a start in this many seasons are left out of the league measure
TOP = 3                # pass catchers per game: the team's top three by recent targets
TARGET_HALF_LIFE = 4.0
SPEARMAN_VAR = 1.06    # a rank correlation's Fisher z varies about 1.06 / (n - 3) by chance
MIN_ATTEMPTS = 15      # a start where he threw fewer passes ended early and says little


def starts(games: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    """One row per quarterback start: his points, and the combined points of his team's top
    pass catchers that week, chosen by their targets in earlier games (known before kickoff).
    `games` is player games (gsis_id, t, team, position, dk_points, attempts, targets);
    `schedule` has one row per team per game with qb_id, the quarterback who started."""
    catchers = games[games["position"].isin(["WR", "TE"])].sort_values("t").copy()
    catchers["recent_targets"] = catchers.groupby("gsis_id")["targets"].transform(
        lambda s: s.fillna(0).ewm(halflife=TARGET_HALF_LIFE).mean().shift())
    catchers = catchers.dropna(subset=["recent_targets"])
    rank = catchers.groupby(["t", "team"])["recent_targets"].rank(ascending=False, method="first")
    top = catchers[rank <= TOP].groupby(["t", "team"])["dk_points"].sum().rename("catchers")
    qb = games[games["position"] == "QB"][["gsis_id", "t", "dk_points", "attempts"]]
    s = schedule[["season", "week", "t", "team", "qb_id"]].dropna(subset=["qb_id"])
    s = s.merge(qb, left_on=["qb_id", "t"], right_on=["gsis_id", "t"])
    s = s[s["attempts"].fillna(0) >= MIN_ATTEMPTS].merge(top, left_on=["t", "team"], right_index=True)
    return (s.rename(columns={"dk_points": "qb_points"})[["qb_id", "season", "week", "t", "team", "qb_points", "catchers"]]
            .sort_values("t").reset_index(drop=True))


def factors(qb_starts: pd.DataFrame, t: int) -> dict:
    """Each quarterback's link factor for a slate in week t (season * 100 + week), from his
    starts before t; quarterbacks not listed are typical (factor 1)."""
    past = qb_starts[qb_starts["t"] < t]
    season = t // 100
    ids, z, n = [], [], []
    for qb, g in past.groupby("qb_id", sort=False):
        g = g.tail(WINDOW)
        if len(g) < MIN_STARTS or g["season"].max() < season - RECENT_SEASONS:
            continue
        r = spearmanr(g["qb_points"], g["catchers"]).statistic
        if np.isfinite(r):
            ids.append(qb); z.append(np.arctanh(np.clip(r, -0.95, 0.95))); n.append(len(g))
    if len(ids) < 10:
        return {}
    z, noise = np.array(z), SPEARMAN_VAR / (np.array(n) - 3.0)
    typical = z.mean()
    real_spread = max(z.var() - noise.mean(), 0.0)      # how far quarterbacks differ beyond chance
    weight = real_spread / (real_spread + noise)
    shrunk = typical + weight * (z - typical)
    return dict(zip(ids, np.tanh(shrunk) / np.tanh(typical)))


def apply(m: np.ndarray, game: pd.DataFrame) -> np.ndarray:
    """Scale each quarterback's links to his own wide receivers and tight ends by his
    factor (a qb_link column; missing or NaN means typical)."""
    if "qb_link" not in game:
        return m
    f = game["qb_link"].to_numpy(float)
    pos, team = game["position"].to_numpy(), game["team"].to_numpy()
    m = m.copy()
    for i in np.flatnonzero((pos == "QB") & np.isfinite(f) & (f != 1.0)):
        j = np.flatnonzero((team == team[i]) & np.isin(pos, ["WR", "TE"]))
        m[i, j] *= f[i]
        m[j, i] *= f[i]
    return m


def for_slate(players: pd.DataFrame, nflverse_dir: str = "data/raw/nflverse", log=lambda m: None) -> pd.DataFrame:
    """The slate with each quarterback's link factor (a qb_link column), measured from every
    start in the downloaded nflverse data (scripts/fetch_nflverse.py). Without the data, or
    for a quarterback it cannot match, links stay typical."""
    import glob
    import os

    from .history import load_player_games, load_schedule

    files = sorted(glob.glob(os.path.join(nflverse_dir, "stats_player_week_*.csv")))
    if not files or not os.path.exists(os.path.join(nflverse_dir, "games.csv")):
        log("No nflverse data: every quarterback keeps the typical link to his pass catchers.")
        return players
    latest = int(files[-1][-8:-4])
    seasons = [s for s in range(latest - 3, latest + 1) if os.path.exists(os.path.join(nflverse_dir, f"stats_player_week_{s}.csv"))]
    games = load_player_games(nflverse_dir, seasons)
    qb_starts = starts(games, load_schedule(os.path.join(nflverse_dir, "games.csv"), seasons))
    found = factors(qb_starts, int(qb_starts["t"].max()) + 1)
    roster_path = os.path.join(nflverse_dir, f"roster_weekly_{latest}.csv")
    if "gsis_id" not in players or players["gsis_id"].isna().all():
        if not os.path.exists(roster_path):
            log(f"No roster file {roster_path}: every quarterback keeps the typical link.")
            return players
        from .ids import match_players

        roster = pd.read_csv(roster_path, low_memory=False)
        ids = match_players(players, roster[roster["week"] == roster["week"].max()])["gsis_id"]
    else:
        ids = players["gsis_id"]
    link = ids.map(found).where(players["position"] == "QB")
    qbs = players.assign(qb_link=link)[players["position"] == "QB"].sort_values("mean", ascending=False)
    shown = qbs[qbs["mean"] >= 10]
    log("Each quarterback's link to his pass catchers (1 = typical, from his last "
        f"{WINDOW} starts): " + ", ".join(f"{n.strip()} {v:.2f}" if np.isfinite(v) else f"{n.strip()} typical"
                                          for n, v in zip(shown["name"], shown["qb_link"])))
    return players.assign(qb_link=link)
