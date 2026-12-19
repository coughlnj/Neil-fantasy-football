"""How players' points move together, and how far a team's can go: phase 8's measure
(docs/simulator_plan.md), the tables `python -m scrimmage players` prints beside its roles and
pairs. Each compares real games with the same games replayed with their players, over one
seed or more:

- passing_table: a team's passing, game by game, and how much of its swing from game to game
  within the team's season is beyond what chance gives;
- quarterback_table: the quarterback's points, their spread and both tails;
- plays_table: plays in a game, 2021-24 and 2025-26 apart;
- links_table: how each role's points go with its team's passing and with the other side's;
- line_table: points by the line, and the defences facing each band.

A real figure comes with its standard error, from resampling games (team-seasons for the
passing table, whose figures are measured within each team's season). A simulated figure is
the average of its seeds' figures, with that average's standard error (none for one seed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .benchmark import RUSH_OR_PASS, team_points

DROPBACKS = ["pass", "sack", "scramble"]
ERAS = {"2021-24": (2021, 2024), "2025-26": (2025, 2026), "all": (0, 9999)}
BANDS = [-np.inf, 16, 19, 22, 25, 28, 31, np.inf]
BAND_NAMES = ["16 or fewer", "16-19", "19-22", "22-25", "25-28", "28-31", "over 31"]
LINK_ROLES = ["QB", "RB1", "WR1", "WR2", "TE1", "DST"]
# Each role's points against these columns of its team-game; opp_ is the other side's offence.
LINKS = {"own dropbacks": "dropbacks", "own yards a pass": "yards_a_pass", "own points": "points",
         "other side's dropbacks": "opp_dropbacks", "other side's points": "opp_points"}
COUNTS = [("dropbacks", "dropbacks"), ("attempts", "attempts"), ("targets", "targets"),
          ("completions", "completions"), ("passing yards", "pass_yards"), ("sacks", "sacks"),
          ("interceptions", "interceptions")]
# (label, numerator, denominator, kind). Yards a pass is completions' yards over attempts, its
# chance spread that of single passes about the team-season's average; the others are shares.
RATES = [("yards a pass", "pass_yards", "attempts", "yards"),
         ("completion rate", "completions", "attempts", "share"),
         ("interception rate", "interceptions", "attempts", "share"),
         ("sack rate", "sacks", "dropbacks", "share")]


# ---------------------------------------------------------------------------------- team-games
def team_games(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per team and game of an event log, real or simulated (games named '<game>#<rep>'),
    for the games `games` has a line for: the game, its real id (`base`), season and week, the
    team and its opponent, whether at home, and the points the line implied for each; the team's
    rush and pass plays in regulation (`plays`) and in all (`plays_all`), dropbacks, attempts,
    targets, completions, passing yards (completions' own yards) and their squares over the
    attempts (`pass_sq`), sacks, interceptions, first downs, yards a pass and points; the other
    side's dropbacks, plays (in all) and points; and whether the game went to overtime."""
    e = log
    ev = e["event"].to_numpy()
    yards = e["yards"].to_numpy(float)
    if "own_yards" in e:            # simulated: the play's own yards, as the official play-by-play counts them
        own = e["own_yards"].to_numpy(float)
        yards = np.where(np.isfinite(own), own, yards)
    is_pass = ev == "pass"
    complete = is_pass & (e["complete"].to_numpy(float) == 1)
    gained = np.where(complete, np.nan_to_num(yards), 0.0)
    if "target" in e:               # real: a pass with a receiver named
        target = is_pass & (e["target"].fillna(0).to_numpy(float) == 1)
    elif "receiver" in e:           # simulated: a pass the player layer gave a receiver
        target = is_pass & e["receiver"].notna().to_numpy()
    else:
        target = np.full(len(e), np.nan)
    scrim = np.isin(ev, RUSH_OR_PASS)
    part = pd.DataFrame({
        "game": e["game"].to_numpy(), "side": e["home_off"].to_numpy(int),
        "plays": scrim & (e["qtr"].to_numpy() <= 4), "plays_all": scrim, "dropbacks": np.isin(ev, DROPBACKS),
        "attempts": is_pass, "targets": target, "completions": complete, "pass_yards": gained,
        "pass_sq": gained ** 2, "sacks": ev == "sack",
        "interceptions": is_pass & (e["interception"].to_numpy(float) == 1),
        "first_downs": scrim & (e["first_down"].to_numpy(float) == 1)})
    stats = [c for c in part if c not in ("game", "side")]
    sums = part.groupby(["game", "side"])[stats].sum().unstack("side", fill_value=0)
    index = sums.index.to_numpy()
    base = pd.Series(index).astype(str).str.split("#").str[0].to_numpy()
    lines = games.dropna(subset=["spread_line", "total_line"]).drop_duplicates("game").set_index("game")
    kept = np.isin(base, lines.index)
    sums, index, base = sums[kept], index[kept], base[kept]
    g = lines.loc[base]
    total, spread = g["total_line"].to_numpy(float), g["spread_line"].to_numpy(float)
    implied = {"home": total / 2 + spread / 2, "away": total / 2 - spread / 2}
    points = team_points(e).reindex(index)
    overtime = (e.groupby("game")["qtr"].max().reindex(index) >= 5).to_numpy()
    rows = []
    for side, me, other in ((1, "home", "away"), (0, "away", "home")):
        r = pd.DataFrame({"game": index, "base": base, "season": g["season"].to_numpy(), "week": g["week"].to_numpy(),
                          "team": g[f"{me}_team"].to_numpy(), "opp": g[f"{other}_team"].to_numpy(), "home": side,
                          "implied": implied[me], "opp_implied": implied[other]})
        for c in stats:
            r[c] = sums[(c, side)].to_numpy(float)
        r["points"] = points[me].to_numpy(float)
        r["opp_points"] = points[other].to_numpy(float)
        r["opp_dropbacks"] = sums[("dropbacks", 1 - side)].to_numpy(float)
        r["opp_plays_all"] = sums[("plays_all", 1 - side)].to_numpy(float)
        r["overtime"] = overtime
        rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out["yards_a_pass"] = out["pass_yards"] / out["attempts"].where(out["attempts"] > 0)
    return out


def per_game(tg: pd.DataFrame) -> pd.DataFrame:
    """team_games as one row per game: the home side's columns with _h, the away side's with _a."""
    h = tg[tg["home"] == 1].set_index("game")
    a = tg[tg["home"] == 0].set_index("game").reindex(h.index)
    cols = ["plays", "plays_all", "first_downs", "points"]
    out = pd.DataFrame({"base": h["base"], "season": h["season"], "overtime": h["overtime"]})
    for c in cols:
        out[f"{c}_h"], out[f"{c}_a"] = h[c], a[c]
    return out.reset_index()


def pool_seeds(sims: list) -> pd.DataFrame:
    """Several seeds' replays (roles.replay_players) as one frame, each seed's games named apart
    ('<game>#<rep>@<k>') so that no two replays share a name."""
    if len(sims) == 1:
        return sims[0]
    return pd.concat([s.assign(game=s["game"].astype(str) + f"@{k}") for k, s in enumerate(sims)], ignore_index=True)


# ---------------------------------------------------------------------------------- figures
def _mean(x, w) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    return float(np.sum(w[ok] * x[ok]) / np.sum(w[ok])) if ok.any() else np.nan


def _sd(x, w) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return np.nan
    m = np.sum(w[ok] * x[ok]) / np.sum(w[ok])
    return float(np.sqrt(np.sum(w[ok] * (x[ok] - m) ** 2) / np.sum(w[ok])))


def _corr(x, y, w) -> float:
    x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    if ok.sum() < 3:
        return np.nan
    x, y, w = x[ok], y[ok], w[ok]
    dx, dy = x - np.average(x, weights=w), y - np.average(y, weights=w)
    den = np.sqrt(np.average(dx ** 2, weights=w) * np.average(dy ** 2, weights=w))
    return float(np.average(dx * dy, weights=w) / den) if den > 0 else np.nan


def _quantile(x, w, q: float) -> float:
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return np.nan
    order = np.argsort(x[ok], kind="stable")
    xs, cw = x[ok][order], np.cumsum(w[ok][order])
    return float(xs[min(np.searchsorted(cw, q * cw[-1]), len(xs) - 1)])


def _groups(x, group, w):
    """Per group (integer codes): its rows with x finite, their sum of squares about the group's
    own mean, and the group's weight (w is the same for all a group's rows)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x)
    g, x, w = group[ok], x[ok], w[ok]
    size = int(group.max()) + 1 if len(group) else 0
    n = np.bincount(g, minlength=size).astype(float)
    mean = np.bincount(g, weights=x, minlength=size) / np.maximum(n, 1)
    ss = np.bincount(g, weights=(x - mean[g]) ** 2, minlength=size)
    weight = np.bincount(g, weights=w, minlength=size) / np.maximum(n, 1)
    return n, ss, weight


def _within(x, group, w) -> float:
    """The pooled variance of x about each group's own mean: the groups' sums of squares over
    their rows less one, each group weighted by w."""
    n, ss, weight = _groups(x, group, w)
    den = np.sum(weight * np.maximum(n - 1, 0))
    return float(np.sum(weight * ss) / den) if den > 0 else np.nan


def _pooled(v, group, w) -> float:
    """The average of v as _within pools its groups: each group's mean of v weighted by w times
    its rows less one. With v each row's sampling variance, it is what _within comes to when the
    rows of a group differ by chance alone."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    ok = np.isfinite(v)
    size = int(group.max()) + 1 if len(group) else 0
    n = np.bincount(group[ok], minlength=size).astype(float)
    mean = np.bincount(group[ok], weights=v[ok], minlength=size) / np.maximum(n, 1)
    weight = np.bincount(group[ok], weights=w[ok], minlength=size) / np.maximum(n, 1)
    den = np.sum(weight * np.maximum(n - 1, 0))
    return float(np.sum(weight * np.maximum(n - 1, 0) * mean) / den) if den > 0 else np.nan


def compare(real: pd.DataFrame, sims: list, figures, unit: str, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """figures(frame, w) gives a Series of figures with each row weighted by w. Real: the figures
    with every row once, and their sd over `boot` resamples of real[unit] (each unit drawn's rows
    weighted by how often it was drawn), the standard error. Simulated: each seed's figures, their
    mean, and its standard error over the seeds."""
    figure = figures(real, np.ones(len(real)))
    codes, units = pd.factorize(real[unit])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        counts = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)).astype(float)
        draws.append(figures(real, counts[codes]))
    each = pd.concat([figures(s, np.ones(len(s))) for s in sims], axis=1)
    k = each.shape[1]
    se = each.std(axis=1, ddof=1) / np.sqrt(k) if k > 1 else pd.Series(np.nan, index=each.index)
    real_se = pd.concat(draws, axis=1).std(axis=1) if draws else pd.Series(np.nan, index=figure.index)
    return pd.DataFrame({"real": figure, "real se": real_se, "sim": each.mean(axis=1), "sim se": se})


def _team_season(tg: pd.DataFrame) -> np.ndarray:
    return pd.factorize(tg["team"].astype(str) + " " + tg["season"].astype(str))[0]


def _passing(tg: pd.DataFrame, w: np.ndarray) -> pd.Series:
    ts = _team_season(tg)
    out = {}
    for label, col in COUNTS:
        x = tg[col].to_numpy(float)
        out[(label, "a game")] = _mean(x, w)
        out[(label, "sd")] = _sd(x, w)
        out[(label, "sd within a team's season")] = np.sqrt(_within(x, ts, w))
    for label, num, den, kind in RATES:
        a, b = tg[num].to_numpy(float), tg[den].to_numpy(float)
        ok = b > 0
        rate = np.where(ok, a / np.where(ok, b, 1.0), np.nan)
        size = int(ts.max()) + 1
        sa, sb = np.bincount(ts, weights=a, minlength=size), np.bincount(ts, weights=b, minlength=size)
        p = sa / np.maximum(sb, 1.0)
        if kind == "yards":         # the spread of one pass's yards about the team-season's average
            one = np.bincount(ts, weights=tg["pass_sq"].to_numpy(float), minlength=size) / np.maximum(sb, 1.0) - p ** 2
        else:
            one = p * (1.0 - p)
        chance = np.where(ok, one[ts] / np.where(ok, b, 1.0), np.nan)
        within, luck = _within(rate, ts, w), _pooled(chance, ts, w)
        out[(label, "over all games")] = np.sum(w * a) / np.sum(w * b)
        out[(label, "sd within a team's season")] = np.sqrt(within)
        out[(label, "of which chance")] = np.sqrt(luck)
        out[(label, "sd beyond chance")] = np.sqrt(max(within - luck, 0.0))
    return pd.Series(out)


def _quarterback(r: pd.DataFrame, w: np.ndarray) -> pd.Series:
    x = r["dk"].to_numpy(float)
    return pd.Series({"mean": _mean(x, w), "sd": _sd(x, w), "10th percentile": _quantile(x, w, 0.10),
                      "90th percentile": _quantile(x, w, 0.90), "99th percentile": _quantile(x, w, 0.99),
                      "under 5 points (%)": 100 * _mean(x < 5, w), "30 or more (%)": 100 * _mean(x >= 30, w)})


def _plays(g: pd.DataFrame, w: np.ndarray) -> pd.Series:
    out = {}
    season = g["season"].to_numpy()
    reg = (g["plays_h"] + g["plays_a"]).to_numpy(float)
    total = (g["plays_all_h"] + g["plays_all_a"]).to_numpy(float)
    diff = (g["plays_all_h"] - g["plays_all_a"]).to_numpy(float)
    for era, (lo, hi) in ERAS.items():
        ww = w * ((season >= lo) & (season <= hi))
        out[(era, "rush and pass plays a team, regulation")] = _mean(reg, ww) / 2
        out[(era, "a game, regulation")] = _mean(reg, ww)
        out[(era, "a game, overtime included: sd")] = _sd(total, ww)
        out[(era, "one team's less the other's: sd")] = _sd(diff, ww)
        out[(era, "the two teams' plays (correlation)")] = _corr(g["plays_all_h"], g["plays_all_a"], ww)
        out[(era, "the two teams' first downs (correlation)")] = _corr(g["first_downs_h"], g["first_downs_a"], ww)
        out[(era, "overtime (%)")] = 100 * _mean(g["overtime"].astype(float), ww)
    return pd.Series(out)


def _links(j: pd.DataFrame, w: np.ndarray) -> pd.Series:
    out = {}
    dk = j["dk"].to_numpy(float)
    role = j["role"].to_numpy()
    for r in LINK_ROLES:
        ww = w * (role == r)
        for label, col in LINKS.items():
            out[(r, label)] = _corr(dk, j[col].to_numpy(float), ww)
    return pd.Series(out)


def _lines(t: pd.DataFrame, w: np.ndarray) -> pd.Series:
    out = {}
    band = pd.cut(t["implied"], BANDS, labels=BAND_NAMES).to_numpy()
    over = (t["points"] - t["implied"]).to_numpy(float)
    facing = t["facing_dst"].to_numpy(float)
    low = (t["points"] <= 10).to_numpy(float)
    for name in BAND_NAMES:
        ww = w * (band == name)
        out[(name, "implied")] = _mean(t["implied"].to_numpy(float), ww)
        out[(name, "points over the line")] = _mean(over, ww)
        out[(name, "10 points or fewer (%)")] = 100 * _mean(low, ww)
        out[(name, "the defence facing them: points")] = _mean(facing, ww)
    return pd.Series(out)


# ---------------------------------------------------------------------------------- tables
def passing_table(real_tg: pd.DataFrame, sim_tgs: list, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """A team's passing, game by game (rows: what, and how): each count's average a game, its sd
    and its sd within each team's season; each rate's pooled level, its sd within each team's
    season, the part of that spread chance gives (each game's attempts or dropbacks drawn at the
    team-season's own rate, and yards a pass from the spread of its single passes), and the sd
    beyond it. Real standard errors from team-seasons resampled."""
    real = real_tg.assign(team_season=_team_season(real_tg))
    return compare(real, sim_tgs, _passing, "team_season", boot, seed)


def quarterback_table(real_roles: pd.DataFrame, sim_roles: list, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """The quarterback's DraftKings points: mean, sd, 10th, 90th and 99th percentiles, and how
    often under 5 and 30 or more. Real standard errors from games resampled."""
    pick = [r[r["role"] == "QB"] for r in [real_roles, *sim_roles]]
    pick = [r.assign(base=r["game"].astype(str).str.split("#").str[0]) for r in pick]
    return compare(pick[0], pick[1:], _quarterback, "base", boot, seed)


def plays_table(real_tg: pd.DataFrame, sim_tgs: list, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Plays in a game, 2021-24, 2025-26 and all (rows: era, figure): a team's rush and pass
    plays in regulation and the game's; the spread of the game's total and of one team's less
    the other's, overtime included; how the two teams' plays and first downs go together; and
    how often a game goes to overtime. Real standard errors from games resampled."""
    return compare(per_game(real_tg), [per_game(t) for t in sim_tgs], _plays, "base", boot, seed)


def _with_roles(roles: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    r = roles[roles["role"].isin(LINK_ROLES)][["game", "team", "role", "dk"]]
    cols = ["game", "team", "base", *LINKS.values()]
    return r.merge(tg[cols], on=["game", "team"], how="inner")


def links_table(real_roles: pd.DataFrame, real_tg: pd.DataFrame, sim_roles: list, sim_tgs: list, boot: int = 200,
                seed: int = 0) -> pd.DataFrame:
    """How each role's DraftKings points go with its team-game (rows: role, what): the
    correlation with its own team's dropbacks, yards a pass and points, and with the other
    side's dropbacks and points. Real standard errors from games resampled."""
    sims = [_with_roles(r, t) for r, t in zip(sim_roles, sim_tgs)]
    return compare(_with_roles(real_roles, real_tg), sims, _links, "base", boot, seed)


def _facing(roles: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    dst = roles[roles["role"] == "DST"][["game", "team", "dk"]].rename(columns={"team": "opp", "dk": "facing_dst"})
    return tg.merge(dst.drop_duplicates(["game", "opp"]), on=["game", "opp"], how="left")


def line_table(real_roles: pd.DataFrame, real_tg: pd.DataFrame, sim_roles: list, sim_tgs: list, boot: int = 200,
               seed: int = 0) -> pd.DataFrame:
    """Points by the line (rows: band of the team's implied points, figure): the band's average
    implied points, its points over the line, how often it scores 10 or fewer, and the
    DraftKings points of the defences facing it; with the real team-games in each band. Real
    standard errors from games resampled."""
    real = _facing(real_roles, real_tg)
    table = compare(real, [_facing(r, t) for r, t in zip(sim_roles, sim_tgs)], _lines, "base", boot, seed)
    counts = pd.cut(real["implied"], BANDS, labels=BAND_NAMES).value_counts()
    table["real team-games"] = [counts.get(band, 0) for band in table.index.get_level_values(0)]
    return table


def tables(real_tg: pd.DataFrame, real_roles: pd.DataFrame, sim_tgs: list, sim_roles: list, boot: int = 200,
           seed: int = 0) -> dict:
    """Phase 8's tables from the real games' team-games and roles (roles.real_roles) and each
    seed's (team_games of its event log, and roles.replay_players)."""
    return {"passing": passing_table(real_tg, sim_tgs, boot, seed),
            "quarterback": quarterback_table(real_roles, sim_roles, boot, seed),
            "plays": plays_table(real_tg, sim_tgs, boot, seed),
            "links": links_table(real_roles, real_tg, sim_roles, sim_tgs, boot, seed),
            "by_line": line_table(real_roles, real_tg, sim_roles, sim_tgs, boot, seed)}
