"""Team and coach habits (phase 2): how far each team's calls differ from the league's in
the same situations, real against simulated.

One season of a team's games mixes its habits with chance. So each season is split in two
(even and odd weeks), and a habit is what carries over from one half to the other: across
teams, the covariance of their figures in the two halves is the variance of their lasting
habits, free of the chance in either half. To check that the engine gives each team its
own habits, each half is replayed with the habits measured on the other half
(`replay_halves`) and compared with the real games of the same half.

Half a season only shows part of a habit. The share of a half's variance between teams
that the other half predicts is the half's reliability. A habit taken from the other
half's figure and shrunk by the right amount reproduces that share of the lasting habit,
and the real figures then move one for one with the simulated ones (a calibration slope
of 1; above 1, the engine plays habits too timidly). Read the share with the slope:
playing habits harder reproduces more of them but pushes the slope below 1. A habit
measured on more plays than the figure counts can beat the reliability at a slope of 1
(the engine's pace is measured against the league in the same situation, and its
no-huddle habit when trailing leans on the team's no-huddle use at every score).
Fourth-down and two-point habits belong to a head coach with a team and last from season
to season, so they are measured on all of the pair's games outside the half replayed.
Looks (shotgun, play-action, personnel) are shares over the league's mix of looks in the
same situation (models.look_chances), counted where the data has the tag: play-action from
2022, personnel to the last season nflverse has published. How dropbacks end (sacks,
scrambles, throws at or behind the line, deep throws, and those two on third and fourth down
with 7 or more to go) is over the league's mix among plays of the same look in the same
situation (models.ending_chances). Run strength is the quality a
team's runs were run with, measured by each run's rank among the real runs the engine would
draw for it (models.run_strength), by the offence and by the defence it ran against. Pass
rates over expected are counted by the defence faced too, outside the late windows of each
half. Third downs converted are over the league's rate in the same log at the same yards to
go; plays per drive count the drives that start before the last two minutes of each half.

    python -m scrimmage teams          # replay 2021-26 this way and print the tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from . import teams as T
from .benchmark import team_points
from .log import RUNNING, drives, late_window

RP = ["pass", "sack", "scramble", "run"]


def name_teams(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Add season, week, offence and defence to an event log, real or simulated (simulated
    games are named '<game>#<rep>'), and the offence's head coach where `games` has them."""
    base = log["game"].astype(str).str.split("#").str[0]
    g = games.set_index("game")
    home = base.map(g["home_team"]).replace(T.TEAM_ALIASES).to_numpy()
    away = base.map(g["away_team"]).replace(T.TEAM_ALIASES).to_numpy()
    at_home = log["home_off"].to_numpy() == 1
    out = log.assign(season=base.map(g["season"]).to_numpy(), week=base.map(g["week"]).to_numpy(),
                     offence=np.where(at_home, home, away), defence=np.where(at_home, away, home))
    if "home_coach" in g:
        out["coach"] = np.where(at_home, base.map(g["home_coach"]), base.map(g["away_coach"]))
    return out


# The habits, in the order they are reported. Pass rates are over what the league does in
# the same situation (the engine's pass-or-run model); fourth downs and two-point tries over
# the engine's models of those calls.
HABITS = ["pass rate over expected", "  early downs, within 8 points", "  third and fourth downs, within 8",
          "  inside the opponent's 20", "  last 2:00 of the first half", "  last 5:00 of the game", "  ahead by 9+",
          "  behind by 9+", "  against each defence, outside the late windows",
          "no-huddle share", "  within 8 points", "  behind by 9+ ", "seconds between snaps, huddled",
          "seconds between snaps, no huddle", "shotgun share, within 8 points",
          "fourth downs: goes for it over expected", "  outside the end of each half", "  end of each half",
          "two-point tries over expected",
          "shotgun over expected: dropbacks", "  runs", "play-action over expected (dropbacks)",
          "11 personnel over expected", "12 personnel over expected", "21 personnel over expected",
          "13 personnel over expected", "sacks over expected (dropbacks)", "scrambles over expected",
          "throws at or behind the line over expected", "  third and fourth & 7+", "deep throws over expected",
          "  third and fourth & 7+ ", "run strength (quality on runs)", "  runs against the defence",
          "third downs converted over expected", "plays per drive"]


def habit_rows(log: pd.DataFrame, model: M.GameModel) -> pd.DataFrame:
    """One row per play (or drive) and habit it counts toward: habit, season, half (week % 2),
    offence (for a run against a defence, the defence), rep (which replay of the game, from a
    simulated game's name; 0 for real games) and the value. The log needs season, week,
    offence and defence (`name_teams`)."""
    e = log.sort_values(["game", "seq"], kind="stable").reset_index(drop=True)
    diff = (e["off_score"] - e["def_score"]).to_numpy()
    close = np.abs(diff) <= 8
    normal = (e["late"].to_numpy() == 0) & (e["qtr"].to_numpy() <= 4)
    rp = e["event"].isin(RP).to_numpy()
    parts = []

    name_rep = e["game"].astype(str).str.split("#")
    rep = name_rep.str[1].fillna(0).astype(int).to_numpy() if name_rep.str.len().max() > 1 else np.zeros(len(e), int)

    def add(name, mask, value, team=None):
        mask = np.asarray(mask, bool) & np.isfinite(value)
        team = e["offence"].to_numpy() if team is None else team
        parts.append(pd.DataFrame({"habit": name, "season": e["season"].to_numpy()[mask],
                                   "half": e["week"].to_numpy()[mask] % 2, "offence": team[mask],
                                   "rep": rep[mask], "value": np.asarray(value, float)[mask]}))

    # Pass or run, over the league in the same situation.
    scrim = rp & e["down"].between(1, 4).to_numpy() & e["yl"].between(1, 99).to_numpy()
    p = e[scrim]
    over = np.full(len(e), np.nan)
    over[scrim] = (p["event"] != "run").to_numpy(float) - M.boosted_prob(model.pass_model, M.pass_frame_of(p))
    down, yl, qtr, half_sec = (e[c].to_numpy() for c in ("down", "yl", "qtr", "half_sec"))
    add(HABITS[0], scrim, over)
    add(HABITS[1], scrim & (down <= 2) & close & normal, over)
    add(HABITS[2], scrim & (down >= 3) & close & normal, over)
    add(HABITS[3], scrim & (yl <= 20) & normal, over)
    add(HABITS[4], scrim & (qtr == 2) & (half_sec <= 120), over)
    add(HABITS[5], scrim & (qtr == 4) & (e["game_sec"].to_numpy() <= 300), over)
    add(HABITS[6], scrim & (diff >= 9) & normal, over)
    add(HABITS[7], scrim & (diff <= -9) & normal, over)
    add(HABITS[8], scrim & normal, over, team=e["defence"].to_numpy())

    # Tempo.
    hurry = e["no_huddle"].fillna(0).to_numpy(float)
    add(HABITS[9], rp & normal, hurry)
    add(HABITS[10], rp & normal & close, hurry)
    add(HABITS[11], rp & normal & (diff <= -9), hurry)
    nxt = e.groupby("game", sort=False).shift(-1)
    runoff = (e["elapsed"] - M.play_duration(e["event"], e["yards"].fillna(0), e["complete"].fillna(0))).to_numpy()
    paced = (rp & (M.tempo_window(e["qtr"], e["half_sec"], e["game_sec"]) == 0) & (np.abs(diff) <= 14)
             & (nxt["qtr"] == e["qtr"]).to_numpy() & (nxt["clock_before"] == RUNNING).to_numpy()
             & nxt["event"].isin(RP + ["punt", "field_goal", "penalty"]).to_numpy()
             & (nxt["home_off"] == e["home_off"]).to_numpy())
    next_hurry = nxt["no_huddle"].fillna(0).to_numpy() == 1
    add(HABITS[12], paced & ~next_hurry, runoff)
    add(HABITS[13], paced & next_hurry, runoff)
    add(HABITS[14], rp & normal & close, e["shotgun"].fillna(0).to_numpy(float))

    # Fourth down: punt, field goal or go, over the engine's model of the call.
    fourth = M.fourth_down_calls(e)
    f = e[fourth]
    if len(f):
        go = np.full(len(e), np.nan)
        go[fourth] = f["event"].isin(RP).to_numpy(float) - M.go_chance(model, f)
        late = late_window(e["qtr"], e["half_sec"], e["game_sec"]) | (qtr >= 5)
        add(HABITS[15], fourth, go)
        add(HABITS[16], fourth & ~late, go)
        add(HABITS[17], fourth & late, go)
    # Two-point tries after touchdowns.
    pat = e["event"].isin(["extra_point", "two_point"]).to_numpy()
    t = e[pat]
    if len(t):
        two = np.full(len(e), np.nan)
        two[pat] = (t["event"] == "two_point").to_numpy(float) - M.two_point_chance(model, t)
        add(HABITS[18], pat, two)
    # Looks, over the league's mix in the same situation.
    if model.plays.look_key is not None and scrim.any():
        chance = M.look_chances(model, p)
        run = np.zeros(len(e), bool)
        run[scrim] = (p["event"] == "run").to_numpy()
        pa, pers = M.look_tags(p)

        def over(observed, expected):
            out = np.full(len(e), np.nan)
            out[scrim] = observed - expected
            return out

        gun = over(p["shotgun"].fillna(0).to_numpy(float), chance @ M.LOOK_SHOTGUN)
        add(HABITS[19], scrim & ~run, gun)
        add(HABITS[20], scrim & run, gun)
        add(HABITS[21], scrim & ~run, over(pa, chance @ M.LOOK_PLAY_ACTION))
        for j in range(4):
            used = np.where(np.isfinite(pers), pers == j, np.nan)
            add(HABITS[22 + j], scrim, over(used, chance @ (M.LOOK_PERSONNEL == j)))
    # How dropbacks end, over the league's mix among plays of the same look in the same
    # situation (last-second throws from far out left out).
    hail = (half_sec <= 8) & (yl >= 40) & np.isin(qtr, [2, 4, 5])
    dropback = scrim & e["event"].isin(["pass", "sack", "scramble"]).to_numpy() & ~hail
    if model.plays.ending_key is not None and dropback.any():
        d = e[dropback]
        chance = M.ending_chances(model, d)
        ending = M.dropback_ending(d["event"], d["air_yards"])
        long_ = M.long_dropback(down, e["togo"].to_numpy())
        for name, j, where in ((HABITS[26], 3, dropback), (HABITS[27], 4, dropback), (HABITS[28], 1, dropback),
                               (HABITS[29], 1, dropback & long_), (HABITS[30], 2, dropback),
                               (HABITS[31], 2, dropback & long_)):
            value = np.full(len(e), np.nan)
            value[dropback] = (ending == j) - chance[:, j]
            add(name, where, value)
    # Strength on runs (models.run_strength), by the offence and by the defence.
    if model.plays.look_key is not None:
        strength = M.run_strength(model, e)
        add(HABITS[32], np.isfinite(strength), strength)
        add(HABITS[33], np.isfinite(strength), strength, team=e["defence"].to_numpy())
    # Third downs converted (a first down or a touchdown), over the league's rate in the same
    # log at the same yards to go (to 15).
    third = scrim & (down == 3)
    if third.any():
        t3 = e[third]
        done = ((t3["first_down"] == 1) | (t3["touchdown"] == 1)).astype(float)
        over = np.full(len(e), np.nan)
        over[third] = done - done.groupby(np.minimum(t3["togo"].to_numpy(), 15)).transform("mean")
        add(HABITS[34], third, over)
    # Plays per drive, of the drives that start before the last two minutes of each half.
    d = drives(e)
    d = d[(d["half"] <= 2) & (d["start_half_sec"] > 120)]
    who = e.groupby(["game", "home_off"])[["season", "week", "offence"]].first()
    who = who.reindex(pd.MultiIndex.from_arrays([d["game"], d["home_off"]]))
    d_rep = d["game"].astype(str).str.split("#").str[1].fillna(0).astype(int).to_numpy()
    parts.append(pd.DataFrame({"habit": HABITS[35], "season": who["season"].to_numpy(),
                               "half": who["week"].to_numpy() % 2, "offence": who["offence"].to_numpy(),
                               "rep": d_rep, "value": d["plays"].to_numpy(float)}))
    return pd.concat(parts, ignore_index=True)


def team_figures(rows: pd.DataFrame) -> pd.DataFrame:
    """Each team's mean of each habit by season, half and replay: index (habit, season,
    offence), columns (half, rep)."""
    return rows.groupby(["habit", "season", "offence", "half", "rep"])["value"].mean().unstack(["half", "rep"])


def _cov(a, b) -> float:
    return float(np.cov(a, b)[0, 1])


def _moments(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """r: real figures, shape (teams, 2 halves); s: simulated, shape (teams, 2 halves, reps).
    Returns [real across halves, real within a half, simulated across halves, real with
    simulated in the same half, simulated replay with replay in the same half]."""
    sm = s.mean(axis=2)
    within = [_cov(s[:, h, 0], s[:, h, 1]) for h in (0, 1)] if s.shape[2] > 1 else [np.nan]
    return np.array([_cov(r[:, 0], r[:, 1]), (np.var(r[:, 0], ddof=1) + np.var(r[:, 1], ddof=1)) / 2,
                     _cov(sm[:, 0], sm[:, 1]), (_cov(r[:, 0], sm[:, 0]) + _cov(r[:, 1], sm[:, 1])) / 2,
                     np.mean(within)])


def compare(real_rows: pd.DataFrame, sim_rows: pd.DataFrame, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """For each habit: the league's average, real and simulated; how much teams' lasting
    habits differ from the rest of the league that season (sd), real and simulated; the
    half-season figure's reliability (the share of its variance between teams that the
    other half predicts); the share of each real team's lasting habit that its simulated
    games reproduce, replayed with the habits of the other half (1: all of it, 0: none); and
    the calibration slope of real figures on simulated ones (1: habits played at the right
    strength). Shares and slopes are left out where real teams, or simulated ones, barely
    differ. Standard errors from resampling team-seasons."""
    real, sim = team_figures(real_rows), team_figures(sim_rows)
    reps = sorted(sim.columns.get_level_values("rep").unique())
    rng = np.random.default_rng(seed)
    sd = lambda v: np.sqrt(np.maximum(v, 0.0))
    out = {}
    for habit in HABITS:
        if habit not in real.index.get_level_values(0) or habit not in sim.index.get_level_values(0):
            continue
        r = real.loc[habit].reindex(columns=pd.MultiIndex.from_product([[0, 1], [0]]))
        s = sim.loc[habit].reindex(r.index).reindex(columns=pd.MultiIndex.from_product([[0, 1], reps]))
        ok = r.notna().all(axis=1) & s.notna().all(axis=1)
        if ok.sum() < 10:
            continue
        # Teams against the rest of the league that season: the whole league's drift from
        # season to season is not a team's habit.
        r, s = r[ok], s[ok]
        r, s = r - r.groupby(level="season").transform("mean"), s - s.groupby(level="season").transform("mean")
        r = r.to_numpy().reshape(-1, 2)
        s = s.to_numpy().reshape(-1, 2, len(reps))
        m = _moments(r, s)
        draws = np.array([_moments(r[i], s[i]) for i in rng.integers(0, len(r), (boot, len(r)))])
        se = np.nanstd(draws, axis=0)
        real_differ = m[0] > 2 * se[0]
        sim_differ = m[4] > 2 * se[4]
        share = lambda v: v[3] / v[0] if v[0] > 0 else np.nan
        slope = lambda v: v[3] / v[4] if v[4] > 0 else np.nan
        shares = np.array([share(v) for v in draws])
        slopes = np.array([slope(v) for v in draws])
        out[habit] = {
            "league, real": real_rows.loc[real_rows["habit"] == habit, "value"].mean(),
            "league, sim": sim_rows.loc[sim_rows["habit"] == habit, "value"].mean(),
            "teams differ, real (sd)": sd(m[0]), "+/-": np.nanstd(sd(draws[:, 0])),
            "teams differ, sim (sd)": sd(m[2]), "+/- ": np.nanstd(sd(draws[:, 2])),
            "reliability": m[0] / m[1] if real_differ else np.nan,
            "share reproduced": share(m) if real_differ else np.nan, "+/-  ": np.nanstd(shares) if real_differ else np.nan,
            "slope": slope(m) if real_differ and sim_differ else np.nan,
            "+/-   ": np.nanstd(slopes) if real_differ and sim_differ else np.nan,
            "team-seasons": len(r)}
    return pd.DataFrame(out).T


def pair_stats(log: pd.DataFrame) -> pd.DataFrame:
    """Per game, each team's plays, pass share, no-huddle share, first downs, yards per play,
    seconds per play at normal tempo and points: columns '<stat>_h' and '<stat>_a'."""
    e = log.reset_index(drop=True)
    scrim = e[e["event"].isin(RP)]
    key = [scrim["game"], scrim["home_off"]]
    sums = pd.DataFrame({
        "plays": 1.0, "yards": scrim["yards"].astype(float), "dropbacks": (scrim["event"] != "run").astype(float),
        "first_downs": scrim["first_down"].astype(float), "no_huddle": scrim["no_huddle"].fillna(0).astype(float),
    }).groupby(key).sum()
    t = pd.DataFrame(index=sums.index)
    t["plays"] = sums["plays"]
    t["pass share"] = sums["dropbacks"] / sums["plays"]
    t["no-huddle share"] = sums["no_huddle"] / sums["plays"]
    t["first downs"] = sums["first_downs"]
    t["yards per play"] = sums["yards"] / sums["plays"]
    neutral = scrim[(scrim["late"] == 0) & ((scrim["off_score"] - scrim["def_score"]).abs() <= 8)
                    & scrim["elapsed"].notna() & (scrim["oob"] == 0)
                    & ~((scrim["event"] == "pass") & (scrim["complete"] == 0)) & (scrim["touchdown"] == 0)
                    & (scrim["interception"] == 0) & (scrim["fumble_lost"] == 0)]
    t["seconds per play"] = neutral.groupby([neutral["game"], neutral["home_off"]])["elapsed"].mean()
    d = drives(e)
    d = d[d["half"] <= 2]
    t["drives"] = d.groupby([d["game"], d["home_off"]]).size()
    w = t.unstack("home_off")
    out = pd.DataFrame(index=w.index)
    for c in t.columns:
        out[f"{c}_h"], out[f"{c}_a"] = w[(c, 1)], w[(c, 0)]
    pts = team_points(e)
    out["points_h"], out["points_a"] = pts["home"].reindex(out.index), pts["away"].reindex(out.index)
    return out


PAIRS = ["plays", "pass share", "no-huddle share", "first downs", "yards per play", "seconds per play", "drives",
         "points"]


def pair_correlations(stats: pd.DataFrame) -> pd.Series:
    """How the two teams in a game move together: the correlation of each statistic."""
    out = {}
    for s in PAIRS:
        a, b = stats[f"{s}_h"], stats[f"{s}_a"]
        ok = a.notna() & b.notna()
        out[s] = np.corrcoef(a[ok], b[ok])[0, 1]
    return pd.Series(out)


def pair_table(real: pd.DataFrame, sim: pd.DataFrame, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    se = pd.concat([pair_correlations(real.iloc[rng.integers(0, len(real), len(real))]) for _ in range(boot)],
                   axis=1).std(axis=1)
    return pd.DataFrame({"real": pair_correlations(real), "+/-": se, "simulated": pair_correlations(sim)})


def replay_halves(model: M.GameModel, real: pd.DataFrame, games: pd.DataFrame, seasons, reps: int = 2, seed: int = 0,
                  qmap: T.QualityMap | None = None, log=lambda msg: None) -> pd.DataFrame:
    """Replay each half of each season (even or odd weeks) with every team's habits measured
    on the other half, and its head coach's fourth-down and two-point habits on all of the
    coach's other games with the team (other seasons too: half a season shows little of
    them).
    `real`: the real event log with season, week, offence and coach. Returns the simulated
    log with teams named (`name_teams`)."""
    qmap = qmap or T.QualityMap(model, seed=seed)
    logs = []
    for season in seasons:
        for half in (0, 1):
            this = (real["season"] == season) & (real["week"] % 2 == half)
            other = real[(real["season"] == season) & ~this]
            part = games[(games["season"] == season) & (games["week"] % 2 == half)]
            coaches = T.head_coaches(part) if "home_coach" in part else None
            style = T.team_style(other, model, history=real[~this], coaches=coaches, games=games, qmap=qmap)
            _, sim = T.replay(model, part, style, reps=reps, seed=seed * 10000 + season * 2 + half, qmap=qmap)
            logs.append(sim)
        log(f"replayed {season}")
    return name_teams(pd.concat(logs, ignore_index=True), games)
