"""Team tendencies and strengths: how a team differs from the league.

A team's style (`team_style`), one column per habit:
  lean          how much more (or less) a team passes than the league in the same situation
                (log-odds), on early downs outside the opponent's 20, beyond what each
                game's line gives it
  lean_red_zone, lean_third, lean_half_end, lean_game_end
                the same on early downs inside the opponent's 20, on third and fourth
                down, in the last two minutes of the first half, and in the last five
                minutes of the game and overtime (models.PASS_SITUATIONS)
  pass_against  how much more (or less) often the offences its defence faces pass than they
                otherwise would (log-odds), outside the late windows of each half
  pace          seconds a team lets run before a huddled snap over the league, at normal tempo
  hurry         how much more often (log-odds) it goes to the line without a huddle before
                first to third down, outside the late windows of each half, unless down 9
                or more
  hurry_behind  the same when down 9 or more
  hurry_pace    seconds it lets run before a snap without a huddle, over the league
                (the four tempo habits beyond what each game's line and home field give it)
  go            how much more often (log-odds) it goes for it on fourth down than the league
                in the same situation, outside the late windows of each half
  go_late       the same in the late windows and overtime
  two_point     how much more often (log-odds) it goes for two after a touchdown
  gun, play_action, pers_12, pers_21, pers_13, pers_other, and gun_run, pers_12_run, ...
                its looks on dropbacks and on runs (models.LOOK_HABITS): how much more often
                (log-odds) it lines up in the shotgun, fakes a handoff before a dropback, or
                brings each personnel group (backs and tight ends) other than 11, than the
                league in the same situation (`team_looks`)
  behind, deep, sack, scramble
                how its dropbacks end (models.ENDING_HABITS): how much more often (log-odds,
                each over a pass thrown 1 to 19 yards) it throws at or behind the line, throws
                20 yards or more, is sacked or scrambles, than the league from the same look in
                the same situation (`team_endings`), beyond what each game's line gives it
  behind_long, deep_long, sack_long, scramble_long
                what it adds to those on third and fourth down with 7 or more to go
                (models.LONG_ENDING_HABITS)
go, go_late and two_point belong to the head coach with that team: they are measured on all
of the pair's games (`team_calls`). In each game the offence's pass habits move with what its
line expects of it, and with the pass_against of the defence it faces, and so do how its
dropbacks end with its line, and its tempo with its line and home field (`game_plans`).
And its strength:
  quality       how much better (or worse) an offence's plays turn out, set so the simulated
                scoring matches what the betting line expects
  run_edge      how much better its runs turn out than the engine plays them from its line
                (`team_runs`), in the units of quality
  run_stop      the same for the runs against its defence, taken off the opponent's
And the officials' season:
  flags         how much more often (log) flags come in the games measured than the model's
                rate has them (`season_flags`), the same for every team: real seasons differ,
                teams within one hardly do (phase 9 step 3)
Every team's pace, hurry_pace, go and go_late also carry the season's own, measured on the
same games (`season_pace`, `season_go`; phase 9 step 4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .engine import QUALITY_MAX, simulate
from .log import RUNNING, late_window

TEAM_ALIASES = {"LA": "LAR", "WSH": "WAS", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LAR"}
STYLE = (M.PASS_SITUATIONS + ("pass_against", "pace", "hurry", "hurry_behind", "hurry_pace", "go", "go_late",
                              "two_point") + tuple(M.LOOK_HABITS) + tuple(M.ENDING_HABITS)
         + tuple(M.LONG_ENDING_HABITS) + ("run_edge", "run_stop", "flags"))
ENDING_NAMES = {**M.ENDING_HABITS, **M.LONG_ENDING_HABITS}
ENGINE_NAMES = {"lean": "pass_lean"}            # the engine's keyword where it differs


def engine_style(style: dict | None) -> dict:
    """A style as keywords for `simulate` (look habits go together as `looks`, ending habits
    as `endings`)."""
    style = style or {}
    out = {ENGINE_NAMES.get(k, k): v for k, v in style.items() if k not in M.LOOK_HABITS and k not in ENDING_NAMES}
    for keyword, names in (("looks", M.LOOK_HABITS), ("endings", ENDING_NAMES)):
        part = {k: v for k, v in style.items() if k in names}
        if part:
            out[keyword] = part
    return out


def with_teams(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Add the offence's and defence's team names to an event log of real games, and the
    offence's head coach where `games` has them."""
    g = games.set_index("game")
    home = log["game"].map(g["home_team"]).replace(TEAM_ALIASES)
    away = log["game"].map(g["away_team"]).replace(TEAM_ALIASES)
    at_home = log["home_off"] == 1
    out = log.assign(offence=np.where(at_home, home, away), defence=np.where(at_home, away, home))
    if "home_coach" in g:
        out["coach"] = np.where(at_home, log["game"].map(g["home_coach"]), log["game"].map(g["away_coach"]))
    return out


def head_coaches(games: pd.DataFrame) -> pd.Series:
    """Each team's head coach in `games` (the one who coached most of them)."""
    sides = [games[[f"{side}_team", f"{side}_coach"]].set_axis(["team", "coach"], axis=1) for side in ("home", "away")]
    g = pd.concat(sides, ignore_index=True)
    g["team"] = g["team"].replace(TEAM_ALIASES)
    return g.groupby("team")["coach"].agg(lambda c: c.value_counts().index[0])


# How much real teams' pass habits differ, lasting from one half of a season to the other
# (2021-26, against the rest of the league each season), in log-odds over the engine's
# pass-or-run model, beyond what each game's line gives them (PLAN_LINE). A team's habit on
# early downs outside the opponent's 20 has an sd of 0.18 (0.21 counting the line's part).
# In each other situation of models.PASS_SITUATIONS its habit follows that one (red zone 1.2
# times as strongly, third and fourth downs and the end of the first half 1.15 times, the
# end of the game 0.6 times) plus a part of its own.
LEAN_SD = 0.18
PASS_SLOPE = (1.0, 1.2, 1.15, 1.15, 0.6)
PASS_OWN_SD = (0.25, 0.35, 0.35, 0.29)
# Each game's plan follows its line. Real offences pass more the more points their line
# expects of them: on early downs outside the opponent's 20, by 0.039 in log-odds a point,
# and in each other situation by PASS_SLOPE times that, as a habit does (+/- 0.003, the five
# situations together; 2021-26, beyond each offence's and each defence's season). Each on
# its own: early downs 0.037, red zone 0.045, third and fourth downs 0.056, end of the first
# half 0.045, end of the game 0.022 (+/- 0.004 to 0.01). Their opponent's line adds almost
# nothing (0.004 +/- 0.003). Points count from LINE_CENTRE, the mean of 2025-26, the
# pass-or-run model's seasons (2021-26: 22.3).
PLAN_LINE, LINE_CENTRE = 0.039, 22.4
# How its dropbacks end follows the line too. Per point a team's line expects of it over
# LINE_CENTRE, in log-odds over a pass thrown 1 to 19 yards (models.ENDING_FEATURES: behind
# the line, deep, sack, scramble), beyond each offence's habits for the season (2021-26,
# 115,000 dropbacks): on third and fourth down with 7 or more to go (row 1) it throws behind
# the line less (-0.023 +/- 0.005) and deep more (+0.026 +/- 0.006), and is sacked a little
# less (-0.011 +/- 0.007); on its other dropbacks (row 0) it is sacked less (-0.031 +/- 0.003),
# throws behind the line less (-0.017 +/- 0.002) and deep a little more (+0.009 +/- 0.003).
# Scrambles barely move (+0.005 and +0.012, +/- 0.004 and 0.008), and the opponent's line
# moves none much (at most 0.012 a point, +/- 0.006). Measured forward (weeks 4-18, the line
# against the team's earlier ones), they move as much or a little more. (The standard errors
# take the habits fitted alongside as known; for throws behind the line, replays of the engine
# measured the same way vary about three times as much between seeds.)
ENDING_LINE = np.array([[-0.017, 0.009, -0.031, 0.005], [-0.023, 0.026, -0.011, 0.012]])
# And defences differ in how often the offences they face pass, beyond those offences' own
# habits: an sd of 0.11 in log-odds outside the late windows, lasting from one half of a
# season to the other (half a season shows 0.39 of it).
PASS_AGAINST_SD = 0.11
# Rounds of fitting team habits, game plans and defences' habits in turn (team_pass).
PASS_ROUNDS = 4


def team_pass(log: pd.DataFrame, model: M.GameModel, games: pd.DataFrame | None = None,
              plan_line: float = PLAN_LINE) -> pd.DataFrame:
    """Each team's pass habit in each situation of models.PASS_SITUATIONS (columns), from
    real games (log must have an `offence` column): its habit on early downs times each
    situation's slope, plus the situation's own part, fitted together and shrunk toward the
    league by how much real teams differ. Each game's plan (models.PLAN_SD) is fitted along
    with them, so that a few games with unusual plans count for no more than they show.
    Given the games' betting lines (`games`), the habits are net of what each game's line
    gives its offences (`game_plans`, at `plan_line`); without them they keep it. Given the
    log's `defence` column, each defence's pass_against is fitted along with them too (one
    more column)."""
    p = log[log["event"].isin(["pass", "sack", "scramble", "run"]) & log["down"].between(1, 4)
            & log["yl"].between(1, 99)]
    logit = M.pass_logit(model, M.pass_frame_of(p))
    y = (p["event"] != "run").to_numpy(float)
    sit = M.pass_situation(p["qtr"], late_window(p["qtr"], p["half_sec"], p["game_sec"]), p["down"], p["yl"])
    slope = np.asarray(PASS_SLOPE)
    if games is not None and plan_line:
        implied = np.nan_to_num(own_implied(p, games), nan=LINE_CENTRE)
        logit = logit + plan_line * slope[sit] * (implied - LINE_CENTRE)
    design = np.column_stack([slope[sit]] + [(sit == j).astype(float) for j in range(1, len(slope))])
    team = p["offence"].to_numpy()
    # Each team's habits, each game's plan and each defence's habit, in turn: for normal
    # shrinkage this converges to fitting them all together. Plans and defences' habits
    # are outside the late windows (early downs, red zone, third down), as the engine plays them.
    planned = sit <= 2
    game = (p["game"].astype(str) + "|" + p["offence"].astype(str)).to_numpy()[planned]
    defence = p["defence"].to_numpy()[planned] if "defence" in p else None
    plan, against = np.zeros(len(p)), np.zeros(len(p))
    for _ in range(PASS_ROUNDS):
        b = _logit_shifts(logit + plan + against, y, team, design, (LEAN_SD,) + PASS_OWN_SD)
        habit = np.einsum("ij,ij->i", design, b.reindex(team).to_numpy())
        if model.plan_sd > 0:
            g = _logit_shift((logit + habit + against)[planned], y[planned], game, model.plan_sd)
            plan[planned] = g.reindex(game).to_numpy()
        if defence is not None:
            d = _logit_shift((logit + habit + plan)[planned], y[planned], defence, PASS_AGAINST_SD)
            against[planned] = d.reindex(defence).to_numpy()
        if model.plan_sd <= 0 and defence is None:
            break
    own = np.column_stack([np.zeros(len(b)), b.to_numpy()[:, 1:]])
    out = pd.DataFrame(b.to_numpy()[:, :1] * slope + own, index=b.index, columns=list(M.PASS_SITUATIONS))
    if defence is not None:
        out = out.join(d.rename("pass_against"), how="outer").fillna(0.0)
    return out


# How much real teams' tempo habits differ, lasting from one half of a season to the other
# (2021-26, against the rest of the league each season): the no-huddle shift in log-odds,
# and seconds before huddled and no-huddle snaps (which barely go together: correlation
# 0.13). Down 9 or more, the no-huddle habit is 0.74 of the usual one (correlation 0.87)
# plus a small part of its own.
HURRY_SD, BEHIND_SLOPE, BEHIND_SD = 1.15, 0.74, 0.5
PACE_SD, HURRY_PACE_SD = 1.0, 2.4
# Each game's tempo follows its line and home field, beyond each offence's habits for the
# season (2021-26). Per point its line expects of it over LINE_CENTRE, an offence goes to the
# line without a huddle more often: by 0.037 in log-odds unless down 9 or more (+/- 0.009),
# by 0.076 when down 9 or more (+/- 0.011). At home it does so by 0.18 more than away (+/-
# 0.04), and snaps 0.39 seconds sooner, huddled or not (+/- 0.05). Its paces barely follow
# the line (-0.008 seconds a point, +/- 0.010), and the opponent's line moves neither much
# (+0.006 +/- 0.007 in log-odds, +0.014 +/- 0.008 seconds). Measured forward (weeks 4-18,
# the line against the team's earlier ones), the no-huddle part is as large.
HURRY_LINE, HURRY_HOME, PACE_HOME = (0.037, 0.076), 0.18, -0.39


def _logit_shift(logit: np.ndarray, y: np.ndarray, team: np.ndarray, prior_sd: float) -> pd.Series:
    """Each team's shift to the log-odds `logit` that best fits its choices `y` (0/1), shrunk
    toward 0 by a normal prior with sd `prior_sd`."""
    codes, names = pd.factorize(team)
    n = len(names)
    b = np.zeros(n)
    for _ in range(60):
        q = 1.0 / (1.0 + np.exp(-np.clip(logit + b[codes], -30, 30)))
        grad = np.bincount(codes, y - q, n) - b / prior_sd ** 2
        hess = np.bincount(codes, q * (1 - q), n) + 1.0 / prior_sd ** 2
        # Newton steps of at most one unit: a few choices the model thought certain can
        # otherwise throw a step far past the answer.
        step = np.clip(grad / hess, -1.0, 1.0)
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return pd.Series(b, index=names)


def _logit_shifts(logit: np.ndarray, y: np.ndarray, team: np.ndarray, design: np.ndarray,
                  prior_sd) -> pd.DataFrame:
    """Each team's shifts b, one per column of `design`, such that a choice's log-odds are
    `logit` + design @ b, best fitting its choices `y` (0/1), each shrunk toward 0 by a
    normal prior with sd `prior_sd` (one per column, all above 0)."""
    codes, names = pd.factorize(team)
    n, k = len(names), design.shape[1]
    prec = 1.0 / np.asarray(prior_sd, float) ** 2
    b = np.zeros((n, k))
    for _ in range(60):
        q = 1.0 / (1.0 + np.exp(-np.clip(logit + np.einsum("ij,ij->i", design, b[codes]), -30, 30)))
        r, w = y - q, q * (1 - q)
        grad = np.column_stack([np.bincount(codes, design[:, j] * r, n) for j in range(k)]) - b * prec
        hess = np.empty((n, k, k))
        for j in range(k):
            for m in range(j, k):
                hess[:, j, m] = hess[:, m, j] = np.bincount(codes, design[:, j] * design[:, m] * w, n)
        hess += np.diag(prec)
        # Damped as in _logit_shift.
        step = np.clip(np.linalg.solve(hess, grad[..., None])[..., 0], -1.0, 1.0)
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return pd.DataFrame(b, index=names)


def _shrunk_mean(resid: pd.Series, team: np.ndarray, prior_sd: float) -> pd.Series:
    """Each team's mean of `resid`, shrunk toward 0 by its spread within teams and how much
    teams really differ (`prior_sd`)."""
    g = resid.groupby(team)
    within = float((resid - g.transform("mean")).var())
    stats = g.agg(["mean", "size"])
    return stats["mean"] * stats["size"] / (stats["size"] + within / prior_sd ** 2)


def _waits(e: pd.DataFrame) -> pd.DataFrame:
    """Seconds from the end of each play of `e` (an event log with `offence`, `season` and
    `diff`) that left the clock running to the same offence's next snap in the quarter, at
    normal tempo in games within 14 points: by season, team, whether it went to the line
    without a huddle (`hurry`) and score group, with its `home_off`."""
    nxt = e.groupby("game", sort=False).shift(-1)
    runoff = e["elapsed"] - M.play_duration(e["event"], e["yards"].fillna(0), e["complete"].fillna(0))
    ok = (e["event"].isin(["pass", "sack", "scramble", "run"])
          & (M.tempo_window(e["qtr"], e["half_sec"], e["game_sec"]) == 0) & (e["diff"].abs() <= 14)
          & (nxt["qtr"] == e["qtr"]) & (nxt["clock_before"] == RUNNING) & (nxt["home_off"] == e["home_off"])
          & nxt["event"].isin(["pass", "sack", "scramble", "run", "punt", "field_goal", "penalty"]) & runoff.notna())
    return pd.DataFrame({"season": e["season"], "team": e["offence"], "hurry": nxt["no_huddle"].fillna(0).astype(int),
                         "group": M.score_group(e["diff"]), "runoff": runoff.clip(0, 45),
                         "home_off": e["home_off"]})[ok]


def team_tempo(log: pd.DataFrame, model: M.GameModel, games: pd.DataFrame | None = None,
               tempo_line: float = 1.0) -> pd.DataFrame:
    """Each team's tempo habits from real games (log must have `offence` and `season`):
    hurry, hurry_behind, pace and hurry_pace (see the module docstring). The no-huddle habits
    are fitted over the engine's model of the offence's choice, the paces over the league
    that season in the same score group. Given the games' betting lines (`games`), the habits
    are net of what each game's line and home field give its offence (`game_plans`, at
    `tempo_line`); without them they keep it."""
    e = log.reset_index(drop=True)
    e = e.assign(diff=e["off_score"] - e["def_score"])
    snaps = M.before_snaps(e)
    x, y = M.offence_choice(snaps)
    free = (~snaps["by_def"].to_numpy() & ~snaps["fresh"].to_numpy()
            & ~late_window(snaps["qtr"], snaps["when"], snaps["when_game"])
            & (snaps["qtr"].to_numpy() <= 4) & (snaps["down"].to_numpy() <= 3))
    p = np.clip(M.choice_prob(model.choice, x[free])[:, M.HURRY], 1e-6, 1 - 1e-6)
    logit, hurried = np.log(p / (1 - p)) + M.hurry_shift_of(model, x[free]), (y[free] == M.HURRY).astype(float)
    team, behind = snaps["offence"].to_numpy()[free], snaps["diff"].to_numpy()[free] <= -9
    given = games is not None and tempo_line
    if given:
        points = tempo_line * (np.nan_to_num(own_implied(snaps[free], games), nan=LINE_CENTRE) - LINE_CENTRE)
        home = tempo_line * (snaps["home_off"].to_numpy()[free] - 0.5)
        logit = logit + np.where(behind, HURRY_LINE[1], HURRY_LINE[0]) * points + HURRY_HOME * home
    hurry = _logit_shift(logit[~behind], hurried[~behind], team[~behind], HURRY_SD)
    base = BEHIND_SLOPE * hurry.reindex(team[behind]).fillna(0.0).to_numpy()
    own = _logit_shift(logit[behind] + base, hurried[behind], team[behind], BEHIND_SD)
    hurry_behind = (BEHIND_SLOPE * hurry).add(own, fill_value=0.0)

    # Seconds from the end of a play that leaves the clock running to the next snap, at
    # normal tempo, against the league in the same score group, huddled or not.
    f = _waits(e)
    f["resid"] = f["runoff"] - f.groupby(["season", "hurry", "group"])["runoff"].transform("mean")
    if given:
        f["resid"] -= tempo_line * PACE_HOME * (f["home_off"] - 0.5)
    huddled, fast = f[f["hurry"] == 0], f[f["hurry"] == 1]
    pace = _shrunk_mean(huddled["resid"], huddled["team"].to_numpy(), PACE_SD)
    hurry_pace = _shrunk_mean(fast["resid"], fast["team"].to_numpy(), HURRY_PACE_SD)
    out = pd.DataFrame({"pace": pace, "hurry": hurry, "hurry_behind": hurry_behind, "hurry_pace": hurry_pace})
    return out.fillna(0.0)


# How much real head coaches' fourth-down and two-point habits differ (2021-26), in log-odds
# over the engine's models. A habit belongs to a coach with a team: it carries from one
# season to the next as fully as from one half of a season to the other, and two to five
# seasons apart nearly as much, but not to the team's next coach (covariance 0.01 +/- 0.02)
# nor, for the eight coaches who moved, to their next team. Going for it on fourth down,
# outside the late windows of each half: sd 0.54. In them the habit follows that one 0.45
# times as strongly, plus a part of its own (sd 0.28). Going for two: sd 0.33, too little
# to see in half a season (one season shows a seventh of it), so it is measured on all of
# the pair's seasons.
GO_SD, GO_LATE_SLOPE, GO_LATE_OWN_SD = 0.54, 0.45, 0.28
TWO_POINT_SD = 0.33


def team_calls(log: pd.DataFrame, model: M.GameModel, coaches: pd.Series | None = None) -> pd.DataFrame:
    """Each team's fourth-down and two-point habits (go, go_late, two_point): log-odds shifts
    over the engine's models, measured on the real games in `log` (columns offence and coach)
    of each head coach with each team, and shrunk toward the league by how much coaches
    differ. `coaches` names the coach whose habits each team plays (team -> coach; by
    default the one who called most of its plays in `log`); a team whose coach has no games
    with it in `log` plays the league's."""
    pair = (log["offence"].astype(str) + "|" + log["coach"].astype(str)).to_numpy()
    fourth = M.fourth_down_calls(log)
    f = log[fourth]
    p = np.clip(M.go_chance(model, f), 1e-6, 1 - 1e-6)
    late = (late_window(f["qtr"], f["half_sec"], f["game_sec"]) | (f["qtr"] >= 5)).to_numpy()
    design = np.column_stack([np.where(late, GO_LATE_SLOPE, 1.0), late.astype(float)])
    b = _logit_shifts(np.log(p / (1 - p)), f["event"].isin(["pass", "sack", "scramble", "run"]).to_numpy(float),
                      pair[fourth], design, (GO_SD, GO_LATE_OWN_SD))
    calls = pd.DataFrame({"go": b[0], "go_late": GO_LATE_SLOPE * b[0] + b[1]})
    pat = log["event"].isin(["extra_point", "two_point"]).to_numpy()
    t = log[pat]
    p = np.clip(M.two_point_chance(model, t), 1e-6, 1 - 1e-6)
    two = _logit_shift(np.log(p / (1 - p)), (t["event"] == "two_point").to_numpy(float), pair[pat], TWO_POINT_SD)
    calls = calls.join(two.rename("two_point"), how="outer").fillna(0.0)
    if coaches is None:
        coaches = log.groupby("offence")["coach"].agg(lambda c: c.value_counts().index[0])
    out = calls.reindex((coaches.index.astype(str) + "|" + coaches.astype(str)).to_numpy()).fillna(0.0)
    return out.set_axis(coaches.index)


# How much of a head coach's look habits with a team, measured on the pair's other seasons,
# carries to a season whose data lacks the tag (play-action before 2022, personnel for a
# season nflverse has not published yet): the slope of a season's habit, as team_looks fits
# it from the season's own plays, on the other seasons' (2021-26, 137 to 165 team-seasons,
# +/- 0.07). Tight-end groupings carry least: they follow the roster more than the coach.
LOOK_CARRY = {"gun": 0.76, "play_action": 0.68, "pers_12": 0.62, "pers_21": 0.73, "pers_13": 0.51, "pers_other": 0.68,
              "gun_run": 0.79, "pers_12_run": 0.60, "pers_21_run": 0.74, "pers_13_run": 0.38, "pers_other_run": 0.80}


def _look_habits(log: pd.DataFrame, model: M.GameModel, group: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Look habits (columns models.LOOK_HABITS) by `group` (one value per row of `log`), and
    whether each group's plays had the tag each habit needs."""
    keep = (log["event"].isin(["pass", "sack", "scramble", "run"]) & log["down"].between(1, 4)
            & log["yl"].between(1, 99)).to_numpy()
    p, group = log[keep], np.asarray(group)[keep]
    kind = (p["event"] == "run").to_numpy(int)
    pa, pers = M.look_tags(p)
    counts, shift = M.look_mix(model, p), M.look_shift(model, p)
    consistent = M.look_consistent(p["shotgun"].fillna(0), pa, pers)
    habits, known = {}, {}
    for k in (0, 1):
        m = kind == k
        codes, names = pd.factorize(group[m])
        prior = M.look_prior(codes, len(names), pa[m], pers[m], k)
        # Each play counts as 1 / LOOK_DISPERSION of one: the same as a prior that much tighter.
        habit, = M.fit_look_shifts(counts[m], consistent[m], [(codes, len(names), prior / np.sqrt(M.LOOK_DISPERSION))],
                                   offset=shift[m])
        habit[prior <= 1e-3] = 0.0
        for name, (kk, j) in M.LOOK_HABITS.items():
            if kk == k:
                habits[name] = pd.Series(habit[:, j], index=names)
                known[name] = pd.Series(prior[:, j] > 1e-3, index=names)
    names = list(M.LOOK_HABITS)
    return (pd.DataFrame(habits).reindex(columns=names).fillna(0.0),
            pd.DataFrame(known).reindex(columns=names).fillna(False).astype(bool))


def team_looks(log: pd.DataFrame, model: M.GameModel, history: pd.DataFrame | None = None,
               coaches: pd.Series | None = None) -> pd.DataFrame:
    """Each team's look habits (columns models.LOOK_HABITS) from real games (log must have an
    `offence` column): on its dropbacks and on its runs, shifts in log-odds to the mix of
    looks among the real plays each snap draws from, over the league's shift in the
    situation (models.look_shift), fitted together and shrunk toward the league by how much
    real teams differ (models.LOOK_SD), each play counting as 1 / models.LOOK_DISPERSION of
    an independent one.

    A tag the log lacks for a team (play-action before 2022, personnel for a season not yet
    published) is taken from its head coach's games with the team in `history` (columns
    offence and coach), times LOOK_CARRY; the coach is the one in `coaches` (team -> coach),
    by default the one who called most of its plays in `log`. Without such games the habit
    is the league's."""
    habits, known = _look_habits(log, model, log["offence"].to_numpy())
    if history is None or "coach" not in history or known.all().all():
        return habits
    if coaches is None:
        if "coach" not in log:
            return habits
        coaches = log.groupby("offence")["coach"].agg(lambda c: c.value_counts().index[0])
    pair = (history["offence"].astype(str) + "|" + history["coach"].astype(str)).to_numpy()
    past, past_known = _look_habits(history, model, pair)
    carry = pd.Series(LOOK_CARRY)[habits.columns]
    for team in habits.index:
        key = f"{team}|{coaches.get(team)}"
        if key in past.index:
            fill = ~known.loc[team] & past_known.loc[key]
            habits.loc[team, fill] = (carry * past.loc[key])[fill]
    return habits


def team_endings(log: pd.DataFrame, model: M.GameModel, games: pd.DataFrame | None = None,
                 ending_line: float = 1.0) -> pd.DataFrame:
    """Each team's ending habits (columns models.ENDING_HABITS, then LONG_ENDING_HABITS) from
    real games (log must have an `offence` column): on its dropbacks, shifts in log-odds to
    the mix of endings among the real plays of the same look each snap draws from
    (models.ending_mix), over the league's shift in the situation (models.ending_shift), and
    what it adds to them on third and fourth down with 7 or more to go, fitted together and
    shrunk toward the league by how much real teams differ (models.ENDING_SD and
    LONG_ENDING_SD). Given the games' betting lines (`games`), the habits are beyond what
    each game's line gives its offence (`game_plans`, ENDING_LINE times `ending_line`);
    without them they keep it. Last-second throws from far out are left out: the engine draws
    those from other plays."""
    names = list(M.ENDING_HABITS) + list(M.LONG_ENDING_HABITS)
    keep = (log["event"].isin(["pass", "sack", "scramble"]) & log["down"].between(1, 4) & log["yl"].between(1, 99)
            & ~((log["half_sec"] <= 8) & (log["yl"] >= 40) & log["qtr"].isin([2, 4, 5]))).to_numpy()
    p = log[keep]
    if not len(p) or model.plays.ending_key is None:
        return pd.DataFrame(columns=names, dtype=float)
    codes, teams = pd.factorize(p["offence"].to_numpy())
    ended = np.eye(M.N_ENDINGS, dtype=bool)[M.dropback_ending(p["event"], p["air_yards"])]
    long_ = M.long_dropback(p["down"], p["togo"])
    offset = M.ending_shift(model, p)
    if games is not None and ending_line:
        implied = np.nan_to_num(own_implied(p, games), nan=LINE_CENTRE)
        offset = offset + (ending_line * (implied - LINE_CENTRE)[:, None] * ENDING_LINE[long_.astype(np.int64)]) \
            @ M.ENDING_FEATURES.T
    # The extra on third and fourth down with 7 or more to go: one level per team there, and
    # one held at 0 for every other dropback.
    k = M.ENDING_FEATURES.shape[1]
    extra_sd = np.vstack([np.tile(np.maximum(M.LONG_ENDING_SD, 1e-3), (len(teams), 1)), np.full((1, k), 1e-3)])
    habit, extra = M.fit_look_shifts(M.ending_mix(model, p), ended,
                                     [(codes, len(teams), M.ENDING_SD),
                                      (np.where(long_, codes, len(teams)), len(teams) + 1, extra_sd)],
                                     offset=offset, features=M.ENDING_FEATURES)
    both = np.hstack([habit[:, list(M.ENDING_HABITS.values())], extra[:-1, list(M.LONG_ENDING_HABITS.values())]])
    return pd.DataFrame(both, index=teams, columns=names)


# How much real teams' strength on runs differs beyond what the engine gives them from their
# lines, lasting from one half of a season to the other (2021-26), in the units of quality
# (models.run_strength): offences by RUN_EDGE_SD, defences by RUN_STOP_SD.
RUN_EDGE_SD, RUN_STOP_SD = 0.075, 0.075


def _two_way(resid: np.ndarray, off: np.ndarray, de: np.ndarray, prior_sd: tuple[float, float],
             iters: int = 30) -> tuple[pd.Series, pd.Series]:
    """Offence and defence effects a and b (resid ~ mean + a[off] - b[de]), each shrunk toward
    0 by a normal prior (sds `prior_sd`) against the spread of resid, by backfitting."""
    oc, on = pd.factorize(off)
    dc, dn = pd.factorize(de)
    noise = float(np.var(resid))
    ko, kd = noise / prior_sd[0] ** 2, noise / prior_sd[1] ** 2
    no, nd = np.bincount(oc, minlength=len(on)), np.bincount(dc, minlength=len(dn))
    a, b, mean = np.zeros(len(on)), np.zeros(len(dn)), float(np.mean(resid))
    for _ in range(iters):
        a = np.bincount(oc, resid - mean + b[dc], len(on)) / (no + ko)
        b = np.bincount(dc, a[oc] - resid + mean, len(dn)) / (nd + kd)
        mean = float(np.mean(resid - a[oc] + b[dc]))
    return pd.Series(a, index=on), pd.Series(b, index=dn)


def team_runs(log: pd.DataFrame, model: M.GameModel, games: pd.DataFrame, qmap: "QualityMap",
              style: pd.DataFrame | None = None, prior_sd: tuple[float, float] = (RUN_EDGE_SD, RUN_STOP_SD),
              iters: int = 4) -> pd.DataFrame:
    """Each team's run_edge and run_stop from real games (log in game order, with offence and
    defence; games with their betting lines): how much better its runs turned out, and how
    much worse the runs against its defence, than the engine plays them from each game's
    line, the teams' `style` and these edges priced in by `qmap` (found together, `iters`
    rounds), shrunk toward 0 by how much real teams differ (`prior_sd`), net of the league's
    mean."""
    strength = M.run_strength(model, log)
    ok = np.isfinite(strength)
    runs = pd.DataFrame({"game": log["game"].to_numpy()[ok], "offence": log["offence"].to_numpy()[ok],
                         "defence": log["defence"].to_numpy()[ok], "strength": strength[ok]})
    g = games.dropna(subset=["spread_line", "total_line"])
    g = g[g["game"].isin(runs["game"].unique())].reset_index(drop=True)
    runs = runs[runs["game"].isin(g["game"])]
    ih, ia = implied_points(g)
    home, away = (g[f"{side}_team"].replace(TEAM_ALIASES).reset_index(drop=True) for side in ("home", "away"))
    col = pd.Series(np.arange(len(g)), index=g["game"]).loc[runs["game"]].to_numpy()
    row = np.where(runs["offence"].to_numpy() == home.to_numpy()[col], 0, 1)
    base = pd.DataFrame(index=pd.Index([], dtype=object)) if style is None else style
    edges = pd.DataFrame({"run_edge": 0.0, "run_stop": 0.0}, index=pd.Index(sorted(set(home) | set(away))))
    for _ in range(iters):
        both = base.drop(columns=["run_edge", "run_stop"], errors="ignore").join(edges, how="outer").fillna(0.0)
        q = qmap(ih, ia, game_plans(_game_habits(both, home, away), ih, ia))
        resid = runs["strength"].to_numpy() - qmap.run_quality * q[row, col]
        edge, stop = _two_way(resid, runs["offence"].to_numpy(), runs["defence"].to_numpy(), prior_sd)
        edges = pd.DataFrame({"run_edge": edge, "run_stop": stop}).fillna(0.0)
    return edges


# How much real seasons' pace and fourth-down calls differ, beyond chance (2021-26): the waits
# before a snap at normal tempo by SEASON_PACE_SD seconds huddled and SEASON_HURRY_PACE_SD
# without a huddle, going for it on fourth down outside the late windows (over the engine's
# model and the coaches' habits) by SEASON_GO_SD in log-odds. The engine draws its waits from
# the fit's recent seasons together and its fourth downs from a model of all of them, so each
# season's own comes with its teams' styles (season_pace, season_go; phase 9 step 4).
SEASON_PACE_SD, SEASON_HURRY_PACE_SD, SEASON_GO_SD = 0.24, 1.0, 0.16
# How much real seasons' flag rates differ (log): no-play flags on the snaps of downs 1-4 came
# on 6.3%, 6.1%, 6.2%, 7.1%, 6.7% and 7.3% of them in 2021-26, an sd of 0.075 about their mean.
# Teams within a season hardly differ beyond chance (each half season's rates against the
# other's: r = 0.45 in 2021, then -0.18 to +0.11), nor do crews from year to year (+0.70,
# -0.25, +0.04, +0.17), so the season's level is the one that lasts (phase 9 step 3).
FLAG_SEASON_SD = 0.07


def season_flags(log: pd.DataFrame, model: M.GameModel) -> float:
    """How much more often (log) flags wiped out the snaps of `log`'s games (no-play rows on
    downs 1-4 between the 1 and the 99, of those and the plays there) than the model has them
    at those snaps' downs and distances (models.flag_rate), shrunk toward 0 by how much real
    seasons differ (FLAG_SEASON_SD) against the count's own noise."""
    snap = log["down"].between(1, 4) & log["yl"].between(1, 99)
    flagged = snap & (log["event"] == "penalty")
    played = snap & log["event"].isin(["pass", "sack", "scramble", "run"])
    n_flags, n_plays = int(flagged.sum()), int(played.sum())
    if n_flags == 0 or n_plays == 0 or float(getattr(model, "penalty_rate", 0.0)) <= 0:
        return 0.0
    at = log[flagged | played]
    rate = float(M.flag_rate(model, at["down"].to_numpy(), at["togo"].to_numpy()).mean())
    shrink = FLAG_SEASON_SD ** 2 / (FLAG_SEASON_SD ** 2 + 1.0 / n_flags)
    return float(shrink * np.log(n_flags / (n_flags + n_plays) / rate))


def _shrunk(resid: np.ndarray, prior_sd: float) -> float:
    """The mean of `resid`, shrunk toward 0 by its own noise against how much it really
    varies (`prior_sd`)."""
    resid = np.asarray(resid, dtype=float)
    resid = resid[np.isfinite(resid)]
    if len(resid) < 2:
        return 0.0
    return float(prior_sd ** 2 / (prior_sd ** 2 + resid.var() / len(resid)) * resid.mean())


def season_pace(log: pd.DataFrame, model: M.GameModel) -> tuple[float, float]:
    """How many more seconds than the engine draws (model.tempo, the fit's recent seasons) the
    offences of `log`'s games let run before a snap at normal tempo, huddled and without a
    huddle, shrunk toward 0 by how much real seasons differ (SEASON_PACE_SD,
    SEASON_HURRY_PACE_SD). Each wait is taken against the mean of the pool's waits it would be
    drawn from (by score group, huddled or not)."""
    pool = getattr(model, "tempo", None)
    if pool is None or not len(log):
        return 0.0, 0.0
    e = log.reset_index(drop=True)
    f = _waits(e.assign(diff=e["off_score"] - e["def_score"]))
    seconds = np.asarray(pool.columns["seconds"], dtype=float)
    means = np.array([seconds[a:a + n].mean() if n else np.nan for a, n in zip(pool.start, pool.size)])
    resid = f["runoff"].to_numpy(float) - means[f["group"].to_numpy() * 2 + f["hurry"].to_numpy()]
    hurry = f["hurry"].to_numpy() == 1
    return _shrunk(resid[~hurry], SEASON_PACE_SD), _shrunk(resid[hurry], SEASON_HURRY_PACE_SD)


def season_go(log: pd.DataFrame, model: M.GameModel, style: pd.DataFrame) -> float:
    """How much more often (log-odds) the offences of `log`'s games went for it on fourth down
    outside the late windows than the engine's model with each team's habit (`style`'s go)
    has them, shrunk toward 0 by how much real seasons differ (SEASON_GO_SD)."""
    if "offence" not in log:
        return 0.0
    f = log[M.fourth_down_calls(log)]
    f = f[~(late_window(f["qtr"], f["half_sec"], f["game_sec"]) | (f["qtr"] >= 5)).to_numpy()]
    if not len(f):
        return 0.0
    p = np.clip(M.go_chance(model, f), 1e-6, 1 - 1e-6)
    own = style["go"].reindex(f["offence"].to_numpy()).fillna(0.0).to_numpy() if "go" in style else 0.0
    went = f["event"].isin(["pass", "sack", "scramble", "run"]).to_numpy(float)
    return float(_logit_shift(np.log(p / (1 - p)) + own, went, np.zeros(len(f), dtype=int), SEASON_GO_SD).iloc[0])


def team_style(log: pd.DataFrame, model: M.GameModel, history: pd.DataFrame | None = None,
               coaches: pd.Series | None = None, games: pd.DataFrame | None = None,
               qmap: "QualityMap | None" = None) -> pd.DataFrame:
    """Every team's style (one row per team, columns STYLE) from its real games: pass, tempo,
    look and ending habits from `log` (a look tag `log` lacks from `history`, see `team_looks`);
    fourth-down and two-point habits from its head coach's games with the team in `history`
    (default: `log`), for the coaches in `coaches` (see `team_calls`). Without coaches in the
    log those are the league's. Its run edge and run stop (`team_runs`) from `log` too, given
    the games' betting lines (`games`) and the `qmap` that will play them; else the league's.
    Pass, ending and tempo habits are net of what each game's line (and for tempo, home
    field) gives (`team_pass`, `team_endings`, `team_tempo`) given `games`; without them
    they keep it, and are replayed with plan_line=0, ending_line=0 and tempo_line=0. Every
    team's flags are the season's in `log` (`season_flags`), and its paces and fourth-down
    habits add the season's own (`season_pace`, `season_go`)."""
    looks = team_looks(log, model, history, coaches)
    style = team_tempo(log, model, games).join(team_pass(log, model, games), how="outer").join(looks, how="outer") \
        .join(team_endings(log, model, games), how="outer")
    history = log if history is None else history
    if "coach" in history:
        style = style.join(team_calls(history, model, coaches), how="outer")
    # The season's own pace and fourth-down calls, for every team (phase 9 step 4).
    pace, hurry_pace = season_pace(log, model)
    for k, v in (("pace", pace), ("hurry_pace", hurry_pace)):
        style[k] = style[k].fillna(0.0) + v if k in style else v
    go = season_go(log, model, style.fillna(0.0))
    for k, v in (("go", go), ("go_late", GO_LATE_SLOPE * go)):
        style[k] = style[k].fillna(0.0) + v if k in style else v
    if games is not None and qmap is not None and "defence" in log:
        style = style.join(team_runs(log, model, games, qmap, style.fillna(0.0)), how="outer")
    style = style.reindex(columns=list(STYLE)).fillna(0.0)
    style["flags"] = season_flags(log, model)
    return style


class QualityMap:
    """Turns the points a betting line expects of each side into the two offences' quality,
    from how scoring moves with quality in simulated games.

    A line already prices in how a team plays: a pass-happy or fast team needs less quality
    to score what its line expects. So the map is fitted on simulated games with random
    qualities and styles. Each side's points are regressed on its own and its opponent's
    quality and style, with the bend when the offences are far from neutral (two good
    offences score more together than their separate edges add up to) and when a style is
    far from the league's (very fast and very slow teams both run more plays than a
    straight line says). Each game's two qualities are then solved for together, by
    Newton's method, for each side's line plus the model's line_level: the line sets which
    team is the stronger and by how much, and the recent seasons' real scoring the level
    (phase 9 step 5)."""

    # A little wider than real teams' habits as `replay` plays them: 1.2 times the root mean
    # square of each over 2021-26 games, with each season's team styles (`team_style`) and
    # each game's plan (`game_plans`; phase 2 step 15). The league used to draw them with
    # about twice the variance (from the spread of real teams' raw habits, before team_style
    # shrinks them): replayed teams' standardised squared habits came to 0.51 of the league's
    # on average. How scoring bends with quality depends on the habits, so that map's quality
    # curve was fitted where real teams don't play. Replaying 2025-26 32 times on four map
    # seeds, teams whose lines implied 18 to 22 points scored 0.33 under them and those at 26
    # to 28 0.36 over; on this league's, from 18 to 26 points within 0.05 on average, and at
    # 26 to 28 0.19 over.
    STYLE_SD = {"lean": 0.28, "lean_red_zone": 0.4, "lean_third": 0.5, "lean_half_end": 0.45, "lean_game_end": 0.35,
                "pace": 1.2, "hurry": 1.4, "hurry_behind": 1.2, "hurry_pace": 2.9, "go": 0.55, "go_late": 0.29,
                "two_point": 0.26, "gun": 0.91, "play_action": 0.34, "pers_12": 0.87, "pers_21": 1.8, "pers_13": 1.4,
                "pers_other": 1.3, "gun_run": 0.97, "pers_12_run": 0.63, "pers_21_run": 1.9, "pers_13_run": 1.5,
                "pers_other_run": 1.6, "behind": 0.22, "deep": 0.16, "sack": 0.25, "scramble": 0.6, "behind_long": 0.19,
                "deep_long": 0.21, "sack_long": 0.092, "scramble_long": 0.032, "run_edge": 0.063, "run_stop": 0.062}
    QUALITY_TERMS = ("base", "own quality", "opponent's quality", "own x opponent's", "own squared",
                     "opponent's squared", "own cubed", "opponent's cubed", "own squared x opponent's",
                     "own x opponent's squared")
    # The powers of the side's own quality and its opponent's in each of QUALITY_TERMS. Since
    # phase 9 step 5 an edge reaches beyond the better of two plays (engine.QUALITY_MAX), where
    # each unit of it is worth less, so the curve bends the other way at its ends: cubed terms.
    POWERS = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (3, 0), (0, 3), (2, 1), (1, 2))
    # The simulated games' qualities: from -CORE to CORE, where most lines put teams, but for
    # WIDE_SHARE of offences, from anywhere the engine plays, so that the curve holds at its ends.
    CORE, WIDE_SHARE = 0.8, 0.25
    # Added to every side's line (the model's line_level; a map made without a model, none).
    level = 0.0

    def __init__(self, model: M.GameModel, n: int = 40000, seed: int = 0, run_quality: float = M.RUN_QUALITY):
        rng = np.random.default_rng(seed)
        self.names = tuple(self.STYLE_SD)
        self.run_quality = run_quality
        self.level = float(model.line_level)
        q = rng.uniform(-self.CORE, self.CORE, (2, n))
        wide = rng.random((2, n)) < self.WIDE_SHARE
        q[wide] = rng.uniform(-QUALITY_MAX, QUALITY_MAX, int(wide.sum()))
        style = {k: sd * rng.standard_normal((2, n)) for k, sd in self.STYLE_SD.items()}
        stats, _ = simulate(model, n, rng, quality=q, run_quality=run_quality, **engine_style(style))
        x = np.vstack([_terms(q, style, self.names, 0), _terms(q, style, self.names, 1)])
        y = np.r_[stats["points"][0], stats["points"][1]]
        self.coef = np.linalg.lstsq(x, y, rcond=None)[0]
        # Both offences neutral, and how a side's points move with each quality near there.
        self.base, self.a, self.b = (float(v) for v in self.coef[:3])

    @property
    def terms(self) -> list[str]:
        return [*self.QUALITY_TERMS] + [f"{side} {k}{power}" for k in self.names for power in ("", " squared")
                                        for side in ("own", "opponent's")]

    def curve(self, own, opp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What a side's own quality and its opponent's give its points, beyond the base, and
        how that moves with each of them."""
        own, opp = np.asarray(own, float), np.asarray(opp, float)
        f, d_own, d_opp = np.zeros_like(own), np.zeros_like(own), np.zeros_like(own)
        for c, (a, b) in zip(self.coef[1:len(self.POWERS)], self.POWERS[1:]):
            f = f + c * own ** a * opp ** b
            if a:
                d_own = d_own + c * a * own ** (a - 1) * opp ** b
            if b:
                d_opp = d_opp + c * b * own ** a * opp ** (b - 1)
        return f, d_own, d_opp

    def __call__(self, implied_home, implied_away, style: dict | None = None) -> np.ndarray:
        """Shape (2, len) array of qualities for home (row 0) and away (row 1), each side's for
        its line plus `level`. style: each team's habits by name, each of shape (2, len); a
        habit left out is the league's."""
        i = np.vstack([np.asarray(implied_home, float), np.asarray(implied_away, float)]) + self.level
        c, n_q = self.coef, len(self.POWERS)
        # What each side needs from quality: its line, less what both teams' styles give it.
        given = np.full_like(i, c[0])
        for j, k in enumerate(self.names):
            v = np.zeros_like(i) if style is None or k not in style else np.asarray(style[k], float)
            own, opp, own2, opp2 = c[n_q + 4 * j: n_q + 4 + 4 * j]
            given += own * v + opp * v[::-1] + own2 * v ** 2 + opp2 * v[::-1] ** 2
        r = i - given
        det = self.a * self.a - self.b * self.b
        q = np.clip(np.vstack([self.a * r[0] - self.b * r[1], self.a * r[1] - self.b * r[0]]) / det,
                    -QUALITY_MAX, QUALITY_MAX)
        for _ in range(12):
            f0, d00, d01 = self.curve(q[0], q[1])
            f1, d11, d10 = self.curve(q[1], q[0])
            f0, f1 = f0 - r[0], f1 - r[1]
            det = d00 * d11 - d01 * d10
            q = np.clip(q - np.vstack([d11 * f0 - d01 * f1, d00 * f1 - d10 * f0]) / det, -QUALITY_MAX, QUALITY_MAX)
        return q


def _terms(q, style: dict, names, side) -> np.ndarray:
    """The QualityMap's regression terms for one side of each game (shape (n, 10 + 4 * habits)):
    the quality terms (QualityMap.POWERS), then for each habit its own and the opponent's value
    and their squares."""
    o, p = side, 1 - side
    cols = [q[o] ** a * q[p] ** b for a, b in QualityMap.POWERS]
    for k in names:
        v = style[k] if k in style else np.zeros_like(q)
        cols += [v[o], v[p], v[o] ** 2, v[p] ** 2]
    return np.column_stack(cols)


def _game_habits(style: pd.DataFrame | None, home: pd.Series, away: pd.Series) -> dict:
    """Each habit of STYLE in `style` for the home (row 0) and away (row 1) team of each game,
    shape (2, games); a team left out plays the league's."""
    if style is None:
        return {}
    return {k: np.vstack([home.map(style[k]).fillna(0.0).to_numpy(), away.map(style[k]).fillna(0.0).to_numpy()])
            for k in STYLE if k in style}


def game_plans(habits: dict, implied_home, implied_away, plan_line: float = PLAN_LINE,
               ending_line: float = 1.0, tempo_line: float = 1.0) -> dict:
    """Each game's habits (by name, each of shape (2, games), as `_game_habits` gives them)
    with each offence's plan for it: its pass habits in models.PASS_SITUATIONS plus what its
    line gives it (plan_line times PASS_SLOPE for each point it is expected to score over
    LINE_CENTRE), and outside the late windows the pass_against of the defence it faces,
    which the engine knows no other way (it is left out); and its ending habits plus what
    its line gives them (ending_line times ENDING_LINE for each point: row 0 to
    models.ENDING_HABITS, and what row 1 adds to it to LONG_ENDING_HABITS); and its tempo
    habits plus what its line and home field give them (tempo_line times HURRY_LINE for each
    point to hurry and hurry_behind, and HURRY_HOME and PACE_HOME, half of each to the home
    team, row 0, and taken off the away team)."""
    out = {k: v for k, v in habits.items() if k != "pass_against"}
    implied = np.vstack([np.asarray(implied_home, float), np.asarray(implied_away, float)])
    against = habits.get("pass_against")
    for j, k in enumerate(M.PASS_SITUATIONS):
        lean = out.get(k, 0.0) + plan_line * PASS_SLOPE[j] * (implied - LINE_CENTRE)
        if against is not None and j < 3:       # early downs, red zone, third down
            lean = lean + np.asarray(against, float)[::-1]
        out[k] = lean
    if ending_line:
        points = ending_line * (implied - LINE_CENTRE)
        for k, j in M.ENDING_HABITS.items():
            out[k] = out.get(k, 0.0) + ENDING_LINE[0, j] * points
        for k, j in M.LONG_ENDING_HABITS.items():
            out[k] = out.get(k, 0.0) + (ENDING_LINE[1, j] - ENDING_LINE[0, j]) * points
    if tempo_line:
        points = tempo_line * (implied - LINE_CENTRE)
        home = tempo_line * np.array([[0.5], [-0.5]]) * np.ones_like(implied)
        for k, slope in zip(("hurry", "hurry_behind"), HURRY_LINE):
            out[k] = out.get(k, 0.0) + slope * points + HURRY_HOME * home
        for k in ("pace", "hurry_pace"):
            out[k] = out.get(k, 0.0) + PACE_HOME * home
    return out


def pass_offsets(log: pd.DataFrame, games: pd.DataFrame, plan_line: float = PLAN_LINE) -> np.ndarray:
    """What each snap's line adds to an average offence's log-odds of a dropback in the
    engine (`game_plans`: plan_line times PASS_SLOPE in the snap's models.PASS_SITUATIONS for
    each point its line expects of it over LINE_CENTRE); 0 where `games` has no line. The
    league's pass model fits its shifts by state over these (models.fit's pass_offset)."""
    qtr, hs, gs = (log[c].to_numpy() for c in ("qtr", "half_sec", "game_sec"))
    situation = M.pass_situation(qtr, late_window(qtr, hs, gs), log["down"].to_numpy(), log["yl"].to_numpy())
    points = np.nan_to_num(own_implied(log, games) - LINE_CENTRE)
    return plan_line * np.asarray(PASS_SLOPE)[situation] * points


def hurry_offsets(log: pd.DataFrame, games: pd.DataFrame, tempo_line: float = 1.0) -> np.ndarray:
    """What each snap's line and home field add to an average offence's log-odds of going to
    the line without a huddle in the engine, where it adds them (`game_plans`: tempo_line
    times HURRY_LINE, by whether the offence is down 9 or more, for each point its line
    expects of it over LINE_CENTRE, 0 where `games` has no line; and HURRY_HOME, half to the
    home offence and half off the away one). The league's choice model fits its shifts by
    state over these (models.fit's hurry_offset), outside the late windows."""
    points = tempo_line * np.nan_to_num(own_implied(log, games) - LINE_CENTRE)
    home = tempo_line * (log["home_off"].to_numpy() - 0.5)
    behind = (log["off_score"] - log["def_score"]).to_numpy() <= -9
    return np.where(behind, HURRY_LINE[1], HURRY_LINE[0]) * points + HURRY_HOME * home


def with_line_offsets(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """`log` with the columns models.fit fits the league's shifts by state over, pass_offset
    and hurry_offset, and the one it reads the recent seasons' scoring against the lines
    from: implied, the points each row's offence was expected to score (`own_implied`)."""
    return log.assign(pass_offset=pass_offsets(log, games), hurry_offset=hurry_offsets(log, games),
                      implied=own_implied(log, games))


def implied_points(games: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Home and away points the spread and total imply (spread_line: home favoured by)."""
    total, spread = games["total_line"].to_numpy(float), games["spread_line"].to_numpy(float)
    return total / 2 + spread / 2, total / 2 - spread / 2


def own_implied(log: pd.DataFrame, games: pd.DataFrame) -> np.ndarray:
    """The points the betting line expected of each row's offence (log: game and home_off;
    NaN where `games` has no line for the game)."""
    g = games.dropna(subset=["spread_line", "total_line"])
    ih, ia = implied_points(g)
    home = log["game"].map(pd.Series(ih, index=g["game"].to_numpy())).to_numpy(float)
    away = log["game"].map(pd.Series(ia, index=g["game"].to_numpy())).to_numpy(float)
    return np.where(log["home_off"].to_numpy() == 1, home, away)


def replay(model: M.GameModel, games: pd.DataFrame, style: pd.DataFrame | None = None, reps: int = 2, seed: int = 0,
           qmap: QualityMap | None = None, run_quality: float = M.RUN_QUALITY, log_games: bool = True,
           plan_line: float = PLAN_LINE, ending_line: float = 1.0, tempo_line: float = 1.0, on_play=None,
           on_try=None, shifts: dict | None = None):
    """Simulate real games again, each `reps` times, with their betting lines and the
    teams' styles (one row per team, columns from STYLE; a team or habit left out is the
    league's), each offence's plan and endings following its line at `plan_line` and
    `ending_line`, and its tempo its line and home field at `tempo_line` (`game_plans`).
    `shifts` adds to habits game by game: by name, arrays of shape (2, games with a line)
    for the home and away teams. Games with a line are played in order, each `reps` times in
    a row; on_play and on_try go to the engine (players.Box). Returns (stats, log); log games
    are named '<game id>#<rep>'."""
    games = games.dropna(subset=["spread_line", "total_line"]).reset_index(drop=True)
    qmap = qmap or QualityMap(model, seed=seed, run_quality=run_quality)
    ih, ia = (np.repeat(v, reps) for v in implied_points(games))
    home = pd.Series(games["home_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy())
    away = pd.Series(games["away_team"].replace(TEAM_ALIASES).repeat(reps).to_numpy())
    habits = _game_habits(style, home, away)
    for k, v in (shifts or {}).items():
        habits[k] = habits.get(k, 0.0) + np.repeat(np.asarray(v, dtype=float).reshape(2, len(games)), reps, axis=1)
    habits = game_plans(habits, ih, ia, plan_line, ending_line, tempo_line)
    quality = qmap(ih, ia, habits)
    n = len(home)
    stats, log = simulate(model, n, np.random.default_rng(seed), quality=quality, run_quality=run_quality,
                          log_games=n if log_games else 0, on_play=on_play, on_try=on_try, **engine_style(habits))
    names = np.char.add(np.char.add(games["game"].repeat(reps).to_numpy().astype(str), "#"),
                        np.tile(np.arange(reps), len(games)).astype(str))
    if len(log):
        log["game"] = names[log["game"].to_numpy(int)]
    return stats, log
