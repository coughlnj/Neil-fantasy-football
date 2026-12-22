"""Play games snap by snap, with the real clock.

Every simulated game carries its own state: quarter and game clock, whether the clock is
running, the two-minute warning, each side's timeouts, who has the ball, down, distance,
field position and score. Each step, every game still going takes its next event:

  between plays   when a play ends, the defence may call a timeout; otherwise the offence
                  huddles, hurries to the line, spikes the ball or calls a timeout. It lets
                  the play clock run for as long as real offences did with that choice in
                  that situation, unless the two-minute warning or the end of the quarter
                  comes first;
  the snap        kneel, spike, field goal, punt, pass or run, chosen from the situation;
                  the result is a real play from a similar situation;
  after the play  the play's own seconds come off, and the clock stops or keeps running
                  by the rules (incompletions, out of bounds late in a half, scores,
                  changes of possession, flags).

Team 0 is the home team, team 1 the away team. All games advance together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .log import EVENTS, RESTART, RUNNING, STOPPED, late_window

KICKOFF, SCRIM, PAT, OVER = 0, 1, 2, 3
CODE = {name: i for i, name in enumerate(EVENTS)}
LOG_COLUMNS = ["game", "qtr", "clock", "half_sec", "game_sec", "home_off", "off_score", "def_score", "off_to", "def_to",
               "event", "by_off", "down", "togo", "yl", "yards", "complete", "interception", "fumble_lost", "touchdown",
               "def_td", "safety", "oob", "first_down", "penalty", "pen_yards", "fg_made", "kick_distance", "xp_good",
               "two_pt_good", "no_huddle", "shotgun", "play_action", "personnel", "clock_before", "air_yards",
               "touchback", "pre_snap", "own_yards", "source", "passer", "receiver", "carrier", "left", "onside",
               "kick_formation"]
# NaN where an event has none. `yards` is where the next snap is (penalties after the play
# included); `own_yards` the play's own, as the official play-by-play counts them; `source`
# the real event a snap, flag, punt or kickoff was drawn from (its number in model.sources);
# `passer`, `receiver` and `carrier` the players on_play and on_try picked (their IDs),
# `left` those whose last play it was (on_play's: the regulars the player layer takes out),
# `onside` 1 for a kickoff drawn from a real onside kick, and `kick_formation` 1 or 2 for a
# flag in punt or field goal formation (an "other" row, as real logs have them).
UNSET = ("by_off", "kick_distance", "air_yards", "play_action", "personnel", "own_yards", "source", "passer",
         "receiver", "carrier", "left")
STATS = ["points", "plays", "dropbacks", "pass_att", "completions", "pass_yards", "pass_td", "interceptions", "sacks",
         "rush_att", "rush_yards", "rush_td", "fumbles_lost", "fg_att", "fg_made", "punts", "return_td", "defence_td",
         "safeties", "timeouts"]
# A defence more points down than this lets a leader's kneel-downs run out the clock, and the
# leader kneels without counting its timeouts. One closer keeps stopping the clock: in the
# last two minutes of 2021-26 games, defences down 9 to 16 called a timeout after 48% of the
# plays that left the clock running (2021-24; 66% in 2025-26), those down 17 or more after 6%
# (1%). Phase 9 step 4 took it from 8 points (a defence two scores down conceded) to 16.
CONCEDE = 16
# Each offence's edge goes up to this either way. Up to 1 it is the chance of keeping the
# better (or worse) of two plays, and beyond that the chance of keeping the better of that
# one and a third, so that the lines at the ends of the league's are within reach (phase 9
# step 5: at 0.95, the edge of two plays, the engine could not hold a team under about 17.6
# points against an average one).
QUALITY_MAX = 1.95


def reaches_two_minutes(before, after) -> np.ndarray:
    """Whether the clock ran from above 2:00 to 2:00 or less, in the whole seconds the log
    keeps (it cuts the clock down to the second): the two-minute warning then comes, as the
    log's reading (`log.clock_after`) has it. On the engine's exact clock a snap could come at
    120.4 seconds with the clock running and be logged at 2:00, which real games almost never
    have (1 such snap in 480 games of 2025-26, the engine's 0.05 a game before phase 9 step 4)."""
    whole_before = np.floor(np.asarray(before, dtype=float) + 1e-6)
    return (whole_before > 120) & (np.floor(np.asarray(after, dtype=float) + 1e-6) <= 120)


def _per_game(value, n) -> np.ndarray:
    """A per-team setting as shape (2, n): one value per team, or already one per game."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.full((2, n), float(a))
    if a.ndim == 1:
        return np.repeat(a[:, None], n, axis=1)
    return a


class _Recorder:
    """Keeps the event log of the first `n_log` games."""

    def __init__(self, n_log: int):
        self.n_log = n_log
        self.parts: list[dict] = []

    def add(self, games: np.ndarray, **cols):
        if self.n_log <= 0 or len(games) == 0:
            return
        keep = games < self.n_log
        if not keep.any():
            return
        part = {"game": games[keep]}
        for name, value in cols.items():
            value = np.asarray(value)
            part[name] = value[keep] if value.ndim else np.full(int(keep.sum()), value)
        part["order"] = np.full(int(keep.sum()), len(self.parts))
        self.parts.append(part)

    def frame(self, season_type: str) -> pd.DataFrame:
        if not self.parts:
            return pd.DataFrame(columns=LOG_COLUMNS)
        frame = pd.concat([pd.DataFrame(p) for p in self.parts], ignore_index=True)
        frame = frame.sort_values(["game", "order"], kind="stable").drop(columns="order").reset_index(drop=True)
        frame["event"] = np.asarray(EVENTS, dtype=object)[frame["event"].to_numpy(int)]
        for col in LOG_COLUMNS:
            if col not in frame:
                frame[col] = np.nan
        frame = frame[LOG_COLUMNS].copy()
        code = frame["personnel"].to_numpy(float)
        known = np.isfinite(code)
        names = np.full(len(frame), None, dtype=object)
        names[known] = np.asarray(M.PERSONNEL, dtype=object)[code[known].astype(int)]
        frame["personnel"] = names
        flags = [c for c in LOG_COLUMNS if c not in UNSET]
        frame[flags] = frame[flags].fillna(0)
        # Game clocks are kept to the whole second, as on the official play-by-play.
        whole = np.floor(frame["clock"].to_numpy(float) + 1e-6)
        shift = whole - frame["clock"].to_numpy(float)
        frame["clock"] = whole
        frame["half_sec"] = np.round(frame["half_sec"] + shift)
        frame["game_sec"] = np.where(frame["qtr"] <= 4, np.round(frame["game_sec"] + shift), 0.0)
        frame["seq"] = frame.groupby("game").cumcount()
        same = frame["game"].eq(frame["game"].shift(-1)) & frame["qtr"].eq(frame["qtr"].shift(-1))
        frame["elapsed"] = (frame["clock"] - frame["clock"].shift(-1)).where(same)
        frame["late"] = late_window(frame["qtr"], frame["half_sec"], frame["game_sec"]).astype(int)
        frame["season_type"] = season_type
        return frame


def simulate(model: M.GameModel, n: int, rng: np.random.Generator, quality=0.0, run_quality: float = M.RUN_QUALITY,
             pass_lean=0.0, lean_red_zone=0.0, lean_third=0.0, lean_half_end=0.0, lean_game_end=0.0, pace=0.0,
             hurry=0.0, hurry_behind=0.0, hurry_pace=0.0, go=0.0, go_late=0.0, two_point=0.0, run_edge=0.0,
             run_stop=0.0, flags=0.0, looks: dict | None = None, endings: dict | None = None, season_type: str = "REG",
             log_games: int = 0, on_play=None, on_try=None, max_steps: int = 700, threads: int | None = 1):
    """Simulate one matchup n times.

    quality: each offence's edge, from -QUALITY_MAX to QUALITY_MAX (a second real play of the
      same look and ending is drawn and the better, or worse, one kept with this probability;
      one that ended differently, complete rather than incomplete or kept rather than turned
      over, only part of the time: model.swap_complete, model.swap_turnover; and one that
      succeeded where the first had too, models.play_success, only model.swap_success of the
      time. Beyond 1 either way, a third is drawn and weighed against the one kept, as the
      second was, with the chance of what is beyond 1).
      One value per team, or shape (2, n). Each game adds its own draws around it:
      model.team_sd for each offence, model.game_sd for both. Each offence's pass habit
      moves by its own draw too (model.plan_sd), outside the late windows.
    run_quality: how strongly quality applies to designed runs relative to dropbacks.
    run_edge: added to each offence's quality on its runs (after run_quality); run_stop:
      taken off the quality of the runs against each team's defence. Each per team or
      shape (2, n); rows are teams, so row 0's run_stop applies to row 1's runs.
    pass_lean: added to each offence's pass-or-run log-odds on early downs outside the
      opponent's 20; lean_red_zone, lean_third, lean_half_end and lean_game_end instead in
      the other situations of models.PASS_SITUATIONS. Each per team or shape (2, n).
    pace: seconds each offence takes before a huddled snap over the league average (normal
      tempo, or the clock restarting on the referee's signal); hurry_pace: the same before
      a snap without a huddle.
    hurry: added to each offence's log-odds of going to the line without a huddle before
      first to third down, outside the last two minutes of the first half and the last five
      of the game; hurry_behind: the same when down 9 or more. Each per team or shape (2, n).
      Each game moves pace and both no-huddle habits by its own draws (model.hurry_game_sd,
      model.pace_game_sd and the rest; models.HURRY_GAME_SD), the no-huddle ones centred to
      keep the habits' chances over games.
    go: added to each offence's log-odds of going for it on fourth down (against punting or
      kicking a field goal), outside the late windows of each half; go_late: the same in
      them and in overtime. two_point: added to the log-odds of going for two after a
      touchdown. Each per team or shape (2, n).
    looks: each offence's look habits, by the names of models.LOOK_HABITS (shotgun,
      play-action and personnel groups on dropbacks and runs; each per team or shape (2,
      n)): shifts in log-odds to the mix of looks among the real plays a snap draws from. A
      habit left out is the league's.
    endings: each offence's ending habits, by the names of models.ENDING_HABITS (throws at or
      behind the line, deep throws, sacks and scrambles; each per team or shape (2, n)):
      shifts in log-odds, each over a pass thrown 1 to 19 yards, to how the real plays of a
      dropback's look in its window ended; and by the names of models.LONG_ENDING_HABITS,
      what it adds to them on third and fourth down with 7 or more to go. A habit left out
      is the league's. Each game moves each offence's ending habits by draws of their own
      (model.ending_day_sd; models.ENDING_DAY_SD), centred to keep its shares over games.
    flags: the log of how much more often flags come in each team's games than the model has them
      (models.flag_rate; teams.season_flags: the season's, the same for every team); a game's flags
      come at the mean of its two teams', on every flag the engine draws (scrimmage snaps, kicks
      and tries, and punts' and kickoffs' share flagged), each game's own factor
      (model.flag_game_sd) on top. Per team or shape (2, n).
    log_games: keep the event log of this many games (see log.py).
    on_play: optional callback(games, offence, play) for the dropbacks and runs of each step,
      to attach players (players.Box). play holds arrays: event (codes of CODE), complete,
      interception, fumble_lost, target (a pass thrown to a receiver; NaN where the pool
      does not say), scored, air_yards, yards (what a player is credited with: the real
      play's own yards, penalties after it left out; to the goal line on a touchdown; where
      it stopped when a touchdown from farther out falls short), gain (where the next snap
      is), the snap's yl, down, togo, qtr, half_sec and diff (the offence's lead), and the
      play's shotgun (0/1) and personnel (index in models.PERSONNEL; NaN where unknown).
      What it returns, if a dict of arrays (passer, receiver, carrier: the players it
      picked), is logged with each play.
    on_try: optional callback(games, offence) for the two-point tries that succeed; what it
      returns is logged with them, as on_play's.

    threads: threads each decision model may use (None: as many as it likes). The models
      are asked about small batches at every step, where extra threads barely help on an
      idle machine (2,000 games: 2.5s against 3.2s with one) and, when other programs
      keep the processor busy, make the engine several times slower (15.7s against 3.4s).

    Returns (stats, log): stats[name] has shape (2, n); log is a DataFrame (empty unless
    log_games > 0)."""
    style = {"lean": pass_lean, "lean_red_zone": lean_red_zone, "lean_third": lean_third, "lean_half_end": lean_half_end,
             "lean_game_end": lean_game_end, "pace": pace, "hurry": hurry, "hurry_behind": hurry_behind,
             "hurry_pace": hurry_pace, "go": go, "go_late": go_late, "two_point": two_point, "run_edge": run_edge,
             "run_stop": run_stop, "flags": flags, "looks": looks or {}, "endings": endings or {}}
    if threads is not None:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=threads, user_api="openmp"):
            return _simulate(model, n, rng, quality, run_quality, style, season_type, log_games, on_play, on_try,
                             max_steps)
    return _simulate(model, n, rng, quality, run_quality, style, season_type, log_games, on_play, on_try, max_steps)


def _day_draw(sd: float, corr: float, plan, rng: np.random.Generator, n: int):
    """A draw for each offence on the day with spread sd (None if 0), correlated corr with the
    game plan's standard draw (plan, shape (2, n); None: no plan drawn)."""
    if sd <= 0:
        return None
    z = rng.standard_normal((2, n))
    if plan is not None and corr:
        z = corr * plan + np.sqrt(1.0 - corr * corr) * z
    return sd * z


def _simulate(model, n, rng, quality, run_quality, style, season_type, log_games, on_play, on_try, max_steps):
    quality = _per_game(quality, n)
    if model.team_sd > 0 or model.game_sd > 0:
        # What the line doesn't know: each offence's form on the day, and conditions both share.
        quality = quality + model.team_sd * rng.standard_normal((2, n)) + model.game_sd * rng.standard_normal(n)
    quality = np.clip(quality, -QUALITY_MAX, QUALITY_MAX)
    pace, hurry_pace = (_per_game(style[k], n) for k in ("pace", "hurry_pace"))
    # Each offence's pass habit in each of the situations of models.PASS_SITUATIONS, with its
    # game plan on the day outside the late windows (early downs, red zone, third down).
    leans = np.stack([_per_game(style[k], n) for k in M.PASS_SITUATIONS])
    plan = None
    if model.plan_sd > 0:
        plan = rng.standard_normal((2, n))
        leans[:3] = leans[:3] + model.plan_sd * plan
    # Named apart from `hurry`, each step's choice to go to the line without a huddle.
    habit_close, habit_behind = _per_game(style["hurry"], n), _per_game(style["hurry_behind"], n)
    hurry_habit = bool(np.any(habit_close != 0) or np.any(habit_behind != 0))
    # Each offence's tempo on the day (models.HURRY_GAME_SD): its no-huddle habit moves by a
    # draw of its own (down 9 or more, part of that and a part of its own), centred where it
    # is played so that its share over games stays its habit's; and its pace before huddled
    # snaps by a draw that goes with that one (model.tempo_game_corr) and one both offences share.
    hurry_day = None
    if model.hurry_game_sd > 0 or model.behind_game_sd > 0:
        z = rng.standard_normal((2, 2, n))
        hurry_day = model.hurry_game_sd * z[0]
        behind_day = model.behind_game_slope * hurry_day + model.behind_game_sd * z[1]
        behind_sd = float(np.hypot(model.behind_game_slope * model.hurry_game_sd, model.behind_game_sd))
        hurry_habit = True
    if model.pace_game_sd > 0 or model.pace_shared_sd > 0:
        own = rng.standard_normal((2, n))
        if hurry_day is not None and model.hurry_game_sd > 0 and model.tempo_game_corr:
            rho = model.tempo_game_corr
            own = rho * z[0] + np.sqrt(1.0 - rho * rho) * own
        pace = pace + model.pace_game_sd * own + model.pace_shared_sd * rng.standard_normal(n)
    # How often flags come in each game: its season's (the mean of its two teams' styles) and its
    # own factor, the crew and the game (models.FLAG_GAME_SD), with a mean of 1 over games.
    flag_level = np.exp(_per_game(style["flags"], n).mean(axis=0))
    flag_sd = getattr(model, "flag_game_sd", 0.0)
    if flag_sd > 0:
        flag_level = flag_level * np.exp(flag_sd * rng.standard_normal(n) - 0.5 * flag_sd * flag_sd)
    # Fourth-down and two-point habits (log-odds shifts), each offence's.
    go_normal, go_late, two_habit = (_per_game(style[k], n) for k in ("go", "go_late", "two_point"))
    go_habit, two_on = bool(np.any(go_normal != 0) or np.any(go_late != 0)), bool(np.any(two_habit != 0))
    # Each offence's passing day (models.ENDING_DAY_SD): its quality on dropbacks moves by a
    # draw that goes with its game plan's, and its quality on runs by one the plan goes against
    # (a team that passes more that day passes better and runs worse).
    pass_day = _day_draw(getattr(model, "pass_day_sd", 0.0), getattr(model, "pass_day_plan", 0.0), plan, rng, n)
    run_day = _day_draw(getattr(model, "run_day_sd", 0.0), -getattr(model, "run_day_plan", 0.0), plan, rng, n)
    # Each offence's strength on runs: its quality there, its own edge and the defence's.
    run_q = quality * run_quality + _per_game(style["run_edge"], n) - _per_game(style["run_stop"], n)[::-1]
    if run_day is not None:
        run_q = run_q + run_day
    run_q = np.clip(run_q, -QUALITY_MAX, QUALITY_MAX)
    if pass_day is not None:
        quality = np.clip(quality + pass_day, -QUALITY_MAX, QUALITY_MAX)
    # Look habits: shape (2 teams, n games, 2 kinds of play (dropback, run), look features).
    look_habit = np.zeros((2, n, 2, M.LOOK_FEATURES.shape[1]))
    for name, value in style["looks"].items():
        kind, feature = M.LOOK_HABITS[name]
        look_habit[:, :, kind, feature] = _per_game(value, n)
    tilted = model.plays.look_key is not None
    # Ending habits: shape (2 teams, n games, 2 (other dropbacks, third and fourth down with 7
    # or more to go), ending features), for pools that keep endings.
    ending_habit = np.zeros((2, n, 2, M.ENDING_FEATURES.shape[1]))
    for name, value in style["endings"].items():
        if name in M.LONG_ENDING_HABITS:
            ending_habit[:, :, 1, M.LONG_ENDING_HABITS[name]] += _per_game(value, n)
        else:
            ending_habit[:, :, :, M.ENDING_HABITS[name]] += _per_game(value, n)[:, :, None]
    # How each offence's dropbacks end on the day (models.ENDING_DAY_SD): each ending habit,
    # sacks among them, moves by a draw of its own, the draws correlated, each centred so that
    # the offence's shares over games stay its habits'.
    ending_sd = getattr(model, "ending_day_sd", None)
    if ending_sd is not None and np.any(np.asarray(ending_sd) > 0):
        sd = np.asarray(ending_sd, float)
        draws = rng.standard_normal((len(sd), 2, n))
        corr = getattr(model, "ending_day_corr", None)
        if corr is not None:
            draws = np.tensordot(np.linalg.cholesky(np.asarray(corr, float)), draws, axes=1)
        for j in M.ENDING_HABITS.values():
            if sd[j] > 0:
                rate = M.ENDING_RATES[j]
                centre = M.logit_centre(np.log(rate / (1.0 - rate)), sd[j])
                ending_habit[:, :, :, j] += (sd[j] * draws[j] - centre)[:, :, None]
    ended = model.plays.ending_key is not None
    post = season_type == "POST"
    col = model.plays.columns
    # An offence that needs the clock stopped near the end of a half (models.URGENT) shifts how
    # its dropbacks end, and within the look and ending drawn keeps a play that would leave the
    # clock running only with its state's weight, else draws again (phase 2 step 16).
    urgent_on = ended and getattr(model, "urgent_clock", None) is not None
    if urgent_on:
        pool_stops = M.clock_stops(col)
        clock_beta = np.column_stack([np.zeros(len(model.urgent_clock)), model.urgent_clock])
        clock_keep = np.exp(clock_beta - clock_beta.max(axis=1, keepdims=True))
    ends = M.play_end(col)
    success_swap = model.swap_success < 1
    partial_swap = model.swap_complete < 1 or model.swap_turnover < 1 or success_swap
    if success_swap:
        pool_lost = (col["interception"] + col["fumble_lost"]) > 0
        pool_first = (col["penalty"] == 1) & (col["auto_first"] == 1)
    codes = {"plays": np.array([CODE[e] for e in col["event"]]),
             "hail": np.array([CODE[e] for e in model.hail.columns["event"]])}
    RUN, PASS, SACK, SCRAMBLE = CODE["run"], CODE["pass"], CODE["sack"], CODE["scramble"]
    base_duration = np.zeros(len(EVENTS))
    base_duration[[RUN, PASS, SACK, SCRAMBLE]] = [M.DURATION_BASE[n] for n in ("run", "pass", "sack", "scramble")]
    stats = {name: np.zeros((2, n), dtype=np.float32) for name in STATS}
    score = stats["points"]
    rec = _Recorder(log_games)

    qtr = np.ones(n, dtype=np.int64)
    clock = np.full(n, 900.0)
    pos = rng.integers(0, 2, n)                 # who has the ball (on a kickoff: who receives it)
    first_receiver = pos.copy()
    phase = np.full(n, KICKOFF)
    down = np.ones(n, dtype=np.int64)
    togo = np.full(n, 10.0)
    yl = np.full(n, 75.0)
    tos = np.full((2, n), 3, dtype=np.int64)
    cstate = np.full(n, STOPPED)
    warned = np.zeros(n, dtype=bool)            # two-minute warning given this half
    ot_done = np.zeros(n, dtype=np.int64)       # possessions finished in overtime
    free_kick = np.zeros(n, dtype=bool)         # the next kickoff follows a safety
    # Whether the last event was a flag that wiped out a snap, and of what kind (models.AFTER_*;
    # AFTER_OOB: none). Where the clock restarts on the referee's signal (after a play out of
    # bounds, or after a flag if it was running and it isn't late in the half: log.clock_after),
    # the offence's wait before the next snap comes from real ones after the same; and right
    # after a flag offences seldom hurry to the line (models.fit's flag_hurry; phase 9 step 3).
    after_flag = np.zeros(n, dtype=np.int8)
    restart_kinds = len(model.restart.start) // 2
    kneeling = np.zeros(n, dtype=bool)          # the offence has started kneeling this possession
    # As of each game's last snap: the offence (-1 after a kickoff), the quarter, and whether the
    # two-minute warning had come. A snap after a change in any of them is a fresh one, before
    # which the offence huddles (models.fit, phase 2 step 14).
    last_off = np.full(n, -1)
    last_qtr = np.zeros(n, dtype=np.int64)
    last_warned = np.zeros(n, dtype=bool)
    active = np.ones(n, dtype=bool)

    def half_sec(g):
        return np.where(qtr[g] <= 4, clock[g] + 900.0 * ((qtr[g] == 1) | (qtr[g] == 3)), clock[g])

    def game_sec(g):
        return np.where(qtr[g] <= 4, clock[g] + 900.0 * (4 - qtr[g]), 0.0)

    def record(g, kind, **cols):
        if rec.n_log <= 0:
            return
        off = pos[g]
        base = dict(qtr=qtr[g], clock=clock[g].copy(), half_sec=half_sec(g), game_sec=game_sec(g),
                    home_off=(off == 0).astype(int), off_score=score[off, g].copy(), def_score=score[1 - off, g].copy(),
                    off_to=tos[off, g].copy(), def_to=tos[1 - off, g].copy(), event=np.full(len(g), CODE[kind]),
                    down=down[g].copy(), togo=togo[g].copy(), yl=yl[g].copy())
        base.update(cols)
        rec.add(g, **base)

    def marked(g, kind):
        """Flags on extra points (kind 0), two-point tries (1) and field goals (2) that stand, as
        often as real ones (models.fit's marks) by the games' flag level: columns for `record`.
        They change nothing else (drawn whether or not the games are logged)."""
        if getattr(model, "marks", None) is None or len(g) == 0:
            return {}
        kind = np.broadcast_to(np.asarray(kind, dtype=np.int64), (len(g),))
        on = rng.random(len(g)) < np.asarray(model.mark_rate)[kind] * flag_level[g]
        yards = np.zeros(len(g))
        if on.any():
            yards[on] = model.marks.columns["pen_yards"][model.marks.draw(kind[on], rng.random(int(on.sum())))]
        return {"penalty": on.astype(int), "pen_yards": yards}

    def turnover_on_downs(g):
        failed = g[down[g] > 4]
        pos[failed] = 1 - pos[failed]
        yl[failed] = 100 - yl[failed]
        new_series(failed)
        cstate[failed] = STOPPED
        possession_ends(failed)

    def new_series(g):
        kneeling[g] = False
        down[g] = 1
        togo[g] = np.minimum(10.0, yl[g])

    def possession_ends(g):
        """In overtime, count a finished possession."""
        ot = g[qtr[g] >= 5]
        ot_done[ot] += 1

    def check_overtime(g):
        """End overtime games that are decided: someone leads after both sides have had the
        ball, or the defence scored on the first possession."""
        ot = g[(qtr[g] >= 5) & active[g]]
        if len(ot):
            decided = score[0, ot] != score[1, ot]
            over = decided & (ot_done[ot] >= 2)
            active[ot[over]] = False
            phase[ot[over]] = OVER

    def end_quarter(g):
        """The quarter's clock has run out."""
        if len(g) == 0:
            return
        q = qtr[g]
        nxt = g[(q == 1) | (q == 3)]
        qtr[nxt] += 1
        clock[nxt] = 900.0
        cstate[nxt] = STOPPED
        half = g[q == 2]
        qtr[half], clock[half] = 3, 900.0
        tos[:, half] = 3
        warned[half] = False
        phase[half] = KICKOFF
        pos[half] = 1 - first_receiver[half]
        free_kick[half] = False
        cstate[half] = STOPPED
        reg = g[q == 4]
        tied = score[0, reg] == score[1, reg]
        done = reg[~tied]
        active[done], phase[done] = False, OVER
        extra = reg[tied]
        qtr[extra] = 5
        clock[extra] = 900.0 if post else 600.0
        tos[:, extra] = 3 if post else 2
        warned[extra] = False
        phase[extra] = KICKOFF
        pos[extra] = rng.integers(0, 2, len(extra))
        free_kick[extra] = False
        ot_done[extra] = 0
        cstate[extra] = STOPPED
        ot = g[q >= 5]
        if post:          # playoff overtime goes on in new periods
            clock[ot] = 900.0
            cstate[ot] = STOPPED
        else:
            active[ot], phase[ot] = False, OVER

    def run_clock(g, seconds):
        """Take seconds off during a play; the two-minute warning stops the clock after it."""
        before = clock[g].copy()
        clock[g] = np.maximum(before - seconds, 0.0)
        crossed = np.isin(qtr[g], [2, 4]) & ~warned[g] & reaches_two_minutes(before, clock[g])
        warned[g[crossed]] = True
        return crossed

    # ------------------------------------------------------------------ kickoffs
    def do_kickoffs(g):
        if len(g) == 0:
            return
        receiver = pos[g]
        kicker = 1 - receiver
        ko = model.kickoffs
        onside_kick = getattr(model, "onside_kick", None)
        if onside_kick is None or "onside" not in ko:
            row = rng.integers(0, len(ko["start"]), len(g))
        else:
            # The kicking side tries an onside kick where real sides do, asked only where it is
            # behind in the fourth quarter, and the kick is one of the real onside kicks or one
            # of the others (phase 9 step 2, models.ONSIDE_LEAF).
            lead = score[kicker, g] - score[receiver, g]
            asked = (qtr[g] == 4) & (lead < 0)
            onside = np.zeros(len(g), dtype=bool)
            if asked.any():
                k = g[asked]
                x = M.onside_frame(qtr[k], half_sec(k), game_sec(k), lead[asked], tos[kicker[asked], k],
                                   tos[receiver[asked], k])
                onside[asked] = rng.random(len(k)) < M.boosted_prob(onside_kick, x)
            # Flagged as often as the pool's own kicks of the kind, by the game's flag level.
            row = np.empty(len(g), dtype=np.int64)
            flagged = ko["penalty"] == 1
            for kind in (0, 1):
                rows, these = np.flatnonzero(ko["onside"] == kind), np.flatnonzero(onside == kind)
                fl = flagged[rows]
                want = rng.random(len(these)) < np.minimum(fl.mean() * flag_level[g[these]], 1.0)
                for f in (True, False):
                    r = rows[fl == f] if (fl == f).any() else rows
                    pick = these[want == f]
                    row[pick] = r[rng.integers(0, len(r), len(pick))]
        start = ko["start"][row].copy()
        safety_kick = free_kick[g]
        start[safety_kick] = np.clip(start[safety_kick] - 12, 30, 80)
        ret, kept, secs = ko["return_td"][row], ko["recovered"][row], ko["seconds"][row]
        # The real kick's touchback (2021-26: 453 of 15,953 kickoffs ran no time without one,
        # onside kicks, kicks out of bounds and fair catches among them).
        touchback = ko["touchback"][row] if "touchback" in ko else (secs == 0).astype(int)
        record(g, "kickoff", touchdown=ret.astype(int), touchback=touchback, clock_before=STOPPED,
               penalty=ko["penalty"][row], pen_yards=ko["pen_yards"][row] if "pen_yards" in ko else 0,
               source=ko["source"][row] if "source" in ko else np.nan,
               onside=ko["onside"][row] if "onside" in ko else 0)
        free_kick[g] = False
        last_off[g] = -1
        crossed = run_clock(g, secs)
        cstate[g] = STOPPED
        if ret.any():
            k = g[ret]
            score[receiver[ret], k] += 6
            stats["return_td"][receiver[ret], k] += 1
            phase[k] = PAT
            check_touchdown_win(k, receiver[ret])
        plain = ~ret
        k = g[plain]
        pos[k] = np.where(kept[plain], kicker[plain], receiver[plain])
        yl[k] = np.clip(start[plain], 1, 99)
        new_series(k)
        phase[k] = SCRIM
        stop_if_expired(g)

    def check_touchdown_win(g, team):
        """In overtime a touchdown that puts the side that had the ball second (or later)
        ahead ends the game at once."""
        ot = (qtr[g] >= 5) & (ot_done[g] >= 1)
        lead = score[team, g] > score[1 - team, g]
        done = g[ot & lead]
        active[done], phase[done] = False, OVER

    def stop_if_expired(g):
        g = g[active[g] & (clock[g] <= 0) & (phase[g] != PAT)]
        clock[g] = 0.0
        end_quarter(g)

    # ------------------------------------------------------------------ tries after touchdowns
    def do_pats(g):
        if len(g) == 0:
            return
        team = pos[g]
        diff = score[team, g] - score[1 - team, g]
        x = M.decision_frame(qtr[g], half_sec(g), game_sec(g), diff, tos[team, g], tos[1 - team, g], STOPPED, 0, 0, 0)
        p = M.boosted_prob(model.two_point, x)
        if two_on:
            p = np.clip(p, 1e-6, 1 - 1e-6)
            p = 1.0 / (1.0 + (1 - p) / p * np.exp(-two_habit[team, g]))
        two = rng.random(len(g)) < p
        # A flag before the try (models.fit's try_flags), logged as real ones are: a no-play row
        # at the try's spot with the clock stopped; the try is then tried from where the flag
        # left the ball (phase 9 step 3).
        spot = np.where(two, 2, 15)
        if getattr(model, "try_flags", None) is not None:
            kind = two.astype(int)
            fl = rng.random(len(g)) < np.asarray(model.try_flag_rate)[kind] * flag_level[g]
            if fl.any():
                k, cols = g[fl], model.try_flags.columns
                row = model.try_flags.draw(kind[fl], rng.random(int(fl.sum())))
                record(k, "penalty", penalty=1, pen_yards=cols["yards"][row],
                       pre_snap=cols["pre_snap"][row].astype(int), clock_before=STOPPED, down=0, togo=0, yl=spot[fl],
                       source=cols["source"][row] if "source" in cols else np.nan)
                spot[fl] = np.clip(spot[fl] - cols["yards"][row], 1, 40)
        good = rng.random(len(g)) < np.where(two, model.two_point_rate, model.xp_rate)
        picks = None
        if on_try is not None and (two & good).any():
            picks = on_try(g[two & good], team[two & good])
        for flag, name in ((two, "two_point"), (~two, "extra_point")):
            k = g[flag]
            who = {}
            if name == "two_point" and isinstance(picks, dict):
                won = good[flag]
                for col, ids in picks.items():
                    who[col] = np.full(len(k), None, dtype=object)
                    who[col][won] = ids
            record(k, name, xp_good=(good[flag] & ~two[flag]).astype(int), two_pt_good=(good[flag] & two[flag]).astype(int),
                   down=0, togo=0, yl=spot[flag], clock_before=STOPPED, **who, **marked(k, int(name == "two_point")))
        score[team, g] += np.where(two, 2 * good, 1 * good)
        possession_ends(g)
        phase[g] = KICKOFF
        pos[g] = 1 - team                        # the scoring side kicks off
        check_overtime(g)
        stop_if_expired(g)

    # ------------------------------------------------------------------ snaps from scrimmage
    def do_snaps(g):
        if len(g) == 0:
            return
        off, de = pos[g], 1 - pos[g]
        diff = score[off, g] - score[de, g]
        state = cstate[g].copy()
        label = state.copy()                                         # the clock as the log shows it
        moving = state != STOPPED
        hs, gs = half_sec(g), game_sec(g)
        start = (last_off[g] != off) | (last_qtr[g] != qtr[g])      # a possession's or a quarter's first snap
        fresh = start | (warned[g] & ~last_warned[g])

        # When the play ends, the defence may call a timeout. Otherwise the offence huddles,
        # hurries to the line, spikes the ball or calls a timeout itself. Both decide on the
        # situation as the play left it.
        knelt_last = kneeling[g].astype(float)
        can_kneel_out = M.run_out(hs, down[g], tos[de, g], moving)
        # A defence three scores down lets a kneel-down run, as the kneel rule below expects.
        can_def = (tos[de, g] > 0) & ~(kneeling[g] & (diff > CONCEDE))
        can_off = tos[off, g] > 0
        call_def = np.zeros(len(g), dtype=bool)
        if can_def.any():
            x = M.decision_frame(qtr[g], hs, gs, -diff, tos[de, g], tos[off, g], state, down[g], togo[g], yl[g],
                                 can_kneel_out, knelt_last)
            p = np.zeros(len(g))
            p[can_def] = M.timeout_def_prob(model, x[can_def], qtr[g][can_def], hs[can_def])
            call_def = can_def & (rng.random(len(g)) < p)
        xc = M.decision_frame(qtr[g], hs, gs, diff, tos[off, g], tos[de, g], state, down[g], togo[g], yl[g],
                              can_kneel_out, knelt_last)
        prob = M.choice_prob(model.choice, xc)
        # The league's shift by state to going to the line without a huddle (models.HURRY_STATES),
        # to a timeout before a possession's or a quarter's first snap, and away from going to
        # the line without a huddle right after a flag (models.fit).
        prob[:, M.HURRY] *= np.exp(M.hurry_shift_of(model, xc))
        prob[:, M.TIMEOUT] *= np.where(start, np.exp(model.start_timeout), 1.0)
        prob[:, M.HURRY] *= np.where(after_flag[g] != M.AFTER_OOB, np.exp(getattr(model, "flag_hurry", 0.0)), 1.0)
        if hurry_habit:
            # Each offence's habit of going to the line without a huddle, outside the late
            # windows, before first to third down (no one hurries out to punt).
            free = ~late_window(qtr[g], hs, gs) & (qtr[g] <= 4) & (down[g] <= 3)
            behind = diff <= -9
            habit = np.where(behind, habit_behind[off, g], habit_close[off, g])
            if hurry_day is not None:
                # The day's draw, less what keeps the chance over games where the habit has it.
                p = np.clip(prob[:, M.HURRY], 1e-9, 1 - 1e-9)
                base = np.log(p / (1 - p)) + habit
                habit = habit + np.where(behind, behind_day[off, g] - M.logit_centre(base, behind_sd),
                                         hurry_day[off, g] - M.logit_centre(base, model.hurry_game_sd))
            prob[:, M.HURRY] *= np.where(free, np.exp(habit), 1.0)
        prob[:, M.TIMEOUT] *= can_off & ~call_def
        prob[:, M.SPIKE] *= moving & (down[g] <= 3) & (hs <= 150) & ~call_def
        cum = np.cumsum(prob, axis=1)
        choice = (rng.random(len(g))[:, None] * cum[:, -1:] > cum).sum(axis=1)
        call_off = choice == M.TIMEOUT
        hurry = choice == M.HURRY
        spiking = choice == M.SPIKE
        # An offence with a field goal in hand does not let a running clock run out on it
        # (2021-26, after plays that left the clock running: with a timeout left, 90% called
        # one with under 10 seconds left and the rest saw the defence call one or the time
        # run out; without, all spiked with 5 to 20 seconds left). In the last 30 seconds it
        # calls a timeout, or without one spikes in the last 20, unless the defence calls one
        # first; and it snaps before time runs out (below). The models alone stopped the clock
        # for only about half of these offences in the engine (phase 2 step 13).
        in_hand = M.field_goal_in_hand(qtr[g], gs, diff, yl[g])
        stop = in_hand & moving & ~call_def & (hs <= M.HALF_END)
        call_off |= stop & can_off
        spiking = (spiking | (stop & ~can_off & (hs <= M.KICK_SPIKE) & (down[g] <= 3))) & ~call_off
        hurry &= ~call_off & ~spiking

        def wait(m):
            """Seconds the offence lets run before the snap, for the games in mask `m`: drawn
            from real snaps after the same choice."""
            out = np.zeros(int(m.sum()))
            st, gm, om, hu, sp = state[m], g[m], off[m], hurry[m].astype(int), spiking[m]
            run = (st == RUNNING) & ~sp
            if run.any():
                q, h, s = qtr[gm][run], hs[m][run], gs[m][run]
                tb = M.tempo_bucket(q, h, s, diff[m][run]) * 2 + hu[run]
                u = rng.random(int(run.sum()))
                rows = model.tempo.draw(tb, u)
                window = M.tempo_window(q, h, s)
                if model.tempo.key is not None:
                    # In the last two minutes of each half, from the real waits nearest the
                    # same seconds left (models.fit, phase 2 step 15).
                    late = np.isin(window, M.LATE_TEMPO_WINDOWS)
                    if late.any():
                        rows[late] = model.tempo.draw_near(tb[late], u[late], np.clip(h[late], 0, 255))
                normal = window == 0
                own = np.where(hu[run] == 1, hurry_pace[om[run], gm[run]], pace[om[run], gm[run]])
                out[run] = model.tempo.columns["seconds"][rows] + normal * own
            rs = (st == RESTART) & ~sp
            if rs.any():
                kind = np.minimum(after_flag[gm[rs]].astype(int), restart_kinds - 1)
                rows = model.restart.draw(kind * 2 + hu[rs], rng.random(int(rs.sum())))
                own = np.where(hu[rs] == 1, hurry_pace[om[rs], gm[rs]], pace[om[rs], gm[rs]])
                out[rs] = model.restart.columns["seconds"][rows] + own
            sp = sp & (st != STOPPED)
            if sp.any():
                rows = model.spike_wait.draw(np.zeros(int(sp.sum()), int), rng.random(int(sp.sum())))
                out[sp] = model.spike_wait.columns["seconds"][rows]
            return np.clip(out, 0.0, 44.0)

        runoff = wait(np.ones(len(g), dtype=bool))
        # After a kneel the offence lets the whole play clock run.
        knelt = (state == RUNNING) & kneeling[g]
        runoff[knelt] = np.clip(40.0 - np.abs(rng.normal(0.8, 0.8, int(knelt.sum()))), 0.0, 44.0)
        # Near the end of the first and third quarters (by the seconds left), and of each half
        # for an offence that neither calls a timeout nor spikes (in the fourth quarter, one
        # not ahead; by the situation), the offence snaps again only as often as real offences
        # do, and otherwise lets the time run out. When it does snap, it is before time runs out.
        before = clock[g]
        # One kneeling to set up a kick lets the play clock run, but not out (2021-26: the
        # kick came with 3 to 13 seconds left; phase 2 step 13).
        set_kick = knelt & in_hand & (before > 6.0)
        runoff[set_kick] = np.minimum(runoff[set_kick], before[set_kick] - rng.uniform(2.0, 5.0, int(set_kick.sum())))
        near_q = (state != STOPPED) & np.isin(qtr[g], [1, 3]) & (before < len(model.quarter_end)) & ~knelt
        near_h = (state != STOPPED) & ((qtr[g] == 2) | ((qtr[g] == 4) & (diff <= 0))) & (before < M.HALF_END) \
            & ~knelt & ~call_def & ~call_off & ~spiking & (model.half_end is not None)
        near = near_q | near_h
        if near.any():
            left = before[near]
            sec = left.astype(int)
            half = near_h[near]
            rate = np.zeros(len(left))
            if half.any():
                # One with a field goal in hand always snaps again (above), and so does one a
                # score behind in the fourth quarter with the seconds to (M.chasing).
                sure = in_hand[near_h] | M.chasing(qtr[g][near_h], diff[near_h], before[near_h])
                rate[half] = np.where(sure, 1.0, M.boosted_prob(model.half_end, xc[near_h]))
            if (~half).any():
                rate[~half] = model.quarter_end[sec[~half]]
            snap = rng.random(len(left)) < rate
            w = runoff[near]
            idx = np.flatnonzero(near)
            short = snap & (w >= left)
            for _ in range(20):
                if not short.any():
                    break
                m = np.zeros(len(g), dtype=bool)
                m[idx[short]] = True
                w[short] = wait(m)
                short = snap & (w >= left)
            # At the end of a half the offence hurrying to snap gets it off in time.
            hurried = short & half
            w[hurried] = left[hurried] * rng.uniform(0.4, 0.9, int(hurried.sum()))
            out = ~snap | (short & ~half)
            w[out] = np.maximum(w[out], left[out])
            runoff[near] = w
        # So does an offence spiking the ball: real ones spike with as little as a second left
        # (about two thirds of the time left goes before the spike when under ten remain).
        late_spike = spiking & (state != STOPPED) & (runoff >= before) & np.isin(qtr[g], [2, 4, 5])
        runoff[late_spike] = before[late_spike] * rng.uniform(0.4, 0.9, int(late_spike.sum()))

        # Timeouts: a side may stop the clock (or just take one) before the snap.
        called = call_def | call_off
        if called.any() and (state[called] != STOPPED).any():
            # How long the clock runs before the timeout, from real timeouts at that stage of
            # the game by the same side.
            k = called & (state != STOPPED)
            # By the caller's score too, and whether an offence has a field goal in hand
            # (models fitted before phase 2 step 13: neither).
            scored = len(model.partial.start) == M.N_PARTIAL_SCORED
            caller_diff = np.where(call_off[k], diff[k], -diff[k]) if scored else None
            kick = M.field_goal_in_hand(qtr[g][k], gs[k], diff[k], yl[g][k]) if scored else None
            pb = M.partial_bucket(qtr[g][k], hs[k], gs[k], call_off[k], caller_diff, kick)
            rows = model.partial.draw(pb, rng.random(int(k.sum())))
            runoff[k] = model.partial.columns["seconds"][rows]
        runoff[called & (state == STOPPED)] = 0.0

        # The two-minute warning, or the end of the quarter, may come first. A side calling
        # a timeout to stop the clock does so before it runs out.
        runoff = np.where(called, np.minimum(runoff, np.maximum(before - 1.0, 0.0)), runoff)
        after = before - runoff
        warn = np.isin(qtr[g], [2, 4]) & ~warned[g] & reaches_two_minutes(before, after)
        after = np.where(warn, 120.0, after)
        warned[g[warn]] = True
        called &= ~warn
        expire = (after <= 0) & ~called
        clock[g] = np.maximum(after, 0.0)
        if expire.any():
            end_quarter(g[expire])
        if called.any():
            k = g[called]
            by_off = call_off[called]
            record(k, "timeout", by_off=by_off.astype(float), clock_before=label[called])
            caller = np.where(by_off, off[called], de[called])
            tos[caller, k] -= 1
            stats["timeouts"][caller, k] += 1
        stopped_now = called | warn
        state = np.where(stopped_now, STOPPED, state)
        label = np.where(stopped_now, STOPPED, label)
        # After a break, the offence huddles: a timeout, the warning, a quarter's end or a new
        # possession (models.fit).
        hurry &= ~(stopped_now | fresh)
        keep = ~expire
        g, off, de, diff, state, label = g[keep], off[keep], de[keep], diff[keep], state[keep], label[keep]
        hurry, spiking = hurry[keep], spiking[keep]
        if len(g) == 0:
            return
        cstate[g] = state
        hs, gs = half_sec(g), game_sec(g)

        # The call.
        xo = M.decision_frame(qtr[g], hs, gs, diff, tos[off, g], tos[de, g], state, down[g], togo[g], yl[g],
                              M.run_out(hs, down[g], tos[de, g], False), kneeling[g].astype(float))
        todo = np.ones(len(g), dtype=bool)
        late_fg = (down[g] <= 3) & (yl[g] <= 50) & (hs <= 40)
        if late_fg.any():
            p = np.zeros(len(g))
            p[late_fg] = M.boosted_prob(model.last_kick, xo[late_fg])
            late_fg &= rng.random(len(g)) < p
        todo &= ~late_fg
        # Kneel when the clock can be run out: each kneel before fourth down burns a second
        # or two, and the play clock after it unless the defence stops it with a timeout.
        # A defence three scores down seldom bothers stopping the clock (CONCEDE).
        left = np.maximum(4 - down[g], 0)
        useful = np.where(diff > CONCEDE, 0, tos[de, g])
        burn = 1.5 * left + 39.0 * np.maximum(left - useful, 0)
        formation = todo & (qtr[g] >= 4) & (diff > 0) & ((hs <= burn) | ((down[g] == 4) & (hs <= 2)))
        # Late in the fourth quarter a side tied kneels too (to play for overtime, or to set up
        # a kick), and one down 1-3 in field goal range (to run the clock down before the
        # kick), as often as real ones do (phase 2 step 13); before fourth down only, and a
        # kneel there does not commit it to kneeling again.
        set_up = (qtr[g] == 4) & (down[g] <= 3) & (diff <= 0) & ((diff == 0) | ((diff >= -3) & (yl[g] <= M.KICK_RANGE)))
        kneel = todo & ~formation & (hs <= 300) & ((((diff >= 0) | (qtr[g] == 2)) & (qtr[g] != 4)) | set_up)
        if kneel.any():
            p = np.zeros(len(g))
            p[kneel] = M.boosted_prob(model.kneel, xo[kneel])
            kneel &= (rng.random(len(g)) < p) | (kneeling[g] & ~set_up)
        kneel |= formation
        todo &= ~kneel
        spike = todo & spiking & (state != STOPPED)
        todo &= ~spike
        fourth = todo & (down[g] == 4)
        call = np.full(len(g), M.GO)
        if fourth.any():
            p = M.choice_prob(model.fourth, xo[fourth], len(M.FOURTH))
            p[:, M.FIELD_GOAL] *= yl[g][fourth] <= 47          # a 65-yard try at most
            # The model's chances are of fourth downs without a flag, and a flag (below) takes
            # the place of a play, or of a kick in kick formation: ask for each a little more
            # often, as its own flags would have it.
            p[:, M.GO] /= 1.0 - np.minimum(M.flag_rate(model, 4, togo[g][fourth]) * flag_level[g[fourth]], 0.5)
            if getattr(model, "kick_flags", None) is not None:
                for call_kind, rate in ((M.PUNT, model.kick_flag_rate[0]), (M.FIELD_GOAL, model.kick_flag_rate[1])):
                    p[:, call_kind] /= 1.0 - np.minimum(rate * flag_level[g[fourth]], 0.5)
            if go_habit:
                gf, of = g[fourth], off[fourth]
                late = late_window(qtr[gf], hs[fourth], gs[fourth]) | (qtr[gf] >= 5)
                p[:, M.GO] *= np.exp(np.where(late, go_late[of, gf], go_normal[of, gf]))
            cum = np.cumsum(p, axis=1)
            call[fourth] = (rng.random(int(fourth.sum()))[:, None] * cum[:, -1:] > cum).sum(axis=1)
        fg = late_fg | (fourth & (call == M.FIELD_GOAL))
        punt = fourth & (call == M.PUNT)
        todo &= ~fg & ~punt
        flag = todo & (rng.random(len(g)) < M.flag_rate(model, down[g], togo[g]) * flag_level[g])
        todo &= ~flag
        # A flag in kick formation takes the place of a punt or a field goal called on fourth
        # down, as often as real ones do (models.fit; phase 9 step 3).
        kick_flag = np.zeros(len(g), dtype=bool)
        kick_kind = (~punt).astype(int)                 # 0 punt, 1 field goal (models.fit's kick_flags)
        if getattr(model, "kick_flags", None) is not None:
            kick_flag = fourth & (fg | punt) & (rng.random(len(g)) < np.asarray(model.kick_flag_rate)[kick_kind]
                                                * flag_level[g])
            fg &= ~kick_flag
            punt &= ~kick_flag
        # A flag before the snap leaves the next snap as fresh as this one was.
        snapped = g[~(flag | kick_flag)]
        last_off[snapped], last_qtr[snapped], last_warned[snapped] = (off[~(flag | kick_flag)], qtr[snapped],
                                                                      warned[snapped])

        if kneel.any():
            k = g[kneel]
            yards = rng.choice([-1.0, -2.0, 0.0, -3.0], len(k), p=[0.87, 0.07, 0.05, 0.01])
            dur = np.clip(M.DURATION_BASE["kneel"] + 0.5 * rng.standard_normal(len(k)), 0.5, 3)
            record(k, "kneel", yards=yards, own_yards=yards, clock_before=label[kneel])
            kneeling[k] = True
            run_clock(k, dur)
            yl[k] = np.minimum(yl[k] - yards, 99)
            togo[k] -= yards
            down[k] += 1
            cstate[k] = RUNNING
            turnover_on_downs(k)
        if spike.any():
            k = g[spike]
            record(k, "spike", clock_before=label[spike])
            run_clock(k, np.ones(len(k)))
            down[k] += 1
            cstate[k] = STOPPED

        def wipe_out(sel, pool, row, event, kick, **extra):
            """Flags that wipe out the snap in the games of mask `sel`, rows `row` of `pool`.
            The clock goes as the real rule has it (log.clock_after; phase 9 step 3): if it was
            running before the flag and it isn't late in the half, the officials restart it on
            their signal, once the flag's own play is over (models.FLAG_PLAY_SECONDS; none before
            the snap), and the offence's wait before the next snap is drawn then (`wait`, from
            real ones after the same kind of flag); unless the play passed the two-minute warning.
            Otherwise it stays stopped, and the flag's real seconds to the next snap run at once.
            A flag in kick formation (`kick`) restarts it only before the snap: one after the
            kick takes the kick's own time and leaves it stopped, as a kick does."""
            k = g[sel]
            cols = pool.columns
            moved = cols["yards"][row].astype(float)
            pre = cols["pre_snap"][row].astype(bool)
            spot = np.clip(yl[k] - moved, 1, 99)
            moved = yl[k] - spot
            fresh = cols["auto_first"][row] | (moved >= togo[k])
            record(k, event, penalty=1, pen_yards=moved, first_down=fresh.astype(int), pre_snap=pre.astype(int),
                   clock_before=label[sel], no_huddle=hurry[sel].astype(int),
                   source=cols["source"][row] if "source" in cols else np.nan, **extra)
            # Late in the half as the log will read it, in the whole seconds it keeps (`record`).
            whole = np.floor(clock[k] + 1e-6)
            seen_late = late_window(qtr[k], np.round(half_sec(k) + whole - clock[k]),
                                    np.where(qtr[k] <= 4, np.round(game_sec(k) + whole - clock[k]), 0.0))
            restart = (label[sel] != STOPPED) & ~seen_late & (pre | (not kick))
            own = cols["seconds"][row] if kick else np.where(pre, 0.0, M.FLAG_PLAY_SECONDS)
            run_clock(k, np.where(restart, own, cols["seconds"][row]))
            restart &= ~(np.isin(qtr[k], [2, 4]) & reaches_two_minutes(whole, clock[k]))
            togo[k] -= moved
            yl[k] = spot
            new_series(k[fresh])
            togo[k] = np.clip(togo[k], 1, 40)
            cstate[k] = np.where(restart, RESTART, STOPPED)
            kind = M.AFTER_KICK_FLAG if kick else np.where(pre, M.AFTER_PRE_SNAP, M.AFTER_FLAG)
            after_flag[k] = kind

        if flag.any():
            late_now = late_window(qtr[g[flag]], half_sec(g[flag]), game_sec(g[flag]))
            at = M.penalty_bucket(model, state[flag] != STOPPED, late_now, down[g[flag]], togo[g[flag]])
            row = model.penalties.draw(at, rng.random(int(flag.sum())))
            wipe_out(flag, model.penalties, row, "penalty", False)
        if kick_flag.any():
            row = model.kick_flags.draw(kick_kind[kick_flag], rng.random(int(kick_flag.sum())))
            wipe_out(kick_flag, model.kick_flags, row, "other", True, kick_formation=kick_kind[kick_flag] + 1)
        if fg.any():
            k, t = g[fg], off[fg]
            dist = yl[k] + 17
            p = M.predict(np.column_stack([np.ones(len(k)), dist / 10.0, (dist / 10.0) ** 2]), model.fg_w)
            good = rng.random(len(k)) < p
            record(k, "field_goal", fg_made=good.astype(int), kick_distance=dist, clock_before=label[fg],
                   **marked(k, 2))
            stats["fg_att"][t, k] += 1
            stats["fg_made"][t[good], k[good]] += 1
            run_clock(k, np.clip(4.6 + 0.6 * rng.standard_normal(len(k)), 3, 7))
            cstate[k] = STOPPED
            score[t[good], k[good]] += 3
            made = k[good]
            phase[made] = KICKOFF
            pos[made] = 1 - t[good]
            missed = k[~good]
            pos[missed] = 1 - pos[missed]
            yl[missed] = 100 - np.maximum(yl[missed] + 7, 20)
            new_series(missed)
            possession_ends(k)
        if punt.any():
            k, t = g[punt], off[punt]
            zone = np.searchsorted([50, 60, 70, 80], yl[k], side="left")
            if getattr(model, "punt_flagged", None) is None:
                row = model.punts.draw(zone, rng.random(len(k)))
            else:
                # Flagged at the recent seasons' share, by the game's flag level; the pool holds
                # each bucket's flagged punts first (models.fit).
                nf, start, size = model.punt_flagged[zone], model.punts.start[zone], model.punts.size[zone]
                want = rng.random(len(k)) < np.minimum(model.punt_flag_share[zone] * flag_level[k], 1.0)
                want = np.where(nf == 0, False, np.where(nf == size, True, want))
                lo, width = np.where(want, start, start + nf), np.where(want, nf, size - nf)
                row = lo + np.minimum((rng.random(len(k)) * width).astype(np.int64), np.maximum(width - 1, 0))
            back = model.punts.columns["return_td"][row]
            pc = model.punts.columns
            record(k, "punt", def_td=back.astype(int), clock_before=label[punt], penalty=pc["penalty"][row],
                   pen_yards=pc["pen_yards"][row] if "pen_yards" in pc else 0,
                   source=pc["source"][row] if "source" in pc else np.nan)
            stats["punts"][t, k] += 1
            run_clock(k, model.punts.columns["seconds"][row])
            cstate[k] = STOPPED
            pos[k] = 1 - t
            yl[k] = np.clip(model.punts.columns["next_yl"][row], 1, 99)
            new_series(k)
            possession_ends(k)
            if back.any():
                kb = k[back]
                score[1 - t[back], kb] += 6
                stats["return_td"][1 - t[back], kb] += 1
                phase[kb] = PAT
                check_touchdown_win(kb, 1 - t[back])
        if todo.any():
            scrimmage(g[todo], off[todo], diff[todo], state[todo], hurry[todo], label[todo])
        check_overtime(g)
        stop_if_expired(g)

    def scrimmage(k, t, diff, state, hurry, label=None):
        hs, gs = half_sec(k), game_sec(k)
        x = M.pass_frame(qtr[k], hs, gs, diff, tos[t, k], tos[1 - t, k], down[k], togo[k], yl[k], hurry)
        logit = M.pass_logit(model, x) + leans[M.pass_situation(qtr[k], late_window(qtr[k], hs, gs), down[k], yl[k]), t, k]
        is_run = (rng.random(len(k)) >= 1.0 / (1.0 + np.exp(-logit))).astype(np.int64)
        hail = (is_run == 0) & (hs <= 8) & (yl[k] >= 40) & np.isin(qtr[k], [2, 4, 5])
        late = M.late_situation(qtr[k], hs, gs, diff)
        # Models fitted before phase 2 step 13 have no pool for a side down one score with
        # 5:00 to 2:01 left: it draws from the fourth quarter's last five minutes, down 0-16.
        late = np.where(late >= len(model.plays.start) // M.N_BUCKETS, 4, late)
        bucket = M.bucket_index(is_run, down[k], togo[k], yl[k]) + M.N_BUCKETS * late
        q = np.where(is_run == 1, run_q[t, k], quality[t, k])
        if model.late_quality is not None:
            # Late plays come from real offences already better (ahead) or worse (behind)
            # than at other times: that much of the offence's own quality is taken off.
            q = np.clip(q - model.late_quality[is_run, late], -QUALITY_MAX, QUALITY_MAX)
        compare = (q != 0).any()
        third = compare and bool((np.abs(q) > 1).any())
        n_more = int(compare) + int(third)
        if tilted:
            # The look first, from the mix among the real plays drawn from, tilted by the
            # league's shift in this situation and the offence's habits; then how a dropback
            # ends, from the mix among that look's plays, tilted the same way; then the play,
            # of that look and ending. A second play of the same look and ending stands in for
            # quality.
            situation = M.look_situation(hurry, qtr[k], hs, gs, diff)
            shift = model.look_beta[is_run, situation] + look_habit[t, k, is_run]
            urgent = M.urgent_state(qtr[k], hs, gs, diff, tos[t, k], yl[k]) if urgent_on else None
            clock_sel = None
            if ended:
                habit = ending_habit[t, k, M.long_dropback(down[k], togo[k]).astype(np.int64)]
                if urgent is not None:
                    habit = habit + model.urgent_ending[urgent]
                ending_tilt = (model.ending_beta[situation] + habit) @ M.ENDING_FEATURES.T
            else:
                ending_tilt = None
            rows = model.plays.draw_looks(bucket, rng.random(len(k)), yl[k], togo[k], shift @ M.LOOK_FEATURES.T,
                                          more=tuple(rng.random(len(k)) for _ in range(n_more)),
                                          ending_tilt=ending_tilt, cells=urgent_on)
            if urgent_on:
                rows, cells = rows
                clock_sel = (urgent > 0) & (is_run == 0) & ~hail
                if clock_sel.any():
                    for r in rows:
                        keep_clock(r, cells, clock_sel, urgent, k)
                else:
                    clock_sel = None
            row, others = rows[0], rows[1:]
        else:
            draw = (lambda u: model.plays.draw_near(bucket, u, yl[k], togo[k])) if model.plays.key is not None \
                else (lambda u: model.plays.draw(bucket, u))
            row = draw(rng.random(len(k)))
            others = [draw(rng.random(len(k))) for _ in range(n_more)]
            clock_sel = None
        if compare:
            value = lambda r: M.play_value(col["gain"][r], col["td"][r], (col["interception"][r] + col["fumble_lost"][r]) > 0)

            def weigh(row, other, chance):
                swap = (rng.random(len(k)) < chance) & (np.sign(q) * (value(other) - value(row)) > 0)
                if partial_swap:
                    # A second play that ends differently from the first (complete rather than
                    # incomplete, kept rather than turned over) replaces it only part of the time.
                    a, b = ends[row], ends[other]
                    share = np.where(a == b, 1.0, np.where((a == M.TURNOVER) | (b == M.TURNOVER), model.swap_turnover,
                                                           model.swap_complete))
                    if success_swap:
                        # So does one that succeeded where the first had too (a longer gain).
                        both = np.ones(len(k), dtype=bool)
                        for r in (row, other):
                            both &= M.play_success(col["gain"][r], col["td"][r], pool_lost[r], pool_first[r], down[k],
                                                   togo[k], yl[k])
                        share = np.where(both, share * model.swap_success, share)
                    swap &= rng.random(len(k)) < share
                if clock_sel is not None:
                    # An offence that needs the clock stopped weighs it above the yards: of two
                    # plays that leave it differently, it keeps the first (as drawn, tilted).
                    swap &= ~clock_sel | (clock_of(row, k) == clock_of(other, k))
                return np.where(swap, other, row)

            # The second play with the chance of the edge up to 1; a third, against the one
            # kept, with the chance of what is beyond (QUALITY_MAX).
            row = weigh(row, others[0], np.minimum(np.abs(q), 1.0))
            if third:
                row = weigh(row, others[1], np.abs(q) - 1.0)

        hail_rows = model.hail.draw(np.zeros(int(hail.sum()), int), rng.random(int(hail.sum())))

        def column(name):
            if name == "code":
                out = codes["plays"][row]
                source = codes["hail"]
            else:
                out = col[name][row] if name in col else np.full(len(k), np.nan)
                source = model.hail.columns.get(name)
            if hail.any():
                out = out.copy()
                out[hail] = source[hail_rows] if source is not None else np.nan
            return out

        gain = column("gain").astype(float)
        event = column("code")
        complete, intercepted, fumbled = column("complete"), column("interception"), column("fumble_lost")
        td, def_td, oob, penalty = column("td"), column("def_td"), column("oob"), column("penalty")
        lost = (intercepted + fumbled) > 0
        # A real touchdown replayed from farther out than it started scores only as often as
        # real plays that got as far went on to the new distance. Otherwise it stops short,
        # where such plays stopped (models.gain_survival).
        start = column("yl0")
        far = np.flatnonzero((td == 1) & ~lost & (yl[k] > start))
        stopped = np.zeros(len(k), dtype=bool)
        if len(far) and len(model.tail):
            kind = is_run[far]
            reach = model.tail[kind, start[far]] * rng.random(len(far))
            stop = np.empty(len(far), dtype=np.int64)
            for kd in (0, 1):
                m = kind == kd
                stop[m] = np.searchsorted(-model.tail[kd], -reach[m], side="left") - 1
            short = stop < yl[k][far]
            gain[far[short]] = stop[short]
            td[far[short]] = 0
            stopped[far[short]] = True
        spot = yl[k] - gain
        scored = ((td == 1) | (spot <= 0)) & ~lost
        gain = np.where(scored, yl[k], gain)
        spot = np.where(scored, 0.0, spot)
        safety = (spot >= 100) & ~lost
        gain = np.where(safety, yl[k] - 100, gain)
        first = ~lost & (scored | (gain >= togo[k]) | ((penalty == 1) & (column("auto_first") == 1)))
        house = lost & (def_td == 1)
        own = np.where(scored, yl[k], np.where(stopped, gain, np.clip(column("yards"), yl[k] - 100, yl[k] - 1)))

        picks = None
        if on_play is not None:
            picks = on_play(k, t, {"event": event, "complete": complete, "interception": intercepted,
                                   "fumble_lost": fumbled, "target": column("target"), "scored": scored,
                                   "air_yards": column("air_yards"), "yards": own, "gain": gain, "yl": yl[k].copy(),
                                   "down": down[k].copy(), "togo": togo[k].copy(), "qtr": qtr[k].copy(),
                                   "half_sec": hs, "diff": diff, "shotgun": column("shotgun"),
                                   "personnel": column("personnel")})
        record(k, "pass", event=event, yards=gain,
               complete=complete, interception=intercepted, fumble_lost=fumbled, touchdown=scored.astype(int),
               def_td=house.astype(int), safety=safety.astype(int), oob=oob, first_down=first.astype(int), penalty=penalty,
               pen_yards=column("pen_yards"), air_yards=column("air_yards"), no_huddle=hurry.astype(int),
               shotgun=column("shotgun"), play_action=column("play_action").astype(float),
               personnel=column("personnel").astype(float), clock_before=state if label is None else label,
               own_yards=own,
               source=column("source").astype(float), **(picks if isinstance(picks, dict) else {}))
        add_box(k, t, event, gain, complete, intercepted, fumbled, scored)

        dur = base_duration[event] + np.where((event == PASS) & (complete == 0), M.DURATION_BASE["incomplete"] - M.DURATION_BASE["pass"], 0.0)
        dur = dur + M.DURATION_PER_YARD * np.clip(np.abs(gain) - 10, 0, None) + M.DURATION_RETURN * lost
        # Each play's own seconds: that average times a long-tailed draw of mean 1 (models.DURATION_LOG_SD).
        log_sd = M.DURATION_LOG_SD
        dur = np.clip(dur * np.exp(log_sd * rng.standard_normal(len(k)) - log_sd ** 2 / 2), 1.0, 20.0)
        crossed = run_clock(k, dur)

        # Where the ball ends up, and who has it.
        if scored.any():
            ks, ts = k[scored], t[scored]
            score[ts, ks] += 6
            phase[ks] = PAT
            check_touchdown_win(ks, ts)
        if safety.any():
            ks, ts = k[safety], t[safety]
            score[1 - ts, ks] += 2
            stats["safeties"][1 - ts, ks] += 1
            phase[ks] = KICKOFF
            free_kick[ks] = True
            pos[ks] = 1 - ts                          # the side that gave up the safety kicks: receiver is the other
            possession_ends(ks)
            ot_first = ks[(qtr[ks] >= 5) & (ot_done[ks] <= 1)]
            active[ot_first], phase[ot_first] = False, OVER
        if lost.any():
            kl = k[lost]
            after = column("after_turnover")[lost]
            after = np.where(np.isnan(after), 100 - spot[lost], after)
            pos[kl] = 1 - pos[kl]
            yl[kl] = np.clip(after, 1, 99)
            new_series(kl)
            possession_ends(kl)
            if house.any():
                kh = k[house]
                score[pos[kh], kh] += 6
                stats["defence_td"][pos[kh], kh] += 1
                phase[kh] = PAT
                first_ot = kh[(qtr[kh] >= 5) & (ot_done[kh] <= 1)]
                active[first_ot], phase[first_ot] = False, OVER
                check_touchdown_win(kh, pos[kh])
        plain = ~scored & ~safety & ~lost
        kp = k[plain]
        yl[kp] = np.clip(spot[plain], 1, 99)
        moved = first[plain]
        new_series(kp[moved])
        short = kp[~moved]
        togo[short] -= gain[plain][~moved]
        togo[short] = np.maximum(togo[short], 1)
        down[short] += 1
        failed = short[down[short] > 4]
        pos[failed] = 1 - pos[failed]
        yl[failed] = 100 - yl[failed]
        new_series(failed)
        possession_ends(failed)

        incomplete = (event == PASS) & (complete == 0) & ~lost
        changed = np.isin(k, failed)
        late = late_window(qtr[k], half_sec(k), game_sec(k))
        stop = incomplete | scored | safety | lost | changed | crossed
        cstate[k] = np.where(stop, STOPPED, np.where(oob == 1, np.where(late, STOPPED, RESTART), RUNNING))
        after_flag[k] = M.AFTER_OOB

    def clock_of(rows, k):
        """How plays `rows` of the pool would leave the clock (models.CLOCK_CLASSES) on the
        downs and distances of games `k`."""
        return M.clock_class(pool_stops[rows], col["gain"][rows], down[k], togo[k])

    def keep_clock(rows, cells, sel, urgent, k):
        """Of the draws `sel`, draw again within the same look and ending each play that would
        leave the clock running, unless kept with its URGENT state's weight for its class
        (models.CLOCK_CLASSES); up to models.CLOCK_TRIES times. `rows` is changed in place."""
        pending = np.flatnonzero(sel)
        for _ in range(M.CLOCK_TRIES):
            cls = clock_of(rows[pending], k[pending])
            pending = pending[rng.random(len(pending)) >= clock_keep[urgent[pending], cls]]
            if len(pending) == 0:
                break
            rows[pending] = model.plays.cell_rows(cells, pending, rng.random(len(pending)))

    def add_box(k, t, event, gain, complete, intercepted, fumbled, scored):
        def add(name, mask, value=1.0):
            np.add.at(stats[name], (t[mask], k[mask]), value if np.isscalar(value) else value[mask])
        dropback = event != RUN
        add("plays", np.ones(len(k), dtype=bool))
        add("dropbacks", dropback)
        add("sacks", event == SACK)
        add("pass_att", event == PASS)
        add("completions", complete == 1)
        add("pass_yards", complete == 1, gain)
        add("pass_td", (complete == 1) & scored)
        ran = (event == RUN) | (event == SCRAMBLE)
        add("rush_att", ran)
        add("rush_yards", ran, gain)
        add("rush_td", ran & scored)
        add("interceptions", intercepted == 1)
        add("fumbles_lost", fumbled == 1)

    for _ in range(max_steps):
        g = np.flatnonzero(active)
        if len(g) == 0:
            break
        ph = phase[g]
        do_kickoffs(g[ph == KICKOFF])
        do_pats(g[ph == PAT])
        do_snaps(g[ph == SCRIM])
    stats["overtime"] = qtr >= 5
    return stats, rec.frame(season_type)
