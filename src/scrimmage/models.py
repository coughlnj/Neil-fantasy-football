"""Everything the simulator draws on, fitted from real games.

Decisions with many interacting conditions (timeouts, kneels, fourth downs, going for two,
and what the offence does when a play ends: huddle, hurry, spike or call a timeout) are
gradient-boosted classifiers on the game situation. Pass or run is a logistic
regression. Play results are not modelled by formula: a simulated play takes
the result of a real play run in a similar situation, nearest the same yard line and, where
there are enough, with the same yards to go, so yardage, sacks, turnovers and big plays
come in their real proportions. A real touchdown replayed from farther out than it started
scores only as often as real plays go the extra distance (gain_survival). The clock
between snaps is split into how long the play itself lasted and how long the offence let
the play clock run before the next snap.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .describe import NAME, TEAM, UNKNOWN
from .log import RESTART, RUNNING, SCRIMMAGE, STOPPED, late_window


# ---------------------------------------------------------------- small model helpers
def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    """Logistic regression by Newton's method with a small ridge penalty."""
    w = np.zeros(x.shape[1])
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    for _ in range(40):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + penalty, x.T @ (y - p) - penalty @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))


# Pass or run: boosted trees on the situation, both sides' timeouts, whether the offence
# went to the line without a huddle (no-huddle snaps are more often passes), and urgency,
# the margin over the square root of the minutes left in the game (late on, a margin counts
# for more). Out of sample (fitted on two seasons, tested on the next) they predict better
# than the logistic model with hand-made terms that came before (log loss 0.527 against
# 0.552), on third down by distance, by down and score, and late in each half: before the
# half real offences throw on 81% of third downs, which the logistic put at 91%.
PASS_COLUMNS = ["qtr", "half_sec", "game_sec", "diff", "own_to", "opp_to", "down", "togo", "yl", "hurry", "urgency"]


def pass_frame(qtr, half_sec, game_sec, diff, own_to, opp_to, down, togo, yl, hurry) -> np.ndarray:
    """Columns of the pass-or-run model (PASS_COLUMNS), from the offence's point of view."""
    d = np.clip(np.asarray(diff, dtype=float), -30, 30)
    urgency = d / np.sqrt(np.maximum(np.asarray(game_sec, dtype=float), 0) / 60.0 + 1.0)
    cols = [qtr, half_sec, game_sec, d, own_to, opp_to, down, np.clip(togo, 0, 40), yl, hurry, urgency]
    cols = np.broadcast_arrays(*[np.asarray(c, dtype=np.float32) for c in cols])
    return np.column_stack(cols)


def pass_frame_of(log: pd.DataFrame) -> np.ndarray:
    """The pass-or-run model's columns for the snaps of an event log."""
    return pass_frame(log["qtr"], log["half_sec"], log["game_sec"], log["off_score"] - log["def_score"],
                      log["off_to"], log["def_to"], log["down"], log["togo"], log["yl"],
                      log["no_huddle"].fillna(0))


# Fitted on two seasons, the trees see the last two minutes of a game through a few hundred
# plays a season and miss two states there (phase 2 step 13; 2021-26 against the model of
# 2025-26): an offence ahead runs the clock (15% dropbacks, the model 23%), and one down 0-3
# at the opponent's 35 or closer, there or in overtime, plays for the field goal (44%, the
# model 53%; it kneels too, and lets the clock run before its last timeout). Flags for the
# two states move the trees only partway (to 20% and 50%), so each state has a shift in
# log-odds of its own, fitted over all seasons (fit_pass_shift).
#
# They miss the score through the rest of the fourth quarter too (phase 2 step 14; 2021-26,
# all downs, in log-odds beyond the trees and what each game's line adds in the engine, with
# 2021-23 and 2024-26 apart). Before 5:00 an offence down 9 or more passes more (+0.13; +0.11
# and +0.16) and one ahead less (-0.11; -0.11 and -0.11); from 5:00 to 2:01 one down 9+
# passes more still (+0.34; +0.56 and +0.13) and one ahead less (-0.17; -0.22 and -0.12); in
# the last 2:00 one behind without a field goal in hand passes more (+0.33; +0.43 and +0.23).
# Each of these is a state too. The shifts are fitted over the line's part as the engine
# plays it (fit's pass_offset), which the trees leave out: favourites lead more often than
# underdogs, so shifts fitted without it count the line twice (before 5:00 they come to
# +0.06 and -0.06).
#
# And an offence that needs the clock stopped in a half's last minute with no timeout left
# (URGENT) seldom runs: on 6% of its snaps, the engine's 10% (2021-26; phase 2 step 16).
PASS_STATES = ("ahead, last 2:00", "field goal in hand", "down 9+, fourth quarter before 5:00",
               "ahead, fourth quarter before 5:00", "down 9+, 5:00 to 2:01", "ahead, 5:00 to 2:01",
               "behind, last 2:00", "needs the clock stopped, no timeout")
URGENT_PASS_STATE = PASS_STATES.index("needs the clock stopped, no timeout") + 1
KICK_RANGE = 35                  # yards from the goal line: a field goal try of 52 yards or less
KICK_SPIKE = 20                  # seconds: with a field goal in hand and no timeout, spike in the last 20


def field_goal_in_hand(qtr, game_sec, diff, yl) -> np.ndarray:
    """An offence a field goal would tie or put ahead (down 0-3) at KICK_RANGE or closer, in
    the last two minutes of the game or in overtime."""
    qtr, game_sec, diff, yl = (np.asarray(v) for v in (qtr, game_sec, diff, yl))
    late = ((qtr == 4) & (game_sec <= 120)) | (qtr >= 5)
    return late & (diff >= -3) & (diff <= 0) & (yl <= KICK_RANGE)


# Near the end of a half an offence that needs the clock stopped plays for it. Its dropbacks
# stop the clock far more often than the plays of the same situations over the last two
# minutes as a whole, which the engine draws from (2021-26, the first half at any score, the
# fourth quarter and overtime tied or behind by 1 to 8 without a field goal in hand, Hail
# Marys left out; phase 2 step 16): with no timeout left, 87% of those in the last 15
# seconds (the engine's 61%), 68% of those with 16 to 30 left (56%) and 60% with 31 to 60
# left (54%); with a timeout or more, 66% of those in the last 15 seconds (56%), and later
# on about as the engine's. They throw deep more often and behind the line less, are sacked
# less, and whatever the ending seldom stay in bounds: of the short throws in the last 15
# seconds without a timeout, 89% stopped the clock (the engine's 63%). Each state has shifts
# of its own, to the mix of endings (GameModel.urgent_ending) and, within the ending, to how
# the play leaves the clock (CLOCK_CLASSES, GameModel.urgent_clock); without a timeout, to
# the pass-or-run model too (PASS_STATES).
URGENT = ("no timeout, last 15 seconds", "no timeout, 16 to 30 seconds", "no timeout, 31 to 60 seconds",
          "a timeout or more, last 15 seconds")
URGENT_SD = 3.0                  # sd of the prior around 0 on each state's shifts


def urgent_state(qtr, half_sec, game_sec, diff, own_to, yl) -> np.ndarray:
    """0, or 1 + the index in URGENT for an offence that needs the clock stopped near the end
    of a half: any in the first half; in the fourth quarter and overtime, one tied or behind
    by 1 to 8 without a field goal in hand. `diff`: the offence's margin. Seconds count whole,
    as the play-by-play's clock shows them (15.4 left is 15)."""
    qtr, diff, own_to = (np.asarray(v) for v in (qtr, diff, own_to))
    half_sec = np.floor(np.asarray(half_sec, dtype=float) + 1e-6)
    wants = (qtr == 2) | ((qtr >= 4) & (diff <= 0) & (diff >= -8) & ~field_goal_in_hand(qtr, game_sec, diff, yl))
    none = own_to == 0
    state = np.select([none & (half_sec <= 15), none & (half_sec <= 30), none & (half_sec <= 60), half_sec <= 15],
                      [1, 2, 3, 4], 0)
    return np.where(wants, state, 0)


def pass_state(x: np.ndarray, n_shifts: int | None = None) -> np.ndarray:
    """0: other snaps; else 1 + the index in PASS_STATES, from pass_frame columns. With
    `n_shifts` (the length of a model's pass_shift), a model fitted before the last state
    was added gets it under the states it had."""
    qtr, half_sec, game_sec, diff, own_to, yl = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 8]
    last = (qtr == 4) & (game_sec <= 120)
    early, middle = (qtr == 4) & (game_sec > 300), (qtr == 4) & (game_sec > 120) & (game_sec <= 300)
    rushed = np.isin(urgent_state(qtr, half_sec, game_sec, diff, own_to, yl), [1, 2, 3])
    if n_shifts is not None and n_shifts <= URGENT_PASS_STATE:
        rushed = np.zeros(len(x), dtype=bool)
    return np.select([last & (diff > 0), field_goal_in_hand(qtr, game_sec, diff, yl), early & (diff <= -9),
                      early & (diff > 0), middle & (diff <= -9), middle & (diff > 0), rushed, last & (diff < 0)],
                     [1, 2, 3, 4, 5, 6, URGENT_PASS_STATE, 7], 0)


def fit_pass_shift(pass_model, x: np.ndarray, y: np.ndarray, min_rows: int = 100,
                   offset: np.ndarray | None = None) -> np.ndarray:
    """For each state of pass_state, the shift in log-odds that gives the trees' chances
    (plus `offset`, each row's own, if given) the real dropback share of the state's rows (0
    for other snaps, and for a state with fewer than `min_rows`)."""
    p = np.clip(boosted_prob(pass_model, x), 1e-6, 1 - 1e-6)
    base = np.log(p / (1 - p)) + (0.0 if offset is None else np.asarray(offset, float))
    return state_shifts(base, pass_state(x), y, len(PASS_STATES), min_rows)


def state_shifts(base: np.ndarray, state: np.ndarray, y: np.ndarray, n_states: int, min_rows: int) -> np.ndarray:
    """For each state 1 to `n_states`, the shift (from -4 to 4) to the log-odds `base` that
    gives the state's rows their share of `y`; 0 for state 0 and for a state with fewer than
    `min_rows`."""
    shift = np.zeros(n_states + 1)
    for s in range(1, n_states + 1):
        m = state == s
        if m.sum() < min_rows:
            continue
        lo, hi = -4.0, 4.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if (1 / (1 + np.exp(-(base[m] + mid)))).mean() > y[m].mean() else (mid, hi)
        shift[s] = (lo + hi) / 2
    return shift


def pass_logit(model, x: np.ndarray) -> np.ndarray:
    """The league's log-odds of a dropback (pass, sack or scramble) rather than a run."""
    p = np.clip(boosted_prob(model.pass_model, x), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    if model.pass_shift is not None:
        # Models fitted before phase 2 step 14 have shifts for the first two states only, and
        # those fitted before phase 2 step 16 none for the last.
        shift = model.pass_shift
        state = pass_state(x, len(shift))
        logit = logit + np.where(state < len(shift), shift[np.minimum(state, len(shift) - 1)], 0.0)
    return logit


def pass_chance(model, x: np.ndarray) -> np.ndarray:
    """The league's chance of a dropback rather than a run (pass_logit)."""
    return 1.0 / (1.0 + np.exp(-pass_logit(model, x)))


# Where a team's pass habit is measured and played (teams.team_pass): early downs outside
# the opponent's 20, early downs inside it, third and fourth downs, the end of the first
# half (its late window) and the end of the game (its late window and overtime).
PASS_SITUATIONS = ("lean", "lean_red_zone", "lean_third", "lean_half_end", "lean_game_end")


def pass_situation(qtr, late, down, yl) -> np.ndarray:
    """Which of PASS_SITUATIONS a snap is in (0 to 4); `late`: log.late_window."""
    qtr, late, down, yl = (np.asarray(v) for v in (qtr, late, down, yl))
    return np.select([(qtr == 2) & late, ((qtr == 4) & late) | (qtr >= 5), down >= 3, yl <= 20], [3, 4, 2, 1], 0)


DOWN_GROUP = np.array([0, 0, 1, 2, 2])


# Field zones for play results, by yards to the opponent's goal line. They mirror each
# other: 1-5, 6-10, 11-20 and 21-50 yards from either goal line. Backed up near its own goal
# line an offence passes less, is sacked less and loses fewer yards on a sack: real ones
# are sacked on 7% of dropbacks around midfield, 6% at their own 11-20, 4.5% at their own
# 6-10 and 3% inside the 5.
ZONE_EDGES = (5, 10, 20, 50, 79, 89, 94)
N_ZONES = len(ZONE_EDGES) + 1


def bucket_index(kind, down, togo, yl) -> np.ndarray:
    """Which pool of real plays a situation draws from: kind (0 dropback, 1 run), down
    (1st, 2nd, 3rd/4th), distance (1-2, 3-6, 7-10, 11+) and field zone."""
    dist = np.searchsorted([2, 6, 10], np.asarray(togo), side="left")
    zone = np.searchsorted(ZONE_EDGES, np.asarray(yl), side="left")
    return ((np.asarray(kind) * 3 + DOWN_GROUP[np.asarray(down).astype(int)]) * 4 + dist) * N_ZONES + zone


N_BUCKETS = 2 * 3 * 4 * N_ZONES

# Late in a half real plays go differently from the same downs, distances and field
# positions earlier on: a leading offence's runs gain less and seldom go out of bounds, a
# trailing one completes fewer passes and throws more interceptions. Plays there are drawn
# from real plays in the same situation, by the offence's margin. An offence down one score
# (1-8) with 5:00 to 2:01 left gains more than any other late: 6.8 yards a dropback in
# 2021-23 and in 2024-26, against 5.2-5.4 for one tied then and 5.3-5.9 for one down 9-16,
# and it completes 57% (phase 2 step 13).
LATE = ("first half, last 2:00, not ahead", "first half, last 2:00, ahead", "fourth quarter, last 5:00, ahead",
        "fourth quarter, last 5:00, down 0-16", "fourth quarter, last 5:00, down 17+",
        "fourth quarter, 5:00-2:01, down 1-8")
N_PLAY_BUCKETS = N_BUCKETS * (1 + len(LATE))


def late_situation(qtr, half_sec, game_sec, diff) -> np.ndarray:
    """0 for plays at other times, else 1 + the index in LATE. `diff`: the offence's margin.
    Seconds count whole, as the play-by-play's clock shows them (300.4 left is 300), so the
    engine draws a play from the pool its log puts it in (run_ranks reads it back from there)."""
    qtr, diff = np.asarray(qtr), np.asarray(diff)
    half_sec = np.floor(np.asarray(half_sec, dtype=float) + 1e-6)
    game_sec = np.floor(np.asarray(game_sec, dtype=float) + 1e-6)
    h1 = (qtr == 2) & (half_sec <= 120)
    q4 = (qtr == 4) & (game_sec <= 300)
    one_score = q4 & (game_sec > 120) & (diff < 0) & (diff >= -8)
    return np.select([h1 & (diff <= 0), h1, q4 & (diff > 0), one_score, q4 & (diff >= -16), q4], [1, 2, 3, 6, 4, 5], 0)


# The real plays of each late situation come from offences better (ahead) or worse (behind)
# than those at other times: being ahead late goes with the line and with how the day has
# gone. An offence's own quality already says as much, so a leading offence that drew from
# them and then had its quality act on top would count its edge twice (phase 2 step 13), and
# a trailing one its deficit. So before a late play is drawn each situation's quality is
# taken off the offence's: how much better or worse than at other times the engine's
# offences are there, on average over their plays, for dropbacks (row 0) and runs (row 1,
# the quality runs use), by late situation (0: other times, then LATE). Measured in phase 2
# step 13 on 2021-26 games replayed at their lines with league-average teams (3 x 4 replays;
# +/- 0.005). In the last five minutes, for example, the engine's offences down 0-16 are
# 0.06 to 0.09 below their dropbacks at other times: tied ones about level with them, down
# 1-3 0.03 below, down 4-8 0.08 below, down 9-16 0.14 below.
LATE_QUALITY = np.array([[0.0, -0.069, 0.114, 0.109, -0.087, -0.215, -0.063],
                         [0.0, -0.023, 0.023, 0.034, -0.006, -0.063, -0.012]])


def play_bucket_distance(a: int, b: int) -> float:
    """How far apart two play buckets are (late situation * N_BUCKETS + bucket_index). A thin
    late bucket draws from the same bucket at other times before any other late one."""
    (sa, a), (sb, b) = divmod(a, N_BUCKETS), divmod(b, N_BUCKETS)
    if sb not in (0, sa):
        return 1e9
    part = lambda v: (v // (12 * N_ZONES), (v // (4 * N_ZONES)) % 3, (v // N_ZONES) % 4, v % N_ZONES)
    (ka, da, la, za), (kb, db, lb, zb) = part(a), part(b)
    near = 1000 * (ka != kb) + 3 * abs(za - zb) + 2 * abs(la - lb) + 4 * abs(da - db)
    return near + (5 if sb != sa else 5000 if sa else 0)


@dataclass
class Pool:
    """Real outcomes grouped by bucket: draw(bucket, u) returns row numbers into the columns."""
    start: np.ndarray
    size: np.ndarray
    columns: dict = field(default_factory=dict)
    # Pools built with `near`: each row's bucket * 256 + near value, in row order (rows are
    # sorted by both); the bucket whose rows each bucket uses; how many of them a draw uses.
    key: np.ndarray | None = None
    owner: np.ndarray | None = None
    window: np.ndarray | None = None
    near_min: int = 200
    near_share: float = 0.2
    # Pools built with `exact` too: row numbers sorted by bucket, exact value and near value,
    # and their keys ((bucket * 256 + exact) * 256 + near).
    by_exact: np.ndarray | None = None
    exact_key: np.ndarray | None = None
    exact_min: int = 0

    def draw(self, bucket, u) -> np.ndarray:
        bucket = np.asarray(bucket, dtype=np.int64)
        return self.start[bucket] + np.minimum((u * self.size[bucket]).astype(np.int64), self.size[bucket] - 1)

    def draw_window(self, bucket, at, exact=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The rows draw_near draws from, for each draw: which order they lie in (0: row
        order, 1: by_exact), the first position and how many."""
        bucket = np.asarray(bucket, dtype=np.int64)
        at = np.rint(np.asarray(at)).astype(np.int64)
        owner = self.owner[bucket]
        target = owner * 256 + at
        centre = (np.searchsorted(self.key, target, side="left") + np.searchsorted(self.key, target, side="right")) // 2
        k = self.window[bucket]
        first = np.clip(centre - k // 2, self.start[bucket], self.start[bucket] + self.size[bucket] - k)
        order = np.zeros(len(bucket), dtype=np.int64)
        if exact is None or self.by_exact is None:
            return order, first, k
        base = (owner * 256 + np.clip(np.rint(np.asarray(exact)).astype(np.int64), 0, 255)) * 256
        lo, hi = np.searchsorted(self.exact_key, base, side="left"), np.searchsorted(self.exact_key, base + 256, side="left")
        ok = (hi - lo) >= self.exact_min
        if ok.any():
            lo, hi, n, t = lo[ok], hi[ok], (hi - lo)[ok], base[ok] + at[ok]
            centre = (np.searchsorted(self.exact_key, t, side="left") + np.searchsorted(self.exact_key, t, side="right")) // 2
            k2 = np.minimum(n, np.maximum(self.near_min, (self.near_share * n).astype(np.int64)))
            first, k = first.copy(), k.copy()
            order[ok], first[ok], k[ok] = 1, np.clip(centre - k2 // 2, lo, hi - k2), k2
        return order, first, k

    def _rows(self, order, pos) -> np.ndarray:
        if self.by_exact is None:
            return pos
        return np.where(order == 1, self.by_exact[np.where(order == 1, pos, 0)], pos)

    def draw_near(self, bucket, u, at, exact=None) -> np.ndarray:
        """Like draw, from the rows of the bucket whose near value is closest to `at`: the
        `near_share` of them, at least `near_min`. With `exact`, only rows with that exact
        value, when the bucket has `exact_min` of them."""
        order, first, k = self.draw_window(bucket, at, exact)
        return self._rows(order, first + np.minimum((np.asarray(u) * k).astype(np.int64), k - 1))

    # Pools built with `look`: each row's look (0 to N_LOOKS - 1), and the rows of each look in
    # each order, as sorted keys (order * N_LOOKS + look) * rows + position.
    look_key: np.ndarray | None = None

    def look_counts(self, bucket, at, exact=None, window=None) -> np.ndarray:
        """How many rows of each look (shape (draws, N_LOOKS)) draw_near draws from."""
        order, first, k = window if window is not None else self.draw_window(bucket, at, exact)
        lo, hi = self._look_bounds(order, first, k)
        return hi - lo

    def _look_bounds(self, order, first, k):
        n = len(self.columns["look"])
        base = (order[:, None] * N_LOOKS + np.arange(N_LOOKS)[None, :]) * n
        return (np.searchsorted(self.look_key, base + first[:, None], side="left"),
                np.searchsorted(self.look_key, base + (first + k)[:, None], side="left"))

    # Pools built with `ending` too: each row's ending (ENDINGS; 0 for runs), and the rows of
    # each look and ending in each order, as sorted keys
    # ((order * N_LOOKS + look) * N_ENDINGS + ending) * rows + position.
    ending_key: np.ndarray | None = None

    def _ending_bounds(self, order, first, k, look=None):
        """Where the rows of each ending lie in ending_key, for each draw: of its `look`
        (shape (draws, N_ENDINGS)), or of every look (shape (draws, N_LOOKS * N_ENDINGS))."""
        n = len(self.columns["look"])
        if look is None:
            cell = order[:, None] * (N_LOOKS * N_ENDINGS) + np.arange(N_LOOKS * N_ENDINGS)[None, :]
        else:
            cell = ((order * N_LOOKS + look) * N_ENDINGS)[:, None] + np.arange(N_ENDINGS)[None, :]
        return (np.searchsorted(self.ending_key, cell * n + first[:, None], side="left"),
                np.searchsorted(self.ending_key, cell * n + (first + k)[:, None], side="left"))

    def ending_counts(self, bucket, at, exact=None, look=None) -> np.ndarray:
        """How many rows of each ending draw_near draws from: of each draw's `look` (shape
        (draws, N_ENDINGS)), or of each look (shape (draws, N_LOOKS, N_ENDINGS))."""
        order, first, k = self.draw_window(bucket, at, exact)
        lo, hi = self._ending_bounds(order, first, k, None if look is None else np.asarray(look, dtype=np.int64))
        return hi - lo if look is not None else (hi - lo).reshape(len(first), N_LOOKS, N_ENDINGS)

    def draw_looks(self, bucket, u, at, exact=None, tilt=None, more=(), ending_tilt=None, cells=False):
        """Like draw_near, with each look's rows weighted by exp(tilt) (shape (draws,
        N_LOOKS)): the look comes from the mix in the window, tilted, and the row from that
        look's rows there. In a pool built with endings, how the play ends comes between the
        two: from the mix among the look's rows in the window, weighted by exp(ending_tilt)
        (shape (draws, N_ENDINGS); None: as they come), and the row from that look and
        ending. `u` picks all of them. Each of `more` (uniforms) draws another row of the
        same look (and ending) from the same window. Returns the rows for `u`, then for each
        of `more`; with `cells`, also where each draw's look and ending lie (for cell_rows)."""
        u = np.asarray(u, dtype=float)
        order, first, k = self.draw_window(bucket, at, exact)
        lo, hi = self._look_bounds(order, first, k)
        count = (hi - lo).astype(float)
        i = np.arange(len(u))
        look, frac = _pick(count, tilt, u)
        n = len(self.columns["look"])
        if self.ending_key is None:
            start, got, key = lo[i, look], (hi - lo)[i, look], self.look_key
        else:
            elo, ehi = self._ending_bounds(order, first, k, look)
            ending, frac = _pick((ehi - elo).astype(float), ending_tilt, frac)
            start, got, key = elo[i, ending], (ehi - elo)[i, ending], self.ending_key
        out = []
        for v in (frac, *more):
            idx = start + np.minimum((np.asarray(v) * got).astype(np.int64), got - 1)
            out.append(self._rows(order, key[idx] % n))
        return (out, (order, start, got, key)) if cells else out

    def cell_rows(self, cells, which, u) -> np.ndarray:
        """Rows of the same look and ending as draws `which` of a draw_looks call (its
        `cells`), picked by `u`: draws again from where those were drawn."""
        order, start, got, key = cells
        which = np.asarray(which, dtype=np.int64)
        idx = start[which] + np.minimum((np.asarray(u) * got[which]).astype(np.int64), got[which] - 1)
        return self._rows(order[which], key[idx] % len(self.columns["look"]))


def _pick(count: np.ndarray, tilt, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each draw, a class with chance proportional to count * exp(tilt) (shape (draws,
    classes)), picked by `u`; and where `u` fell within that class's share, from 0 to 1, to
    pick again with."""
    if tilt is None:
        w = count
    else:
        w = count * np.exp(tilt - np.max(np.where(count > 0, tilt, -np.inf), axis=1, keepdims=True))
    cum = np.cumsum(w, axis=1)
    x = u * cum[:, -1]
    pick = np.minimum((cum <= x[:, None]).sum(axis=1), count.shape[1] - 1)
    i = np.arange(len(u))
    return pick, np.clip((x - (cum[i, pick] - w[i, pick])) / np.maximum(w[i, pick], 1e-300), 0.0, 1.0)


def build_pool(bucket: np.ndarray, n_buckets: int, columns: dict, min_size=30, nearest=None, near=None,
               near_min: int = 200, near_share: float = 0.2, exact=None, exact_min: int = 50, look=None,
               ending=None) -> Pool:
    """Group outcome columns by bucket. A bucket with too few rows (`min_size`, one number or
    one per bucket) borrows the rows of its nearest well-stocked neighbour (`nearest(a, b)`
    gives the distance; by default the next bucket down, then up).

    near: an optional integer value per row from 0 to 255 (a yard line). Rows are then sorted
    by it within each bucket, and draw_near uses the `near_share` of a bucket's rows (at least
    `near_min`) whose value is closest to the one asked for.
    exact: with `near`, another value per row from 0 to 255 (yards to go). draw_near then keeps
    to rows with the value asked for when the bucket has at least `exact_min` of them.
    look: with `near`, each row's look (0 to N_LOOKS - 1), kept as the column "look", for
    draw_looks and look_counts.
    ending: with `look`, how each row ended (index in ENDINGS), kept as the column "ending",
    for draw_looks and ending_counts."""
    bucket = np.asarray(bucket, dtype=np.int64)
    order = np.argsort(bucket, kind="stable") if near is None else np.lexsort((np.asarray(near), bucket))
    counts = np.bincount(bucket, minlength=n_buckets)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    nearest = nearest or (lambda a, b: abs(a - b) + 0.5 * (b > a))
    min_size = np.broadcast_to(np.asarray(min_size), (n_buckets,))
    full = np.flatnonzero(counts >= min_size)
    if len(full) == 0:
        raise ValueError("no bucket has enough rows")
    start, size, owner = start.copy(), counts.copy(), np.arange(n_buckets)
    for b in np.flatnonzero(counts < min_size):
        donor = full[np.argmin([nearest(b, other) for other in full])]
        start[b], size[b], owner[b] = start[donor], counts[donor], donor
    pool = Pool(start, size, {name: np.asarray(values)[order] for name, values in columns.items()})
    if near is not None:
        b, v = bucket[order], np.asarray(near, dtype=np.int64)[order]
        pool.key, pool.owner, pool.near_min, pool.near_share = b * 256 + v, owner, near_min, near_share
        pool.window = np.minimum(size, np.maximum(near_min, (near_share * size).astype(np.int64)))
        if exact is not None:
            x = np.clip(np.asarray(exact, dtype=np.int64)[order], 0, 255)
            pool.by_exact = np.lexsort((v, x, b))
            pool.exact_key = ((b * 256 + x) * 256 + v)[pool.by_exact]
            pool.exact_min = exact_min
        if look is not None:
            cls = np.asarray(look, dtype=np.int64)[order]
            pool.columns["look"] = cls
            n = len(cls)
            keys = [cls * n + np.arange(n)]
            if pool.by_exact is not None:
                keys.append((N_LOOKS + cls[pool.by_exact]) * n + np.arange(n))
            pool.look_key = np.sort(np.concatenate(keys))
            if ending is not None:
                cell = cls * N_ENDINGS + np.asarray(ending, dtype=np.int64)[order]
                pool.columns["ending"] = cell % N_ENDINGS
                keys = [cell * n + np.arange(n)]
                if pool.by_exact is not None:
                    keys.append((N_LOOKS * N_ENDINGS + cell[pool.by_exact]) * n + np.arange(n))
                pool.ending_key = np.sort(np.concatenate(keys))
    return pool


# A touchdown cuts a play short at the goal line: it shows only that the play would have
# gone at least that far. Run farther from the goal line than it really was, it should
# score only as often as real plays that went that far went on to the new distance, and
# otherwise stop short. How often a play that has gone x yards goes on to x + d hardly
# depends on where it was run (passes that reach 10 yards reach 20 a third of the time,
# in the red zone, in the opponent's half and in the offence's own), so one table per kind
# of play does.
def gain_survival(yards, touchdown, top: int = 100) -> np.ndarray:
    """S[x], x = 0..top + 1: the chance a play goes at least x yards, given it went at least
    0 (Kaplan-Meier, with touchdowns cut short at the goal line)."""
    g, cut = np.asarray(yards, dtype=np.int64), np.asarray(touchdown, dtype=bool)
    g, cut = np.minimum(g[g >= 0], top + 1), cut[g >= 0]
    ends = np.bincount(g[~cut], minlength=top + 2)          # plays stopped after exactly x yards
    cuts = np.bincount(g[cut], minlength=top + 2)           # touchdowns from x yards out
    # Still going at x: stopped plays that reached x, and touchdowns from beyond x.
    at_risk = np.cumsum(ends[::-1])[::-1] + np.cumsum(cuts[::-1])[::-1] - cuts
    hazard = np.divide(ends, at_risk, out=np.zeros(top + 2), where=at_risk > 0)
    return np.concatenate([[1.0], np.cumprod(1.0 - hazard)[:-1]])


# ---------------------------------------------------------------- looks
# A play's look: from the shotgun or not, with play-action or not (dropbacks; FTN charting,
# from 2022) and the offence's personnel by backs and tight ends (nflverse participation, to
# the last finished season). Looks change what plays do. Among real plays in the same draw
# window, play-action dropbacks gain 0.9 yards more, go 20 yards or more 4 points more often
# and are completed 3 points less often. Shotgun dropbacks gain 0.8 yards less, with 1.2
# fewer air yards. Runs from 12 personnel gain 0.3 yards less than the window's, from 11
# 0.2 more. Teams keep their looks from one half of a season to the other
# (teams.team_looks), so the engine draws each team's plays with its own mix of looks.
PERSONNEL = ("11", "12", "21", "13", "other")
N_LOOKS = 2 * 2 * len(PERSONNEL)              # look = (shotgun * 2 + play-action) * 5 + personnel
LOOK_NAMES = ("shotgun", "play-action", "12", "21", "13", "other")
_g, _a, _p = (v.ravel() for v in np.meshgrid(np.arange(2), np.arange(2), np.arange(len(PERSONNEL)), indexing="ij"))
LOOK_FEATURES = np.column_stack([_g, _a] + [_p == j for j in range(1, len(PERSONNEL))]).astype(float)
LOOK_SHOTGUN, LOOK_PLAY_ACTION, LOOK_PERSONNEL = _g, _a, _p
# Each team's look habits (teams.team_looks): shifts in log-odds to the window's mix of looks,
# one per feature of LOOK_FEATURES, on dropbacks and on runs (which have no play-action).
LOOK_HABITS = {"gun": (0, 0), "play_action": (0, 1), "pers_12": (0, 2), "pers_21": (0, 3), "pers_13": (0, 4),
               "pers_other": (0, 5), "gun_run": (1, 0), "pers_12_run": (1, 2), "pers_21_run": (1, 3),
               "pers_13_run": (1, 4), "pers_other_run": (1, 5)}


def look_class(shotgun, play_action, personnel) -> np.ndarray:
    """A look's number from shotgun (0/1), play-action (0/1) and personnel (index in PERSONNEL)."""
    return ((np.asarray(shotgun, dtype=np.int64) * 2 + np.asarray(play_action, dtype=np.int64)) * len(PERSONNEL)
            + np.asarray(personnel, dtype=np.int64))


# How a dropback ends: a pass thrown 1 to 19 yards past the line, one thrown at or behind it
# (screens and the like), a deep one (20 air yards or more), a sack or a scramble (runs: 0).
# Teams keep their mix from one half of a season to the other beyond their looks and the
# plays they draw from (teams.team_endings), so a dropback draws its look, then how it ends,
# then the play.
ENDINGS = ("short", "behind", "deep", "sack", "scramble")
N_ENDINGS = len(ENDINGS)
ENDING_FEATURES = np.eye(N_ENDINGS)[:, 1:]          # shifts in log-odds over a short pass
# Each team's ending habits (teams.team_endings), by style name: the feature each shifts.
ENDING_HABITS = {"behind": 0, "deep": 1, "sack": 2, "scramble": 3}
# And what it adds to them on third and fourth down with 7 or more to go (long_dropback),
# where real teams differ in how often they throw behind the line or deep beyond their
# habits elsewhere, and where each game's line moves its endings differently
# (teams.ENDING_LINE).
LONG_ENDING_HABITS = {"behind_long": 0, "deep_long": 1, "sack_long": 2, "scramble_long": 3}


def long_dropback(down, togo) -> np.ndarray:
    """Whether a dropback is on third or fourth down with 7 or more to go (LONG_ENDING_HABITS)."""
    return (np.asarray(down) >= 3) & (np.asarray(togo) >= 7)


def dropback_ending(event, air_yards) -> np.ndarray:
    """Each play's ending (index in ENDINGS) from its event and air yards; 0 for runs."""
    event, air = np.asarray(event), np.asarray(air_yards, dtype=float)
    return np.select([event == "sack", event == "scramble", (event == "pass") & (air <= 0),
                      (event == "pass") & (air >= 20)], [3, 4, 1, 2], 0)


# How a dropback leaves the clock late in a half (URGENT): stopped (an incomplete pass, out of
# bounds, a turnover, a touchdown, or short on fourth down), running after a first down, or
# running short of one. Within its look and ending, a play of each kind is kept with a weight
# of exp(its state's shift); one that is not is drawn again from there, up to CLOCK_TRIES times.
CLOCK_CLASSES = ("stopped", "running after a first down", "running short of one")
CLOCK_FEATURES = np.eye(len(CLOCK_CLASSES))[:, 1:]      # shifts in log-odds over a stopped clock
CLOCK_TRIES = 8


def clock_stops(columns) -> np.ndarray:
    """Which plays (pool columns) stop the clock late in a half wherever they are run:
    incomplete passes, plays out of bounds, turnovers and touchdowns."""
    c = {name: np.asarray(columns[name]) for name in ("event", "complete", "interception", "fumble_lost", "oob", "td")}
    return (((c["event"] == "pass") & (c["complete"] == 0)) | (c["interception"] == 1) | (c["fumble_lost"] == 1)
            | (c["oob"] == 1) | (c["td"] == 1))


def clock_class(stops, gain, down, togo) -> np.ndarray:
    """Index in CLOCK_CLASSES of plays that gain `gain` on `down` with `togo` to go, of which
    `stops` stop the clock wherever they are run (clock_stops)."""
    gain, down, togo = (np.asarray(v) for v in (gain, down, togo))
    stopped = np.asarray(stops, dtype=bool) | ((down == 4) & (gain < togo))
    return np.where(stopped, 0, np.where(gain >= togo, 1, 2))


def clock_counts(pool, bucket, at, exact, look, ending, stops, down, togo) -> np.ndarray:
    """How many of the plays of each draw's look and ending in its window (draw_looks) would
    leave the clock each way (CLOCK_CLASSES) on `down` with `togo` to go: shape (draws,
    len(CLOCK_CLASSES)). `stops`: clock_stops of the pool's rows."""
    order, first, k = pool.draw_window(bucket, at, exact)
    look, ending = np.asarray(look, dtype=np.int64), np.asarray(ending, dtype=np.int64)
    lo, hi = pool._ending_bounds(order, first, k, look)
    i = np.arange(len(look))
    lo, size = lo[i, ending], (hi - lo)[i, ending]
    draw = np.repeat(i, size)
    pos = np.repeat(lo - (np.cumsum(size) - size), size) + np.arange(int(size.sum()))
    rows = pool._rows(order[draw], pool.ending_key[pos] % len(pool.columns["look"]))
    cls = clock_class(stops[rows], pool.columns["gain"][rows], np.asarray(down)[draw], np.asarray(togo)[draw])
    n = len(CLOCK_CLASSES)
    return np.bincount(draw * n + cls, minlength=len(look) * n).reshape(len(look), n)


# Looks also turn on the moment. Going to the line without a huddle, real offences line up
# in the shotgun far more often than the window's plays, with fewer backs and tight ends and
# less play-action; when behind by 9 or more somewhat so; in the first quarter they bring
# more backs and tight ends. The league's shifts (GameModel.look_beta) in ten situations:
# huddled or not, by the first quarter within 8 points, later within 8, behind by 9+, ahead
# by 9+, and the late windows (late_situation), where the window's plays are late ones too.
LOOK_SITUATIONS = tuple(f"{h}, {w}" for h in ("huddled", "no huddle")
                        for w in ("first quarter within 8", "within 8", "behind 9+", "ahead 9+", "late"))


def look_situation(no_huddle, qtr, half_sec, game_sec, diff) -> np.ndarray:
    """Which of LOOK_SITUATIONS a snap is in. `diff`: the offence's margin."""
    late = late_situation(qtr, half_sec, game_sec, diff) > 0
    qtr, diff = np.asarray(qtr), np.asarray(diff)
    when = np.select([late, diff <= -9, diff >= 9, qtr == 1], [4, 2, 3, 0], 1)
    return np.asarray(no_huddle, dtype=np.int64) * 5 + when


def look_consistent(shotgun, play_action, personnel) -> np.ndarray:
    """Shape (plays, N_LOOKS): the looks that agree with what is known of each play's own
    (play_action and personnel NaN where unknown; personnel as an index in PERSONNEL)."""
    gun = np.asarray(shotgun, dtype=float)[:, None]
    pa = np.asarray(play_action, dtype=float)[:, None]
    pers = np.asarray(personnel, dtype=float)[:, None]
    return ((LOOK_SHOTGUN[None] == gun) & (np.isnan(pa) | (LOOK_PLAY_ACTION[None] == pa))
            & (np.isnan(pers) | (LOOK_PERSONNEL[None] == pers)))


def fit_look_shifts(counts: np.ndarray, consistent: np.ndarray, factors, offset=None, iters: int = 50,
                    features=None) -> list:
    """Shifts to the log-odds of each look's features (LOOK_FEATURES) over the mix of looks in
    each play's draw window (`counts`, shape (plays, N_LOOKS)), that best fit what is known
    of the plays' own looks (`consistent`, look_consistent). factors: (codes, levels,
    prior_sd) for each factor, e.g. team: each play's level, how many levels there are, and
    the sd of a normal prior around 0 (one number, one per feature, or shape (levels,
    features)). A play's shift is the sum of its levels' shifts, plus `offset` ((plays,
    N_LOOKS) log-weights) if given. All factors are fitted together, by Newton's method with
    the curvature as if every tag were known, which never overshoots when some are not (as
    in EM). Plays whose window has none of the looks they could have are left out. Returns
    one array (levels, features) per factor. With `features` (shape (classes, features)),
    the same for other classes than looks (endings: ENDING_FEATURES)."""
    F = LOOK_FEATURES if features is None else np.asarray(features, dtype=float)
    K = F.shape[1]
    counts = np.asarray(counts, dtype=float)
    keep = ((counts > 0) & consistent).any(axis=1)
    counts, consistent = counts[keep], consistent[keep]
    offset = 0.0 if offset is None else np.asarray(offset, dtype=float)[keep]
    codes = [np.asarray(c, dtype=np.int64)[keep] for c, _, _ in factors]
    levels = [int(lv) for _, lv, _ in factors]
    sizes = np.array(levels) * K
    start = np.concatenate([[0], np.cumsum(sizes)])
    prec = np.concatenate([(1.0 / np.broadcast_to(np.asarray(sd, dtype=float), (lv, K)) ** 2).ravel()
                           for (_, lv, sd) in factors])
    logm = np.where(counts > 0, np.log(np.maximum(counts, 1e-300)), -np.inf) + offset
    FF = (F[:, :, None] * F[:, None, :]).reshape(len(F), K * K)

    def spread(p, e):
        return (p @ FF).reshape(-1, K, K) - e[:, :, None] * e[:, None, :]

    def softmax(x):
        x = np.exp(x - x.max(axis=1, keepdims=True))
        return x / x.sum(axis=1, keepdims=True)

    b = np.zeros(start[-1])
    for _ in range(iters):
        shift = sum(b[start[f]:start[f + 1]].reshape(levels[f], K)[codes[f]] for f in range(len(factors)))
        eta = logm + shift @ F.T
        p_all = softmax(eta)
        p_ok = softmax(np.where(consistent, eta, -np.inf))
        e_all, e_ok = p_all @ F, p_ok @ F
        resid = e_ok - e_all
        info = spread(p_all, e_all)
        grad = np.zeros(start[-1])
        hess = np.zeros((start[-1], start[-1]))
        for f in range(len(factors)):
            lv, s = levels[f], start[f]
            grad[s:s + lv * K] = np.column_stack([np.bincount(codes[f], resid[:, j], lv) for j in range(K)]).ravel()
            for g in range(f, len(factors)):
                lg, t = levels[g], start[g]
                pair = codes[f] * lg + codes[g]
                block = np.zeros((lv, lg, K, K))
                for j in range(K):
                    for m in range(j, K):
                        tally = np.bincount(pair, info[:, j, m], lv * lg).reshape(lv, lg)
                        block[:, :, j, m] = block[:, :, m, j] = tally
                full = block.transpose(0, 2, 1, 3).reshape(lv * K, lg * K)
                hess[s:s + lv * K, t:t + lg * K] = full
                if g != f:
                    hess[t:t + lg * K, s:s + lv * K] = full.T
        grad -= b * prec
        hess[np.diag_indices_from(hess)] += prec
        step = np.clip(np.linalg.solve(hess, grad), -1.0, 1.0)
        b = b + step
        if np.abs(step).max() < 1e-5:
            break
    return [b[start[f]:start[f + 1]].reshape(levels[f], K) for f in range(len(factors))]


def impute_looks(kind, down, togo, yl, shotgun, no_huddle, play_action, personnel,
                 rng) -> tuple[np.ndarray, np.ndarray]:
    """Fill in the tags a season's data lacks (play-action before 2022, personnel for a season
    whose participation is not out yet) with draws from plays alike in kind, down, distance,
    field zone, formation and tempo, and the other tag, that have them. Returns play-action
    (0/1; 0 for runs) and personnel (index in PERSONNEL). A tag no play has is 0 throughout."""
    kind = np.asarray(kind, dtype=np.int64)
    pa = np.where(kind == 1, 0.0, np.asarray(play_action, dtype=float))
    pers = np.asarray(personnel, dtype=float)
    zone = np.searchsorted([20, 50], np.asarray(yl), side="left")
    dist = np.searchsorted([2, 6, 10], np.asarray(togo), side="left")
    cell = ((((kind * 3 + DOWN_GROUP[np.asarray(down).astype(int)]) * 4 + dist) * 3 + zone) * 2
            + np.asarray(shotgun, dtype=np.int64)) * 2 + np.asarray(no_huddle, dtype=np.int64)
    coarse = (kind * 2 + np.asarray(shotgun, dtype=np.int64)) * 2 + np.asarray(no_huddle, dtype=np.int64)

    def fill(value, n_values, given):
        """Draw the missing `value`s from known ones in the same cell and `given` tag."""
        missing, known = np.isnan(value), ~np.isnan(value)
        if not missing.any() or not known.any():
            return np.where(missing, 0.0, value)
        out = value.copy()
        for c in (cell * 8 + given, cell, coarse * 8 + given, coarse):
            size = int(c.max()) + 1
            tally = np.zeros((size, n_values))
            np.add.at(tally, (c[known], value[known].astype(np.int64)), 1.0)
            enough = tally.sum(axis=1) >= 30
            todo = np.isnan(out) & enough[c]
            if todo.any():
                share = np.cumsum(tally[c[todo]], axis=1)
                out[todo] = (share < rng.random(int(todo.sum()))[:, None] * share[:, -1:]).sum(axis=1)
        return np.where(np.isnan(out), 0.0, out)

    pers = fill(pers, len(PERSONNEL), np.where(np.isnan(pa), 2, pa).astype(np.int64))
    pa = fill(pa, 2, pers.astype(np.int64))
    return pa.astype(np.int64), pers.astype(np.int64)


# ---------------------------------------------------------------- clock
# Fitted (least squares, play_duration's form) to the 2021-26 regular season's rush and pass
# plays after which the clock stopped at once, with no two-minute warning between: 5.5 seconds
# a play on average, in 2021-24 as in 2025-26. These are the seconds a play takes wherever the
# clock stops after it; where it runs on, the tempo pool's runoff comes on top (models.fit).
DURATION_BASE = {"run": 4.72, "pass": 5.37, "incomplete": 5.02, "sack": 4.90, "scramble": 7.69, "kneel": 1.5,
                 "spike": 1.0}
DURATION_PER_YARD = 0.10         # seconds per yard beyond the first ten
DURATION_RETURN = 3.49           # extra seconds when the ball changes hands during the play
# Around that average a play's seconds spread wide, with a long tail: by the whole-second
# clock 13, 28, 27 and 17% of 2025-26's incompletions took 3, 4, 5 and 6 seconds and 15% took
# 7 or more. The engine draws each play's seconds as the average times a log-normal factor of
# mean 1 with this sd of its log, which gives 12, 27, 28, 18 and 15% on the same clock; a
# normal draw of 0.9 seconds, as before, gave 5, 23, 40, 25 and 6 (phase 8 step 3).
DURATION_LOG_SD = 0.28


def play_duration(event: np.ndarray, yards: np.ndarray, complete: np.ndarray, turnover=None) -> np.ndarray:
    """Average seconds from snap to whistle, from plays after which the clock stopped at
    once (incompletions, touchdowns, turnovers, late plays out of bounds)."""
    event = np.asarray(event)
    base = np.select([event == "run", (event == "pass") & (np.asarray(complete) == 1), event == "pass",
                      event == "sack", event == "scramble", event == "kneel", event == "spike"],
                     [DURATION_BASE["run"], DURATION_BASE["pass"], DURATION_BASE["incomplete"], DURATION_BASE["sack"],
                      DURATION_BASE["scramble"], DURATION_BASE["kneel"], DURATION_BASE["spike"]], 4.5)
    extra = 0.0 if turnover is None else DURATION_RETURN * np.asarray(turnover, dtype=float)
    return base + DURATION_PER_YARD * np.clip(np.abs(np.asarray(yards, dtype=float)) - 10, 0, None) + extra


N_WINDOWS, N_SCORE = 6, 5


def tempo_window(qtr, half_sec, game_sec) -> np.ndarray:
    """0: first three quarters (outside the last two minutes of the half), 1: last two
    minutes of the first half, 2: fourth quarter before its last five minutes, 3: last
    five to two minutes, 4: last two minutes, 5: overtime."""
    qtr, half_sec, game_sec = (np.asarray(v) for v in (qtr, half_sec, game_sec))
    return np.select([qtr >= 5, (qtr == 2) & (half_sec <= 120), (qtr == 4) & (game_sec <= 120),
                      (qtr == 4) & (game_sec <= 300), qtr == 4], [5, 1, 4, 3, 2], 0)


def score_group(diff) -> np.ndarray:
    """0: down 9 or more, 1: down 1-8, 2: tied, 3: up 1-8, 4: up 9 or more."""
    return np.searchsorted([-9, 0, 1, 9], np.asarray(diff), side="right")


def tempo_bucket(qtr, half_sec, game_sec, diff) -> np.ndarray:
    return tempo_window(qtr, half_sec, game_sec) * N_SCORE + score_group(diff)


# The tempo windows whose waits are drawn nearest the seconds left (the last two minutes of
# each half; models.fit, phase 2 step 15), and how many of a bucket's waits such a draw uses:
# the nearest TEMPO_NEAR[1] of them, at least TEMPO_NEAR[0].
LATE_TEMPO_WINDOWS = (1, 4)
TEMPO_NEAR = (30, 0.2)


def wait_cut_short(qtr, half_sec, clock, longest: float = 45.0) -> np.ndarray:
    """Plays after which the wait before the next snap may run into a stop of the clock, by
    the seconds left in the half (`half_sec`) and in the quarter (`clock`) when the play
    ended: those that end within `longest` seconds before the two-minute warning (second and
    fourth quarters) or the end of the first or third quarter."""
    qtr, half_sec, clock = (np.asarray(v) for v in (qtr, half_sec, clock))
    return ((np.isin(qtr, [2, 4]) & (half_sec > 120) & (half_sec <= 120 + longest))
            | (np.isin(qtr, [1, 3]) & (clock <= longest)))


def tempo_distance(a: int, b: int) -> float:
    wa, sa, wb, sb = a // N_SCORE, a % N_SCORE, b // N_SCORE, b % N_SCORE
    near_window = {(3, 4): 1, (4, 3): 1, (2, 3): 1, (3, 2): 1, (5, 4): 1, (4, 5): 1, (0, 2): 1, (2, 0): 1}
    return 10 * (wa != wb) * (1 if (wa, wb) in near_window else 3) + abs(sa - sb)


# In the last 30 seconds of a half a timeout comes as soon as the play ends: windows 6 (first
# half) and 7 (fourth quarter) of the timeout buckets.
LAST_SECONDS = 30
N_PARTIAL = (N_WINDOWS + 2) * 2
# And by whether the side calling it trails, is tied or leads (phase 2 step 13): in the last
# two minutes of a game a side behind calls its timeout as soon as the play ends, one ahead
# lets the play clock run first (2021-26, offences from 2:00 to 0:31: 4.4 seconds on average
# when behind, 12 tied, 40 ahead); before then a defence behind calls at once (5 seconds on
# average in the fourth quarter before 5:00, 28 when ahead). An offence with a field goal in
# hand (field_goal_in_hand) is a state of its own: it lets the clock run down before its
# timeout and kicks after it (2021-26, with 20 to 40 seconds left when the play ended: 17
# seconds on average, leaving 13; with 40 to 80, 30 seconds; one behind and out of range 2
# and 3.5). Counted with the others, those offences had put the means at 6.8 behind and 23
# tied.
N_PARTIAL_SCORED = 4 * N_PARTIAL


def partial_bucket(qtr, half_sec, game_sec, by_off, caller_diff=None, kick=None) -> np.ndarray:
    """Buckets for the seconds a running clock runs before a timeout: the tempo window
    (judged when the play ended), the last 30 seconds of a half apart, who calls it (1 the
    offence) and, given `caller_diff` (the caller's score less the other side's), whether the
    caller trails, is tied or leads, or (`kick`, for an offence) has a field goal in hand
    (N_PARTIAL_SCORED buckets). Without it, the N_PARTIAL buckets of models fitted before
    phase 2 step 13."""
    window = tempo_window(qtr, half_sec, game_sec)
    window = np.where((window == 1) & (np.asarray(half_sec) <= LAST_SECONDS), N_WINDOWS,
                      np.where((window == 4) & (np.asarray(game_sec) <= LAST_SECONDS), N_WINDOWS + 1, window))
    by_off = np.asarray(by_off, dtype=np.int64)
    bucket = window * 2 + by_off
    if caller_diff is None:
        return bucket
    state = np.sign(np.asarray(caller_diff, dtype=float)).astype(np.int64) + 1
    if kick is not None:
        state = np.where(np.asarray(kick, dtype=bool) & (by_off == 1), 3, state)
    return state * N_PARTIAL + bucket


def partial_distance(a: int, b: int) -> float:
    """Between buckets of partial_bucket. A scored bucket short of rows borrows from the same
    window and caller with the next score state up (tied from ahead, behind from tied), and
    before that from the next window; a field goal in hand from itself at other times first."""
    (sa, a), (sb, b) = divmod(a, N_PARTIAL), divmod(b, N_PARTIAL)
    (wa, ca), (wb, cb) = divmod(a, 2), divmod(b, 2)
    base = lambda w: {N_WINDOWS: 1, N_WINDOWS + 1: 4}.get(w, w)
    near = 100 * (ca != cb) + 5 * (wa != wb) + tempo_distance(base(wa) * N_SCORE, base(wb) * N_SCORE)
    if (sa == 3) != (sb == 3):
        return near + 50
    return near + 3 * abs(sa - sb) + 0.5 * (sb < sa)


QUARTER_END = 60                 # seconds: near the end of the first and third quarters
HALF_END = 30                    # seconds: near the end of each half
# An offence one score behind (1 to 8) in the fourth quarter does not let a running clock run
# out on it while it has the seconds to snap again (2021-26, after plays that left the clock
# running with 10 to 35 seconds left: 1 of 205, none of the 105 with a timeout left; in the
# engine, of those without one, 18% with 10 to 20 seconds left and 8% with 20 to 35; phase 2
# step 15). With under 10 seconds left most cannot (85% of those without a timeout).
CHASE_SECONDS = 10


def chasing(qtr, diff, seconds) -> np.ndarray:
    """Offences one score behind in the fourth quarter (`diff`: the offence's margin) with at
    least CHASE_SECONDS left (`seconds`), which snap again before a running clock runs out."""
    qtr, diff, seconds = (np.asarray(v) for v in (qtr, diff, seconds))
    return (qtr == 4) & (diff < 0) & (diff >= -8) & (seconds >= CHASE_SECONDS)


def snap_rate(ends: np.ndarray, again: np.ndarray, n_sec: int, width: int = 5) -> np.ndarray:
    """Chance the offence snaps again before the period ends, by whole seconds left when the
    play ended (0 to n_sec - 1): the share in each 5-second bin, made to rise with the
    seconds left, then interpolated."""
    edges = np.arange(0, n_sec + 1, width)
    k = np.clip(np.digitize(np.asarray(ends), edges) - 1, 0, len(edges) - 2)
    n_bin = np.bincount(k, minlength=len(edges) - 1)
    hit = np.bincount(k, weights=np.asarray(again, dtype=float), minlength=len(edges) - 1)
    rate = increasing(np.where(n_bin > 0, hit / np.maximum(n_bin, 1), 1.0), n_bin)
    return np.interp(np.arange(n_sec) + 0.5, edges[:-1] + width / 2, rate)


def increasing(y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The closest non-decreasing sequence to `y` in weighted least squares (pool
    adjacent violators)."""
    blocks: list[list[float]] = []               # value, weight, length
    for value, w in zip(np.asarray(y, float), np.maximum(np.asarray(weight, float), 1e-9)):
        blocks.append([value, w, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([np.full(n, v) for v, _, n in blocks])


# ---------------------------------------------------------------- decisions (gradient boosting)
def decision_frame(qtr, half_sec, game_sec, diff, own_to, opp_to, clock_state, down, togo, yl, run_out=0,
                   knelt=0) -> np.ndarray:
    """Situation columns shared by the boosted decision models; `diff`, `own_to` and
    `opp_to` are from the point of view of the team deciding. `run_out`: the offence could
    kneel out the half from here (see `run_out`); `knelt`: its last snap was a kneel-down."""
    cols = [qtr, half_sec, game_sec, np.clip(diff, -30, 30), own_to, opp_to, clock_state, down, np.clip(togo, 0, 40), yl,
            run_out, knelt]
    cols = np.broadcast_arrays(*[np.asarray(c, dtype=np.float32) for c in cols])
    return np.column_stack(cols)


DECISION_COLUMNS = ["qtr", "half_sec", "game_sec", "diff", "own_to", "opp_to", "clock_state", "down", "togo", "yl",
                    "run_out", "knelt"]


def run_out(half_sec, down, def_to, moving) -> np.ndarray:
    """1 where the offence could kneel out the half: a second or two for each kneel before
    fourth down, and the play clock before each snap that the defence cannot stop with a
    timeout. `moving`: the clock is running now, so the play clock before the next snap
    counts too."""
    kneels = np.maximum(4 - np.asarray(down, dtype=float), 0)
    clocks = kneels + np.asarray(moving, dtype=float)
    burn = 1.5 * kneels + 39.0 * np.maximum(clocks - np.asarray(def_to, dtype=float), 0)
    return (np.asarray(half_sec, dtype=float) <= burn).astype(np.float32)


# What the offence does when a play ends, before the next snap.
CHOICES = ("huddle", "hurry", "spike", "timeout")
HUDDLE, HURRY, SPIKE, TIMEOUT = range(len(CHOICES))


def fit_boosted(x: np.ndarray, y: np.ndarray, seed: int = 0, iters: int = 60, leaves: int = 31, min_leaf: int = 40):
    """Gradient-boosted trees for a decision. The engine asks these after nearly every play,
    so the size is kept down: 60 rounds of 31 leaves predict as well on later seasons as 120
    of 15, in about 60% of the time. `min_leaf`: the fewest rows in a leaf."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.12, max_leaf_nodes=leaves,
                                           min_samples_leaf=min_leaf, l2_regularization=1.0, random_state=seed)
    model.fit(x, y)
    return model


def boosted_prob(model, x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return np.zeros(0)
    return model.predict_proba(x)[:, 1]


# Onside kicks (phase 9 step 2). Real sides kicked onside only in the fourth quarter and only
# when behind: none of 2024-26's kickoffs from a side ahead or tied was one, nor any before the
# fourth quarter (2025-26: 0 of 795 from a side behind). A boosted model fitted on all of
# 2025-26's kickoffs from a side behind in regulation gave each of those a chance of 0.1% to
# 0.7%: 2 of 279 onside kicks in 1,200 games played by a 2025 fit came in the first half or
# the third quarter. So the choice is asked only where the kicking side is behind in the
# fourth quarter, and fitted on those kickoffs of the recent seasons (the kicks themselves
# come from the same seasons). It turns on the scores needed, the time left and the kicking
# side's timeouts: in 2025-26's last 5:00, down 9 to 16, 33 of 33 kicked onside; down 1 to 8,
# 5 of 62 between 5:00 and 2:00 and 30 of 36 after; down 1 to 16 with no timeouts left, 27 of
# 27, and with three, 13 of 57. Fitted on three of 2025-26's four half-seasons and scored on
# the fourth (358 kickoffs, 91 onside), leaves of at least ONSIDE_LEAF kicks did about as well
# as any (log loss 0.207, best 0.202 with 15; 0.262 with 40, and 0.568 for one rate for all),
# and 2024's kicks, under other onside rules, added nothing.
ONSIDE_LEAF = 20


def onside_frame(qtr, half_sec, game_sec, lead, own_to, opp_to) -> np.ndarray:
    """The onside choice's inputs: decision_frame from the kicking side's point of view
    (`lead` is its score less the receiving side's; `own_to`, its timeouts left)."""
    return decision_frame(qtr, half_sec, game_sec, lead, own_to, opp_to, STOPPED, 0, 0, 0)


# Fourth down.
FOURTH = ("punt", "field_goal", "go")
PUNT, FIELD_GOAL, GO = range(len(FOURTH))


def choice_prob(model, x: np.ndarray, n: int = len(CHOICES)) -> np.ndarray:
    """Chances of each of `n` classes (CHOICES by default), shape (len(x), n)."""
    out = np.zeros((len(x), n))
    if len(x):
        out[:, model.classes_.astype(int)] = model.predict_proba(x)
    return out


# The choice model misses the score through the fourth quarter too (phase 2 step 14; 2021-26,
# the snaps it is fitted on, downs 1-3, in log-odds beyond the model and what each game's line
# and home field add in the engine, with 2021-23 and 2024-26 apart). Before 5:00 an offence
# down 17 or more goes to the line without a huddle more (+0.25; +0.33 and +0.16), one down 9
# to 16 a little more (+0.05; +0.04 and +0.06) and one up 9 or more less (-0.25; -0.46 and
# -0.06). There it is mostly the line counted twice: the model has each state's real share,
# and offences far behind are mostly underdogs, whose line takes from their no-huddle use in
# the engine (which went to the line on 32% of those snaps down 17+, real offences 39%). From
# 5:00 to 2:01 one down 9 or more hurries more (+0.11; +0.06 and +0.16), one tied less (-0.40;
# -0.12 and -0.98) and one ahead much less (-0.70; -1.48 and -0.20: 1.3% of its snaps, where
# the model gave 2.6%); in the last 2:00 one ahead never does (none of 1,249 snaps; the model
# gave 0.8%). Each is a state, with a shift fitted over the line's part as the engine plays it
# (fit's hurry_offset).
HURRY_STATES = ("down 17+, fourth quarter before 5:00", "down 9-16, fourth quarter before 5:00",
                "up 9+, fourth quarter before 5:00", "down 9+, 5:00 to 2:01", "tied, 5:00 to 2:01",
                "ahead, 5:00 to 2:01", "ahead, last 2:00")


def hurry_state(x: np.ndarray) -> np.ndarray:
    """0: other decisions; else 1 + the index in HURRY_STATES, from decision_frame columns
    (downs 1-3 only)."""
    qtr, game_sec, diff, down = x[:, 0], x[:, 2], x[:, 3], x[:, 7]
    early, middle = (qtr == 4) & (game_sec > 300), (qtr == 4) & (game_sec > 120) & (game_sec <= 300)
    last = (qtr == 4) & (game_sec <= 120)
    state = np.select([early & (diff <= -17), early & (diff <= -9), early & (diff >= 9), middle & (diff <= -9),
                       middle & (diff == 0), middle & (diff > 0), last & (diff > 0)], [1, 2, 3, 4, 5, 6, 7], 0)
    return np.where(down <= 3, state, 0)


def hurry_shift_of(model, x: np.ndarray) -> np.ndarray:
    """What the league's shift by state adds to the log-odds of going to the line without a
    huddle, for decision frames `x` (0 for models fitted before phase 2 step 14)."""
    shift = getattr(model, "hurry_shift", None)
    return np.zeros(len(x)) if shift is None else shift[hurry_state(x)]


def offence_choice_prob(choice_model, x: np.ndarray) -> np.ndarray:
    """The choice model's chances (decision frames `x`) with no timeout for an offence that
    has none left and no spike where the engine allows none (on a stopped clock, on fourth
    down or before the last 2:30 of a half); each row sums to 1."""
    prob = choice_prob(choice_model, x)
    prob[:, TIMEOUT] *= x[:, 4] > 0
    prob[:, SPIKE] *= (x[:, 6] != STOPPED) & (x[:, 7] <= 3) & (x[:, 1] <= 150)
    return prob / prob.sum(axis=1, keepdims=True)


def fit_hurry_shift(choice_model, x: np.ndarray, y: np.ndarray, min_rows: int = 100,
                    offset: np.ndarray | None = None) -> np.ndarray:
    """For each state of hurry_state, the shift in log-odds that gives the choice model's
    chances of going to the line without a huddle (offence_choice_prob, plus `offset`, each
    row's own, if given) the real share `y` (0/1) of the state's rows; 0 for other decisions
    and for a state with fewer than `min_rows`."""
    p = np.clip(offence_choice_prob(choice_model, x)[:, HURRY], 1e-6, 1 - 1e-6)
    base = np.log(p / (1 - p)) + (0.0 if offset is None else np.asarray(offset, float))
    return state_shifts(base, hurry_state(x), y, len(HURRY_STATES), min_rows)


def fit_flag_hurry(choice_model, hurry_shift: np.ndarray | None, x: np.ndarray, y: np.ndarray,
                   offset: np.ndarray | None = None, min_rows: int = 100) -> float:
    """The shift in log-odds that gives the chances of going to the line without a huddle
    (offence_choice_prob, with the league's shift by state and `offset`, each row's own) at
    decision frames `x` the real share `y` (0/1); 0 with fewer than `min_rows`."""
    p = np.clip(offence_choice_prob(choice_model, x)[:, HURRY], 1e-6, 1 - 1e-6)
    base = np.log(p / (1 - p)) + (0.0 if hurry_shift is None else hurry_shift[hurry_state(x)])
    base = base + (0.0 if offset is None else np.asarray(offset, float))
    return float(state_shifts(base, np.ones(len(x), dtype=int), y, 1, min_rows)[1])


def fit_start_timeout(choice_model, x: np.ndarray, y: np.ndarray, min_rows: int = 100) -> float:
    """The shift in log-odds that gives the choice model's chances of a timeout by the offence
    (offence_choice_prob) at decision frames `x` the real share `y` (0/1); 0 with fewer than
    `min_rows`."""
    p = np.clip(offence_choice_prob(choice_model, x)[:, TIMEOUT], 1e-6, 1 - 1e-6)
    return float(state_shifts(np.log(p / (1 - p)), np.ones(len(x), dtype=int), y, 1, min_rows)[1])


# Where in a half the defence's timeouts come at the recent seasons' rate (timeout_def_shift):
# real defences there have called more of them lately (on 2025-26's chances with the clock
# running, the trees fitted on all of 2021-26 give 0.228 in the first half's last two minutes
# and 0.288 in the fourth quarter's, where real ones called 0.260 and 0.330; 0.223 from 5:00 to
# 2:01, where real ones called 0.226).
TIMEOUT_WINDOWS = ("first half, last 2:00", "fourth quarter, 5:00 to 2:01", "fourth quarter, last 2:00")
TIMEOUT_SHIFT_SD = 0.5          # prior sd of a window's shift, in log-odds


def timeout_window(qtr, half_sec) -> np.ndarray:
    """1 to 3: which of TIMEOUT_WINDOWS a decision at `half_sec` seconds left in the half falls
    in; 0 if none."""
    q, h = np.asarray(qtr), np.asarray(half_sec, dtype=float)
    return np.select([(q == 2) & (h <= 120), (q == 4) & (h > 120) & (h <= 300), (q == 4) & (h <= 120)], [1, 2, 3], 0)


def group_shifts(base: np.ndarray, group: np.ndarray, y: np.ndarray, n_groups: int, prior_sd: float) -> np.ndarray:
    """For each group 1 to `n_groups`, the shift to the log-odds `base` that best fits its rows'
    outcomes `y` (0/1), shrunk toward 0 by a normal prior with sd `prior_sd`; 0 for group 0."""
    g = np.asarray(group, dtype=int)
    y = np.asarray(y, dtype=float)
    b = np.zeros(n_groups + 1)
    for _ in range(60):
        q = 1.0 / (1.0 + np.exp(-np.clip(base + b[g], -30, 30)))
        grad = np.bincount(g, y - q, n_groups + 1) - b / prior_sd ** 2
        hess = np.bincount(g, q * (1 - q), n_groups + 1) + 1.0 / prior_sd ** 2
        step = np.clip(grad / hess, -1.0, 1.0)
        step[0] = 0.0
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return b


def timeout_def_prob(model, x: np.ndarray, qtr, half_sec) -> np.ndarray:
    """The defence's chance of calling a timeout at decision frames `x`: the trees', with the
    model's shift in each of TIMEOUT_WINDOWS (`qtr`, `half_sec`: where each decision falls)."""
    p = boosted_prob(model.timeout_def, x)
    shift = getattr(model, "timeout_def_shift", None)
    if shift is None or not len(p):
        return p
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + shift[timeout_window(qtr, half_sec)])))


def fourth_down_calls(log: pd.DataFrame) -> np.ndarray:
    """Which rows of an event log are fourth downs the offence chose on: a punt, a field goal
    or a play."""
    return ((log["down"] == 4) & log["event"].isin(["pass", "sack", "scramble", "run", "punt", "field_goal"])
            & log["yl"].between(1, 99)).to_numpy()


def go_chance(model, f: pd.DataFrame) -> np.ndarray:
    """The league's chance of going for it on each of these fourth downs (rows of an event
    log), as the engine asks it: no field goal from beyond the opponent's 47."""
    x = decision_frame(f["qtr"], f["half_sec"], f["game_sec"], f["off_score"] - f["def_score"], f["off_to"],
                       f["def_to"], f["clock_before"], f["down"], f["togo"], f["yl"],
                       run_out(f["half_sec"], f["down"], f["def_to"], False), 0)
    prob = choice_prob(model.fourth, x, len(FOURTH))
    prob[:, FIELD_GOAL] *= f["yl"].to_numpy() <= 47
    return prob[:, GO] / prob.sum(axis=1)


def two_point_chance(model, t: pd.DataFrame) -> np.ndarray:
    """The league's chance of going for two after each of these touchdowns (the extra-point
    and two-point rows of an event log)."""
    x = decision_frame(t["qtr"], t["half_sec"], t["game_sec"], t["off_score"] - t["def_score"], t["off_to"],
                       t["def_to"], STOPPED, 0, 0, 0)
    return boosted_prob(model.two_point, x)


# ---------------------------------------------------------------- the fitted model
# What a betting line doesn't know, as spreads of the offences' quality drawn once per game:
# each team's form on the day, and conditions both teams share. Sized in phase 1b step 7 so
# that, replaying 2021-26 games with their lines, each team's points spread around its line,
# and move with the other team's, as much as in real games: then about 1.6 points a team each.
# They are in units of quality, so they follow how many points a unit is worth. Phase 2 step 5
# took that from 20.2 to 15.9 (quality no longer changes how a dropback ends) and scaled
# them from 0.08 and 0.10 to keep their points; phase 2 step 7 took it to about 8.4
# (SWAP_COMPLETE, RUN_QUALITY), and they were sized again: 0.155 and 0.23, about 1.3 points
# for a team's form and 1.9 for shared conditions. Phase 2 step 9 took it to about 6.7
# (SWAP_SUCCESS), and 0.19 and 0.28 keep those points.
TEAM_SD, GAME_SD = 0.19, 0.28
# Each offence's game plan: its pass habit moves from game to game by a draw with this sd
# (log-odds), outside the late windows. Real teams' pass rates over the pass-or-run model
# move by 4.0 points a game beyond chance around their own habit (2021-26), about 0.21 in
# log-odds. The line explains about a seventh of that variance (teams.PLAN_LINE, played
# apart from this draw); the rest is 3.7 points, about 0.19. The two teams' plans in a game
# barely move together (correlation 0.15 +/- 0.09 beyond chance). Sized in phase 2 steps 2
# and 8.
PLAN_SD = 0.19
# Each offence's tempo on the day. Beyond its habits for the half-season, its line and home
# field (teams.team_tempo, teams.game_plans), a real offence's no-huddle use outside the late
# windows moves from game to game by about 0.74 in log-odds beyond chance (2021-26); down 9 or
# more by about 0.70 of that plus 0.47 of its own (correlation 0.72), as its habits do. Its
# seconds before huddled snaps move by 0.85: 0.77 its own and 0.36 that both offences in the
# game share. Its own two parts go against each other (correlation -0.30: a team that goes
# to the line without a huddle more that day also huddles faster). The two offences' no-huddle
# swings barely go together (0.03 of 0.55), and the seconds before no-huddle snaps, which
# few snaps show, are left to the plays drawn. Measured the same way, the engine's replays
# read less than the sizes they play, so the sizes below are larger than these: with them the
# replays show as much as real games (phase 2 step 12).
HURRY_GAME_SD, BEHIND_GAME_SLOPE, BEHIND_GAME_SD = 0.81, 0.88, 0.55
PACE_GAME_SD, PACE_SHARED_SD, TEMPO_GAME_CORR = 0.78, 0.40, -0.33
# Each offence's sacks on the day: its sack habit moves from game to game by a draw of its own
# (log-odds; since phase 8 step 2, the sack entry of ENDING_DAY_SD's draws), centred at the
# league's rate (SACK_RATE, sacks a dropback in 2021-26) so that its
# share over games stays its habit's. It is drawn after the line has set the offence's quality,
# so a game with more sacks scores less, as a real one does. Sized in phase 3 step 6: replaying
# every 2021-26 game with each half-season's habits from the other half, an offence's sacks in
# a game had a variance of 2.65 (real 3.06) and were 7 or more in 1.5% of games (real 2.4%);
# with 0.30, 3.03 and 2.2%, and its sacks go against its points at -0.31 (-0.30 before; real
# -0.34). The same swing passed in as a habit shift spread the sacks as much but left that link
# where it was: the QualityMap, which prices each game's habits, made up for it.
SACK_GAME_SD = 0.30
SACK_RATE = 0.065
# Each offence's passing day (phase 8 step 2). Within a real team's season, how its dropbacks
# end swings from game to game beyond chance: one day more of its passes are thrown at or behind
# the line, another more of them 20 or more yards (the two going against each other, -0.56 ±
# 0.12), and its sacks and scrambles go together (+0.54 ± 0.20). And a team that throws more
# than its habit that day completes more of its passes and runs worse. ENDING_DAY_SD: each
# game's draw on each of an offence's ending habits (ENDING_HABITS: behind, deep, sack,
# scramble; log-odds over a short pass), correlated ENDING_DAY_CORR and centred at the league's
# shares of dropbacks ending each way in 2021-26 (ENDING_RATES), so that its shares over games
# stay its habits'. Its sack entry is SACK_GAME_SD; the others are sized so that replays of
# 2021-26 swing beyond chance as much as real games. PASS_DAY_SD: a draw on the offence's
# quality on dropbacks, going with its game plan's draw (PLAN_SD) by PASS_DAY_PLAN; RUN_DAY_SD:
# one on its quality on runs, the plan's draw going against it by RUN_DAY_PLAN. These two are
# smaller than real days would want: a team that throws more on the days it passes better
# scores more over a season, the QualityMap takes that back off its quality, and at 0.10 and
# 0.08 interceptions rose beyond real ones' (0.790 a game, against 0.755 ± 0.017).
ENDING_RATES = np.array([0.194, 0.103, SACK_RATE, 0.049])
ENDING_DAY_SD = np.array([0.16, 0.18, SACK_GAME_SD, 0.29])
ENDING_DAY_CORR = np.array([[1.0, -0.56, 0.0, 0.0], [-0.56, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.54],
                            [0.0, 0.0, 0.54, 1.0]])
PASS_DAY_SD, PASS_DAY_PLAN = 0.07, 1.0
RUN_DAY_SD, RUN_DAY_PLAN = 0.055, 0.7


@functools.lru_cache(maxsize=16)
def _centre_grid(sd: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(-12.0, 12.0, 481)
    z, w = np.polynomial.hermite_e.hermegauss(48)
    w = w / w.sum()
    target = 1.0 / (1.0 + np.exp(-grid))
    c = np.zeros_like(grid)
    for _ in range(40):
        q = 1.0 / (1.0 + np.exp(-(grid[:, None] - c[:, None] + sd * z)))
        step = ((q * w).sum(axis=1) - target) / np.maximum((q * (1 - q) * w).sum(axis=1), 1e-300)
        c = c + step
        if np.abs(step).max() < 1e-10:
            break
    return grid, c


def logit_centre(logit, sd: float) -> np.ndarray:
    """The shift c that keeps a chance on average when its log-odds `logit` move by a normal
    draw with sd `sd`: E[sigmoid(logit - c + sd z)] = sigmoid(logit)."""
    logit = np.asarray(logit, float)
    if sd <= 0:
        return np.zeros_like(logit)
    grid, c = _centre_grid(float(sd))
    return np.interp(logit, grid, c)


# Keeping the better of two plays makes an offence better at everything a play can do. Real
# strong offences are better mostly at how far their plays go: on 2021-26, per point of the
# line, their completion rate rises 0.57 points and their giveaways fall by 0.042 per 100
# plays, where always keeping the better of two moved the engine's about twice and two and a
# half times as much. And completions keep the clock running, so the engine's strong offences
# took the ball for longer than real ones do. So a second play that ends differently from
# the first (play_end) replaces it only part of the time: when one of the two was turned
# over, 0.2 of the time; else when one was an incomplete pass, 0.3. Sized in phase 2 step 7
# so that completions and giveaways follow the line as in real games, and the turnovers'
# share again in step 10 (it was 0.15), when strong offences' dropbacks came to end in deep
# throws more often, as real ones' do, and deep throws are intercepted more: replaying every
# 2021-26 game with the league's habits (three seeds), giveaways now fall by 0.044 per 100
# plays a point of the line and interceptions by 0.050 per 100 passes (0.029 and 0.028 with
# 0.15; real 0.042 and 0.045).
SWAP_COMPLETE, SWAP_TURNOVER = 0.3, 0.2
# Real strong offences keep their series on schedule more than they lengthen their gains. On
# 2021-26, per point of the line, they gain 6 to 9 yards on 0.21 points more of their plays
# and 10 to 19 yards on 0.34 more, and run 0.054 more plays a drive; always keeping the
# longer of two plays gave 0.10, 0.47 and 0.027 (replaying every game with the league's
# habits): it made gains of 3 to 5 yards into ones of 10 to 19, and gave first downs on first
# down. So a second play that succeeded (play_success) where the first had too replaces it
# only this share of the time: then 0.21, 0.40 and 0.051 (phase 2 step 9).
SWAP_SUCCESS = 0.4
# How strongly an offence's quality applies to its designed runs, against its dropbacks.
# Real runs' strength (run_strength) moves by 0.027 a point of the line (2021-26, every game),
# 0.030 as phase 2 step 9 reads it. Half of each offence's quality did about that when a unit
# was worth 15.9 points; with the shares above a unit is worth about 8.4, and a quarter does
# (phase 2 step 7). With SWAP_SUCCESS a unit is worth about 6.7, and a quarter gives 0.028.
RUN_QUALITY = 0.25
# A flag after the play, not before the snap, takes about this long off the clock itself: the
# restart pool's waits after one are measured from there (fit), and the engine runs it at the
# flag when the clock then restarts.
FLAG_PLAY_SECONDS = 4.8
# What restarted the clock on the referee's signal, the restart pool's kinds: a play out of
# bounds, a flag after the play, one before the snap, one before a punt or a field goal.
AFTER_OOB, AFTER_FLAG, AFTER_PRE_SNAP, AFTER_KICK_FLAG = 0, 1, 2, 3
# How much more or less often flags come in one game than in another, as its crew and the game
# give it: the spread (sd of the log) of each game's own factor on the flags the engine draws.
# Real crews' rates differ: the crew-seasons of 2025-26 had an sd of 9% around their season's
# rate, net of chance, and of 7% over 2021-25. But a referee's rate one season says little of
# the next (crews change; correlations of +0.70, -0.25, +0.04 and +0.17 from one season to the
# next in 2021-25), and games with the same crew differ beyond chance too (an sd of 15%). One
# factor seems shared by all of a game's flags: the covariance of the counts of any two kinds
# in a game is about 3% of the product of their means, as a shared factor with an sd of about
# 18% would give (2025-26: flags that wipe out a snap with flags on kicks 4.0%, with flags on
# plays that count 2.8%; the two teams' flags 3.4%). Teams' own rates last too little to play
# (a team's flags a game in one half of a season and in the other correlate +0.45 in 2021 and
# -0.18 to +0.11 since). Real flags on plays that count come with the plays the engine draws,
# untouched by the factor, so it is sized by replaying 2025-26 (each game four times, fitted in
# sample) to give the two teams' flags in a game the real correlation: 0.18, where an sd of
# 0.15 gave 0.135 and 0.22 gave 0.214 (none: 0.00); and the spread of a game's flags with it
# (an sd of 4.37 flags; 4.18 and 4.60, none 3.72; phase 9 step 3).
FLAG_GAME_SD = 0.19
# Flags come more often on later downs, and of other kinds. Of the snaps on each down a flag
# wiped out 5.7%, 6.0%, 8.6% and 14.3% (2021-26; on fourth down, of the snaps the offence
# lined up to go for it from, most of them before the snap as it tried to draw the defence
# offside), and on third down 46% helped the offence and 33% gave a first down whatever their
# yards, against 33-36% and 22-25% on first and second. So the fit keeps each down and
# distance's own rate (flag_cell, at the recent seasons' level), and the penalties pool each
# down's own flags, with 3 yards or fewer to go and with more, by the clock (flag_bucket).
# With one rate and the clock alone (before phase 9 step 4) the engine had 7.1-7.4% on every
# down: 1.8 flags a game on third downs, where real games have 2.4.
FLAG_TOGO = (3, 6, 10)


def flag_cell(down, togo) -> np.ndarray:
    """The down and distance (0-15) a flag's rate is kept by: (down - 1) * 4, plus 0 with 1-3
    yards to go, 1 with 4-6, 2 with 7-10 and 3 with more."""
    d = np.clip(np.asarray(down, dtype=np.int64), 1, 4) - 1
    return d * 4 + np.searchsorted(FLAG_TOGO, np.asarray(togo, dtype=float), side="left")


def flag_bucket(running, late, down, togo) -> np.ndarray:
    """The penalties pool's bucket (0-31) of a snap: whether the clock was running before it and
    whether it is late in a half (what the flag's seconds follow), its down, and whether 3 or
    fewer yards are to go (what the flag's kind follows)."""
    clock = np.asarray(running, dtype=np.int64) * 2 + np.asarray(late, dtype=np.int64)
    d = np.clip(np.asarray(down, dtype=np.int64), 1, 4) - 1
    return (clock * 4 + d) * 2 + (np.asarray(togo, dtype=float) <= FLAG_TOGO[0])


def _flag_bucket_distance(a: int, b: int) -> float:
    """build_pool's `nearest` for the penalties pool: a bucket short of rows borrows those of
    the same clock and distance a down away (the later down first), then the other distance's."""
    (ca, da), (cb, db) = divmod(a // 2, 4), divmod(b // 2, 4)
    return 100.0 * (ca != cb) + 10.0 * (a % 2 != b % 2) + abs(da - db) + 0.5 * (db < da)


def flag_rate(model, down, togo) -> np.ndarray:
    """The share of snaps of each down and distance a flag wipes out, before each game's own
    level: the fit's rate for each (flag_cell), or one for all (penalty_rate) in models fitted
    before phase 9 step 4."""
    rates = getattr(model, "penalty_rates", None)
    if rates is None:
        return np.full(np.broadcast(np.asarray(down), np.asarray(togo)).shape, float(model.penalty_rate))
    return np.asarray(rates)[flag_cell(down, togo)]


def penalty_bucket(model, running, late, down, togo) -> np.ndarray:
    """The penalties pool's bucket for each snap (flag_bucket), or the clock's alone in models
    fitted before phase 9 step 4."""
    if getattr(model, "penalty_rates", None) is None:
        return np.asarray(running, dtype=np.int64) * 2 + np.asarray(late, dtype=np.int64)
    return flag_bucket(running, late, down, togo)


@dataclass
class GameModel:
    pass_model: object           # boosted: a dropback (pass, sack or scramble) rather than a run
    fg_w: np.ndarray
    plays: Pool                  # results of real dropbacks and runs, by situation
    hail: Pool                   # last-second throws from far out
    penalties: Pool              # flags that wipe out the snap
    penalty_rate: float
    punts: Pool                  # by field position of the punt
    kickoffs: dict  # arrays: start (yards to goal), return_td, recovered, seconds, penalty, pen_yards, source, onside,
    # touchback (models fitted before phase 9 step 4 have none: a kick with no seconds counts as one)
    xp_rate: float
    two_point_rate: float
    two_point: object            # boosted: go for two after a touchdown
    timeout_def: object          # boosted: defence calls a timeout before this snap
    choice: object               # boosted, one of CHOICES: what the offence does when a play ends
    kneel: object                # boosted: offence kneels
    last_kick: object            # boosted: field goal try on first to third down
    fourth: object               # boosted, one of FOURTH: punt, field goal or go for it on fourth down
    tempo: Pool                  # seconds run off between plays while the clock runs, by tempo_bucket * 2 + hurry
    restart: Pool                # the same when the clock restarts on the referee's signal, by AFTER_* * 2 + hurry
    spike_wait: Pool             # seconds run off before a spike
    partial: Pool                # seconds run off before a timeout stops a running clock, by partial_bucket
    punt_seconds: np.ndarray
    summary: dict = field(default_factory=dict)
    # Chance the offence snaps again before the end of the first or third quarter, by whole
    # seconds left when the play ended (0 to QUARTER_END - 1); otherwise it lets the quarter run out.
    quarter_end: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Boosted: the offence snaps again in the last HALF_END seconds of a half (the fourth
    # quarter: an offence not ahead) when it neither calls a timeout nor spikes, on the
    # offence's choice inputs; None: it always does.
    half_end: object = None
    # Chance a play goes at least x yards (models.gain_survival), for dropbacks (row 0) and
    # runs (row 1); empty: touchdowns score wherever they are drawn.
    tail: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # Boosted, on onside_frame: the kicking side tries an onside kick, asked where it is behind
    # in the fourth quarter (ONSIDE_LEAF); the kick is then drawn from the real onside kicks, and
    # otherwise from the others. None: every kickoff is drawn from all of them (models fitted
    # before phase 9 step 2).
    onside_kick: object = None
    # Spread of each offence's quality from game to game around what its line says (team_sd),
    # and of a shift both offences share (game_sd). See TEAM_SD.
    team_sd: float = 0.0
    game_sd: float = 0.0
    # Taken off each offence's quality before a late play is drawn, by kind of play and late
    # situation (LATE_QUALITY); None: nothing (models fitted before phase 2 step 13).
    late_quality: np.ndarray | None = None
    # Added to the pass-or-run model's log-odds in each state of pass_state (fit_pass_shift);
    # None: nothing (models fitted before phase 2 step 13).
    pass_shift: np.ndarray | None = None
    # Added to the log-odds of the offence going to the line without a huddle in each state
    # of hurry_state (fit_hurry_shift); None: nothing (models fitted before phase 2 step 14).
    hurry_shift: np.ndarray | None = None
    # Added to the log-odds of the offence calling a timeout before a possession's first snap,
    # or a quarter's (fit_start_timeout); 0: nothing (models fitted before phase 2 step 14).
    start_timeout: float = 0.0
    # The shift in log-odds of going to the line without a huddle right after a flag
    # (fit_flag_hurry); 0: none (models fitted before phase 9 step 3).
    flag_hurry: float = 0.0
    # Spread of each offence's pass habit from game to game (its game plan). See PLAN_SD.
    plan_sd: float = 0.0
    # Spread of each offence's tempo from game to game: its no-huddle habit (hurry_game_sd;
    # down 9 or more, behind_game_slope of that plus behind_game_sd of its own) and its pace
    # before huddled snaps (pace_game_sd its own, correlated tempo_game_corr with its no-huddle
    # draw, and pace_shared_sd that both offences share). See HURRY_GAME_SD.
    hurry_game_sd: float = 0.0
    behind_game_slope: float = 0.0
    behind_game_sd: float = 0.0
    pace_game_sd: float = 0.0
    pace_shared_sd: float = 0.0
    tempo_game_corr: float = 0.0
    # Each offence's passing day (0 or None: none). ending_day_sd: the spread of each game's
    # draws on its ending habits, one per ENDING_HABITS (log-odds, centred at ENDING_RATES; the
    # sack entry is its sack habit's), correlated ending_day_corr. pass_day_sd: a draw on its
    # quality on dropbacks, correlated pass_day_plan with its game plan's draw (plan_sd);
    # run_day_sd: one on its quality on runs, the plan's draw going against it by run_day_plan.
    # See ENDING_DAY_SD.
    ending_day_sd: np.ndarray | None = None
    ending_day_corr: np.ndarray | None = None
    pass_day_sd: float = 0.0
    pass_day_plan: float = 0.0
    run_day_sd: float = 0.0
    run_day_plan: float = 0.0
    # The league's shifts to the mix of looks in a draw's window, by kind of play (0
    # dropbacks, 1 runs) and LOOK_SITUATIONS, one per feature of LOOK_FEATURES; and whether
    # the plays had play-action and personnel tags at all (a tag none had is left out of the
    # log).
    look_beta: np.ndarray = field(default_factory=lambda: np.zeros((2, len(LOOK_SITUATIONS), LOOK_FEATURES.shape[1])))
    looks_known: tuple = (False, False)
    # The league's shifts to the mix of endings among the plays of a dropback's look in its
    # window, by LOOK_SITUATIONS, one per feature of ENDING_FEATURES.
    ending_beta: np.ndarray = field(default_factory=lambda: np.zeros((len(LOOK_SITUATIONS), N_ENDINGS - 1)))
    # An offence that needs the clock stopped near the end of a half, by urgent_state (row 0:
    # none): shifts to the mix of endings, one per feature of ENDING_FEATURES; and within its
    # look and ending, to how its dropback leaves the clock, one per feature of CLOCK_FEATURES.
    # None: none (models fitted before phase 2 step 16).
    urgent_ending: np.ndarray | None = None
    urgent_clock: np.ndarray | None = None
    # Keeping the better of two plays (an offence's quality): a second play that ends
    # differently from the first (play_end) replaces it only this share of the time: when
    # one of the two was turned over (swap_turnover), else when one was an incomplete pass
    # (swap_complete). 1: whenever it is better. See SWAP_COMPLETE.
    swap_complete: float = 1.0
    swap_turnover: float = 1.0
    # A second play that succeeded (play_success) where the first had too replaces it only
    # this share of the time. 1: whenever it is better. See SWAP_SUCCESS.
    swap_success: float = 1.0
    # The real events the pools hold, by the number in their "source" column (their row in
    # the log fitted on): each one's game and play_id, so that a simulated event can be told
    # from the real one it drew (phase 5 step 2). None: pools without sources.
    sources: pd.DataFrame | None = None
    # Phase 9 step 3 (models fitted before it: none of these). Each game's own factor on the
    # flags the engine draws (FLAG_GAME_SD). Flags in kick formation on fourth down, by
    # formation (0 punt, 1 field goal), and the share of each kick called that one takes the
    # place of; flags before tries (0 an extra point, 1 two points), and the share of tries
    # with one; flags on extra points, two-point tries and field goals that stand (0, 1, 2:
    # their pen_yards), and the share of each with one. The punts pool holds its flagged
    # punts first in each bucket, punt_flagged of them, drawn at punt_flag_share of the
    # recent seasons' punts (None: as they come).
    flag_game_sd: float = 0.0
    kick_flags: Pool | None = None
    kick_flag_rate: tuple = (0.0, 0.0)
    try_flags: Pool | None = None
    try_flag_rate: tuple = (0.0, 0.0)
    marks: Pool | None = None
    mark_rate: tuple = (0.0, 0.0, 0.0)
    punt_flagged: np.ndarray | None = None
    punt_flag_share: np.ndarray | None = None
    # Added to the defence's log-odds of a timeout in each of TIMEOUT_WINDOWS (timeout_window;
    # 0 elsewhere), so that late in a half it calls them at the recent seasons' rate
    # (timeout_def_prob). None: nothing (models fitted before phase 9 step 4).
    timeout_def_shift: np.ndarray | None = None
    # The share of snaps a flag wipes out on each down and distance (flag_cell), with the
    # penalties pool by flag_bucket. None: penalty_rate on every snap, and the pool by the
    # clock alone (models fitted before phase 9 step 4).
    penalty_rates: np.ndarray | None = None
    # How many points a side the recent seasons' real teams scored over what their betting
    # lines implied (line_level). The QualityMap plays every line this much higher: the line
    # sets which team is the stronger and by how much, and real scoring the level (phase 9
    # step 5). 0: the lines' own level (models fitted on a log without lines).
    line_level: float = 0.0


# A flag before the snap: nothing comes before PENALTY in the text but what can come ahead of a
# snap: the clock (a try has none), the formation, players reported in as eligible, a quarterback
# coming in, and the notes on an injury on the last play or a player's return. Simulated text
# writes a player it doesn't name as #P.
_WHO = rf"(?:{NAME}|{re.escape(UNKNOWN)})"
_AHEAD = (rf"\([^)]*\)|{_WHO}(?:, {_WHO})*(?: and {_WHO})? reported in as eligible\.|"
          rf"{_WHO} (?:in at QB|at quarterback)\.|{TEAM}-{_WHO} was injured during the play\.|"
          rf"\*\* Injury Update: {TEAM}-{_WHO} has returned to the game\.")
PRE_SNAP = re.compile(rf"^(?:(?:{_AHEAD})\s*)*PENALTY")


def _next(log: pd.DataFrame, col: str) -> pd.Series:
    return log.groupby("game")[col].shift(-1)


SNAPPED = SCRIMMAGE + ["punt", "field_goal", "penalty"]


def _next_play(log: pd.DataFrame, col: str) -> pd.Series:
    """The next event's `col` in the same game, timeouts passed over (NaN on a timeout's row).
    A timeout's spot and side are the next snap's, so where a kick or a turnover left the ball
    is the next row's either way; whether a snap came next, and not the next half's kickoff,
    is the next play's."""
    plays = log[log["event"] != "timeout"]
    return plays.groupby("game")[col].shift(-1).reindex(log.index)


def before_snaps(e: pd.DataFrame) -> pd.DataFrame:
    """Each snap of a scrimmage play, punt or field goal on downs 1-4, with the situation as
    the previous play left it. That is when the defence, and then the offence, decide
    whether to call a timeout, and the offence whether to hurry to the line or spike the
    ball. `e`: an event log with a `diff` column (the offence's score minus the defence's).

    Added columns: by_def and by_off (a timeout came right before the snap, and who called
    it); choice_state (the clock as the previous play left it); when and when_game (seconds
    left in the half and in regulation when it ended); knelt (the offence's last snap in
    the half was a kneel-down); def_to_then and off_to_then (timeouts left before any
    called here); out_then (the offence could kneel out the half from there: `run_out`);
    start (the first snap of a possession or after a kickoff, or of a quarter); fresh (those
    and the first after the two-minute warning, when the offence huddles: `fit`); after_flag
    (the offence's snap right after a flag that wiped one out)."""
    snaps = e[e["event"].isin(SCRIMMAGE + ["punt", "field_goal"]) & e["down"].between(1, 4)].copy()
    shift = lambda col, k: e.groupby("game")[col].shift(k).reindex(snaps.index)
    called = shift("event", 1) == "timeout"
    prev_by_off = shift("by_off", 1)
    # The clock as the previous play left it, and the seconds left when it ended: that is
    # when a timeout to stop the clock is called.
    state = np.where(called, shift("clock_before", 1), snaps["clock_before"])
    prev_half = np.where(called, shift("half_sec", 2), shift("half_sec", 1))
    prev_qtr = np.where(called, shift("qtr", 2), shift("qtr", 1))
    prev_event = np.where(called, shift("event", 2), shift("event", 1))
    prev_yards = np.where(called, shift("yards", 2), shift("yards", 1))
    prev_complete = np.where(called, shift("complete", 2), shift("complete", 1))
    prev_home = np.where(called, shift("home_off", 2), shift("home_off", 1))
    ended = prev_half - play_duration(prev_event, np.nan_to_num(prev_yards), np.nan_to_num(prev_complete))
    usable = (prev_qtr == snaps["qtr"]) & np.isfinite(ended) & (state != STOPPED)
    when = np.where(usable, np.maximum(ended, snaps["half_sec"]), snaps["half_sec"])
    moving = state != STOPPED
    half_of = lambda q: np.where(q <= 2, 1, np.where(q <= 4, 2, 3))
    kicks = (e["event"] == "kickoff").astype(int).groupby(e["game"]).cumsum().reindex(snaps.index)
    prev_snap = snaps.assign(kicks=kicks).groupby("game")[["event", "home_off", "qtr", "half_sec", "kicks"]].shift(1)
    by_def = (called & (prev_by_off == 0)).to_numpy()
    by_off = (called & (prev_by_off == 1)).to_numpy()
    snaps["by_def"], snaps["by_off"], snaps["choice_state"], snaps["when"] = by_def, by_off, state, when
    snaps["when_game"] = np.where(snaps["qtr"] <= 4, when + 1800 * (snaps["qtr"] <= 2), 0.0)
    snaps["knelt"] = ((prev_snap["event"] == "kneel") & (prev_snap["home_off"] == snaps["home_off"])
                      & (half_of(prev_snap["qtr"].fillna(0)) == half_of(snaps["qtr"]))).to_numpy(int)
    snaps["def_to_then"] = snaps["def_to"].to_numpy() + by_def          # the counts before the timeout
    snaps["off_to_then"] = snaps["off_to"].to_numpy() + by_off
    snaps["out_then"] = run_out(when, snaps["down"], snaps["def_to_then"], moving)
    warning = snaps["qtr"].isin([2, 4]) & (prev_snap["half_sec"] > 120) & (snaps["half_sec"] <= 120)
    snaps["start"] = ((prev_snap["home_off"] != snaps["home_off"]) | (prev_snap["qtr"] != snaps["qtr"])
                      | (prev_snap["kicks"] != kicks)).to_numpy()
    snaps["fresh"] = snaps["start"].to_numpy() | warning.to_numpy()
    snaps["after_flag"] = np.isin(prev_event, ["penalty", "other"]) & (prev_home == snaps["home_off"].to_numpy())
    return snaps


def offence_choice(snaps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The offence's choice when a play ends (one of CHOICES; a kneel-down counts as a
    huddle) and the decision frame it was made in, for each of `before_snaps`."""
    x = decision_frame(snaps["qtr"], snaps["when"], snaps["when_game"], snaps["diff"], snaps["off_to_then"],
                       snaps["def_to_then"], snaps["choice_state"], snaps["down"], snaps["togo"], snaps["yl"],
                       snaps["out_then"], snaps["knelt"])
    event = snaps["event"].to_numpy()
    hurried = (snaps["no_huddle"].fillna(0).to_numpy() == 1) & (event != "kneel")
    y = np.select([snaps["by_off"].to_numpy(), event == "spike", hurried], [TIMEOUT, SPIKE, HURRY], HUDDLE)
    return x, y


# How much real teams' look habits differ, lasting from one half of a season to the other
# (2021-26, against the rest of the league each season), in log-odds over the mix of looks
# in each draw's window and the league's shifts by situation (look_beta): for dropbacks and
# for runs, one per feature of LOOK_FEATURES (runs have no play-action).
LOOK_SD = np.array([[0.82, 0.36, 0.80, 1.72, 1.44, 1.25],
                    [0.80, 0.001, 0.62, 1.78, 1.58, 1.56]])
# A team's looks also move from game to game beyond chance: around its habit within a
# half-season, each game's count of a look has 1.6 to 3.2 times the variance chance alone
# would give it (2022-25, by look and kind of play). Team habits are fitted counting each
# play as 1 / LOOK_DISPERSION of an independent one, so that half a season counts for as
# much as it predicts of the other half.
LOOK_DISPERSION = 2.5
# How much real teams' ending habits differ, lasting from one half of a season to the other
# (2021-26, against the rest of the league each season, +/- 0.015 to 0.025; scrambles 0.04), in
# log-odds over the mix of endings among the plays of the same look in each draw's window and
# the league's shifts by situation (ending_beta), one per feature of ENDING_FEATURES (throws
# at or behind the line, deep throws, sacks, scrambles, each over a pass thrown 1 to 19
# yards), beyond what each game's line gives them (teams.ENDING_LINE; with it 0.21, 0.18,
# 0.24 and 0.56). Half a season predicts the other half with reliability 0.54, 0.39, 0.29 and
# 0.70. Unlike looks, a team's endings move from game to game by chance alone (each game's
# count varies 0.97 to 1.09 times as much as chance gives it), so every play counts in full.
ENDING_SD = np.array([0.20, 0.18, 0.20, 0.56])
# On third and fourth down with 7 or more to go, a team's throws behind the line and deep
# ones differ from its habits elsewhere by a lasting sd of 0.28 each (+/- 0.04 and 0.07; half
# a season predicts the other half with reliability 0.25 and 0.20). Its sacks and scrambles
# there differ by no more than its habits elsewhere.
LONG_ENDING_SD = np.array([0.28, 0.28, 0.0, 0.0])


def look_prior(codes, levels: int, play_action, personnel, kind: int) -> np.ndarray:
    """Prior sds (levels, features) for each team's look habits on one kind of play
    (LOOK_SD): a habit whose tag none of the team's plays have stays at the league's (else
    it would stand in for the others, which the windows' mix ties to it)."""
    sd = np.tile(LOOK_SD[kind], (levels, 1))
    has_pa = np.bincount(codes, np.isfinite(play_action), levels) > 0
    has_pers = np.bincount(codes, np.isfinite(personnel), levels) > 0
    sd[~has_pa, 1] = 1e-3
    sd[~has_pers, 2:] = 1e-3
    return sd


def look_tags(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Play-action (0/1) and personnel (index in PERSONNEL) of each row; NaN where unknown."""
    pa = log["play_action"].to_numpy(float) if "play_action" in log else np.full(len(log), np.nan)
    if "personnel" in log:
        pers = log["personnel"].map({name: float(i) for i, name in enumerate(PERSONNEL)}).to_numpy(float)
    else:
        pers = np.full(len(log), np.nan)
    return pa, pers


def look_mix(model, snaps: pd.DataFrame) -> np.ndarray:
    """For each dropback or run of an event log, how many of the real plays it would draw
    from have each look: shape (snaps, N_LOOKS)."""
    kind = (snaps["event"] == "run").to_numpy(int)
    diff = (snaps["off_score"] - snaps["def_score"]).to_numpy()
    late = late_situation(snaps["qtr"], snaps["half_sec"], snaps["game_sec"], diff)
    bucket = late * N_BUCKETS + bucket_index(kind, snaps["down"].to_numpy(int), snaps["togo"].to_numpy(),
                                             snaps["yl"].to_numpy())
    return model.plays.look_counts(bucket, snaps["yl"].to_numpy(), snaps["togo"].to_numpy())


def look_shift(model, snaps: pd.DataFrame) -> np.ndarray:
    """The league's shift to each look's log-odds (shape (snaps, N_LOOKS)) for each dropback
    or run of an event log, by its kind and LOOK_SITUATIONS."""
    kind = (snaps["event"] == "run").to_numpy(int)
    situation = look_situation(snaps["no_huddle"].fillna(0), snaps["qtr"], snaps["half_sec"], snaps["game_sec"],
                               (snaps["off_score"] - snaps["def_score"]).to_numpy())
    return model.look_beta[kind, situation] @ LOOK_FEATURES.T


def look_chances(model, snaps: pd.DataFrame) -> np.ndarray:
    """The league's chance of each look (shape (snaps, N_LOOKS)) on each dropback or run of
    an event log: the mix among the real plays it would draw from, shifted as the league
    shifts in its situation."""
    counts = look_mix(model, snaps).astype(float)
    eta = np.where(counts > 0, np.log(np.maximum(counts, 1e-300)) + look_shift(model, snaps), -np.inf)
    w = np.exp(eta - eta.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def ending_mix(model, snaps: pd.DataFrame, chunk: int = 20000) -> np.ndarray:
    """For each dropback of an event log, how many of the real plays it would draw from end
    each way (shape (snaps, N_ENDINGS)), among those of its own look: of the looks that agree
    with what is known of it (look_consistent)."""
    diff = (snaps["off_score"] - snaps["def_score"]).to_numpy()
    late = late_situation(snaps["qtr"], snaps["half_sec"], snaps["game_sec"], diff)
    yl, togo = snaps["yl"].to_numpy(), snaps["togo"].to_numpy()
    bucket = late * N_BUCKETS + bucket_index(np.zeros(len(snaps), np.int64), snaps["down"].to_numpy(int), togo, yl)
    pa, pers = look_tags(snaps)
    ok = look_consistent(snaps["shotgun"].fillna(0), pa, pers)
    out = np.zeros((len(snaps), N_ENDINGS))
    for s in range(0, len(snaps), chunk):
        part = slice(s, s + chunk)
        counts = model.plays.ending_counts(bucket[part], yl[part], togo[part])
        out[part] = (counts * ok[part][:, :, None]).sum(axis=1)
    return out


def ending_shift(model, snaps: pd.DataFrame) -> np.ndarray:
    """The league's shift to each ending's log-odds (shape (snaps, N_ENDINGS)) for each
    dropback of an event log, by LOOK_SITUATIONS, and for one that needs the clock stopped
    by its URGENT state."""
    diff = (snaps["off_score"] - snaps["def_score"]).to_numpy()
    situation = look_situation(snaps["no_huddle"].fillna(0), snaps["qtr"], snaps["half_sec"], snaps["game_sec"], diff)
    shift = model.ending_beta[situation]
    if getattr(model, "urgent_ending", None) is not None:
        shift = shift + model.urgent_ending[urgent_state(snaps["qtr"], snaps["half_sec"], snaps["game_sec"], diff,
                                                         snaps["off_to"], snaps["yl"])]
    return shift @ ENDING_FEATURES.T


def ending_chances(model, snaps: pd.DataFrame) -> np.ndarray:
    """The league's chance of each ending (shape (snaps, N_ENDINGS)) on each dropback of an
    event log: the mix among the real plays of its look it would draw from, shifted as the
    league shifts in its situation. NaN for a dropback whose window has no plays of its look
    (about one real dropback in 2,000)."""
    counts = ending_mix(model, snaps)
    eta = np.where(counts > 0, np.log(np.maximum(counts, 1e-300)) + ending_shift(model, snaps), -np.inf)
    with np.errstate(invalid="ignore"):
        w = np.exp(eta - eta.max(axis=1, keepdims=True))
        return w / w.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- strength
# The engine plays an offence's strength by drawing a second real play of the same look (and
# ending) for a snap and keeping the better one by play_value, with probability q (the
# worse one, with -q); one that ends differently replaces the first only part of the time
# (SWAP_COMPLETE). The better of two plays ranks two thirds of the way up the plays
# they were drawn from, against half for one, so a play played with strength q ranks q / 6
# above the middle on average. A real run's rank among the plays the engine would draw for
# its snap (`run_ranks`) thus measures the strength it was run with: 6 * (mean rank - 1/2)
# over a team's runs is its quality on runs (teams.team_runs). A second play that succeeded
# where the first had too replaces it only part of the time (SWAP_SUCCESS): when a share p
# of the plays succeed, that takes (1 - swap_success) p^3 / 6 off the better of two's rise,
# and the rank is read over what is left (run_strength). Read on the engine's own games, it
# gives back about 0.96 of the quality their runs were played with (+0.8 reads +0.77, -0.4
# reads -0.39), as it did before the share; without reading over what is left, about a tenth
# less.

# How a play ends, for keeping the better of two: the ball kept (a completion, a run, a sack
# or a scramble), an incomplete pass, or the ball lost (intercepted or fumbled away).
KEPT, INCOMPLETE, TURNOVER = 0, 1, 2


def play_end(columns) -> np.ndarray:
    """How each play of a pool's columns ended: KEPT, INCOMPLETE or TURNOVER."""
    lost = (np.asarray(columns["interception"]) + np.asarray(columns["fumble_lost"])) > 0
    incomplete = (np.asarray(columns["event"]) == "pass") & (np.asarray(columns["complete"]) == 0)
    return np.where(lost, TURNOVER, np.where(incomplete, INCOMPLETE, KEPT)).astype(np.int8)


def play_value(gain, td, lost) -> np.ndarray:
    """How the engine ranks two real plays drawn for one snap: the yards to the next snap,
    25 more for a touchdown, 20 fewer for a turnover."""
    return np.asarray(gain, float) + 25.0 * np.asarray(td, float) - 20.0 * np.asarray(lost, float)


# Whether a play kept its series on schedule (its success): the ball kept and 40% of the
# yards to go gained on first down, 60% on second or all of them on third and fourth, or a
# first down or a touchdown.
SUCCESS_NEED = np.array([0.4, 0.6, 1.0, 1.0])


def play_success(gain, td, lost, first, down, togo, yl) -> np.ndarray:
    """Whether plays that gained `gain` (with a touchdown `td`, the ball lost `lost`, a first
    down from a flag `first`) succeeded on a snap of `down` and `togo` at `yl`."""
    gain, togo = np.asarray(gain, float), np.asarray(togo, float)
    need = SUCCESS_NEED[np.clip(np.asarray(down, np.int64), 1, 4) - 1] * togo
    return ~np.asarray(lost, bool) & ((np.asarray(td) == 1) | (gain >= np.asarray(yl, float)) | (gain >= need)
                                      | np.asarray(first, bool))


def drive_goes_on(e: pd.DataFrame) -> pd.Series:
    """Whether the same offence snaps again after each row, in the same half (e has
    next_event, next_home_off and next_qtr)."""
    turnover = (e["interception"] == 1) | (e["fumble_lost"] == 1)
    return ((e["next_home_off"] == e["home_off"]) & e["next_event"].isin(SCRIMMAGE + ["punt", "field_goal", "penalty"])
            & (e["next_qtr"].isin([1, 2]) == e["qtr"].isin([1, 2])) & (e["touchdown"] == 0) & ~turnover)


def pool_gain(e: pd.DataFrame) -> np.ndarray:
    """Each row's gain as the play pool keeps it: to the next snap while the drive goes on
    (penalties after the play included), else the play's own yards (e has next_yl and what
    drive_goes_on needs)."""
    gain = np.where(drive_goes_on(e), e["yl"] - e["next_yl"], e["yards"])
    return np.where(np.isfinite(gain), gain, e["yards"])


def flag_first(e: pd.DataFrame, moved) -> np.ndarray:
    """Whether each row's flag gave a first down by itself, whatever the yards it moved the
    ball (`moved`): realdata's `auto_first`, a foul on the defence of a kind that gives one
    (realdata.NO_FIRST_DOWN). A log without the flags' kinds counts one where nflverse counted
    a first down and the ball moved short of the line. The engine adds those the yards give;
    a flag that gives none leaves the down to play again, as a false start on 1st and 10 leaves
    1st and 15 (2021-26: nflverse counts a first down after 1,134 of the 5,083 flags that wiped
    out a first-down snap; the next snap's down, which the fit read before phase 9 step 4, after
    5,069)."""
    if "auto_first" in e and e["auto_first"].notna().any():
        return (e["auto_first"] == 1).to_numpy()
    return ((e["first_down"] == 1) & (np.asarray(moved, float) < e["togo"])).to_numpy()


def snap_values(log: pd.DataFrame) -> np.ndarray:
    """play_value of each row of an event log in game order, its gain counted as the play
    pool counts it."""
    e = log.assign(next_event=_next(log, "event"), next_home_off=_next(log, "home_off"), next_yl=_next(log, "yl"),
                   next_qtr=_next(log, "qtr"))
    lost = (e["interception"] == 1) | (e["fumble_lost"] == 1)
    return play_value(pool_gain(e), e["touchdown"], lost)


def run_ranks(model, runs: pd.DataFrame, value, need=None):
    """Each run's rank by `value` (0 to 1, ties counted half) among the real runs the engine
    would draw for its snap, of the looks that agree with what is known of its own
    (look_consistent). NaN where there are none. With `need` (the yards each run needed for a
    success, play_success), also the share of those runs that gained them."""
    pool = model.plays
    c = pool.columns
    n = len(c["look"])
    # The pool's values in the order of look_key, the rows of each look in each window order.
    pool_value = np.rint(play_value(c["gain"], c["td"], (c["interception"] + c["fumble_lost"]) > 0)).astype(np.int64)
    kv = pool_value[pool._rows((pool.look_key // n) // N_LOOKS, pool.look_key % n)]
    diff = (runs["off_score"] - runs["def_score"]).to_numpy()
    yl, togo = runs["yl"].to_numpy(), runs["togo"].to_numpy()
    bucket = (late_situation(runs["qtr"], runs["half_sec"], runs["game_sec"], diff) * N_BUCKETS
              + bucket_index(np.ones(len(runs), np.int64), runs["down"].to_numpy(int), togo, yl))
    pa, pers = look_tags(runs)
    ok = look_consistent(runs["shotgun"].fillna(0), pa, pers)
    lo, hi = pool._look_bounds(*pool.draw_window(bucket, yl, togo))
    total = ((hi - lo) * ok).sum(axis=1).astype(float)

    def share_below(levels, ties):
        out = np.full(len(runs), np.nan)
        for level in np.unique(levels):
            i = np.flatnonzero(levels == level)
            less = np.concatenate([[0], np.cumsum(kv < level)])
            below = ((less[hi[i]] - less[lo[i]]) * ok[i]).sum(axis=1)
            if ties:
                same = np.concatenate([[0], np.cumsum(kv == level)])
                below = below + 0.5 * ((same[hi[i]] - same[lo[i]]) * ok[i]).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = below / total[i]
        return out

    rank = share_below(np.rint(np.asarray(value, float)).astype(np.int64), True)
    if need is None:
        return rank
    # A play gained what it needed when its value reaches it (a touchdown is worth more).
    return rank, 1.0 - share_below(np.ceil(np.asarray(need, float) - 1e-9).astype(np.int64), False)


def run_strength(model, log: pd.DataFrame) -> np.ndarray:
    """For each designed run of an event log in game order, 6 * (rank - 1/2) by run_ranks,
    over 1 - (1 - model.swap_success) p^3 where p is the share of those runs that would have
    succeeded: the quality it was run with, on average. NaN for the other rows."""
    value = snap_values(log)
    keep = ((log["event"] == "run") & log["down"].between(1, 4) & log["yl"].between(1, 99)).to_numpy()
    runs = log[keep]
    need = SUCCESS_NEED[np.clip(runs["down"].to_numpy(np.int64), 1, 4) - 1] * runs["togo"].to_numpy(float)
    rank, p = run_ranks(model, runs, value[keep], need=need)
    out = np.full(len(log), np.nan)
    out[keep] = 6.0 * (rank - 0.5) / (1.0 - (1.0 - model.swap_success) * p ** 3)
    return out


def line_level(log: pd.DataFrame) -> float:
    """How many points a side real teams scored over what their betting lines implied, on
    average over the games of `log` with a line (its `implied` column, the points the line
    expected of each row's offence: teams.with_line_offsets); 0 without one."""
    if "implied" not in log:
        return 0.0
    e = log
    off_pts = (6 * e["touchdown"] + 3 * ((e["event"] == "field_goal") & (e["fg_made"] == 1))
               + ((e["event"] == "extra_point") & (e["xp_good"] == 1))
               + 2 * ((e["event"] == "two_point") & (e["two_pt_good"] == 1)))
    def_pts = 6 * e["def_td"] + 2 * e["safety"]
    home = (e["home_off"] == 1).to_numpy()
    sides = pd.DataFrame({"game": e["game"].to_numpy(), "home": np.where(home, off_pts, def_pts),
                          "away": np.where(home, def_pts, off_pts), "home_line": e["implied"].where(home),
                          "away_line": e["implied"].where(~home)})
    g = sides.groupby("game").agg(home=("home", "sum"), away=("away", "sum"), home_line=("home_line", "first"),
                                  away_line=("away_line", "first")).dropna()
    if g.empty:
        return 0.0
    return float((g["home"] - g["home_line"] + g["away"] - g["away_line"]).mean() / 2)


def fit(log: pd.DataFrame, pbp_desc: pd.Series | None = None, outcome_seasons=None, recent_seasons=None,
        seed: int = 0, log_fn=lambda m: None) -> GameModel:
    """Fit everything from an event log of real games (realdata.load_events).

    outcome_seasons: seasons whose plays supply play results (default: all in the log).
    recent_seasons: seasons for kickoffs and other things the rules changed recently.
    A `pass_offset` column in the log, if there is one, is what each snap's line adds to an
    average offence's log-odds of a dropback in the engine (teams.pass_offsets), and the pass
    model's shifts by state are fitted over it (NaN counts as 0). A `hurry_offset` column is
    the same for going to the line without a huddle (teams.hurry_offsets, where the engine adds
    it: outside the late windows, downs 1-3), for the choice model's shifts by state. An
    `implied` column (the points each row's offence was expected to score) gives the recent
    seasons' line_level."""
    log = log.reset_index(drop=True)
    seasons = sorted(log["season"].unique())
    recent_seasons = recent_seasons or seasons[-2:]
    outcome_seasons = outcome_seasons or seasons
    e = log.assign(
        diff=log["off_score"] - log["def_score"],
        next_event=_next(log, "event"), next_home_off=_next(log, "home_off"), next_yl=_next(log, "yl"),
        next_down=_next(log, "down"), next_clock_before=_next(log, "clock_before"), next_qtr=_next(log, "qtr"),
        next_half_sec=_next(log, "half_sec"), next_play=_next_play(log, "event"),
    )
    same_off = e["next_home_off"] == e["home_off"]
    rp = e["event"].isin(["pass", "sack", "scramble", "run"]) & e["down"].between(1, 4) & e["yl"].between(1, 99)

    # Pass or run, from recent seasons (the league's balance shifts year to year).
    calls = e[rp & e["season"].isin(recent_seasons)]
    pass_model = fit_boosted(pass_frame_of(calls), (calls["event"] != "run").to_numpy(int), seed)
    # Late in a game, its shifts in the states it misses (PASS_STATES), over all seasons.
    offset = e.loc[rp, "pass_offset"].fillna(0.0).to_numpy(float) if "pass_offset" in e else None
    pass_shift = fit_pass_shift(pass_model, pass_frame_of(e[rp]), (e.loc[rp, "event"] != "run").to_numpy(int),
                                offset=offset)
    log_fn(f"pass-or-run model from {len(calls)} plays")

    # Field-goal accuracy by distance.
    tries = e[(e["event"] == "field_goal") & e["kick_distance"].notna()]
    dist = tries["kick_distance"].to_numpy(float) / 10.0
    fg_w = fit_logistic(np.column_stack([np.ones_like(dist), dist, dist ** 2]), tries["fg_made"].to_numpy(float))

    # Results of real dropbacks and runs. `gain` is where the next snap was (penalties after
    # the play included); a play that ended the drive keeps its own yardage.
    live = e[rp & e["season"].isin(outcome_seasons)].copy()
    turnover = (live["interception"] == 1) | (live["fumble_lost"] == 1)
    gain = pool_gain(live).astype(np.int16)
    # Where the other side snapped next (a timeout between them aside).
    flipped = (live["next_home_off"] != live["home_off"]) & live["next_play"].isin(SNAPPED)
    after = np.where(turnover & flipped & live["next_yl"].notna(), live["next_yl"], np.nan)
    kind = (live["event"] == "run").to_numpy(int)
    late = late_situation(live["qtr"], live["half_sec"], live["game_sec"], live["diff"])
    bucket = late * N_BUCKETS + bucket_index(kind, live["down"].to_numpy(int), live["togo"].to_numpy(), live["yl"].to_numpy())
    columns = {
        "gain": gain, "yards": live["yards"].to_numpy(np.int16), "event": live["event"].to_numpy(),
        "complete": live["complete"].to_numpy(np.int8), "interception": live["interception"].to_numpy(np.int8),
        "fumble_lost": live["fumble_lost"].to_numpy(np.int8), "td": live["touchdown"].to_numpy(np.int8),
        "def_td": live["def_td"].to_numpy(np.int8), "safety": live["safety"].to_numpy(np.int8),
        "after_turnover": after, "oob": live["oob"].to_numpy(np.int8), "penalty": live["penalty"].to_numpy(np.int8),
        "pen_yards": live["pen_yards"].to_numpy(np.int16), "air_yards": live["air_yards"].fillna(0).to_numpy(np.int16),
        "no_huddle": live["no_huddle"].to_numpy(np.int8), "shotgun": live["shotgun"].to_numpy(np.int8),
        "auto_first": ((live["penalty"] == 1).to_numpy() & flag_first(live, gain)).astype(np.int8),
        "yl0": live["yl"].to_numpy(np.int16), "source": live.index.to_numpy(np.int64),
    }
    if "target" in live:            # a pass thrown to a receiver (not thrown away), for players.Box
        columns["target"] = live["target"].fillna(0).to_numpy(np.int8)
    # Each play's look, with the tags its season lacks drawn from plays alike that have them.
    pa_real, pers_real = look_tags(live)
    looks_known = (bool(np.isfinite(pa_real[kind == 0]).any()), bool(np.isfinite(pers_real).any()))
    shotgun, hurried = live["shotgun"].fillna(0).to_numpy(int), live["no_huddle"].fillna(0).to_numpy(int)
    pa, pers = impute_looks(kind, live["down"].to_numpy(int), live["togo"].to_numpy(), live["yl"].to_numpy(), shotgun,
                            hurried, pa_real, pers_real, np.random.default_rng(seed + 7))
    look = look_class(shotgun, pa, pers)
    ending = np.where(kind == 1, 0, dropback_ending(live["event"], live["air_yards"]))
    columns["play_action"] = np.where(kind == 0, pa, np.nan) if looks_known[0] else np.full(len(live), np.nan)
    columns["personnel"] = pers.astype(float) if looks_known[1] else np.full(len(live), np.nan)
    # How far plays would have gone, for touchdowns run farther from the goal line than they
    # were (0: dropbacks, 1: runs; turnovers left out).
    kept = ((live["interception"] == 0) & (live["fumble_lost"] == 0)).to_numpy()
    tail = np.vstack([gain_survival(live["yards"].to_numpy()[kept & (kind == k)],
                                    live["touchdown"].to_numpy()[kept & (kind == k)]) for k in (0, 1)])
    # A late bucket needs more plays of its own, as its outcomes stand for fewer games. A play
    # is drawn from those of its bucket run nearest the same yard line, with the same yards
    # to go when the bucket has enough (Pool.draw_near).
    plays = build_pool(bucket, N_PLAY_BUCKETS, columns, min_size=np.where(np.arange(N_PLAY_BUCKETS) < N_BUCKETS, 30, 60),
                       nearest=play_bucket_distance, near=live["yl"].to_numpy(), exact=live["togo"].to_numpy(),
                       look=look, ending=ending)
    own = int((np.bincount(bucket, minlength=N_PLAY_BUCKETS)[N_BUCKETS:] >= 60).sum())
    log_fn(f"play results from {len(live)} real plays, {int((late > 0).sum())} of them late in a half "
           f"({own} of {N_PLAY_BUCKETS - N_BUCKETS} late buckets with enough plays of their own)")
    # How looks turn on the moment, within each offence's season (LOOK_SITUATIONS).
    counts = plays.look_counts(bucket, live["yl"].to_numpy(), live["togo"].to_numpy())
    consistent = look_consistent(shotgun, pa_real, pers_real)
    if "offence" in live:
        offence = live["offence"].astype(str)
    else:
        offence = live["game"].astype(str) + live["home_off"].astype(str)
    team = (live["season"].astype(str) + "|" + offence).to_numpy()
    situation = look_situation(hurried, live["qtr"], live["half_sec"], live["game_sec"], live["diff"])
    look_beta = np.zeros((2, len(LOOK_SITUATIONS), LOOK_FEATURES.shape[1]))
    for k in (0, 1):
        m = kind == k
        codes, names = pd.factorize(team[m])
        prior = look_prior(codes, len(names), pa_real[m], pers_real[m], k)
        _, beta = fit_look_shifts(counts[m], consistent[m], [(codes, len(names), prior),
                                                             (situation[m], len(LOOK_SITUATIONS), 3.0)])
        # Set the level so that an offence without habits of its own plays the league's mix of
        # looks, rather than that of the median offence (few teams bring two backs often, so
        # the median offence does so less often than the league).
        level, = fit_look_shifts(counts[m], consistent[m], [(np.zeros(int(m.sum()), np.int64), 1, 3.0)],
                                 offset=beta[situation[m]] @ LOOK_FEATURES.T)
        look_beta[k] = beta + level
    log_fn(f"looks: play-action known for {int(np.isfinite(pa_real[kind == 0]).sum())} of {int((kind == 0).sum())} "
           f"dropbacks, personnel for {int(np.isfinite(pers_real).sum())} of {len(live)} plays")
    # How dropbacks end turns on the moment too (LOOK_SITUATIONS): shifts over the mix among the
    # plays of the same look in each window, within each offence's season.
    m = kind == 0
    mix = plays.ending_counts(bucket[m], live["yl"].to_numpy()[m], live["togo"].to_numpy()[m], look=look[m])
    ended = np.eye(N_ENDINGS, dtype=bool)[ending[m]]
    codes, names = pd.factorize(team[m])
    groups = [(codes, len(names), ENDING_SD), (situation[m], len(LOOK_SITUATIONS), 3.0)]
    _, ending_beta = fit_look_shifts(mix, ended, groups, features=ENDING_FEATURES)
    level, = fit_look_shifts(mix, ended, [(np.zeros(int(m.sum()), np.int64), 1, 3.0)],
                             offset=ending_beta[situation[m]] @ ENDING_FEATURES.T, features=ENDING_FEATURES)
    ending_beta = ending_beta + level
    # An offence that needs the clock stopped (URGENT): its endings over those shifts, and
    # within its ending how it leaves the clock, over the mix among the plays of its look and
    # ending in the window. Hail Marys, drawn from a pool of their own, are left out.
    drop = live[m]
    urgent = urgent_state(drop["qtr"], drop["half_sec"], drop["game_sec"], drop["diff"], drop["off_to"], drop["yl"])
    hail_like = ((drop["half_sec"] <= 8) & (drop["yl"] >= 40) & drop["qtr"].isin([2, 4, 5])).to_numpy()
    sel = (urgent > 0) & ~hail_like
    urgent_ending = np.zeros((len(URGENT) + 1, N_ENDINGS - 1))
    urgent_clock = np.zeros((len(URGENT) + 1, len(CLOCK_CLASSES) - 1))
    if sel.any():
        group = [(urgent[sel] - 1, len(URGENT), URGENT_SD)]
        urgent_ending[1:], = fit_look_shifts(mix[sel], ended[sel], group, features=ENDING_FEATURES,
                                             offset=ending_beta[situation[m][sel]] @ ENDING_FEATURES.T)
        down_u, togo_u = drop["down"].to_numpy(int)[sel], drop["togo"].to_numpy()[sel]
        counts = clock_counts(plays, bucket[m][sel], drop["yl"].to_numpy()[sel], togo_u, look[m][sel], ending[m][sel],
                              clock_stops(plays.columns), down_u, togo_u)
        own_cols = {c: columns[c][m][sel] for c in ("event", "complete", "interception", "fumble_lost", "oob", "td")}
        own = clock_class(clock_stops(own_cols), gain[m][sel], down_u, togo_u)
        urgent_clock[1:], = fit_look_shifts(counts, np.eye(len(CLOCK_CLASSES), dtype=bool)[own], group,
                                            features=CLOCK_FEATURES)
    log_fn(f"needing the clock stopped: {int(sel.sum())} dropbacks; shifts to a running clock "
           + ", ".join(f"{s}: {a:+.2f} after a first down, {b:+.2f} short"
                       for s, (a, b) in zip(URGENT, urgent_clock[1:])))

    hail_rows = e[(e["event"].isin(["pass", "sack", "scramble"])) & (e["half_sec"] <= 8) & (e["yl"] >= 40)
                  & e["qtr"].isin([2, 4, 5])]
    hail = build_pool(np.zeros(len(hail_rows), int), 1, {
        "gain": hail_rows["yards"].to_numpy(np.int16), "yards": hail_rows["yards"].to_numpy(np.int16),
        "event": hail_rows["event"].to_numpy(), "complete": hail_rows["complete"].to_numpy(np.int8),
        "interception": hail_rows["interception"].to_numpy(np.int8), "fumble_lost": hail_rows["fumble_lost"].to_numpy(np.int8),
        "td": hail_rows["touchdown"].to_numpy(np.int8), "def_td": hail_rows["def_td"].to_numpy(np.int8),
        "safety": hail_rows["safety"].to_numpy(np.int8), "after_turnover": np.full(len(hail_rows), np.nan),
        "oob": hail_rows["oob"].to_numpy(np.int8), "penalty": hail_rows["penalty"].to_numpy(np.int8),
        "pen_yards": hail_rows["pen_yards"].to_numpy(np.int16), "air_yards": hail_rows["air_yards"].fillna(0).to_numpy(np.int16),
        "no_huddle": hail_rows["no_huddle"].to_numpy(np.int8), "shotgun": hail_rows["shotgun"].to_numpy(np.int8),
        "auto_first": np.zeros(len(hail_rows), np.int8), "yl0": hail_rows["yl"].to_numpy(np.int16),
        "source": hail_rows.index.to_numpy(np.int64),
        "play_action": look_tags(hail_rows)[0], "personnel": look_tags(hail_rows)[1],
        **({"target": hail_rows["target"].fillna(0).to_numpy(np.int8)} if "target" in hail_rows else {}),
    }, min_size=10)

    # Flags that wipe out the snap: yards (+ helps the offence), a first down whatever the yards
    # (flag_first), and whether the play was run before the flag (a foul before the snap takes no time).
    flags = e[(e["event"] == "penalty") & e["down"].between(1, 4) & e["yl"].between(1, 99)]
    pre = flags["pre_snap"].to_numpy(bool)
    # Time from the flag to the next snap, by whether the clock was running before it and
    # whether it is late in a half (when the clock stays stopped), and the flag's kind, by its
    # down and distance (flag_bucket).
    flag_at = flag_bucket(flags["clock_before"] != STOPPED, flags["late"], flags["down"], flags["togo"])
    flag_seconds = flags["elapsed"].where(flags["next_qtr"] == flags["qtr"]).fillna(0).clip(0, 45).to_numpy(float)
    moved = np.where(flags["next_home_off"] == flags["home_off"], flags["yl"] - flags["next_yl"], flags["pen_yards"])
    moved = np.where(np.isfinite(moved), moved, flags["pen_yards"])
    penalties = build_pool(flag_at, 32, {
        "yards": moved.astype(np.int16), "auto_first": flag_first(flags, moved), "pre_snap": pre,
        "seconds": flag_seconds, "source": flags.index.to_numpy(np.int64)}, nearest=_flag_bucket_distance)
    # Flags have come more often from season to season (of the snaps on downs 1-4: 6.2% in
    # 2021-23, 7.1% in 2024, 6.7% in 2025 and 7.3% in 2026 so far), so the rate is the recent
    # seasons'; each season's own comes with its teams' styles (teams.season_flags; phase 9 step 3).
    recent = e["season"].isin(recent_seasons)
    n_flags = int(flags["season"].isin(recent_seasons).sum())
    penalty_rate = float(n_flags / (n_flags + (rp & recent).sum()))
    # Each down and distance's own rate (FLAG_TOGO), from every season, at the recent level.
    at_flags = np.bincount(flag_cell(flags["down"], flags["togo"]), minlength=16)
    at_plays = np.bincount(flag_cell(e.loc[rp, "down"], e.loc[rp, "togo"]), minlength=16)
    penalty_rates = (at_flags / np.maximum(at_flags + at_plays, 1)
                     * penalty_rate / (at_flags.sum() / (at_flags.sum() + at_plays.sum())))
    log_fn("flags that wipe out a snap, by down: "
           + ", ".join(f"{d + 1}: {penalty_rates[4 * d:4 * d + 4].round(3).tolist()}" for d in range(4)))

    def moved_by(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """How far a flag that wipes out a snap moved the ball (to the next snap by the same
        offence, else its yards), and whether it gave a first down whatever its yards (flag_first)."""
        same = f["next_home_off"] == f["home_off"]
        y = np.where(same, f["yl"] - f["next_yl"], f["pen_yards"])
        y = np.where(np.isfinite(y), y, f["pen_yards"])
        return y.astype(np.int16), flag_first(f, y)

    # Flags in kick formation on fourth down (nflverse's "other" rows; realdata), by formation:
    # the share of punts and field goals called that one takes the place of (2021-26: 4.1% and
    # 3.0%, every season within 3.6-5.0% and 2.6-3.3%), and the seconds one after the kick
    # took (the kick's own: the clock then stays stopped). After one before the snap the clock
    # restarts if it was running and it isn't late (log.clock_after).
    kick_flags, kick_flag_rate = None, (0.0, 0.0)
    if "kick_formation" in e:
        kf = e[(e["event"] == "other") & (e["penalty"] == 1) & (e["down"] == 4) & e["yl"].between(1, 99)
               & (e["kick_formation"] > 0)]
        kind = (kf["kick_formation"] == 2).to_numpy(int)
        called = e[(e["down"] == 4) & e["yl"].between(1, 99)]
        n_kicks = np.array([(called["event"] == "punt").sum(), (called["event"] == "field_goal").sum()])
        n_kick_flags = np.bincount(kind, minlength=2)
        if n_kick_flags.min() >= 10:
            kmoved, kfresh = moved_by(kf)
            kpre = kf["pre_snap"].to_numpy() == 1
            own = kf["elapsed"].where(kf["next_qtr"] == kf["qtr"]).fillna(0).clip(0, 25).to_numpy(float)
            kick_flags = build_pool(kind, 2, {"yards": kmoved, "auto_first": kfresh, "pre_snap": kpre,
                                              "seconds": np.where(kpre, 0.0, own),
                                              "source": kf.index.to_numpy(np.int64)}, min_size=10)
            kick_flag_rate = tuple(float(v) for v in n_kick_flags / (n_kick_flags + n_kicks))
    # Flags before tries (a row with no down, right before the try; 2021-26: before 0.9% of
    # extra points and 8.4% of two-point tries), and flags on tries and field goals that stand
    # (on 1.5% of extra points, 2.0% of two-point tries and 0.3% of field goals).
    tf = e[(e["event"] == "penalty") & e["down"].isna() & e["next_event"].isin(["extra_point", "two_point"])]
    tkind = (tf["next_event"] == "two_point").to_numpy(int)
    n_tries = np.array([(e["event"] == "extra_point").sum(), (e["event"] == "two_point").sum()])
    # Each kind keeps to its own rows, however few (a flag before an extra point is not one
    # before a two-point try: half the distance to the goal is a yard, not seven and a half).
    try_flags, try_flag_rate = None, (0.0, 0.0)
    if len(tf) >= 10 and n_tries.min() > 0:
        try_flags = build_pool(tkind, 2, {"yards": tf["pen_yards"].fillna(0).to_numpy(np.int16),
                                          "pre_snap": tf["pre_snap"].to_numpy() == 1,
                                          "source": tf.index.to_numpy(np.int64)}, min_size=1)
        try_flag_rate = tuple(float(v) for v in np.bincount(tkind, minlength=2) / n_tries)
    kicked = e[e["event"].isin(["extra_point", "two_point", "field_goal"])]
    mkind = kicked["event"].map({"extra_point": 0, "two_point": 1, "field_goal": 2}).to_numpy(int)
    mflag = (kicked["penalty"] == 1).to_numpy()
    marks, mark_rate = None, (0.0, 0.0, 0.0)
    if mflag.sum() >= 10:
        marks = build_pool(mkind[mflag], 3, {"pen_yards": kicked["pen_yards"].fillna(0).to_numpy(np.int16)[mflag]},
                           min_size=1)
        mark_rate = tuple(float(v) for v in np.bincount(mkind[mflag], minlength=3)
                          / np.maximum(np.bincount(mkind, minlength=3), 1))

    # Punts: where the other side takes over, return touchdowns, time used.
    punted = e[(e["event"] == "punt") & e["yl"].between(1, 99)]
    other = punted["next_home_off"] != punted["home_off"]
    returned = punted["def_td"] == 1
    # Where the other side snapped next: not a punt that ended a half (the next half's kickoff).
    usable = (other & punted["next_yl"].notna() & punted["next_play"].isin(SNAPPED)) | returned
    punted, returned, other = punted[usable], returned[usable], other[usable]
    # Flagged punts first in each bucket, to be drawn at the recent seasons' share (2021: 7.0%
    # of punts flagged, 2024: 8.6%, 2025-26: 9.3%; phase 9 step 3).
    first = np.argsort(-punted["penalty"].to_numpy(), kind="stable")
    punted, returned = punted.iloc[first], returned.iloc[first]
    zone = np.searchsorted([50, 60, 70, 80], punted["yl"].to_numpy(), side="left")
    punts = build_pool(zone, 5, {"next_yl": punted["next_yl"].fillna(75).to_numpy(float), "return_td": returned.to_numpy(),
                                 "seconds": punted["elapsed"].fillna(9).clip(0, 25).to_numpy(float),
                                 "penalty": punted["penalty"].to_numpy(np.int8),
                                 "pen_yards": punted["pen_yards"].fillna(0).to_numpy(np.int16),
                                 "source": punted.index.to_numpy(np.int64)})
    flagged_punt = punts.columns["penalty"] == 1
    punt_flagged = np.array([flagged_punt[s:s + z].sum() for s, z in zip(punts.start, punts.size)])
    late_punts = punted["season"].isin(recent_seasons).to_numpy()
    punt_flag_share = np.array([punted["penalty"].to_numpy()[late_punts & (zone == b)].mean()
                                if (late_punts & (zone == b)).sum() >= 30 else flagged_punt[s:s + z].mean()
                                for b, (s, z) in enumerate(zip(punts.start, punts.size))])

    # Kickoffs under the current rules: where the receiving team starts.
    ko = e[(e["event"] == "kickoff") & e["season"].isin(recent_seasons)]
    rec_td = ko["touchdown"] == 1
    kept = (ko["next_home_off"] != ko["home_off"]) & ~rec_td        # the kicking team has the ball next
    ok = rec_td | (ko["next_yl"].notna() & ko["next_play"].isin(SNAPPED))     # not one that ended a half
    ko, rec_td, kept = ko[ok], rec_td[ok], kept[ok]
    onside = ko["onside"].fillna(0) if "onside" in ko else pd.Series(0, index=ko.index)
    kickoffs = {"start": ko["next_yl"].fillna(65).to_numpy(float), "return_td": rec_td.to_numpy(),
                "recovered": kept.to_numpy(), "seconds": ko["elapsed"].fillna(0).clip(0, 15).to_numpy(float),
                "penalty": ko["penalty"].to_numpy(np.int8), "pen_yards": ko["pen_yards"].fillna(0).to_numpy(np.int16),
                "source": ko.index.to_numpy(np.int64), "onside": onside.to_numpy(np.int8),
                "touchback": ko["touchback"].fillna(0).to_numpy(np.int8)}
    # Whether the kicking side tries an onside kick (ONSIDE_LEAF), on every fourth-quarter kickoff
    # of the recent seasons from a side behind, those that ended the game included.
    behind = e[(e["event"] == "kickoff") & e["season"].isin(recent_seasons) & (e["qtr"] == 4)
               & (e["def_score"] < e["off_score"])]
    tried = (behind["onside"].fillna(0) if "onside" in behind else pd.Series(0, index=behind.index)).to_numpy(int)
    onside_kick = None
    if 0 < tried.sum() < len(tried) and kickoffs["onside"].any() and not kickoffs["onside"].all():
        x = onside_frame(behind["qtr"], behind["half_sec"], behind["game_sec"], behind["def_score"] - behind["off_score"],
                         behind["def_to"], behind["off_to"])
        onside_kick = fit_boosted(x, tried, seed, min_leaf=ONSIDE_LEAF)
    log_fn(f"onside kicks: {int(tried.sum())} of {len(tried)} fourth-quarter kickoffs from a side behind")

    # Tries after touchdowns.
    pats = e[e["event"].isin(["extra_point", "two_point"]) & e["season"].isin(recent_seasons)]
    xp_rate = float(pats.loc[pats["event"] == "extra_point", "xp_good"].mean())
    two_point_rate = float(pats.loc[pats["event"] == "two_point", "two_pt_good"].mean())
    pat_all = e[e["event"].isin(["extra_point", "two_point"])]
    x = decision_frame(pat_all["qtr"], pat_all["half_sec"], pat_all["game_sec"], pat_all["diff"], pat_all["off_to"],
                       pat_all["def_to"], STOPPED, 0, 0, 0)
    two_point = fit_boosted(x, (pat_all["event"] == "two_point").to_numpy(int), seed)

    # The clock. Before each snap: who called a timeout, if anyone.
    snaps = before_snaps(e)
    state, when, gs = snaps["choice_state"].to_numpy(), snaps["when"].to_numpy(), snaps["when_game"].to_numpy()
    knelt, out_when = snaps["knelt"].to_numpy(), snaps["out_then"].to_numpy()
    by_def = snaps["by_def"].to_numpy()
    def_to, off_to = snaps["def_to_then"].to_numpy(), snaps["off_to_then"].to_numpy()
    # Plays after which a half ran out with the clock running and time left: neither side
    # called a timeout, and the offence let the clock run (a huddle). Without these rows the
    # two models would see the last seconds of a half only when another snap followed, and
    # would call timeouts there far too often (after a kneel-down, deep in the offence's own
    # end).
    ends_at = e["half_sec"] - play_duration(e["event"], e["yards"].fillna(0), e["complete"].fillna(0))
    gained_first = e["first_down"].fillna(0).to_numpy() == 1
    down_after = np.where(gained_first, 1, e["down"] + 1)
    ran_out = (e["event"].isin(["pass", "run", "sack", "scramble", "kneel"]) & e["qtr"].isin([2, 4])
               & ~((e["event"] == "pass") & (e["complete"] == 0)) & (e["interception"] == 0) & (e["fumble_lost"] == 0)
               & (e["touchdown"] == 0) & (e["safety"] == 0) & (e["penalty"] == 0) & (e["oob"] == 0)
               & (e["next_qtr"] != e["qtr"]) & (ends_at > 0) & (down_after <= 4)).to_numpy()
    r = e[ran_out]
    r_yl = (r["yl"] - r["yards"].fillna(0)).clip(1, 99).to_numpy()
    r_down = down_after[ran_out]
    r_togo = np.where(gained_first[ran_out], np.minimum(10, r_yl), (r["togo"] - r["yards"].fillna(0)).clip(lower=1))
    r_when = ends_at[ran_out].to_numpy()
    r_gs = r_when + 1800 * (r["qtr"].to_numpy() <= 2)
    r_out = run_out(r_when, r_down, r["def_to"], True)
    r_knelt = (r["event"] == "kneel").to_numpy(int)
    # The defence decides first whether to call a timeout.
    x = decision_frame(snaps["qtr"], when, gs, -snaps["diff"], def_to, off_to, state, snaps["down"], snaps["togo"],
                       snaps["yl"], out_when, knelt)
    x_r = decision_frame(r["qtr"], r_when, r_gs, -r["diff"], r["def_to"], r["off_to"], RUNNING, r_down, r_togo, r_yl,
                         r_out, r_knelt)
    keep, keep_r = def_to > 0, (r["def_to"] > 0).to_numpy()
    x_def = np.vstack([x[keep], x_r[keep_r]])
    y_def = np.r_[by_def[keep].astype(int), np.zeros(int(keep_r.sum()), dtype=int)]
    timeout_def = fit_boosted(x_def, y_def, seed)
    log_fn(f"defence timeouts: {int(by_def[keep].sum())} in {int(keep.sum() + keep_r.sum())} chances "
           f"({int(keep_r.sum())} as a half ran out)")
    # Late in a half, at the recent seasons' rate (TIMEOUT_WINDOWS): a shift in log-odds over
    # the trees' chances in each window, fitted on the recent seasons' chances there.
    window = timeout_window(np.r_[snaps["qtr"].to_numpy()[keep], r["qtr"].to_numpy()[keep_r]],
                            np.r_[when[keep], r_when[keep_r]])
    late = (window > 0) & np.isin(np.r_[snaps["season"].to_numpy()[keep], r["season"].to_numpy()[keep_r]],
                                  recent_seasons)
    p = np.clip(boosted_prob(timeout_def, x_def[late]), 1e-6, 1 - 1e-6)
    timeout_def_shift = group_shifts(np.log(p / (1 - p)), window[late], y_def[late], len(TIMEOUT_WINDOWS),
                                     TIMEOUT_SHIFT_SD)
    log_fn("defence timeouts late in a half, the recent seasons' shift: "
           + ", ".join(f"{w} {v:+.2f}" for w, v in zip(TIMEOUT_WINDOWS, timeout_def_shift[1:])))
    # If it does not, the offence huddles, hurries to the line (no huddle), spikes the ball or
    # calls a timeout. A kneel-down counts as a huddle: the offence lets the clock run. After
    # a break it did not call, the offence huddles: real ones went to the line without one on
    # 0.2% of snaps after a defensive timeout, 0.1% of a possession's first snaps, 0.08% after
    # the two-minute warning and 0.04% after a quarter break (2021-26). The model is of the
    # other snaps, and the engine sends offences to a huddle after those breaks (phase 2
    # step 14: it had them hurry after 17% of defensive timeouts and 21% of warnings).
    x, y = offence_choice(snaps)
    x_r = decision_frame(r["qtr"], r_when, r_gs, r["diff"], r["off_to"], r["def_to"], RUNNING, r_down, r_togo, r_yl,
                         r_out, r_knelt)
    chose = ~by_def & ~snaps["fresh"].to_numpy()
    x_c, y_c = np.vstack([x[chose], x_r]), np.r_[y[chose], np.full(len(x_r), HUDDLE)]
    choice = fit_boosted(x_c, y_c, seed)
    log_fn("offence choices: " + ", ".join(f"{name} {int((y[chose] == i).sum())}" for i, name in enumerate(CHOICES))
           + f", and {len(x_r)} halves run out")
    offset = np.zeros(len(x_c))
    if "hurry_offset" in snaps:
        offset[:int(chose.sum())] = np.nan_to_num(snaps["hurry_offset"].to_numpy(float)[chose])
        offset *= ~late_window(x_c[:, 0], x_c[:, 1], x_c[:, 2]) & (x_c[:, 0] <= 4) & (x_c[:, 7] <= 3)
    hurry_shift = fit_hurry_shift(choice, x_c, (y_c == HURRY).astype(int), offset=offset)
    # Right after a flag the officials walk it off, and offences seldom go to the line without
    # a huddle (2025-26: after 1.5% of the flags that restarted the clock, against 11% of plays
    # out of bounds), where the model, which has no flags, has them hurry as after any play
    # that left the clock as the flag did (phase 9 step 3: after 8% of those flags).
    flagged = snaps["after_flag"].to_numpy()[chose]
    flag_hurry = fit_flag_hurry(choice, hurry_shift, x_c[:int(chose.sum())][flagged],
                                (y_c[:int(chose.sum())][flagged] == HURRY).astype(int),
                                offset=offset[:int(chose.sum())][flagged])
    log_fn(f"snaps right after a flag: {int(flagged.sum())}, hurried "
           f"{int((y_c[:int(chose.sum())][flagged] == HURRY).sum())} (shift {flag_hurry:+.2f})")
    # Before a possession's first snap, or a quarter's, offences seldom call a timeout: on
    # 0.14% of them outside the late windows and 0.64% inside (2021-26), a sixth of the
    # model's chances, which are of other snaps (in the engine 0.76% and 3.8%: 0.30 timeouts
    # a game, real offences 0.05; phase 2 step 14). After the two-minute warning the engine
    # is about real as it is (1.0% of those snaps, real 0.85%): most of its warnings come
    # while the offence waits to snap, with no call after them.
    start = ~by_def & snaps["start"].to_numpy()
    start_timeout = fit_start_timeout(choice, x[start], (y[start] == TIMEOUT).astype(int))
    log_fn(f"timeouts before a possession's or a quarter's first snap: {int((y[start] == TIMEOUT).sum())} "
           f"of {int(start.sum())} (shift {start_timeout:+.2f})")

    # Kneels and last-second field goals, at the snap, from the offence's point of view.
    out_snap = run_out(snaps["half_sec"], snaps["down"], snaps["def_to"], False)
    xo = decision_frame(snaps["qtr"], snaps["half_sec"], snaps["game_sec"], snaps["diff"], snaps["off_to"], snaps["def_to"],
                        snaps["clock_before"], snaps["down"], snaps["togo"], snaps["yl"], out_snap, knelt)
    kneel = fit_boosted(xo, (snaps["event"] == "kneel").to_numpy(int), seed)
    early_fg = (snaps["down"] <= 3).to_numpy()
    last_kick = fit_boosted(xo[early_fg], (snaps["event"] == "field_goal").to_numpy(int)[early_fg], seed)
    # Fourth down: punt, field goal or go for it. Late in a game the choice turns on the score
    # and the clock together (down three, kick; down two scores, never punt).
    on_fourth = ((snaps["down"] == 4) & snaps["event"].isin(["pass", "sack", "scramble", "run", "punt", "field_goal"])
                 & snaps["yl"].between(1, 99)).to_numpy()
    call = np.select([snaps["event"] == "punt", snaps["event"] == "field_goal"], [PUNT, FIELD_GOAL], GO)
    fourth = fit_boosted(xo[on_fourth], call[on_fourth], seed)

    # Seconds the offence lets run before snapping, after a play that left the clock running.
    dur = play_duration(e["event"], e["yards"], e["complete"])
    nxt_snap = e["next_event"].isin(SCRIMMAGE + ["punt", "field_goal", "penalty"]) & (e["next_qtr"] == e["qtr"])
    two_minute = e["qtr"].isin([2, 4]) & (e["half_sec"] > 120) & (e["next_half_sec"] <= 120)
    base = rp & e["elapsed"].notna() & nxt_snap & ~two_minute & (e["next_home_off"] == e["home_off"])
    after_state = e["next_clock_before"]
    runoff = (e["elapsed"] - dur).clip(0, 45)
    # Whether the offence went to the line without a huddle for the next snap.
    hurry_next = ((_next(log, "no_huddle") == 1) & (e["next_event"] != "kneel")).to_numpy(int)
    # Before a spike (rare: from all seasons).
    spiked = base & (e["next_event"] == "spike") & (after_state == RUNNING)
    spike_wait = build_pool(np.zeros(int(spiked.sum()), int), 1, {"seconds": runoff[spiked].to_numpy(float)}, min_size=10)
    # The tempo context is judged after the play: the score is unchanged on these plays.
    sec_after = e["half_sec"] - dur
    game_after = e["game_sec"] - dur * (e["qtr"] <= 4)
    # A play that ended in the 45 seconds before the two-minute warning, or before the end of
    # the first or third quarter, may have had the wait after it cut short there: of those,
    # only the waits that ended first are in the log. (2021-26: after 92% of such plays by an
    # offence up 1 to 8 from 5:00 to 2:01 the wait ran into the warning, and before the rest
    # it waited 19 seconds for a huddled snap, against 37 after plays that ended sooner; in
    # 2025-26 those few took 0.6 seconds off the mean wait the engine drew there.) So they are
    # left out, and the engine's own waits run into the warning (phase 2 step 14).
    cut = wait_cut_short(e["qtr"], sec_after, e["clock"] - dur)
    # Tempo has been slowing from season to season: use the recent ones. In the last two
    # minutes of each half the clock sets the pace instead. There the waits have held from
    # season to season, but they shorten as the time runs down (2021-26, fourth quarter, by
    # the seconds left when the play ended: hurried waits of 18.0 seconds with 91 to 120
    # left in each pair of seasons and 16.7 to 16.9 with 31 to 60, huddled ones of 33 to 34
    # and 22 to 24), which a draw from the whole window misses (an offence down 1-8 with
    # timeouts left hurried in 15.6 seconds with 30 to 60 left, the engine in 17.1, and
    # huddled in 30 with 90 to 120 left, the engine in 24). So those waits come from all
    # seasons, each kept with the seconds left, and the engine draws from the ones nearest
    # its own (TEMPO_NEAR; phase 2 step 15).
    late_wait = np.isin(tempo_window(e["qtr"], sec_after, game_after), LATE_TEMPO_WINDOWS)
    keep = base & (e["next_event"] != "spike") & ~cut
    base = keep & e["season"].isin(recent_seasons)
    run_rows = (base | (keep & late_wait)) & (after_state == RUNNING)
    tb = tempo_bucket(e.loc[run_rows, "qtr"], sec_after[run_rows], game_after[run_rows], e.loc[run_rows, "diff"])
    tempo = build_pool(tb * 2 + hurry_next[run_rows], N_WINDOWS * N_SCORE * 2,
                       {"seconds": runoff[run_rows].to_numpy(float), "team": e.loc[run_rows, "home_off"].to_numpy()},
                       min_size=40, nearest=lambda a, b: 100 * (a % 2 != b % 2) + tempo_distance(a // 2, b // 2),
                       near=np.clip(np.rint(sec_after[run_rows].to_numpy(float)), 0, 255).astype(np.int64),
                       near_min=TEMPO_NEAR[0], near_share=TEMPO_NEAR[1])
    # After a play out of bounds or a flag early in a half, the clock restarts on the
    # referee's signal: by what restarted it (AFTER_OOB, AFTER_FLAG, AFTER_PRE_SNAP,
    # AFTER_KICK_FLAG) * 2, + 1 if the offence hurried. A flag's runoff is measured from the end
    # of its play: FLAG_PLAY_SECONDS after a flag on the play, none before the snap (2025-26:
    # from the flag to the next snap 16.0 seconds after one on the play and 14.1 after one before
    # the snap, huddled; 8.3 after one before a punt or a field goal, 2021-26; phase 9 step 3).
    rs = base & (after_state == RESTART)
    flag_play = np.where(e["pre_snap"] == 1, 0.0, FLAG_PLAY_SECONDS)
    restarted = (e["elapsed"].notna() & nxt_snap & ~two_minute & (after_state == RESTART)
                 & (e["next_home_off"] == e["home_off"])
                 & ~wait_cut_short(e["qtr"], e["half_sec"] - flag_play, e["clock"] - flag_play))
    flagged = (e["event"] == "penalty") & restarted & e["season"].isin(recent_seasons)
    kick_restart = (e["event"] == "other") & (e["penalty"] == 1) & (e["pre_snap"] == 1) & restarted
    flag_runoff = (e["elapsed"] - flag_play).clip(0, 45)
    kind = np.r_[np.full(int(rs.sum()), AFTER_OOB),
                 np.where(e.loc[flagged, "pre_snap"] == 1, AFTER_PRE_SNAP, AFTER_FLAG),
                 np.full(int(kick_restart.sum()), AFTER_KICK_FLAG)]
    restart = build_pool(kind * 2 + np.r_[hurry_next[rs], hurry_next[flagged], hurry_next[kick_restart]], 8,
                         {"seconds": np.r_[runoff[rs].to_numpy(float), flag_runoff[flagged].to_numpy(float),
                                           flag_runoff[kick_restart].to_numpy(float)]},
                         nearest=lambda a, b: 10 * abs(a // 2 - b // 2) + (a % 2 != b % 2))
    # Before a timeout that stops a running clock, by when, who and the caller's score: in the
    # first three quarters timeouts come late in the play clock, in the last minutes of a
    # half at once, and late in a game at once only from a side behind and out of field goal
    # range.
    to_next = (e["next_event"] == "timeout") & rp & e["elapsed"].notna() & (after_state != STOPPED) & ~two_minute
    nxt_by_off = _next(log, "by_off")
    who = nxt_by_off[to_next].fillna(0).astype(int).to_numpy()
    caller_diff = np.where(who == 1, 1, -1) * e.loc[to_next, "diff"].to_numpy()
    kick = field_goal_in_hand(e.loc[to_next, "qtr"], game_after[to_next], e.loc[to_next, "diff"],
                              e.loc[to_next, "next_yl"])
    pb = partial_bucket(e.loc[to_next, "qtr"], sec_after[to_next], game_after[to_next], who, caller_diff, kick)
    partial = build_pool(pb, N_PARTIAL_SCORED, {"seconds": runoff[to_next].to_numpy(float)}, min_size=20,
                         nearest=partial_distance)
    # Near the end of the first and third quarters: snap again, or let the quarter run out?
    # By the seconds left when a play that kept the clock moving ended, in 5-second bins.
    ends = e["clock"] - dur
    moving = rp & ~((e["event"] == "pass") & (e["complete"] == 0)) & (e["interception"] == 0) \
        & (e["fumble_lost"] == 0) & (e["touchdown"] == 0) & (e["def_td"] == 0) & (e["safety"] == 0) & (e["penalty"] == 0)
    near = moving & e["qtr"].isin([1, 3]) & (ends > 0) & (ends < QUARTER_END) & e["next_event"].notna() \
        & (e["next_event"] != "timeout")
    quarter_end = snap_rate(ends[near], (e["next_qtr"] == e["qtr"])[near], QUARTER_END)
    # The same in the last 30 seconds of each half, when the offence neither called a timeout
    # nor spiked the ball: the second quarter (any offence) and the fourth (one not ahead).
    # Here the field position decides more than the seconds: inside the opponent's 35 an
    # offence snaps again four times in five, from its own 30 or deeper hardly ever, and two
    # scores down it often lets the game end. So a boosted model on the situation as the play
    # left it (the offence's choice inputs). A play after which the game ended counts as not
    # snapping again. Out of bounds stops the clock there.
    game_over = e["next_event"].isna() & (e["qtr"] == 4)
    near_half = (moving & (e["oob"] == 0) & ((e["qtr"] == 2) | ((e["qtr"] == 4) & (e["diff"] <= 0))) & (ends > 0)
                 & (ends < HALF_END) & (e["next_event"].notna() | game_over)
                 & ~e["next_event"].isin(["timeout", "spike", "kneel"]) & (down_after <= 4)).to_numpy()
    h = e[near_half]
    h_yl = (h["yl"] - h["yards"].fillna(0)).clip(1, 99).to_numpy()
    h_down = down_after[near_half]
    h_togo = np.where(gained_first[near_half], np.minimum(10, h_yl), (h["togo"] - h["yards"].fillna(0)).clip(lower=1))
    h_when = ends[near_half].to_numpy()
    x = decision_frame(h["qtr"], h_when, h_when + 1800 * (h["qtr"].to_numpy() <= 2), h["diff"], h["off_to"], h["def_to"],
                       RUNNING, h_down, h_togo, h_yl, run_out(h_when, h_down, h["def_to"], True), 0)
    again = ((h["next_qtr"] == h["qtr"]) & (h["next_home_off"] == h["home_off"])).to_numpy(int)
    half_end = fit_boosted(x, again, seed)
    log_fn(f"end of each half: snapped again after {int(again.sum())} of {len(again)} plays that left the clock running")
    punt_seconds = punted["elapsed"].fillna(9).clip(4, 20).to_numpy(float)

    summary = {"games": int(log["game"].nunique()), "plays": int(rp.sum()), "seasons": [int(s) for s in seasons],
               "pass_rate": float((calls["event"] != "run").mean()), "penalty_rate": penalty_rate}
    return GameModel(pass_model=pass_model, pass_shift=pass_shift, fg_w=fg_w, plays=plays, hail=hail,
                     penalties=penalties, penalty_rate=penalty_rate, punts=punts, kickoffs=kickoffs,
                     onside_kick=onside_kick, xp_rate=xp_rate,
                     two_point_rate=two_point_rate, two_point=two_point, timeout_def=timeout_def, choice=choice,
                     kneel=kneel, last_kick=last_kick, fourth=fourth, tempo=tempo, restart=restart, spike_wait=spike_wait, partial=partial,
                     quarter_end=quarter_end, half_end=half_end, tail=tail, team_sd=TEAM_SD, game_sd=GAME_SD, plan_sd=PLAN_SD,
                     late_quality=LATE_QUALITY.copy(), hurry_shift=hurry_shift, start_timeout=start_timeout,
                     flag_hurry=flag_hurry,
                     hurry_game_sd=HURRY_GAME_SD, behind_game_slope=BEHIND_GAME_SLOPE, behind_game_sd=BEHIND_GAME_SD,
                     pace_game_sd=PACE_GAME_SD, pace_shared_sd=PACE_SHARED_SD, tempo_game_corr=TEMPO_GAME_CORR,
                     ending_day_sd=ENDING_DAY_SD.copy(), ending_day_corr=ENDING_DAY_CORR.copy(),
                     pass_day_sd=PASS_DAY_SD, pass_day_plan=PASS_DAY_PLAN, run_day_sd=RUN_DAY_SD,
                     run_day_plan=RUN_DAY_PLAN,
                     swap_complete=SWAP_COMPLETE, swap_turnover=SWAP_TURNOVER, swap_success=SWAP_SUCCESS,
                     punt_seconds=punt_seconds, summary=summary, look_beta=look_beta, looks_known=looks_known,
                     ending_beta=ending_beta, urgent_ending=urgent_ending, urgent_clock=urgent_clock,
                     sources=log[["game", "play_id"]].copy() if "play_id" in log else None,
                     flag_game_sd=FLAG_GAME_SD, kick_flags=kick_flags, kick_flag_rate=kick_flag_rate,
                     try_flags=try_flags, try_flag_rate=try_flag_rate, marks=marks, mark_rate=mark_rate,
                     punt_flagged=punt_flagged, punt_flag_share=punt_flag_share, timeout_def_shift=timeout_def_shift,
                     penalty_rates=penalty_rates, line_level=line_level(e[e["season"].isin(recent_seasons)]))
