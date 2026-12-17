"""Players on the ball in simulated games: who throws, who is targeted, who carries, their
box-score lines and DraftKings points.

Carried over from the old engine's player layer (ffsim.pbp.players), for many games at once,
each with its own players. Each side of each game has slots for its players (Rosters). A
slot holds the player's targets and designed carries a game, and their lifts in each
situation (SITUATIONS): how much more or less of the ball they get there than their share of
it overall. One quarterback throws. On each dropback and run (engine.simulate's on_play,
through Box.on_play):

  a pass thrown to a receiver goes to a player picked by their targets a game times their
  lifts in the play's situation: its depth, the field zone, the down and distance, the state
  of the game (quarter, clock and margin), the offence's personnel and whether it lined up in
  shotgun; and in its result: whether it was caught, the yards after the catch, a touchdown;
  the quarterback throws it;
  a designed run goes to a player picked the same way by their carries a game (by all but
  the depth, and by the yards it gained or a touchdown); a scramble or a sack is the
  quarterback's;
  a fumble lost is charged to whoever had the ball.

A two-point try that succeeds (Box.on_try) is a pass (to the quarterback and a receiver) or
a run, as real ones were (TRY_PASS), with the ball picked as at the goal line on a short third
down. Each game every player's share swings (SWING): their targets and their carries a game
are multiplied, for the whole game, by draws of their own, so when one gets more of the ball
the others get less. Players leave games partway through (phase 3 step 5). The quarterback who
throws leaves for good with a chance at each team play that grows with the margin late in the
game, more when trailing except in the widest leads (QB_EXIT: injuries, benchings and resting a
starter), and the relief (Rosters.relief) throws from then on. The regular running backs, wide
receivers and tight end leave with an injury at their role's rate (EXIT_RATE). Most of a
player's ball after they leave goes to the player below the regular starters at their position
(TAKEOVER, STARTERS, FIRST_BACKUP), the rest to all in proportion; and their shares are raised
by what leaving takes on average (EXIT_LOSS), so they hold over games.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import CODE
from .models import PERSONNEL

STATS = ("pass_att", "completions", "pass_yards", "pass_td", "interceptions", "carries", "rush_yards", "rush_td",
         "targets", "receptions", "rec_yards", "rec_td", "fumbles_lost", "two_pt")
POSITIONS = ("QB", "RB", "WR", "TE")
# Situations a target or a carry is picked in (phase 3 step 2): a play's level in each. A level
# the play doesn't have (-1) leaves that dimension out of its pick. The last of each kind is the
# play's result (step 4): how a target ended (catch) and what a designed carry gained (gain), a
# touchdown by how far out the snap was. The engine knows the result before the ball is picked,
# so the pick weighs it as it weighs the situation: a player's lift there is how much likelier
# the result is with them than the situation alone gives, as their role's players have had it.
DEPTH_EDGES = (-3, 0, 2, 5, 9, 14, 24)       # air yards
ZONE_EDGES = (5, 10, 20)                     # yards to the goal line
YAC_EDGES = (0, 2, 5, 9, 19)                 # yards after the catch (yards less air yards)
GAIN_EDGES = (-1, 0, 2, 4, 6, 9, 14, 19)     # a designed carry's yards
CATCH_TD, GAIN_TD = 7, 9                     # the first touchdown level of each
SITUATIONS = {
    "depth": ("-3 or less", "-2 to 0", "1-2", "3-5", "6-9", "10-14", "15-24", "25+"),
    "zone": ("5 or less", "6-10", "11-20", "21+"),
    "down": ("1st", "2nd", "3rd-4th, 1-3 to go", "3rd-4th, 4-6", "3rd-4th, 7+"),
    "state": ("normal", "last 2 minutes of a half", "4th quarter, 9-16 apart", "3rd quarter, 17+ apart",
              "4th quarter, 17+ apart"),
    "personnel": PERSONNEL,
    "shotgun": ("under center", "shotgun"),
    "catch": ("not caught", "caught, 0 or less after", "1-2 after", "3-5 after", "6-9 after", "10-19 after",
              "20+ after", "touchdown from 5 or less", "touchdown from 6+"),
    "gain": ("-1 or less", "0", "1-2", "3-4", "5-6", "7-9", "10-14", "15-19", "20+", "touchdown from 1-2",
             "touchdown from 3-5", "touchdown from 6+"),
}
TARGET_DIMS = ("depth", "zone", "down", "state", "personnel", "shotgun", "catch")
CARRY_DIMS = ("zone", "down", "state", "personnel", "shotgun", "gain")
# A two-point try's ball is picked as at the goal line on third or fourth and short.
TRY_LEVELS = {"zone": 0, "down": 2}
# Players leaving games (phase 3 step 5), measured on 2021-25 with who was on the field for each
# play (participation) and the play-by-play's injury notes.
# The quarterback who throws leaves for good before a team play (not the side's first) with the
# chance QB_EXIT[side][period][margin]: sides trailing (0) and level or leading (1); periods the
# first half, the third quarter, the fourth with more than QB_LATE seconds left, and its last
# QB_LATE seconds with overtime; margins 0-8, 9-16, 17-24 and 25+ (QB_MARGINS, the top of each
# band). Fitted so that, on the real plays, the share of each state's dropbacks after the usual
# quarterback had left for good is real ones' (3.3% of all), as is the share of team-games without
# them for 5% of dropbacks or more (9.6%) and for half (2.1%); sparse states share a chance.
# Trailing starters leave more at most margins (injured or benched, and a team that lost its
# starter falls behind); leading ones are rested in the widest leads (87% of the dropbacks 25 or
# more ahead in the last 7:30 are someone else's).
QB_EXIT = (((0.0008, 0.0014, 0.0016, 0.0016),
            (0.0008, 0.0008, 0.0056, 0.0056),
            (0.0008, 0.0053, 0.0053, 0.0272),
            (0.0008, 0.0067, 0.0117, 0.0192)),
           ((0.0002, 0.0006, 0.0006, 0.0006),
            (0.0002, 0.0002, 0.0002, 0.0141),
            (0.0002, 0.0020, 0.0020, 0.1174),
            (0.0002, 0.0007, 0.0434, 0.3736)))
QB_MARGINS = (8, 16, 24)
QB_LATE = 450.0
# Share of games each regular leaves for good with an injury (a play-by-play note, no later snap),
# after a team play drawn as EXIT_PLAYS * u ** (1 / EXIT_SHAPE) (u even on 0-1): the real exits'
# timing. Exits drawn after a side's last play don't happen, so the rates are real ones over 0.92.
EXIT_RATE = {"RB1": 0.018, "RB2": 0.015, "WR1": 0.023, "WR2": 0.019, "WR3": 0.015, "TE1": 0.014}
EXIT_PLAYS = 66.0
EXIT_SHAPE = 1.25
# A player's shares come from games that include the ones they left early, so each class's are
# raised to make up for the share of the ball that leaving takes on average (the loss): real usual
# quarterbacks missed 3.3% of their teams' dropbacks after leaving for good; a regular's injury
# takes 41% of the game they leave (EXIT_LOST).
EXIT_LOSS = {"QB": 0.033}
EXIT_LOST = 0.41
# Each game's swing of each player's share (phase 3 step 3): for the whole game a factor on their
# targets a game and one on their designed carries, lognormal with the sd of their class. The
# classes rank players as the players measure ranks its roles: the quarterback who throws (QB)
# and the others (QBx); running backs by targets and carries a game (RB1, RB2, then RBx); wide
# receivers (WR1 to WR3, then WRx) and tight ends (TE1, then TEx) by targets; anyone else OTH. A
# back's carry swing goes with their target swing (SWING_BACK, a correlation), and the second
# wide receiver's target swing with the first's (SWING_WR). Each factor is divided by what it adds
# to the player's share of the ball on average, so shares hold on average. Fitted on 2021-26:
# picking the ball on real plays, the layer spreads each player's targets and carries in a game
# around what their shares give as far as real players' spread, in team-games with their usual
# players; and a back's targets and carries, and the first two wide receivers' targets, go
# together as real ones' do there. Receivers' and tight ends' few carries don't swing. Fitted
# again at step 5 with players leaving games, which make some of that spread.
SWING_CLASSES = ("QB", "QBx", "RB1", "RB2", "RBx", "WR1", "WR2", "WR3", "WRx", "TE1", "TEx", "OTH")
SWING = {"targets": {"RB1": 0.42, "RB2": 0.48, "RBx": 0.67, "WR1": 0.22, "WR2": 0.34, "WR3": 0.40, "WRx": 0.55,
                     "TE1": 0.21, "TEx": 0.47},
         "carries": {"QB": 0.19, "RB1": 0.38, "RB2": 0.53, "RBx": 0.94}}
SWING_BACK = {"RB1": 0.31, "RB2": 0.72, "RBx": 0.24}
SWING_WR = 0.39
# Regular starters at each position; a starter who leaves is replaced by the next player below
# them. In real games (2019-2025) a lead running back who left early lost about 10.7 touches:
# the second back gained 5.1 and the other backs 2.9 (64% / 36%). A lead pass catcher's
# targets went to the backups as a group, so they go to one player. A pick that would have gone
# to a player who left goes to their backup with the chance TAKEOVER (when the backup is still
# in), and otherwise to all who are left in proportion. On the real plays after a real regular
# left with an injury (2021-25) that hands on about what real teams did: of what the shares would
# still have given a first wide receiver, 76% to the receivers below the second (real 72%); a
# first tight end's, 66% to those below (61%); a first running back's carries, 69% to the second
# back and 27% to those below (70% and 27%). The passer's designed carries go to the relief.
STARTERS = {"WR": 3, "TE": 1, "RB": 1}
FIRST_BACKUP = {"RB": 0.64}
TAKEOVER = 0.6
TRY_PASS = 0.66                  # successful two-point tries that were passes, 2021-26 (238 of 358)
PASS, SACK, SCRAMBLE, RUN = CODE["pass"], CODE["sack"], CODE["scramble"], CODE["run"]


def _offsets(dims):
    at, start = {}, 0
    for d in dims:
        at[d] = start
        start += len(SITUATIONS[d])
    return at, start


TARGET_AT, N_TARGET_LEVELS = _offsets(TARGET_DIMS)
CARRY_AT, N_CARRY_LEVELS = _offsets(CARRY_DIMS)


def lift_columns(kind: str) -> list[str]:
    """Column names of the lifts in a roster frame, in Rosters order: 't_<dim><level>' for
    targets and 'c_<dim><level>' for carries."""
    dims, tag = (TARGET_DIMS, "t") if kind == "targets" else (CARRY_DIMS, "c")
    return [f"{tag}_{d}{i}" for d in dims for i in range(len(SITUATIONS[d]))]


def _cut(x, edges) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(np.isnan(x), -1, np.searchsorted(edges, np.nan_to_num(x), side="left"))


def situation(play, n: int) -> dict[str, np.ndarray]:
    """Each of n plays' level in each dimension of SITUATIONS (-1 where unknown), from a mapping
    of arrays (the engine's play record, or real plays' columns): air_yards, yl (yards to the
    goal line), down, togo, qtr (5 for overtime), half_sec (seconds left in the half), diff (the
    offence's lead), personnel (index in PERSONNEL) and shotgun (0/1); and for the result,
    complete (0/1), scored (a touchdown for the offence) and yards (the player's). Both results
    are given for every play: a target's (catch) counts on passes, a carry's (gain) on runs."""
    def get(name):
        v = play.get(name)
        return None if v is None else np.asarray(v, dtype=float)

    unknown = np.full(n, -1)
    out = {d: unknown for d in SITUATIONS}
    air = get("air_yards")
    if air is not None:
        out["depth"] = _cut(air, DEPTH_EDGES)
    yl = get("yl")
    if yl is not None:
        out["zone"] = _cut(yl, ZONE_EDGES)
    down, togo = get("down"), get("togo")
    if down is not None and togo is not None:
        lv = np.select([down == 1, down == 2, togo <= 3, togo <= 6], [0, 1, 2, 3], 4)
        out["down"] = np.where(np.isnan(down) | np.isnan(togo) | (down < 1), -1, lv)
    qtr, hs, diff = get("qtr"), get("half_sec"), get("diff")
    if qtr is not None and hs is not None and diff is not None:
        wide = np.abs(diff)
        lv = np.select([(qtr >= 4) & (wide >= 17), (qtr == 3) & (wide >= 17), (qtr >= 4) & (wide >= 9),
                        ((qtr == 2) | (qtr == 4)) & (hs <= 120)], [4, 3, 2, 1], 0)
        out["state"] = np.where(np.isnan(qtr) | np.isnan(diff), -1, lv)
    if (pers := get("personnel")) is not None:
        ok = ~np.isnan(pers) & (pers >= 0) & (pers < len(PERSONNEL))
        out["personnel"] = np.where(ok, np.nan_to_num(pers), -1).astype(int)
    if (gun := get("shotgun")) is not None:
        out["shotgun"] = np.where(np.isnan(gun), -1, np.nan_to_num(gun) > 0).astype(int)
    complete, scored, yards = get("complete"), get("scored"), get("yards")
    if complete is not None and scored is not None and yards is not None and yl is not None:
        td = scored > 0
        out["gain"] = np.select([np.isnan(scored) | np.isnan(yards) | (td & np.isnan(yl)), td & (yl <= 2),
                                 td & (yl <= 5), td], [-1, GAIN_TD, GAIN_TD + 1, GAIN_TD + 2], _cut(yards, GAIN_EDGES))
        if air is not None:
            caught = complete == 1
            after = _cut(yards - air, YAC_EDGES)
            out["catch"] = np.select([np.isnan(complete) | (caught & np.isnan(scored)), ~caught,
                                      td & np.isnan(yl), td, after < 0],
                                     [-1, 0, -1, np.where(yl <= 5, CATCH_TD, CATCH_TD + 1), -1], 1 + after)
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}


@dataclass
class Rosters:
    """The players of each side of n games, in slots: arrays of shape (n, 2, slots, ...)."""
    player: np.ndarray           # (n, 2, P) player IDs; "" for an empty slot
    position: np.ndarray         # (n, 2, P) one of POSITIONS (a fullback counts as a running back), or ""
    targets: np.ndarray          # (n, 2, P) targets a game
    carries: np.ndarray          # (n, 2, P) designed carries a game
    passer: np.ndarray           # (n, 2) slot of the quarterback who throws (-1: none)
    target_lift: np.ndarray      # (n, 2, P, N_TARGET_LEVELS) lifts in each level of TARGET_DIMS, in order
    carry_lift: np.ndarray       # (n, 2, P, N_CARRY_LEVELS) lifts in each level of CARRY_DIMS
    relief: np.ndarray           # (n, 2) slot of the quarterback who throws once the passer leaves (-1: none)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, n: int, slots: int | None = None) -> "Rosters":
        """frame: one row per player in a game, with columns game (0 to n-1), side (0 home, 1 away),
        player, position, targets and carries (a game), passer (bool: the one who throws) and,
        where known, the lifts (lift_columns; 1 where missing) and db (dropbacks a game). Slots are
        filled in order of the player's targets and carries, most first. The relief is the other
        quarterback with the most dropbacks a game (with no db, the first in slot order)."""
        f = frame.assign(_w=frame["targets"] + frame["carries"])
        f = f.sort_values(["game", "side", "passer", "_w"], ascending=[True, True, False, False], kind="stable")
        slot = f.groupby(["game", "side"]).cumcount().to_numpy()
        P = int(slot.max()) + 1 if slots is None else slots
        keep = slot < P
        f, slot = f[keep], slot[keep]
        g, s = f["game"].to_numpy(int), f["side"].to_numpy(int)
        player = np.full((n, 2, P), "", dtype=object)
        position = np.full((n, 2, P), "", dtype="<U2")
        targets, carries = np.zeros((n, 2, P)), np.zeros((n, 2, P))
        target_lift = np.ones((n, 2, P, N_TARGET_LEVELS))
        carry_lift = np.ones((n, 2, P, N_CARRY_LEVELS))
        passer = np.full((n, 2), -1)
        player[g, s, slot] = f["player"].to_numpy()
        position[g, s, slot] = f["position"].replace({"FB": "RB"}).to_numpy()
        targets[g, s, slot] = f["targets"].to_numpy(float)
        carries[g, s, slot] = f["carries"].to_numpy(float)
        for lift, kind in ((target_lift, "targets"), (carry_lift, "carries")):
            for i, col in enumerate(lift_columns(kind)):
                if col in f:
                    lift[g, s, slot, i] = f[col].fillna(1.0).to_numpy(float)
        throws = f["passer"].to_numpy(bool)
        passer[g[throws], s[throws]] = slot[throws]
        relief = np.full((n, 2), -1)
        db = f["db"].fillna(0.0).to_numpy(float) if "db" in f else np.zeros(len(f))
        others = ((position[g, s, slot] == "QB") & ~throws).nonzero()[0]
        # most dropbacks first, then the earlier slot; the first of each side's game is the relief
        others = others[np.lexsort((slot[others], -db[others], s[others], g[others]))]
        first = np.unique(g[others] * 2 + s[others], return_index=True)[1]
        relief[g[others[first]], s[others[first]]] = slot[others[first]]
        return cls(player, position, targets, carries, passer, target_lift, carry_lift, relief)

    def repeat(self, reps: int) -> "Rosters":
        """Each game `reps` times in a row (game i becomes i * reps to i * reps + reps - 1)."""
        return Rosters(*(np.repeat(a, reps, axis=0) for a in (self.player, self.position, self.targets, self.carries,
                                                              self.passer, self.target_lift, self.carry_lift,
                                                              self.relief)))


def _backups(rosters: Rosters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each slot: the first and second players who take over when it leaves (-1: none), and
    the first one's share of the work (STARTERS, FIRST_BACKUP); the passer's is the relief."""
    n, _, P = rosters.player.shape
    first, second, share = np.full((n, 2, P), -1), np.full((n, 2, P), -1), np.ones((n, 2, P))
    usage = rosters.targets + rosters.carries
    seen: dict = {}
    for g in range(n):
        for s in range(2):
            key = (tuple(rosters.position[g, s]), usage[g, s].tobytes())
            if key in seen:
                first[g, s], second[g, s], share[g, s] = seen[key]
                continue
            for position, starters in STARTERS.items():
                group = np.flatnonzero(rosters.position[g, s] == position)
                group = group[np.argsort(-usage[g, s, group], kind="stable")]
                for rank, i in enumerate(group):
                    nxt = max(rank + 1, starters)
                    first[g, s, i] = group[nxt] if nxt < len(group) else -1
                    second[g, s, i] = group[nxt + 1] if nxt + 1 < len(group) else -1
                    share[g, s, i] = FIRST_BACKUP.get(position, 1.0)
            seen[key] = (first[g, s].copy(), second[g, s].copy(), share[g, s].copy())
    g, s = np.nonzero(rosters.passer >= 0)
    p = rosters.passer[g, s]
    first[g, s, p], second[g, s, p], share[g, s, p] = rosters.relief[g, s], -1, 1.0
    return first, second, share


def qb_exit_cell(play, n: int) -> np.ndarray:
    """Each of n plays' cell of QB_EXIT, flattened (side * 16 + period * 4 + margin band, side 1
    when the offence is level or leading), from the engine's play record or real plays' columns
    (qtr, half_sec, diff); -1 where unknown."""
    qtr, hs, diff = (play.get(k) for k in ("qtr", "half_sec", "diff"))
    if qtr is None or hs is None or diff is None:
        return np.full(n, -1)
    qtr, hs, diff = (np.asarray(v, dtype=float) for v in (qtr, hs, diff))
    period = np.select([qtr <= 2, qtr == 3, (qtr == 4) & (hs > QB_LATE)], [0, 1, 2], 3)
    band = np.searchsorted(QB_MARGINS, np.abs(np.nan_to_num(diff)), side="left")
    ahead = np.nan_to_num(diff) >= 0
    return np.where(np.isnan(qtr) | np.isnan(hs) | np.isnan(diff), -1, ahead * 16 + period * 4 + band)


def swing_classes(rosters: Rosters) -> np.ndarray:
    """Each slot's class for its swing: an index in SWING_CLASSES, shape (n, 2, P)."""
    n, _, P = rosters.player.shape
    at = {c: i for i, c in enumerate(SWING_CLASSES)}
    out = np.full((n, 2, P), at["OTH"])
    out[rosters.position == "QB"] = at["QBx"]
    slots = np.broadcast_to(np.arange(P), (n, 2, P))
    for position, top in (("RB", ("RB1", "RB2")), ("WR", ("WR1", "WR2", "WR3")), ("TE", ("TE1",))):
        mine = rosters.position == position
        out[mine] = at[position + "x"]
        score = rosters.targets + rosters.carries if position == "RB" else rosters.targets
        order = np.argsort(np.where(mine, -score, np.inf), axis=2, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, slots, axis=2)
        for r, name in enumerate(top):
            out[mine & (rank == r)] = at[name]
    g, s = np.nonzero(rosters.passer >= 0)
    out[g, s, rosters.passer[g, s]] = at["QB"]
    out[rosters.player == ""] = at["OTH"]
    return out


def draw_swings(rosters: Rosters, rng: np.random.Generator, sd: dict | None = None, back: dict | None = None,
                wr: float | None = None) -> dict[str, np.ndarray]:
    """Each slot's factor on its targets and on its carries a game for the whole game (SWING):
    {"targets": (n, 2, P), "carries": (n, 2, P)}. sd, back and wr default to SWING, SWING_BACK
    and SWING_WR; sd={} draws no swings (every factor 1)."""
    sd = SWING if sd is None else sd
    back = SWING_BACK if back is None else back
    wr = SWING_WR if wr is None else wr
    cls = swing_classes(rosters)
    shape = cls.shape
    z = {"targets": rng.standard_normal(shape), "carries": rng.standard_normal(shape)}
    rho = np.array([back.get(c, 0.0) for c in SWING_CLASSES])[cls]
    z["carries"] = rho * z["targets"] + np.sqrt(1.0 - rho ** 2) * z["carries"]
    first = cls == SWING_CLASSES.index("WR1")
    second = (cls == SWING_CLASSES.index("WR2")) & first.any(axis=2, keepdims=True)
    lead = np.where(first, z["targets"], 0.0).sum(axis=2, keepdims=True)
    z["targets"] = np.where(second, wr * lead + np.sqrt(1.0 - wr ** 2) * z["targets"], z["targets"])
    out = {}
    for kind, base in (("targets", rosters.targets), ("carries", rosters.carries)):
        s = np.array([sd.get(kind, {}).get(c, 0.0) for c in SWING_CLASSES])[cls]
        # What a factor adds to the player's share on average (to second order): less as it
        # also grows the side's total, more as the others' factors shrink it.
        total = base.sum(axis=2, keepdims=True)
        share = np.where(total > 0, base / np.where(total > 0, total, 1.0), 0.0)
        v = np.expm1(s ** 2)
        mean = 1.0 - share * v + (share ** 2 * v).sum(axis=2, keepdims=True)
        out[kind] = np.exp(s * z[kind] - s ** 2 / 2) / np.maximum(mean, 0.25)
    return out


def _pick(weights: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The slot each row of weights (m, P) gives for u in [0, 1), in proportion to the weights;
    -1 when a row has no weight."""
    cum = np.cumsum(weights, axis=1)
    total = cum[:, -1]
    who = (u[:, None] * total[:, None] > cum).sum(axis=1)
    return np.where(total > 0, np.minimum(who, weights.shape[1] - 1), -1)


class Box:
    """Each player's box-score line in each simulated game. Pass on_play and on_try to
    engine.simulate; stats[name] then has shape (n, 2, P), slot by slot as in the Rosters.
    With track, situations[kind] counts each slot's targets and carries in each level of
    TARGET_DIMS and CARRY_DIMS: shape (n, 2, P, levels). swing, swing_back and swing_wr size
    each game's swings (draw_swings; swing={} for none); swings[kind] holds the factors.
    exit_rate (by swing class; EXIT_RATE by default, {} for none), qb_exit (QB_EXIT by default,
    0 for none) and takeover (TAKEOVER) set who leaves and who takes over; exit_at holds the team
    play after which each slot has left (inf: never)."""

    def __init__(self, rosters: Rosters, rng: np.random.Generator, exit_rate: dict | None = None,
                 try_pass: float = TRY_PASS, track: bool = False, swing: dict | None = None,
                 swing_back: dict | None = None, swing_wr: float | None = None, qb_exit=None,
                 takeover: float = TAKEOVER):
        self.rosters, self.rng, self.try_pass, self.takeover = rosters, rng, try_pass, takeover
        n, _, P = rosters.player.shape
        self.stats = {name: np.zeros((n, 2, P), dtype=np.float32) for name in STATS}
        self.passer = rosters.passer
        self.qb_exit = np.broadcast_to(np.asarray(QB_EXIT if qb_exit is None else qb_exit, dtype=float),
                                       (2, 4, 4)).ravel()
        exit_rate = EXIT_RATE if exit_rate is None else exit_rate
        cls = swing_classes(rosters)
        rate = np.array([exit_rate.get(c, 0.0) for c in SWING_CLASSES])[cls]
        leaves = rng.random((n, 2, P)) < rate
        self.exit_at = np.where(leaves, EXIT_PLAYS * rng.random((n, 2, P)) ** (1.0 / EXIT_SHAPE), np.inf)
        loss = rate * EXIT_LOST
        if self.qb_exit.any():
            loss = np.where(cls == SWING_CLASSES.index("QB"), EXIT_LOSS["QB"], loss)
        self.base = {}
        for kind, base in (("targets", rosters.targets), ("carries", rosters.carries)):
            # The weight that gives the player 1 / (1 - loss) times their pick share p of the side's
            # ball: (1 - p) / (1 - p - loss) times their own.
            total = base.sum(axis=2, keepdims=True)
            p = np.minimum(np.where(total > 0, base / np.where(total > 0, total, 1.0), 0.0), 0.9)
            self.base[kind] = base * (1.0 - p) / (1.0 - p - loss)
        self.team_plays = np.zeros((n, 2))
        self.first, self.second, self.first_share = _backups(rosters)
        self.swings = draw_swings(rosters, rng, swing, swing_back, swing_wr)
        self.situations = ({"targets": np.zeros((n, 2, P, N_TARGET_LEVELS), dtype=np.float32),
                            "carries": np.zeros((n, 2, P, N_CARRY_LEVELS), dtype=np.float32)} if track else None)

    def _add(self, name, games, side, slot, mask, value=1.0):
        mask = mask & (slot >= 0)
        v = value if np.isscalar(value) else np.asarray(value, dtype=np.float32)[mask]
        np.add.at(self.stats[name], (games[mask], side[mask], slot[mask]), v)

    def _weights(self, kind, games, side, levels):
        """Each play's weight for each slot: targets (or carries) a game times the game's swing
        and the slot's lift in each of the play's known levels."""
        r = self.rosters
        lift, at = (r.target_lift, TARGET_AT) if kind == "targets" else (r.carry_lift, CARRY_AT)
        w = self.base[kind][games, side] * self.swings[kind][games, side]
        for dim, start in at.items():
            level = levels[dim]
            known = level >= 0
            if known.any():
                w[known] *= lift[games[known], side[known], :, start + level[known]]
        return w

    def _track(self, kind, games, side, who, levels):
        if self.situations is None:
            return
        at = TARGET_AT if kind == "targets" else CARRY_AT
        for dim, start in at.items():
            m = (who >= 0) & (levels[dim] >= 0)
            np.add.at(self.situations[kind], (games[m], side[m], who[m], start + levels[dim][m]), 1.0)

    def _choose(self, weights, games, side):
        """A player for each play, picked in proportion to its weights (m, P). One who has left
        the game is replaced, with the chance `takeover`, by a backup still in it; otherwise the
        pick is drawn again among the players still in, in proportion."""
        who = _pick(weights, self.rng.random(len(games)))
        on = who >= 0
        gone = np.zeros(len(who), dtype=bool)
        gone[on] = self.team_plays[games[on], side[on]] > self.exit_at[games[on], side[on], who[on]]
        if not gone.any():
            return who
        i = np.flatnonzero(gone)
        g, s, w = games[i], side[i], who[i]
        out = self.team_plays[g, s][:, None] > self.exit_at[g, s]
        backup = np.where(self.rng.random(len(i)) < self.first_share[g, s, w], self.first[g, s, w],
                          self.second[g, s, w])
        ok = backup >= 0
        ok[ok] = ~out[ok, backup[ok]]
        take = ok & (self.rng.random(len(i)) < self.takeover)
        again = _pick(np.where(out, 0.0, weights[i]), self.rng.random(len(i)))
        who[i] = np.where(take, backup, again)
        return who

    def _throws(self, games, side, cell=None):
        """Who throws for each play: the passer, or the relief once the passer has left. With
        `cell` (qb_exit_cell), the passer first leaves before this play with QB_EXIT's chance
        there (not before the side's first play)."""
        qb = self.passer[games, side]
        if cell is not None:
            plays = self.team_plays[games, side]
            h = np.where((cell >= 0) & (qb >= 0) & (plays > 1), self.qb_exit[np.maximum(cell, 0)], 0.0)
            if h.any():
                at = np.maximum(qb, 0)
                still = np.isinf(self.exit_at[games, side, at])
                leave = still & (self.rng.random(len(games)) < h)
                self.exit_at[games[leave], side[leave], at[leave]] = plays[leave] - 1
        gone = np.zeros(len(qb), dtype=bool)
        have = qb >= 0
        gone[have] = self.team_plays[games[have], side[have]] > self.exit_at[games[have], side[have], qb[have]]
        return np.where(gone, self.rosters.relief[games, side], qb)

    def on_play(self, games, side, play):
        """Credit each play's players; returns who they were (IDs, None for none): the passer
        (the quarterback in, on every play), the receiver of a thrown pass and the ball
        carrier of a run, a scramble or a catch; and who left the game after it ("left": the
        regulars whose exit comes before the side's next play, their IDs joined by ";"). A
        quarterback who leaves does so before a play (QB_EXIT), which the passer shows."""
        self.team_plays[games, side] += 1
        event = np.asarray(play["event"])
        levels = situation(play, len(games))
        qb = self._throws(games, side, qb_exit_cell(play, len(games)))
        is_pass = event == PASS
        complete = is_pass & (np.asarray(play["complete"]) == 1)
        target = np.asarray(play["target"], dtype=float)
        thrown = is_pass & (np.isnan(target) | (target == 1) | complete)
        scored = np.asarray(play["scored"], dtype=bool)
        yards = np.asarray(play["yards"], dtype=float)
        add = self._add
        add("pass_att", games, side, qb, is_pass)
        add("completions", games, side, qb, complete)
        add("pass_yards", games, side, qb, complete, yards)
        add("pass_td", games, side, qb, complete & scored)
        add("interceptions", games, side, qb, is_pass & (np.asarray(play["interception"]) == 1))
        carrier = np.where(event == RUN, -1, qb)
        if thrown.any():
            t = np.flatnonzero(thrown)
            g, s, c = games[t], side[t], complete[t]
            lv = {d: v[t] for d, v in levels.items()}
            receiver = self._choose(self._weights("targets", g, s, lv), g, s)
            self._track("targets", g, s, receiver, lv)
            add("targets", g, s, receiver, np.ones(len(t), dtype=bool))
            add("receptions", g, s, receiver, c)
            add("rec_yards", g, s, receiver, c, yards[t])
            add("rec_td", g, s, receiver, c & scored[t])
            carrier[t[c]] = receiver[c]
        runs = event == RUN
        if runs.any():
            r = np.flatnonzero(runs)
            g, s = games[r], side[r]
            lv = {d: v[r] for d, v in levels.items()}
            carrier[r] = self._choose(self._weights("carries", g, s, lv), g, s)
            self._track("carries", g, s, carrier[r], lv)
        ran = runs | (event == SCRAMBLE)
        add("carries", games, side, carrier, ran)
        add("rush_yards", games, side, carrier, ran, yards)
        add("rush_td", games, side, carrier, ran & scored)
        add("fumbles_lost", games, side, carrier, np.asarray(play["fumble_lost"]) == 1)
        caught = np.full(len(games), -1)
        if thrown.any():
            caught[t] = receiver
        return {"passer": self._ids(games, side, qb), "receiver": self._ids(games, side, caught),
                "carrier": self._ids(games, side, np.where(ran | complete, carrier, -1)),
                "left": self._leaving(games, side)}

    def _leaving(self, games, side) -> np.ndarray:
        """The players whose last play this is: their exit comes before the side's next play
        (IDs joined by ";", None for none)."""
        k = self.team_plays[games, side][:, None]
        ex = self.exit_at[games, side]
        rows, slots = np.nonzero((ex >= k) & (ex < k + 1))
        out = np.full(len(games), None, dtype=object)
        for r, s in zip(rows, slots):
            pid = self.rosters.player[games[r], side[r], s]
            out[r] = pid if out[r] is None else f"{out[r]};{pid}"
        return out

    def _ids(self, games, side, slot) -> np.ndarray:
        """The players in these slots (None where -1)."""
        out = np.full(len(games), None, dtype=object)
        ok = slot >= 0
        out[ok] = self.rosters.player[games[ok], side[ok], slot[ok]]
        return out

    def on_try(self, games, side):
        """A two-point try that succeeded: a pass (the quarterback and a receiver) or a run, the
        ball picked as at the goal line on a short third down (TRY_LEVELS). Returns who they
        were, as on_play."""
        m = len(games)
        levels = {d: np.full(m, TRY_LEVELS.get(d, -1)) for d in SITUATIONS}
        passed = self.rng.random(m) < self.try_pass
        qb = self._throws(games, side)
        catcher = self._choose(self._weights("targets", games, side, levels), games, side)
        runner = self._choose(self._weights("carries", games, side, levels), games, side)
        self._add("two_pt", games, side, qb, passed)
        self._add("two_pt", games, side, np.where(passed, catcher, runner), np.ones(m, dtype=bool))
        return {"passer": self._ids(games, side, np.where(passed, qb, -1)),
                "receiver": self._ids(games, side, np.where(passed, catcher, -1)),
                "carrier": self._ids(games, side, np.where(passed, -1, runner))}


def draftkings(s: dict) -> np.ndarray:
    """DraftKings classic points from player stat arrays (any shape)."""
    return (0.04 * s["pass_yards"] + 4 * s["pass_td"] - s["interceptions"] + 3 * (s["pass_yards"] >= 300)
            + 0.1 * s["rush_yards"] + 6 * s["rush_td"] + 3 * (s["rush_yards"] >= 100)
            + s["receptions"] + 0.1 * s["rec_yards"] + 6 * s["rec_td"] + 3 * (s["rec_yards"] >= 100)
            - s["fumbles_lost"] + 2 * s["two_pt"])


def defence_points(box: dict, team: int) -> np.ndarray:
    """DraftKings points of a team's defence and special teams, from the engine's box score (each
    stat of shape (2, n)): sacks, takeaways, touchdowns, safeties and points allowed. Points off
    the team's own offence's turnovers returned for touchdowns do not count as allowed."""
    other = 1 - team
    allowed = box["points"][other] - 7.0 * box["defence_td"][other]
    tiers = np.select([allowed < 1, allowed < 7, allowed < 14, allowed < 21, allowed < 28, allowed < 35],
                      [10.0, 7.0, 4.0, 1.0, 0.0, -1.0], -4.0)
    return (box["sacks"][other] + 2 * box["interceptions"][other] + 2 * box["fumbles_lost"][other]
            + 6 * (box["defence_td"][team] + box["return_td"][team]) + 2 * box["safeties"][team] + tiers)
