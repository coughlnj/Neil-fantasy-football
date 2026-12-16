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
  shotgun; the quarterback throws it;
  a designed run goes to a player picked the same way by their carries a game (by all but
  the depth); a scramble or a sack is the quarterback's;
  a fumble lost is charged to whoever had the ball.

A two-point try that succeeds (Box.on_try) is a pass (to the quarterback and a receiver) or
a run, as real ones were (TRY_PASS), with the ball picked as at the goal line on a short third
down. A running back, wide receiver or tight end may leave a game partway through (injury or
benching): their later targets and carries go to the player below the regular starters at
their position (STARTERS, FIRST_BACKUP).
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
# the play doesn't have (-1) leaves that dimension out of its pick.
DEPTH_EDGES = (-3, 0, 2, 5, 9, 14, 24)       # air yards
ZONE_EDGES = (5, 10, 20)                     # yards to the goal line
SITUATIONS = {
    "depth": ("-3 or less", "-2 to 0", "1-2", "3-5", "6-9", "10-14", "15-24", "25+"),
    "zone": ("5 or less", "6-10", "11-20", "21+"),
    "down": ("1st", "2nd", "3rd-4th, 1-3 to go", "3rd-4th, 4-6", "3rd-4th, 7+"),
    "state": ("normal", "last 2 minutes of a half", "4th quarter, 9-16 apart", "3rd quarter, 17+ apart",
              "4th quarter, 17+ apart"),
    "personnel": PERSONNEL,
    "shotgun": ("under center", "shotgun"),
}
TARGET_DIMS = ("depth", "zone", "down", "state", "personnel", "shotgun")
CARRY_DIMS = ("zone", "down", "state", "personnel", "shotgun")
# A two-point try's ball is picked as at the goal line on third or fourth and short.
TRY_LEVELS = {"zone": 0, "down": 2}
# Share of games a player at each position leaves partway through, after a team play drawn
# evenly up to EXIT_PLAYS: the old engine's settings (ffsim.settings, "pbp").
EXIT_RATE = {"RB": 0.13, "WR": 0.11, "TE": 0.09}
EXIT_PLAYS = 70.0
# Regular starters at each position; a starter who leaves is replaced by the next player below
# them. In real games (2019-2025) a lead running back who left early lost about 10.7 touches:
# the second back gained 5.1 and the other backs 2.9 (64% / 36%). A lead pass catcher's
# targets went to the backups as a group, so they go to one player.
STARTERS = {"WR": 3, "TE": 1, "RB": 1}
FIRST_BACKUP = {"RB": 0.64}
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
    offence's lead), personnel (index in PERSONNEL) and shotgun (0/1)."""
    def get(name):
        v = play.get(name)
        return None if v is None else np.asarray(v, dtype=float)

    unknown = np.full(n, -1)
    out = {"depth": unknown, "zone": unknown, "down": unknown, "state": unknown, "personnel": unknown,
           "shotgun": unknown}
    if (air := get("air_yards")) is not None:
        out["depth"] = _cut(air, DEPTH_EDGES)
    if (yl := get("yl")) is not None:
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

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, n: int, slots: int | None = None) -> "Rosters":
        """frame: one row per player in a game, with columns game (0 to n-1), side (0 home, 1 away),
        player, position, targets and carries (a game), passer (bool: the one who throws) and,
        where known, the lifts (lift_columns; 1 where missing). Slots are filled in order of the
        player's targets and carries, most first."""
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
        return cls(player, position, targets, carries, passer, target_lift, carry_lift)

    def repeat(self, reps: int) -> "Rosters":
        """Each game `reps` times in a row (game i becomes i * reps to i * reps + reps - 1)."""
        return Rosters(*(np.repeat(a, reps, axis=0) for a in (self.player, self.position, self.targets, self.carries,
                                                              self.passer, self.target_lift, self.carry_lift)))


def _backups(rosters: Rosters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each slot: the first and second players who take over when it leaves (-1: none), and
    the first one's share of the work (STARTERS, FIRST_BACKUP)."""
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
    return first, second, share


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
    TARGET_DIMS and CARRY_DIMS: shape (n, 2, P, levels)."""

    def __init__(self, rosters: Rosters, rng: np.random.Generator, exit_rate: dict | None = None,
                 try_pass: float = TRY_PASS, track: bool = False):
        self.rosters, self.rng, self.try_pass = rosters, rng, try_pass
        n, _, P = rosters.player.shape
        self.stats = {name: np.zeros((n, 2, P), dtype=np.float32) for name in STATS}
        self.passer = rosters.passer
        rate = np.zeros((n, 2, P))
        for position, r in (EXIT_RATE if exit_rate is None else exit_rate).items():
            rate[rosters.position == position] = r
        leaves = rng.random((n, 2, P)) < rate
        self.exit_at = np.where(leaves, rng.uniform(0.0, EXIT_PLAYS, (n, 2, P)), np.inf)
        self.team_plays = np.zeros((n, 2))
        self.first, self.second, self.first_share = _backups(rosters)
        self.situations = ({"targets": np.zeros((n, 2, P, N_TARGET_LEVELS), dtype=np.float32),
                            "carries": np.zeros((n, 2, P, N_CARRY_LEVELS), dtype=np.float32)} if track else None)

    def _add(self, name, games, side, slot, mask, value=1.0):
        mask = mask & (slot >= 0)
        v = value if np.isscalar(value) else np.asarray(value, dtype=np.float32)[mask]
        np.add.at(self.stats[name], (games[mask], side[mask], slot[mask]), v)

    def _weights(self, kind, games, side, levels):
        """Each play's weight for each slot: targets (or carries) a game times the slot's lift
        in each of the play's known levels."""
        r = self.rosters
        base, lift, at = ((r.targets, r.target_lift, TARGET_AT) if kind == "targets"
                          else (r.carries, r.carry_lift, CARRY_AT))
        w = base[games, side].copy()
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
        """A player for each play, picked in proportion to its weights (m, P); one who has left
        the game is replaced by a backup, or drawn again when there is none."""
        who = _pick(weights, self.rng.random(len(games)))
        for _ in range(4):
            on = who >= 0
            gone = np.zeros(len(who), dtype=bool)
            gone[on] = self.team_plays[games[on], side[on]] > self.exit_at[games[on], side[on], who[on]]
            if not gone.any():
                break
            g, s, w = games[gone], side[gone], who[gone]
            backup = np.where(self.rng.random(len(w)) < self.first_share[g, s, w], self.first[g, s, w],
                              self.second[g, s, w])
            again = _pick(weights[gone], self.rng.random(len(w)))
            who[gone] = np.where(backup >= 0, backup, again)
        return who

    def on_play(self, games, side, play):
        self.team_plays[games, side] += 1
        event = np.asarray(play["event"])
        levels = situation(play, len(games))
        qb = self.passer[games, side]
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

    def on_try(self, games, side):
        """A two-point try that succeeded: a pass (the quarterback and a receiver) or a run, the
        ball picked as at the goal line on a short third down (TRY_LEVELS)."""
        m = len(games)
        levels = {d: np.full(m, TRY_LEVELS.get(d, -1)) for d in SITUATIONS}
        passed = self.rng.random(m) < self.try_pass
        qb = self.passer[games, side]
        catcher = self._choose(self._weights("targets", games, side, levels), games, side)
        runner = self._choose(self._weights("carries", games, side, levels), games, side)
        self._add("two_pt", games, side, qb, passed)
        self._add("two_pt", games, side, np.where(passed, catcher, runner), np.ones(m, dtype=bool))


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
