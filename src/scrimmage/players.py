"""Players on the ball in simulated games: who throws, who is targeted, who carries, their
box-score lines and DraftKings points.

Carried over from the old engine's player layer (ffsim.pbp.players), for many games at once,
each with its own players. Each side of each game has slots for its players (Rosters). A
slot holds the player's weights: targets a game at each depth (AIR_EDGES) and carries a game
outside and inside the 5. One quarterback throws. On each dropback and run (engine.simulate's
on_play, through Box.on_play):

  a pass thrown to a receiver goes to a player picked by the weights at its depth, and the
  quarterback throws it: attempts, completions, yards, touchdowns and interceptions;
  a designed run goes to a player picked by the weights of its zone; a scramble or a sack
  is the quarterback's;
  a fumble lost is charged to whoever had the ball.

A two-point try that succeeds (Box.on_try) is a pass (to the quarterback and a receiver) or
a run, as real ones were (TRY_PASS). A running back, wide receiver or tight end may leave a
game partway through (injury or benching): their later targets and carries go to the player
below the regular starters at their position (STARTERS, FIRST_BACKUP).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import CODE

AIR_EDGES = (2, 12)              # targets: at or behind the line and short, intermediate, deep
N_AIR, N_ZONE = 3, 2             # depths of a target; zones of a carry (outside the 5, inside it)
STATS = ("pass_att", "completions", "pass_yards", "pass_td", "interceptions", "carries", "rush_yards", "rush_td",
         "targets", "receptions", "rec_yards", "rec_td", "fumbles_lost", "two_pt")
POSITIONS = ("QB", "RB", "WR", "TE")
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


@dataclass
class Rosters:
    """The players of each side of n games, in slots: arrays of shape (n, 2, slots, ...)."""
    player: np.ndarray           # (n, 2, P) player IDs; "" for an empty slot
    position: np.ndarray         # (n, 2, P) one of POSITIONS (a fullback counts as a running back), or ""
    targets: np.ndarray          # (n, 2, P, N_AIR) target weights at each depth
    carries: np.ndarray          # (n, 2, P, N_ZONE) carry weights outside and inside the 5
    passer: np.ndarray           # (n, 2) slot of the quarterback who throws (-1: none)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, n: int, slots: int | None = None) -> "Rosters":
        """frame: one row per player in a game, with columns game (0 to n-1), side (0 home, 1 away),
        player, position, t0..t2, r0, r1 and passer (bool: the one who throws). Slots are filled in
        order of the player's weights, most first."""
        f = frame.assign(_w=frame[[f"t{b}" for b in range(N_AIR)] + [f"r{z}" for z in range(N_ZONE)]].sum(axis=1))
        f = f.sort_values(["game", "side", "passer", "_w"], ascending=[True, True, False, False], kind="stable")
        slot = f.groupby(["game", "side"]).cumcount().to_numpy()
        P = int(slot.max()) + 1 if slots is None else slots
        keep = slot < P
        f, slot = f[keep], slot[keep]
        g, s = f["game"].to_numpy(int), f["side"].to_numpy(int)
        player = np.full((n, 2, P), "", dtype=object)
        position = np.full((n, 2, P), "", dtype="<U2")
        targets = np.zeros((n, 2, P, N_AIR))
        carries = np.zeros((n, 2, P, N_ZONE))
        passer = np.full((n, 2), -1)
        player[g, s, slot] = f["player"].to_numpy()
        position[g, s, slot] = f["position"].replace({"FB": "RB"}).to_numpy()
        targets[g, s, slot] = f[[f"t{b}" for b in range(N_AIR)]].to_numpy(float)
        carries[g, s, slot] = f[[f"r{z}" for z in range(N_ZONE)]].to_numpy(float)
        throws = f["passer"].to_numpy(bool)
        passer[g[throws], s[throws]] = slot[throws]
        return cls(player, position, targets, carries, passer)

    def repeat(self, reps: int) -> "Rosters":
        """Each game `reps` times in a row (game i becomes i * reps to i * reps + reps - 1)."""
        return Rosters(*(np.repeat(a, reps, axis=0) for a in (self.player, self.position, self.targets, self.carries,
                                                              self.passer)))


def _cumulative(w: np.ndarray) -> np.ndarray:
    """Cumulative shares for picking a slot: w has shape (n, 2, P, B); returns (n, 2, B + 1, P),
    one table per bucket and a last one over all buckets. A bucket no slot has weight in uses
    the weights over all buckets. A table whose last entry is 0 has nobody to pick."""
    cols = np.moveaxis(np.concatenate([w, w.sum(axis=-1, keepdims=True)], axis=-1), -1, 2)
    empty = cols.sum(axis=-1) <= 0
    cols = np.where(empty[..., None], cols[:, :, -1:, :], cols)
    cum = np.cumsum(cols, axis=-1)
    total = cum[..., -1:]
    return np.where(total > 0, cum / np.where(total > 0, total, 1.0), 0.0)


def _pick(table: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The slot each row of cumulative shares (m, P) gives for u in [0, 1); -1 when the table is empty."""
    who = (u[:, None] > table).sum(axis=1)
    return np.where(table[:, -1] > 0, np.minimum(who, table.shape[1] - 1), -1)


def _backups(rosters: Rosters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each slot: the first and second players who take over when it leaves (-1: none), and
    the first one's share of the work (STARTERS, FIRST_BACKUP)."""
    n, _, P = rosters.player.shape
    first, second, share = np.full((n, 2, P), -1), np.full((n, 2, P), -1), np.ones((n, 2, P))
    usage = rosters.targets.sum(axis=-1) + rosters.carries.sum(axis=-1)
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


class Box:
    """Each player's box-score line in each simulated game. Pass on_play and on_try to
    engine.simulate; stats[name] then has shape (n, 2, P), slot by slot as in the Rosters."""

    def __init__(self, rosters: Rosters, rng: np.random.Generator, exit_rate: dict | None = None,
                 try_pass: float = TRY_PASS):
        self.rosters, self.rng, self.try_pass = rosters, rng, try_pass
        n, _, P = rosters.player.shape
        self.stats = {name: np.zeros((n, 2, P), dtype=np.float32) for name in STATS}
        self.passer = rosters.passer
        self.tgt = _cumulative(rosters.targets)
        self.run = _cumulative(rosters.carries)
        rate = np.zeros((n, 2, P))
        for position, r in (EXIT_RATE if exit_rate is None else exit_rate).items():
            rate[rosters.position == position] = r
        leaves = rng.random((n, 2, P)) < rate
        self.exit_at = np.where(leaves, rng.uniform(0.0, EXIT_PLAYS, (n, 2, P)), np.inf)
        self.team_plays = np.zeros((n, 2))
        self.first, self.second, self.first_share = _backups(rosters)

    def _add(self, name, games, side, slot, mask, value=1.0):
        mask = mask & (slot >= 0)
        v = value if np.isscalar(value) else np.asarray(value, dtype=np.float32)[mask]
        np.add.at(self.stats[name], (games[mask], side[mask], slot[mask]), v)

    def _choose(self, table, bucket, games, side):
        """A player for each play from the table of its bucket; one who has left the game is
        replaced by a backup, or drawn again when there is none."""
        who = _pick(table[games, side, bucket], self.rng.random(len(games)))
        for _ in range(4):
            on = who >= 0
            gone = np.zeros(len(who), dtype=bool)
            gone[on] = self.team_plays[games[on], side[on]] > self.exit_at[games[on], side[on], who[on]]
            if not gone.any():
                break
            g, s, w = games[gone], side[gone], who[gone]
            backup = np.where(self.rng.random(len(w)) < self.first_share[g, s, w], self.first[g, s, w],
                              self.second[g, s, w])
            again = _pick(table[g, s, bucket[gone]], self.rng.random(len(w)))
            who[gone] = np.where(backup >= 0, backup, again)
        return who

    def on_play(self, games, side, play):
        self.team_plays[games, side] += 1
        event = np.asarray(play["event"])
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
            air = np.nan_to_num(np.asarray(play["air_yards"], dtype=float)[t])
            depth = np.searchsorted(AIR_EDGES, air, side="left")
            receiver = self._choose(self.tgt, depth, games[t], side[t])
            g, s, c = games[t], side[t], complete[t]
            add("targets", g, s, receiver, np.ones(len(t), dtype=bool))
            add("receptions", g, s, receiver, c)
            add("rec_yards", g, s, receiver, c, yards[t])
            add("rec_td", g, s, receiver, c & scored[t])
            carrier[t[c]] = receiver[c]
        runs = event == RUN
        if runs.any():
            r = np.flatnonzero(runs)
            zone = (np.asarray(play["yl"])[r] <= 5).astype(int)
            carrier[r] = self._choose(self.run, zone, games[r], side[r])
        ran = runs | (event == SCRAMBLE)
        add("carries", games, side, carrier, ran)
        add("rush_yards", games, side, carrier, ran, yards)
        add("rush_td", games, side, carrier, ran & scored)
        add("fumbles_lost", games, side, carrier, np.asarray(play["fumble_lost"]) == 1)

    def on_try(self, games, side):
        """A two-point try that succeeded: a pass (the quarterback and a receiver picked over all
        depths) or a run (a carrier picked from the weights inside the 5)."""
        passed = self.rng.random(len(games)) < self.try_pass
        qb = self.passer[games, side]
        catcher = self._choose(self.tgt, np.full(len(games), N_AIR), games, side)
        runner = self._choose(self.run, np.ones(len(games), dtype=int), games, side)
        self._add("two_pt", games, side, qb, passed)
        self._add("two_pt", games, side, np.where(passed, catcher, runner), np.ones(len(games), dtype=bool))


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
