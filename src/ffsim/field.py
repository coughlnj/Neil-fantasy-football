"""Sample the lineups opponents enter, matched to projected ownership."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

# Fields already built in this process, keyed by everything that decides them (see
# _field_key). A weekly run builds the same fields for every simulator and for grading;
# with a fixed seed each rebuild gives the identical lineups, so they are built once.
_FIELD_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_FIELD_CACHE_LIMIT = 24

# How entrants pair players, as multipliers on a player's chance of being picked once the other
# is in the lineup (1 = no effect). The opponent field's draw (_draw_built) uses all but
# third_pass_catcher; our own candidate search (planned stack types) the first five.
# - player_facing_dst: a running back or pass catcher facing the lineup's defense;
# - rb_with_own_dst, rb_with_qb, rb_facing_qb: a running back with his defense, his quarterback,
#   or facing the quarterback;
# - third_pass_catcher: a third pass catcher in a planned double stack;
# - dst_with_qb, catcher_with_own_dst: the defense with its own quarterback, a pass catcher with
#   his own defense (a defense facing the quarterback is field.dst_vs_qb_penalty, or dst_vs_qb);
# - rb_with_own_catcher: a running back and a pass catcher of one team;
# - away from the quarterback's game (building around a second game): two pass catchers of one
#   team (catchers_one_team), pass catchers on both sides (catchers_facing), a running back
#   and a pass catcher on both sides (rb_facing_catcher), two running backs on both sides
#   (rbs_facing).
PAIRING = ("player_facing_dst", "rb_with_own_dst", "rb_with_qb", "rb_facing_qb", "third_pass_catcher",
           "dst_with_qb", "catcher_with_own_dst", "rb_with_own_catcher",
           "catchers_one_team", "catchers_facing", "rb_facing_catcher", "rbs_facing")


def _lean(weight: float) -> float:
    return float(np.log(max(weight, 1e-12)))


def _each_lineup(logw: np.ndarray, idx: np.ndarray, spread: np.ndarray | None, u: np.ndarray | None) -> np.ndarray:
    """Each lineup's log-weights for the players idx: the shared ones, moved along `spread` by the
    lineup's own draw u (the same for every lineup without a spread)."""
    w = logw[idx][None, :]
    return w if spread is None else w + u * spread[idx][None, :]


class LineupSampler:
    """Draws many DraftKings classic lineups at once, weighted per player.

    Lineups favour pass catchers who share a team with the quarterback (stacks), avoid a
    defense facing that quarterback (and, more mildly, any player facing their defense),
    lean toward running backs tied to the lineup's games, and must land inside a salary window.
    The opponent field also pairs the rest of the lineup as real entrants do (see PAIRING).
    """

    def __init__(self, players: pd.DataFrame, settings: dict, cfg: dict | None = None):
        self.cfg = cfg or settings["field"]
        self.cap = settings["site"]["salary_cap"]
        self.salary = players["salary"].to_numpy(float)
        teams = {t: i for i, t in enumerate(sorted(set(players["team"]) | set(players["opponent"])))}
        self.team = players["team"].map(teams).to_numpy()
        self.opp = players["opponent"].map(teams).to_numpy()
        pos = players["position"].to_numpy()
        self.idx = {p: np.flatnonzero(pos == p) for p in ("QB", "RB", "WR", "TE", "DST")}
        self.idx["catcher"] = np.flatnonzero(np.isin(pos, ["WR", "TE"]))
        # Target share of lineups by salary left unspent (None: no preference), and how
        # strongly the flex pick is drawn toward using up the cap while sampling.
        unspent = self.cfg.get("unspent_salary")
        self.unspent = np.array(unspent, dtype=float) if unspent else None
        self.fade = 150.0 if unspent else np.inf
        self.catcher = np.isin(pos, ["WR", "TE"])
        # Planned stack types, for samplers that set them (our own candidate search). The
        # opponent field instead uses stacking weights (see _draw) and plans none.
        if "stack_classes" in self.cfg:
            c = self.cfg["stack_classes"]
            self.class_target = np.array(
                [c["none"], c["single"], c["single_bringback"], c["double"], c["double_bringback"]], dtype=float
            )
        elif "stack_mix" in self.cfg:
            mix, bb = self.cfg["stack_mix"], self.cfg["bringback_rate"]
            self.class_target = np.array(
                [mix["none"], mix["single"] * (1 - bb), mix["single"] * bb, mix["double"] * (1 - bb), mix["double"] * bb]
            )
        else:
            self.class_target = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
        self.class_target = self.class_target / self.class_target.sum()
        self.flex_bonus = {p: np.log(self.cfg["flex_weight"][p]) for p in ("RB", "WR", "TE")}
        # How entrants build around games (see PAIRING).
        self.pairing = self.cfg.get("pairing") or {}
        self.pair_log = {k: _lean(self.pairing.get(k, 1.0)) for k in PAIRING}
        self.n_teams = len(teams)
        self.is_te = pos == "TE"

    def _draw(self, logw: np.ndarray, kind: np.ndarray, rng: np.random.Generator,
              stacking: dict | None = None, pairing: dict | None = None, spread: np.ndarray | None = None):
        """Draw one lineup per entry of `kind`. Returns the lineups, their salaries, a mask
        of the usable ones, and the salary of each lineup before its flex.

        With `stacking` (the opponent field), stacks are not planned: the lineup is built
        one pick at a time, each leaning toward or away from the players already in as real
        entrants do (see _draw_built; `pairing` overrides the configured pairing weights). How
        often lineups end up single- or double-stacked, with or without a bring-back, then
        follows from the slate: cheap, popular teammates get doubled up, a lone expensive one
        does not. `kind` only sets the batch size in that case.

        Without it, `kind` is the stack type to aim for (0 none, 1 single, 2 single +
        bring-back, 3 double, 4 double + bring-back) and the mask keeps the lineups that
        came out as aimed.

        `spread` (per player) gives each lineup weights of its own: the log-weights plus
        spread times a standard normal draw for the lineup (entrants who chase what the
        spread measures harder, or less hard, than their group does)."""
        if stacking is not None:
            return self._draw_built(logw, len(kind), rng, stacking, pairing, spread)
        batch = len(kind)
        u = None if spread is None else rng.standard_normal(batch)[:, None]

        def keys(position: str) -> np.ndarray:
            idx = self.idx[position]
            return _each_lineup(logw, idx, spread, u) + rng.gumbel(size=(batch, len(idx)))

        qb = self.idx["QB"][keys("QB").argmax(axis=1)]
        q_team, q_opp = self.team[qb][:, None], self.opp[qb][:, None]
        c_idx = self.idx["catcher"]
        mate = self.team[c_idx][None, :] == q_team
        foe = self.team[c_idx][None, :] == q_opp
        adjust = np.zeros((batch, len(logw)))
        # Chosen pass catchers are forced in; others are shut out where the type calls
        # for it (no teammates, exactly one teammate, no opposing catcher).
        base = _each_lineup(logw, c_idx, spread, u) + rng.gumbel(size=(batch, len(c_idx)))
        mate_order = np.argsort(-np.where(mate, base, -np.inf), axis=1)[:, :2]
        foe_pick = np.where(foe, base, -np.inf).argmax(axis=1)[:, None]
        block = (mate & (kind <= 2)[:, None]) | (foe & np.isin(kind, [1, 3])[:, None])
        adjust[:, c_idx] = np.where(block, -np.inf, 0.0)
        force = lambda who, col: adjust.__setitem__((np.flatnonzero(who), c_idx[col[who]]), 1e6)
        force(kind >= 1, mate_order[:, 0])
        force(kind >= 3, mate_order[:, 1])
        force(np.isin(kind, [2, 4]), foe_pick[:, 0])

        # Defense first, so the flex can be chosen to fit the salary that is left.
        dst_idx = self.idx["DST"]
        penalty = np.log(max(self.cfg["dst_vs_qb_penalty"], 1e-12))
        k = keys("DST") + np.where(self.opp[dst_idx][None, :] == q_team, penalty, 0.0)
        dst = dst_idx[k.argmax(axis=1)]

        # Players built around the games already chosen: away from those facing the
        # defense; running backs toward the defense's team and the quarterback's game;
        # in a double stack, a third pass catcher from the quarterback's team.
        skill = np.concatenate([self.idx[p] for p in ("RB", "WR", "TE")])
        d_team = self.team[dst][:, None]
        pl = self.pair_log
        adjust[:, skill] += np.where(self.opp[skill][None, :] == d_team, pl["player_facing_dst"], 0.0)
        rb = self.idx["RB"]
        rb_team = self.team[rb][None, :]
        adjust[:, rb] += (np.where(rb_team == d_team, pl["rb_with_own_dst"], 0.0)
                                      + np.where(rb_team == q_team, pl["rb_with_qb"], 0.0)
                                      + np.where(rb_team == q_opp, pl["rb_facing_qb"], 0.0))
        adjust[:, c_idx] += np.where(mate & (kind >= 3)[:, None], pl["third_pass_catcher"], 0.0)

        picks, pools = [qb[:, None]], []
        for position, count in (("RB", 2), ("WR", 3), ("TE", 1)):
            idx = self.idx[position]
            k = keys(position) + adjust[:, idx]
            order = np.argsort(-k, axis=1)[:, :count]
            picks.append(idx[order])
            np.put_along_axis(k, order, -np.inf, axis=1)
            pools.append((idx, k + self.flex_bonus[position]))
        core = np.concatenate(picks + [dst[:, None]], axis=1)
        base = self.salary[core].sum(axis=1)

        # The flex takes whoever fits: players who would break the cap are out, and the
        # more salary a player would leave unspent the less likely he is.
        flex_idx = np.concatenate([idx for idx, _ in pools])
        k = np.concatenate([key for _, key in pools], axis=1)
        left = self.cap - base[:, None] - self.salary[flex_idx][None, :]
        fill = 0.0 if np.isinf(self.fade) else -left / self.fade
        k = np.where(left >= 0, k + fill, -np.inf)
        choice = k.argmax(axis=1)
        fits = np.isfinite(k[np.arange(batch), choice])
        lineups = np.concatenate([core[:, :-1], flex_idx[choice][:, None], core[:, -1:]], axis=1)

        catcher = self.catcher[lineups]
        mates = (catcher & (self.team[lineups] == q_team)).sum(axis=1)
        bring = (catcher & (self.team[lineups] == q_opp)).any(axis=1)
        got = np.where(mates == 0, 0, 2 * np.minimum(mates, 2) - 1 + bring)
        return lineups, self.salary[lineups].sum(axis=1), fits & (got == kind), base

    def _draw_built(self, logw: np.ndarray, batch: int, rng: np.random.Generator, stacking: dict,
                    pairing: dict | None = None, spread: np.ndarray | None = None):
        """The opponent field's lineups (see _draw), built one pick at a time: the quarterback
        and his favourite pass catcher, the defense, the pass catchers (the favourite's position
        first), the running backs and the flex. Every player keeps one random draw for the
        whole lineup, and each pick leans toward or away from the players already in:

        - stacking: the favourite gets first_teammate, the quarterback's other pass catchers
          more_teammates, and every one left third_teammate once two are in. Once the lineup
          holds one of them, the opposing pass catchers get opponent (the bring-back), and
          opponent_more once one of them is in too. A missing third_teammate or opponent_more
          stays at more_teammates or opponent.
        - pairing: the weights of PAIRING (the field's own, with `pairing` over them), and
          dst_vs_qb on the defense (field.dst_vs_qb_penalty unless given).

        With every weight at 1, each position takes the players with its best keys, as when
        each position was drawn at once. `spread` is as in _draw."""
        given = {**self.pairing, **(pairing or {})}
        pl = {k: _lean(given.get(k, 1.0)) for k in PAIRING}
        dst_vs_qb = _lean(given.get("dst_vs_qb", self.cfg["dst_vs_qb_penalty"]))
        first, more = _lean(stacking["first_teammate"]), _lean(stacking["more_teammates"])
        third = _lean(stacking.get("third_teammate", stacking["more_teammates"]))
        opp_one = _lean(stacking["opponent"])
        opp_more = _lean(stacking.get("opponent_more", stacking["opponent"]))
        u = None if spread is None else rng.standard_normal(batch)[:, None]

        def keys(position: str) -> np.ndarray:
            idx = self.idx[position]
            return _each_lineup(logw, idx, spread, u) + rng.gumbel(size=(batch, len(idx)))

        qb = self.idx["QB"][keys("QB").argmax(axis=1)]
        q_team, q_opp = self.team[qb], self.opp[qb]
        # Each entrant has a favourite among the quarterback's pass catchers (drawn by the
        # usual weights).
        c_idx = self.idx["catcher"]
        mate = self.team[c_idx][None, :] == q_team[:, None]
        fancy = np.where(mate, _each_lineup(logw, c_idx, spread, u) + rng.gumbel(size=(batch, len(c_idx))), -np.inf)
        favourite = np.where(mate.any(axis=1), c_idx[fancy.argmax(axis=1)], -1)
        dst_idx = self.idx["DST"]
        k = (keys("DST") + np.where(self.opp[dst_idx][None, :] == q_team[:, None], dst_vs_qb, 0.0)
             + np.where(self.team[dst_idx][None, :] == q_team[:, None], pl["dst_with_qb"], 0.0))
        dst = dst_idx[k.argmax(axis=1)]
        d_team = self.team[dst][:, None]

        # Each player's key before the other picks: his weight and draw, and how he sits with
        # the quarterback and the defense.
        start = {}
        for position in ("RB", "WR", "TE"):
            idx = self.idx[position]
            team = self.team[idx][None, :]
            k = keys(position) + np.where(self.opp[idx][None, :] == d_team, pl["player_facing_dst"], 0.0)
            if position == "RB":
                k += (np.where(team == d_team, pl["rb_with_own_dst"], 0.0)
                      + np.where(team == q_team[:, None], pl["rb_with_qb"], 0.0)
                      + np.where(team == q_opp[:, None], pl["rb_facing_qb"], 0.0))
            else:
                k += np.where(team == d_team, pl["catcher_with_own_dst"], 0.0)
            start[position] = k

        def build(rows: np.ndarray, order: list[str]):
            n, r = len(rows), np.arange(len(rows))
            qt, qo = q_team[rows], q_opp[rows]
            # Leans on each team's running backs and pass catchers from the players in so far.
            lean = {"RB": np.zeros((n, self.n_teams)), "catcher": np.zeros((n, self.n_teams))}
            mates, foes = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
            taken = {p: np.zeros((n, len(self.idx[p])), dtype=bool) for p in ("RB", "WR", "TE")}
            side = {}
            for p in ("WR", "TE"):
                team = self.team[self.idx[p]][None, :]
                side[p] = (team == qt[:, None], team == qo[:, None], self.idx[p][None, :] == favourite[rows][:, None])

            def current(p: str) -> np.ndarray:
                k = start[p][rows] + lean["RB" if p == "RB" else "catcher"][:, self.team[self.idx[p]]]
                if p != "RB":
                    own, other, fav = side[p]
                    k = k + np.where(own, np.where(mates[:, None] >= 2, third, np.where(fav, first, more)), 0.0)
                    bring = np.where(foes >= 1, opp_more, opp_one) * (mates >= 1)
                    k = k + np.where(other, bring[:, None], 0.0)
                return np.where(taken[p], -np.inf, k)

            picks = []
            for p in order:
                col = current(p).argmax(axis=1)
                taken[p][r, col] = True
                player = self.idx[p][col]
                picks.append(player)
                t, o = self.team[player], self.opp[player]
                apart = (t != qt) & (t != qo)          # away from the quarterback's game
                if p == "RB":
                    lean["catcher"][r, t] += pl["rb_with_own_catcher"]
                    lean["catcher"][r, o] += np.where(apart, pl["rb_facing_catcher"], 0.0)
                    lean["RB"][r, o] += np.where(apart, pl["rbs_facing"], 0.0)
                else:
                    mates += t == qt
                    foes += t == qo
                    lean["RB"][r, t] += pl["rb_with_own_catcher"]
                    lean["RB"][r, o] += np.where(apart, pl["rb_facing_catcher"], 0.0)
                    lean["catcher"][r, t] += np.where(apart, pl["catchers_one_team"], 0.0)
                    lean["catcher"][r, o] += np.where(apart, pl["catchers_facing"], 0.0)
            core = np.stack([qb[rows], *picks, dst[rows]], axis=1)
            base = self.salary[core].sum(axis=1)

            # The flex takes whoever fits: players who would break the cap are out, and the
            # more salary a player would leave unspent the less likely he is.
            flex_idx = np.concatenate([self.idx[p] for p in ("RB", "WR", "TE")])
            k = np.concatenate([current(p) + self.flex_bonus[p] for p in ("RB", "WR", "TE")], axis=1)
            left = self.cap - base[:, None] - self.salary[flex_idx][None, :]
            fill = 0.0 if np.isinf(self.fade) else -left / self.fade
            k = np.where(left >= 0, k + fill, -np.inf)
            choice = k.argmax(axis=1)
            fits = np.isfinite(k[r, choice])
            return np.concatenate([core[:, :-1], flex_idx[choice][:, None], core[:, -1:]], axis=1), fits, base

        lineups, fits, base = np.zeros((batch, 9), dtype=int), np.zeros(batch, dtype=bool), np.zeros(batch)
        te_first = (favourite >= 0) & self.is_te[np.maximum(favourite, 0)]
        for rows, order in ((np.flatnonzero(~te_first), ["WR", "WR", "WR", "TE"]),
                            (np.flatnonzero(te_first), ["TE", "WR", "WR", "WR"])):
            if len(rows):
                lineups[rows], fits[rows], base[rows] = build(rows, order + ["RB", "RB"])
        return lineups, self.salary[lineups].sum(axis=1), fits, base

    def salary_tilt(self, logw: np.ndarray, rng: np.random.Generator, classes: np.ndarray | None = None,
                    around: float | None = None, stacking: dict | None = None,
                    pairing: dict | None = None, spread: np.ndarray | None = None) -> np.ndarray:
        """Lean the weights toward cheaper or dearer players so that, before the flex is
        chosen, a typical lineup has about one typical flex salary left. Returns the weights;
        the lean found is kept in self.last_tilt. `around` (a previous lean) narrows the search.
        `classes`, `stacking`, `pairing` and `spread` are as in sample()."""
        flex = np.concatenate([self.idx[p] for p in ("RB", "WR", "TE")])
        weight = np.exp(logw[flex] - logw[flex].max())
        room = float((weight * self.salary[flex]).sum() / weight.sum())
        if not np.isinf(self.fade):
            room += self.fade
        lo, hi = -3.0, 3.0  # change in log-weight per $1,000 of salary
        steps = 9
        if around is not None:      # weights moved only a little since the last search
            lo, hi, steps = max(around - 0.4, -3.0), min(around + 0.4, 3.0), 5
        for _ in range(steps):
            mid = (lo + hi) / 2
            if stacking is not None:
                kind = np.zeros(4000, dtype=int)
            else:
                kind = rng.choice(5, size=4000, p=self.class_target if classes is None else classes)
            base = self._draw(logw + mid * self.salary / 1000, kind, rng, stacking, pairing, spread)[3]
            lo, hi = (mid, hi) if np.median(base) < self.cap - room else (lo, mid)
        self.last_tilt = (lo + hi) / 2
        return logw + self.last_tilt * self.salary / 1000

    def sample(
        self,
        logw: np.ndarray,
        n: int,
        rng: np.random.Generator,
        classes: np.ndarray | None = None,
        best_of: float = 1.0,
        value: np.ndarray | None = None,
        stacking: dict | None = None,
        pairing: dict | None = None,
        spread: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return n lineups as sorted player indices, shape (n, 9), with stack types in
        the given proportions (default: the configured ones). With `stacking` (see _draw)
        stack types are not set in advance and `classes` is ignored; `pairing` then
        overrides the configured pairing weights.

        best_of models how hard entrants optimise: each lineup is the highest-valued of
        that many draws (value is per player, e.g. projected points). 2.5 means half the
        lineups are the best of 2 and half the best of 3; 1 means no selection. `spread`
        gives each lineup weights of its own (see _draw)."""
        if stacking is not None:
            classes = np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # one pool: every usable lineup counts
        else:
            classes = self.class_target if classes is None else np.asarray(classes, dtype=float) / np.sum(classes)
        if value is None or best_of <= 1:
            best_of = 1.0
        draws = int(np.ceil(best_of))
        want = np.floor(classes * n).astype(int)
        want[np.argmax(classes)] += n - want.sum()
        need = want * draws
        found, empty = [[] for _ in range(5)], 0
        while need.sum() > 0 and empty < 40:
            kind = rng.choice(5, size=20000, p=need / need.sum())
            lineups, total, ok, _ = self._draw(logw, kind, rng, stacking, pairing, spread)
            ok &= (total <= self.cap) & (total >= self.cfg["min_salary"])
            if self.unspent is not None and ok.any():  # thin to the target spread of unspent salary
                band = np.searchsorted([100, 200, 500, 1000, 2000], self.cap - total, side="right")
                seen = np.bincount(band[ok], minlength=6) / ok.sum()
                keep = np.divide(self.unspent, seen, out=np.zeros(6), where=seen > 0)
                ok &= rng.random(len(kind)) < (keep / keep.max())[band]
            empty = 0 if ok.any() else empty + 1
            for c in np.flatnonzero(need):
                take = lineups[ok & (kind == c)][: need[c]]
                found[c].append(take)
                need[c] -= len(take)
        if need.sum() > 0:
            raise RuntimeError(
                "Could not build enough lineups inside the salary window. Check salaries and "
                "ownership, or lower field.min_salary."
            )
        chosen = []
        for c in np.flatnonzero(want):
            sets = np.concatenate(found[c]).reshape(want[c], draws, -1)
            if draws > 1:
                score = value[sets].sum(axis=2)
                fewer = rng.random(want[c]) >= best_of - (draws - 1)  # these get one draw fewer
                score[fewer, -1] = -np.inf
                sets = sets[np.arange(want[c]), score.argmax(axis=1)]
            else:
                sets = sets[:, 0]
            chosen.append(sets)
        out = np.sort(np.concatenate(chosen), axis=1)
        return out[rng.permutation(len(out))]


def target_ownership(players: pd.DataFrame, settings: dict) -> np.ndarray:
    """Ownership as fractions, rescaled so each position fills its roster slots."""
    own = players["ownership"].to_numpy(float)
    if np.isnan(own).all():
        raise ValueError("The projections have no ownership column, which the field needs.")
    own = np.nan_to_num(own, nan=0.0).clip(min=0.0) / 100.0
    pos = players["position"].to_numpy()
    for p in ("QB", "DST"):
        own[pos == p] /= own[pos == p].sum()
    flex = np.isin(pos, settings["site"]["flex_positions"])
    split = settings["field"].get("flex_split")
    if split:
        total = sum(split.values())
        for p in settings["site"]["flex_positions"]:
            own[pos == p] *= (settings["site"]["roster"][p] + split[p] / total) / own[pos == p].sum()
    own[flex] *= 7.0 / own[flex].sum()
    return own


def value_gap(players: pd.DataFrame, target: np.ndarray) -> np.ndarray:
    """Each player's projected points per $1,000 of salary, less his position's average (weighted
    by the target ownership): how much value an entrant chasing it sees in him."""
    pos = players["position"].to_numpy()
    salary = players["salary"].to_numpy(float)
    per_k = np.divide(players["mean"].to_numpy(float), salary / 1000, out=np.zeros(len(players)),
                      where=salary > 0)
    per_k = np.nan_to_num(per_k, nan=0.0)
    out = np.zeros(len(players))
    for p in np.unique(pos):
        m = pos == p
        w = target[m]
        out[m] = per_k[m] - ((w * per_k[m]).sum() / w.sum() if w.sum() > 0 else per_k[m].mean())
    return out


def entrant_groups(settings: dict) -> list[dict]:
    """The kinds of entrant in the field. Without field.groups, one group using the
    field-wide stacking weights."""
    cfg = settings["field"]
    groups = cfg.get("groups")
    if not groups:
        return [{"name": "everyone", "share": 1.0, "sharpness": 1.0, "best_of": 1.0, "stacking": cfg["stacking"]}]
    return groups


def _field_key(players: pd.DataFrame, settings: dict, n: int, seed: int) -> str:
    """Fingerprint of every input a field depends on: the whole player table (salaries,
    positions, teams, projections, ownership...), all settings, the size and the seed. The
    quarterbacks' and lead backs' links (qb_link, rb_link) are left out: only the default and
    hybrid simulators read them, and every simulator's slates of one projections file meet the
    same field."""
    players = players.drop(columns=["qb_link", "rb_link", "rb_catch_share"], errors="ignore")
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(players, index=True).to_numpy().tobytes())
    digest.update(",".join(map(str, players.columns)).encode())
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode())
    digest.update(f"{n}|{seed}".encode())
    return digest.hexdigest()


def sample_field_by_group(players: pd.DataFrame, settings: dict, n: int, seed: int | None = None):
    """Sample n opponent lineups. Returns (lineups, realised ownership fractions, group
    index of each lineup). With a seed, a field already built from identical inputs is
    reused (copies are returned, so callers cannot alter the stored one)."""
    if seed is None:
        return _sample_field_by_group(players, settings, n, seed)
    key = _field_key(players, settings, n, seed)
    if key not in _FIELD_CACHE:
        if len(_FIELD_CACHE) >= _FIELD_CACHE_LIMIT:
            _FIELD_CACHE.pop(next(iter(_FIELD_CACHE)))
        _FIELD_CACHE[key] = _sample_field_by_group(players, settings, n, seed)
    return tuple(part.copy() for part in _FIELD_CACHE[key])


def _sample_field_by_group(players: pd.DataFrame, settings: dict, n: int, seed: int | None = None):
    rng = np.random.default_rng(seed)
    sampler = LineupSampler(players, settings)
    target = target_ownership(players, settings)
    groups = entrant_groups(settings)
    shares = np.array([g["share"] for g in groups], dtype=float)
    shares = shares / shares.sum()
    value = players["mean"].to_numpy(float) if "mean" in players.columns else None
    wanted_unspent = sampler.unspent.copy() if sampler.unspent is not None else None
    active = target > 0
    logw = np.where(active, np.log(np.where(active, target, 1.0)), -np.inf)
    cfg = settings["field"]
    pos = players["position"].to_numpy()
    # Each group leans from the field's ownership: toward value (points per $1,000), and along a
    # taste for some players over others that the kinds of entrant share in opposite directions.
    # The taste is unknown before the contest, so each field draws its own. Within a group, some
    # entrants chase value harder than others: each lineup's value lean is the group's plus
    # value_spread times a draw of its own.
    value_lean = value_gap(players, target)
    taste = rng.standard_normal(len(players)) if any(g.get("random_lean") for g in groups) else 0.0
    leans = [g.get("value_lean", 0.0) * value_lean + g.get("random_lean", 0.0) * taste for g in groups]
    spreads = [g["value_spread"] * value_lean if g.get("value_spread") else None for g in groups]

    tilts: dict[int, float] = {}       # each group's salary lean from the previous round, to start from

    def draw(weights: np.ndarray, count: int):
        sizes = np.floor(shares * count).astype(int)
        sizes[np.argmax(shares)] += count - sizes.sum()
        parts, labels = [], []
        for number, (group, size) in enumerate(zip(groups, sizes)):
            if size == 0:
                continue
            stacking = group.get("stacking")
            classes = None
            if stacking is None:
                classes = np.asarray(group["stack_classes"], dtype=float)
                classes = classes / classes.sum()
            # Sharpness below 1 flattens the weights: more off-the-board picks.
            own = np.where(active, weights * group.get("sharpness", 1.0) + leans[number], -np.inf)
            pairing = group.get("pairing")
            tilted = sampler.salary_tilt(own, rng, classes, tilts.get(number), stacking, pairing, spreads[number])
            tilts[number] = sampler.last_tilt
            parts.append(sampler.sample(tilted, size, rng, classes, group.get("best_of", 1.0), value, stacking,
                                        pairing, spreads[number]))
            labels.append(np.full(size, number))
        order = rng.permutation(count)
        return np.concatenate(parts)[order], np.concatenate(labels)[order]

    start = logw.copy()
    best = (logw.copy(), dict(sampler.flex_bonus), None if wanted_unspent is None else sampler.unspent.copy())
    best_gap = np.inf
    # Nudge the weights until sampled ownership matches the target. Adjustments are
    # capped, and the best round is kept, so targets that cannot all be met at once
    # (given salaries) settle on the closest achievable field instead of running away.
    for _ in range(cfg["calibration_rounds"]):
        try:
            trial, _ = draw(logw, cfg["calibration_lineups"])
        except RuntimeError:
            break
        seen = np.bincount(trial.ravel(), minlength=len(players)) / len(trial)
        gap = np.abs(seen - target).max()
        if gap < best_gap:
            best = (logw.copy(), dict(sampler.flex_bonus), None if wanted_unspent is None else sampler.unspent.copy())
            best_gap = gap
        if wanted_unspent is not None:  # selection shifts salary use; steer it back
            band = np.searchsorted([100, 200, 500, 1000, 2000], sampler.cap - sampler.salary[trial].sum(axis=1), side="right")
            got = np.maximum(np.bincount(band, minlength=6) / len(trial), 1e-4)
            sampler.unspent = sampler.unspent * (np.maximum(wanted_unspent, 1e-4) / got) ** 0.7
            sampler.unspent = sampler.unspent / sampler.unspent.sum()
        for p, slots in settings["site"]["roster"].items():
            if p in sampler.flex_bonus:
                want, have = target[pos == p].sum() - slots, seen[pos == p].sum() - slots
                sampler.flex_bonus[p] += 0.8 * np.clip(np.log(max(want, 0.005) / max(have, 0.005)), -2.0, 2.0)
        step = np.log(target[active]) - np.log(np.maximum(seen[active], 0.2 / len(trial)))
        logw[active] = np.clip(logw[active] + 0.8 * np.clip(step, -2.0, 2.0), start[active] - 3.0, start[active] + 3.0)
    logw, sampler.flex_bonus, unspent = best
    if unspent is not None:
        sampler.unspent = unspent
    lineups, labels = draw(logw, n)
    realised = np.bincount(lineups.ravel(), minlength=len(players)) / len(lineups)
    return lineups, realised, labels


def sample_field(players: pd.DataFrame, settings: dict, n: int, seed: int | None = None):
    """Sample n opponent lineups. Returns (lineups, realised ownership fractions)."""
    lineups, realised, _ = sample_field_by_group(players, settings, n, seed)
    return lineups, realised


# The players whose ownership moves with their side of a game when the field splits its attention
# between the two sides (ownership_error.game_split_sd); running backs miss on their own.
SPLIT_POSITIONS = ("QB", "WR", "TE", "DST")


def game_sides(players: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each player's game (0, 1, ... in order of the games' teams; -1 when the team or the
    opponent isn't known) and side of it (1 for the team whose code sorts first, else -1)."""
    n = len(players)
    if "team" not in players or "opponent" not in players:
        return np.full(n, -1), np.zeros(n)
    keys = [tuple(sorted((t, o))) if isinstance(t, str) and isinstance(o, str) else None
            for t, o in zip(players["team"], players["opponent"])]
    index = {k: i for i, k in enumerate(sorted({k for k in keys if k}))}
    game = np.array([index[k] if k else -1 for k in keys], dtype=int)
    side = np.array([(1.0 if t == k[0] else -1.0) if k else 0.0 for k, t in zip(keys, players["team"])])
    return game, side


def shaken_ownership(players: pd.DataFrame, settings: dict, rng: np.random.Generator) -> np.ndarray:
    """One plausible version of the real ownership (percent): each player's projected
    figure moved by a random miss of the size the provider typically makes, with each
    position's total kept the same. With `game_split_sd`, the two sides of each game also
    split the field's attention, as real misses do: one side's players of `split_positions`
    move up by a draw of the game's own and the other side's down by as much."""
    error = settings["field"]["ownership_error"]
    own = players["ownership"].fillna(0.0).to_numpy(float)
    at = np.log(np.clip(own, error["at_pct"][0], error["at_pct"][-1]))
    sd = np.interp(at, np.log(error["at_pct"]), error["log_sd"])
    shift = sd * rng.standard_normal(len(own))
    split = float(error.get("game_split_sd") or 0.0)
    if split > 0:
        game, side = game_sides(players)
        moves = np.isin(players["position"].to_numpy(), error.get("split_positions", SPLIT_POSITIONS)) & (game >= 0)
        draw = split * rng.standard_normal(game.max() + 1 if len(game) else 0)
        shift = shift + np.where(moves, side * draw[np.maximum(game, 0)] if len(draw) else 0.0, 0.0)
    out = own * np.exp(shift)
    pos = players["position"].to_numpy()
    for p in np.unique(pos):
        on = pos == p
        if out[on].sum() > 0:
            out[on] *= own[on].sum() / out[on].sum()
    return np.minimum(out, 100.0)


def sample_field_scenarios(players: pd.DataFrame, settings: dict, n: int, seed: int | None = None, log=lambda m: None,
                           cache_dir: str | None = None):
    """Opponent fields for grading: one per ownership scenario (a single field from the
    projected ownership when scenarios are switched off). With a seed and `cache_dir`, the
    fields are kept on disk, keyed by every input they depend on, and reused by later
    commands on the same slate (building them takes several minutes). Large fields are
    built side by side in separate processes, with the same results."""
    return FieldScenarios(players, settings, n, seed, cache_dir).fields(log)


# Lineups drawn from the projected-ownership field to measure how far the shaken-ownership
# fields lift every ROI (see roi.calibration_lineups), and the seed offset they use.
CALIBRATION_LINEUPS = 1500
CALIBRATION_SEED = 5003
_CALIBRATION_PARTS = ("lineups", "realised", "groups")      # what sample_field_by_group returns
# Below this many lineups in all, fields are quicker to build here than to start processes for.
PARALLEL_MIN_LINEUPS = 20_000


class FieldScenarios:
    """The grading fields of sample_field_scenarios, started now and collected with
    fields(). Large ones are built in other processes (one per field, as many at once as
    there are processor cores) while this one carries on, for example sampling the main
    field and searching for candidates. With `calibration`, the calibration lineups (see
    roi.calibration_lineups) are built alongside, kept in this process's cache and stored
    with the fields. Every field comes out exactly as it would built here, one after another."""

    def __init__(self, players: pd.DataFrame, settings: dict, n: int, seed: int | None = None,
                 cache_dir: str | None = None, calibration: bool = False, workers: int | None = None):
        self.players, self.settings, self.n, self.seed = players, settings, n, seed
        self.path, self.stored, self.stored_calibration = None, None, False
        count = int(settings["field"].get("ownership_scenarios", 1) or 1)
        self.single = count <= 1 or players["ownership"].isna().all()
        calibration_job = None
        if calibration and not self.single and seed is not None:
            calibration_job = (players, settings, CALIBRATION_LINEUPS, seed + CALIBRATION_SEED)
        if cache_dir and seed is not None:
            self.path = os.path.join(cache_dir, f"fields_{_field_key(players, settings, n, seed)[:24]}.npz")
            if os.path.exists(self.path):
                with np.load(self.path) as stored:
                    names = sorted((f for f in stored.files if f.startswith("field_")), key=lambda f: int(f.split("_")[1]))
                    self.stored = [stored[f] for f in names]
                    # The calibration lineups are kept in the same file (building them takes a minute or more).
                    if calibration_job is not None and all(f"calibration_{p}" in stored.files for p in _CALIBRATION_PARTS):
                        _remember(calibration_job, tuple(stored[f"calibration_{p}"] for p in _CALIBRATION_PARTS))
                        self.stored_calibration = True
        jobs = []
        if self.stored is None and not self.single:
            # The ownership versions are drawn here, in order, so each field gets the same one
            # it would get built here.
            rng = np.random.default_rng(None if seed is None else seed + 7919)
            for k in range(count):
                version = players.assign(ownership=shaken_ownership(players, settings, rng))
                jobs.append((version, settings, n, None if seed is None else seed + 101 * (k + 1)))
        self.grading = len(jobs)
        self.calibration_job = calibration_job
        if calibration_job is not None and _field_key(*calibration_job) not in _FIELD_CACHE:
            jobs.append(calibration_job)
        # Fields already in this process's cache need no building.
        self.jobs = [job for job in jobs if job[3] is None or _field_key(*job) not in _FIELD_CACHE]
        workers = min(len(self.jobs), workers or os.cpu_count() or 1)
        big = sum(job[2] for job in self.jobs) >= PARALLEL_MIN_LINEUPS
        self.pool = _process_pool(workers) if big and workers > 1 else None
        self.futures = [self.pool.submit(_sample_field_by_group, *job) for job in self.jobs] if self.pool else None
        self.all_jobs = jobs

    def fields(self, log=lambda m: None) -> list[np.ndarray]:
        """Wait for the fields and return the grading ones."""
        built = {}
        if self.pool is not None:
            try:
                for job, future in zip(self.jobs, self.futures):
                    built[id(job)] = future.result()
            finally:
                self.pool.shutdown()
                self.pool = None
            for job in self.jobs:
                _remember(job, built[id(job)])
        grading = []
        for k, job in enumerate(self.all_jobs):
            if id(job) in built and job[3] is None:       # no seed, so not in the cache: use it as built
                lineups = built[id(job)][0]
            else:                                         # from the cache, or built here now
                lineups = sample_field_by_group(*job)[0]
            if k < self.grading:
                grading.append(lineups)
                log(f"Ownership scenario {k + 1} of {self.grading}: opponent field sampled.")
        if self.stored is not None:
            log(f"Opponent fields reused from {self.path}.")
            if self.calibration_job is not None and not self.stored_calibration:
                self._save(self.stored)       # a file from before calibration lineups were kept: add them
            return self.stored
        fields = [sample_field(self.players, self.settings, self.n, self.seed)[0]] if self.single else grading
        if self.path:
            self._save(fields)
        return fields

    def _save(self, fields: list[np.ndarray]) -> None:
        """Keep the fields on disk (as small integers), with the calibration lineups when asked for."""
        small = np.int16 if len(self.players) < 32000 else np.int32
        parts = {f"field_{k}": f.astype(small) for k, f in enumerate(fields)}
        if self.calibration_job is not None:
            lineups, realised, groups = sample_field_by_group(*self.calibration_job)    # from this process's cache
            parts.update(calibration_lineups=lineups, calibration_realised=realised, calibration_groups=groups)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        np.savez_compressed(self.path + ".part.npz", **parts)
        os.replace(self.path + ".part.npz", self.path)

    def cancel(self) -> None:
        """Stop building, without waiting for fields in progress (after an error)."""
        if self.pool is None:
            return
        for process in list((getattr(self.pool, "_processes", None) or {}).values()):
            process.terminate()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.pool = None


def _process_pool(workers: int):
    """Worker processes started fresh (not copied from this one), which works the same on
    Linux, macOS and Windows and is safe while this process runs threads."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def _remember(job: tuple, value: tuple) -> None:
    """Keep a field built in another process in this process's cache (see sample_field_by_group)."""
    players, settings, n, seed = job
    if seed is None:
        return
    key = _field_key(players, settings, n, seed)
    if key not in _FIELD_CACHE and len(_FIELD_CACHE) >= _FIELD_CACHE_LIMIT:
        _FIELD_CACHE.pop(next(iter(_FIELD_CACHE)))
    _FIELD_CACHE[key] = value


def field_report(lineups: np.ndarray, players: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Describe how a set of lineups is built, so it can be compared with real contests."""
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))
    salary = players["salary"].to_numpy(float)[lineups].sum(axis=1)
    l_pos, l_team = pos[lineups], team[lineups]
    is_qb = l_pos == "QB"
    qb_team = l_team[is_qb][:, None]
    qb_opp = opp[lineups][is_qb][:, None]
    catcher = np.isin(l_pos, ["WR", "TE"])
    mates = (catcher & (l_team == qb_team)).sum(axis=1)
    bring_back = (catcher & (l_team == qb_opp)).any(axis=1)
    dst_faces_qb = ((l_pos == "DST") & (opp[lineups] == qb_team)).any(axis=1)
    flex = {p: ((l_pos == p).sum(axis=1) > n).mean() for p, n in (("RB", 2), ("WR", 3), ("TE", 1))}
    _, counts = np.unique(lineups, axis=0, return_counts=True)
    pct = lambda x: round(100 * float(np.mean(x)), 1)
    rows = [
        ("QB with no pass catcher", pct(mates == 0), "%"),
        ("QB with exactly 1 pass catcher", pct(mates == 1), "%"),
        ("QB with 2 or more pass catchers", pct(mates >= 2), "%"),
        ("Stacks that add an opposing pass catcher", pct(bring_back[mates >= 1]), "%"),
        ("Defense facing its own QB", pct(dst_faces_qb), "%"),
        ("Flex is a RB", pct(flex["RB"]), "%"),
        ("Flex is a WR", pct(flex["WR"]), "%"),
        ("Flex is a TE", pct(flex["TE"]), "%"),
        ("Median salary used", float(np.median(salary)), "$"),
        ("Average salary left unspent", round(float(settings["site"]["salary_cap"] - salary.mean()), 0), "$"),
        ("Lineups using $49,500 or more", pct(salary >= settings["site"]["salary_cap"] - 500), "%"),
        ("Lineups that duplicate another in this sample", pct(np.repeat(counts, counts) > 1), "%"),
    ]
    if "mean" in players.columns:
        totals = players["mean"].to_numpy(float)[lineups].sum(axis=1)
        rows.append(("Average projected lineup total", round(float(totals.mean()), 1), "pts"))
        rows.append(("Spread (sd) of projected lineup totals", round(float(totals.std()), 2), "pts"))
    return pd.DataFrame(rows, columns=["measure", "value", "unit"])
