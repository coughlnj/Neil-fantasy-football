"""Attach players to simulated games: who throws, who is targeted, who carries, and
what that is worth in DraftKings points.

Each team's split of targets and carries starts from what its players have done this
season (recent games counting most) and is then adjusted until the simulated averages
line up with the projections supplied for the slate, so injuries and role changes the
projections know about carry through.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import models as M
from .engine import simulate_game

AIR_EDGES = [2, 12]              # targets: behind or near the line, intermediate, deep
N_AIR = 3
N_ZONE = 2                       # carries: outside the 5, inside the 5
PLAYER_STATS = ["pass_yards", "pass_td", "interceptions", "rush_yards", "rush_td", "receptions", "rec_yards", "rec_td",
                "fumbles_lost", "targets", "carries"]
TEAM_ALIASES = {"LA": "LAR", "WSH": "WAS", "JAC": "JAX"}
# Starting weights for a player with no history, per game: targets by depth, carries by zone.
# Regular starters per position; a starter who leaves a game is replaced by the next player below them.
STARTERS = {"WR": 3, "TE": 1, "RB": 1}
# Share of a departing starter's work that goes to his first backup, the rest to the next one
# down. In real games (2019-2025) a lead running back who left early lost about 10.7 touches:
# the second back gained 5.1 and the backs below him 2.9 (64% / 36%). A lead pass catcher's
# targets went to the backups as a group (see Matchup.simulate), so they go to one player.
FIRST_BACKUP = {"RB": 0.64}
DEFAULT_USAGE = {"WR": ([0.3, 1.5, 1.0], [0.05, 0.0]), "TE": ([0.4, 1.2, 0.4], [0.0, 0.0]),
                 "RB": ([1.2, 0.4, 0.05], [5.0, 0.6]), "QB": ([0.0, 0.0, 0.0], [1.5, 0.2])}


SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def player_key(name: str) -> str:
    """First initial and surname, so 'Jaxon Smith-Njigba' and 'J.Smith-Njigba' agree,
    as do 'Kenneth Walker III' and 'K.Walker', and 'C.J. Stroud' and 'C.Stroud'."""
    name = str(name).lower().replace(".", ". ").replace("-", "")
    parts = [re.sub(r"[^a-z]", "", part) for part in name.split()]
    parts = [part for part in parts if part and part not in SUFFIXES]
    if len(parts) < 2:
        return "".join(parts)
    rest = [part for part in parts[1:] if len(part) > 1] or parts[1:]      # drop middle initials
    return parts[0][0] + "." + "".join(rest)


def usage_history(plays: pd.DataFrame, season: int | None = None, half_life: float = 4.0) -> pd.DataFrame:
    """Per-game target and carry weights for every player, by team, from one season.
    A game `half_life` games back counts half as much as the latest one.

    Columns: team, id (the NFL player ID), key, name, t0..t2 (targets by depth), r0, r1
    (carries by zone), dropbacks."""
    season = int(plays["season"].max()) if season is None else season
    p = plays[(plays["season"] == season) & plays["kind"].isin(["dropback", "rush"]) & plays["down"].between(1, 4)].copy()
    p["team"] = p["posteam"].replace(TEAM_ALIASES)
    order = p.groupby("team")["game_id"].transform(lambda g: pd.factorize(g)[0])
    games_played = order.groupby(p["team"]).transform("max") + 1
    p["w"] = 0.5 ** ((games_played - 1 - order) / half_life)
    total = p.drop_duplicates(["team", "game_id"]).groupby("team")["w"].sum()

    # Players are identified by their NFL player ID; plays without one fall back to the name.
    for role in ("receiver", "rusher", "passer"):
        ids = p[f"{role}_player_id"] if f"{role}_player_id" in p else pd.Series(np.nan, index=p.index, dtype=object)
        p[f"{role}_who"] = ids.fillna("name:" + p[f"{role}_player_name"].astype(str))
    target = (p["pass_attempt"] == 1) & (p["sack"] != 1) & (p["qb_scramble"] != 1) & p["receiver_player_name"].notna()
    carry = (p["kind"] == "rush") & p["rusher_player_name"].notna()
    air = np.searchsorted(AIR_EDGES, p["air_yards"].fillna(0).to_numpy(), side="left")
    zone = (p["yardline_100"] <= 5).to_numpy(int)
    rows, names = [], []
    for mask, role, bucket, label in ((target, "receiver", air, "t"), (carry, "rusher", zone, "r")):
        part = p[mask].assign(bucket=bucket[mask.to_numpy()], id=p.loc[mask, f"{role}_who"])
        rows.append(part.groupby(["team", "id", "bucket"])["w"].sum().unstack(fill_value=0.0).add_prefix(label))
        names.append(part[["id", f"{role}_player_name"]].set_axis(["id", "name"], axis=1))
    passer = p[(p["kind"] == "dropback") & p["passer_player_name"].notna()].assign(id=lambda d: d["passer_who"])
    rows.append(passer.groupby(["team", "id"])["w"].sum().rename("dropbacks").to_frame())
    names.append(passer[["id", "passer_player_name"]].set_axis(["id", "name"], axis=1))
    usage = pd.concat(rows, axis=1).fillna(0.0)
    for col in [f"t{i}" for i in range(N_AIR)] + [f"r{i}" for i in range(N_ZONE)] + ["dropbacks"]:
        if col not in usage:
            usage[col] = 0.0
    usage = usage.div(total, level="team", axis=0).reset_index()
    usage["name"] = usage["id"].map(pd.concat(names).drop_duplicates("id").set_index("id")["name"])
    usage["key"] = usage["name"].map(player_key)
    return usage


def draftkings_points(stats: dict) -> np.ndarray:
    """DraftKings classic scoring for skill players, from per-player stat arrays."""
    s = stats
    return (0.04 * s["pass_yards"] + 4 * s["pass_td"] - s["interceptions"] + 3 * (s["pass_yards"] >= 300)
            + 0.1 * s["rush_yards"] + 6 * s["rush_td"] + 3 * (s["rush_yards"] >= 100)
            + s["receptions"] + 0.1 * s["rec_yards"] + 6 * s["rec_td"] + 3 * (s["rec_yards"] >= 100)
            - s["fumbles_lost"])


def defence_points(box: dict, team: int) -> np.ndarray:
    """DraftKings scoring for a team's defence and special teams, from the box score."""
    other = 1 - team
    allowed = box["points"][other] - 7.0 * box["defence_td"][other]     # points off our offence's turnovers do not count
    tiers = np.select([allowed < 1, allowed < 7, allowed < 14, allowed < 21, allowed < 28, allowed < 35],
                      [10.0, 7.0, 4.0, 1.0, 0.0, -1.0], -4.0)
    return (box["sacks"][other] + 2 * box["interceptions"][other] + 2 * box["fumbles_lost"][other]
            + 6 * (box["defence_td"][team] + box["return_td"][team]) + 2 * box["safeties"][team] + tiers)


class Matchup:
    """One game on the slate: the two teams' players and how the ball is shared."""

    def __init__(self, players: pd.DataFrame, usage: pd.DataFrame, min_projection: float = 0.5):
        teams = list(pd.unique(players["team"]))
        if len(teams) != 2:
            raise ValueError(f"a matchup needs two teams, got {teams}")
        self.teams = teams
        self.players = players
        self.side = players["team"].map({teams[0]: 0, teams[1]: 1}).to_numpy()
        pos = players["position"].to_numpy()
        mean = players["mean"].to_numpy(float)
        self.is_dst = pos == "DST"
        self.target_mean = mean
        volume = usage[[f"t{b}" for b in range(N_AIR)] + [f"r{z}" for z in range(N_ZONE)]].sum(axis=1)
        ranked = usage.assign(volume=volume).sort_values("volume", ascending=False)
        # Without an ID, a name key two players share goes to the one with more of the ball.
        by_name = ranked.drop_duplicates(["team", "key"]).set_index(["team", "key"])
        by_id = usage.set_index(["team", "id"])
        # A player who changed teams keeps his usage from the team he played for most.
        anywhere = ranked.drop_duplicates("id").set_index("id")
        ids = players["gsis_id"] if "gsis_id" in players else pd.Series(np.nan, index=players.index)
        n = len(players)
        self.target_w = np.zeros((n, N_AIR))
        self.rush_w = np.zeros((n, N_ZONE))
        self.passer = [-1, -1]
        self.has_history = np.zeros(n, dtype=bool)

        def history(name, team, gsis):
            if isinstance(gsis, str) and gsis:
                if (team, gsis) in by_id.index:
                    return by_id.loc[(team, gsis)]
                return anywhere.loc[gsis] if gsis in anywhere.index else None
            key = (team, player_key(name))
            return by_name.loc[key] if key in by_name.index else None

        for i, (name, team, gsis) in enumerate(zip(players["name"], players["team"], ids)):
            if self.is_dst[i] or mean[i] < min_projection:
                continue
            row = history(name, team, gsis)
            if row is not None and pos[i] != "QB":
                self.target_w[i] = [row[f"t{b}"] for b in range(N_AIR)]
                self.rush_w[i] = [row[f"r{z}"] for z in range(N_ZONE)]
                self.has_history[i] = self.target_w[i].sum() + self.rush_w[i].sum() > 0.5
            if not self.has_history[i]:
                tgt, run = DEFAULT_USAGE[pos[i]]
                scale = 0.25 if pos[i] != "QB" else 1.0
                self.target_w[i], self.rush_w[i] = np.array(tgt) * scale, np.array(run) * scale
            if pos[i] == "QB" and row is not None:
                self.rush_w[i] = [row[f"r{z}"] for z in range(N_ZONE)]
                self.has_history[i] = True
        for side in (0, 1):
            qbs = np.flatnonzero((self.side == side) & (pos == "QB"))
            if len(qbs) == 0:
                raise ValueError(f"{teams[side]} has no quarterback in the projections")
            self.passer[side] = int(qbs[np.argmax(mean[qbs])])
            backups = qbs[qbs != self.passer[side]]
            self.rush_w[backups] = 0.0
        self.factor = np.ones(n)                 # each player's share multiplier, adjusted by fit()
        self.quality = np.zeros(2)
        self.pass_shift = np.zeros(2)
        self.game_plan_sd = 0.0                  # game-to-game variation in each team's lean toward the pass
        self.form_sd = 0.0                       # and in each offence's quality (its form on the day)
        # Chance that a running back, receiver or tight end leaves a game partway through
        # (injury or benching); his later targets and carries go to teammates.
        self.exit_rate = {"RB": 0.0, "WR": 0.0, "TE": 0.0}
        self.run_quality = 1.0                   # how strongly quality applies to designed runs (see simulate_game)

    def _shares(self):
        """Cumulative share tables: who is targeted (by side and depth), who carries (by side and zone)."""
        n = len(self.players)
        tgt = np.zeros((2, N_AIR, n))
        run = np.zeros((2, N_ZONE, n))
        for side in (0, 1):
            on = self.side == side
            w = self.target_w * self.factor[:, None] * on[:, None]
            r = self.rush_w * self.factor[:, None] * on[:, None]
            for b in range(N_AIR):
                col = w[:, b] if w[:, b].sum() > 0 else w.sum(axis=1)
                tgt[side, b] = np.cumsum(col / col.sum())
            for z in range(N_ZONE):
                col = r[:, z] if r[:, z].sum() > 0 else r.sum(axis=1)
                run[side, z] = np.cumsum(col / col.sum())
        return tgt, run

    def simulate(self, model: M.GameModel, n_sims: int, rng: np.random.Generator):
        """Play the game n_sims times. Returns (DraftKings points per player, box score, player stats)."""
        n = len(self.players)
        col = model.plays.columns
        tgt, run = self._shares()
        passer = np.array(self.passer)
        stats = {name: np.zeros((n, n_sims), dtype=np.float32) for name in PLAYER_STATS}

        def pick(table, u):
            return (u[:, None] > table).sum(axis=1).clip(max=n - 1)

        # Mid-game exits: the team play after which each player is gone in each game (inf: he stays).
        pos = self.players["position"].to_numpy()
        rate = np.array([self.exit_rate.get(p, 0.0) for p in pos])
        leaves = rng.random((n, n_sims)) < rate[:, None]
        exit_at = np.where(leaves, rng.uniform(0, 70, (n, n_sims)), np.inf)
        team_plays = np.zeros((2, n_sims))
        stats["touches_h1"] = np.zeros((n, n_sims), dtype=np.float32)
        stats["touches_h2"] = np.zeros((n, n_sims), dtype=np.float32)

        # Who takes over when a player leaves: the next player at his position below the
        # regular starters (WR4 for any of the top three receivers, TE2, RB2). In real games
        # (2019-2025) a lead pass catcher who left early lost about 4.9 targets; backups gained
        # 4.0 and the other regulars nothing, so his work does not spread over the starters.
        # -1: the replacement is not on the slate.
        usage = (self.target_w.sum(axis=1) + self.rush_w.sum(axis=1)) * self.factor
        first, second, first_share = np.full(n, -1), np.full(n, -1), np.ones(n)
        for side in (0, 1):
            for position, starters in STARTERS.items():
                group = np.flatnonzero((self.side == side) & (pos == position))
                group = group[np.argsort(-usage[group], kind="stable")]
                for rank, i in enumerate(group):
                    nxt = max(rank + 1, starters)
                    first[i] = group[nxt] if nxt < len(group) else -1
                    second[i] = group[nxt + 1] if nxt + 1 < len(group) else -1
                    first_share[i] = FIRST_BACKUP.get(position, 1.0)

        def choose(tables, u, games, offence):
            """Pick a player from each play's share table; a player who has left is replaced
            by a backup (-1 when the backup is not on the slate)."""
            who = pick(tables, u)
            for _ in range(4):
                on = who >= 0
                gone = np.zeros(len(who), dtype=bool)
                gone[on] = team_plays[offence[on], games[on]] >= exit_at[who[on], games[on]]
                if not gone.any():
                    break
                g = who[gone]
                who[gone] = np.where(rng.random(len(g)) < first_share[g], first[g], second[g])
            return who

        def on_play(games, offence, row, gain, scored, is_run, yardline, half):
            team_plays[offence, games] += 1
            qb = passer[offence]
            complete, target, scramble = col["complete"][row], col["target"][row], col["scramble"][row]
            lost = col["turnover"][row]
            u = rng.random(len(games))
            carrier = np.full(len(games), -1)
            if target.any():
                t = np.flatnonzero(target)
                depth = np.searchsorted(AIR_EDGES, col["air_yards"][row[t]], side="left")
                receiver = choose(tgt[offence[t], depth], u[t], games[t], offence[t])
                on = receiver >= 0                   # off the slate: only the quarterback's line counts
                second = half[t] >= 2
                np.add.at(stats["targets"], (receiver[on], games[t][on]), 1)
                np.add.at(stats["touches_h1"], (receiver[on & ~second], games[t][on & ~second]), 1)
                np.add.at(stats["touches_h2"], (receiver[on & second], games[t][on & second]), 1)
                done = complete[t]
                g, q = games[t][done], qb[t][done]
                stats["pass_yards"][q, g] += gain[t][done]
                stats["pass_td"][q, g] += scored[t][done]
                caught = done & on
                g, r = games[t][caught], receiver[caught]
                stats["receptions"][r, g] += 1
                stats["rec_yards"][r, g] += gain[t][caught]
                stats["rec_td"][r, g] += scored[t][caught]
                carrier[t[done]] = receiver[done]
            picked = lost == 1
            stats["interceptions"][qb[picked], games[picked]] += 1
            runs = (is_run == 1) | scramble
            if runs.any():
                r = np.flatnonzero(runs)
                zone = (yardline[r] <= 5).astype(int)
                back = np.where(scramble[r], qb[r], choose(run[offence[r], zone], u[r], games[r], offence[r]))
                designed = ~scramble[r] & (back >= 0)
                second = half[r] >= 2
                np.add.at(stats["carries"], (back[designed], games[r][designed]), 1)
                np.add.at(stats["touches_h1"], (back[designed & ~second], games[r][designed & ~second]), 1)
                np.add.at(stats["touches_h2"], (back[designed & second], games[r][designed & second]), 1)
                on = back >= 0
                stats["rush_yards"][back[on], games[r][on]] += gain[r][on]
                stats["rush_td"][back[on], games[r][on]] += scored[r][on]
                carrier[r] = back
            sacked = col["sack"][row]
            carrier[sacked] = qb[sacked]
            fumbled = (lost == 2) & (carrier >= 0)
            stats["fumbles_lost"][carrier[fumbled], games[fumbled]] += 1

        lean = np.repeat(np.asarray(self.pass_shift, dtype=float)[:, None], n_sims, axis=1)
        if self.game_plan_sd > 0:      # each team's plan for the day: more through the air, or more on the ground
            lean = lean + self.game_plan_sd * rng.standard_normal((2, n_sims))
        box = simulate_game(model, n_sims, rng, tuple(self.quality), lean, on_play, run_quality=self.run_quality,
                            form_sd=self.form_sd)
        points = draftkings_points(stats)
        for side in (0, 1):
            for i in np.flatnonzero(self.is_dst & (self.side == side)):
                points[i] = defence_points(box, side)
        return points, box, stats

    def fit(self, model: M.GameModel, rounds: int = 10, n_sims: int = 3000, seed: int = 0) -> None:
        """Adjust each player's share of the ball, and each offence's quality, until the
        simulated averages are close to the projections."""
        rng = np.random.default_rng(seed)
        skill = ~self.is_dst & (self.target_w.sum(axis=1) + self.rush_w.sum(axis=1) > 0)
        qb = np.zeros(len(self.players), dtype=bool)
        qb[self.passer] = True
        for _ in range(rounds):
            points, _, _ = self.simulate(model, n_sims, rng)
            sim = points.mean(axis=1)
            ratio = np.clip(self.target_mean / np.maximum(sim, 0.05), 0.2, 5.0)
            self.factor[skill & ~qb] *= ratio[skill & ~qb] ** 0.7
            self.factor[qb] *= ratio[qb] ** 0.3                 # a QB's share is only his designed runs
            self.factor = np.clip(self.factor, 1e-3, 1e3)
            for side in (0, 1):
                on = (self.side == side) & skill
                gap = np.log(self.target_mean[on].sum() / max(sim[on].sum(), 1.0))
                self.quality[side] = float(np.clip(self.quality[side] + 1.6 * gap, -0.95, 0.95))
