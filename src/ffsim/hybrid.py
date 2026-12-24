"""The hybrid simulator: each player's range keeps the projection's mean, floor and ceiling
but takes its shape, above all its tails, from real outcomes; players are linked by
correlations measured from real games, not set by hand.

Both pieces come from a profile fitted to past player-games (fit_profile), each with the
projection a player had going in and what he scored:

- Shape. For each position and projection level, where real scores landed relative to the
  floor and ceiling: v = (score - floor) / (ceiling - floor), so v = 0 at the floor and 1 at
  the ceiling. Its quantiles are stored on a grid of normal scores. A player's simulated
  range is his floor plus his floor-to-ceiling width times that shape, shifted so its average
  is his projection. Beyond the ceiling, outcomes follow what real players did, not a
  normal curve.
- Links. Every player in a game gets a role (QB, RB1, RB2, RB3+, WR1 ... WR4+, TE1, TE2+,
  DST by projection within his team). For each pair of roles, same team or opposing, the
  correlation of real outcomes across games, each outcome ranked among players in the same
  role at the same projection level. Pairs seen in fewer games borrow the figure for their
  two positions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .simulate import _nearest_valid

Z_GRID = np.round(np.arange(-3.5, 3.7501, 0.05), 4)    # normal scores where each shape is tabulated
DEPTH = {"QB": 1, "RB": 3, "WR": 4, "TE": 2, "DST": 1}  # deeper players share the last role (WR4 = WR4+)
_QUAD = ndtri((np.arange(4000) + 0.5) / 4000)           # for averages over a range


def roles(players: pd.DataFrame) -> np.ndarray:
    """QB, RB1, RB2, RB3, WR1..WR4, TE1, TE2, DST: rank by projection within team and
    position, deeper players sharing the last label."""
    rank = players.groupby(["team", "position"])["mean"].rank(ascending=False, method="first").astype(int)
    depth = np.minimum(rank, players["position"].map(DEPTH).fillna(1).astype(int))
    return np.where(players["position"].isin(["QB", "DST"]), players["position"],
                    players["position"] + depth.astype(str)).astype(object)


def pair_key(same_team: bool, a: str, b: str) -> str:
    first, second = sorted([a, b])
    return f"{'same' if same_team else 'opp'}:{first}-{second}"


def position_of(role: str) -> str:
    return role.rstrip("0123456789")


@dataclass
class Profile:
    edges: dict                        # position -> projection levels splitting it into bands
    shapes: dict                       # "POS:band" -> v at each Z_GRID point
    corr: dict = field(default_factory=dict)    # pair_key -> correlation
    games: dict = field(default_factory=dict)   # pair_key -> games it was measured on
    pooled: dict = field(default_factory=dict)  # "same:QB-WR" -> correlation over all such roles
    source: str = ""
    tail: dict = field(default_factory=dict)        # pair_key -> correlation in the upper tail
    tail_pooled: dict = field(default_factory=dict)
    links: str = "tail"                             # which to simulate with: "tail" or "all"
    centers: dict = field(default_factory=dict)     # position -> typical projection of each band

    def band(self, position: str, mean: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges[position], mean)

    def shape(self, position: str, band: int) -> np.ndarray:
        return np.asarray(self.shapes[f"{position}:{band}"])

    def shapes_for(self, position: str, mean: np.ndarray) -> np.ndarray:
        """Each player's shape: blended between the two bands whose typical projections
        bracket his, so a player just below a band edge gets nearly the same shape as one
        just above it (profiles without band centres use the band he falls in)."""
        mean = np.asarray(mean, dtype=float)
        if position not in self.centers:
            return np.vstack([self.shape(position, int(b)) for b in self.band(position, mean)])
        centers = np.asarray(self.centers[position], dtype=float)
        table = np.vstack([self.shape(position, b) for b in range(len(centers))])
        pos = np.interp(mean, centers, np.arange(len(centers)))
        lo = np.floor(pos).astype(int).clip(0, len(centers) - 1)
        hi = np.minimum(lo + 1, len(centers) - 1)
        frac = (pos - lo)[:, None]
        return table[lo] * (1 - frac) + table[hi] * frac

    def correlation(self, same_team: bool, a: str, b: str) -> float:
        tail = self.links == "tail" and self.tail
        own, pooled = (self.tail, self.tail_pooled) if tail else (self.corr, self.pooled)
        key = pair_key(same_team, a, b)
        if key in own:
            return own[key]
        return pooled.get(pair_key(same_team, position_of(a), position_of(b)), 0.0)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump({"z_grid": Z_GRID.tolist(), "edges": {k: list(v) for k, v in self.edges.items()},
                       "shapes": {k: [round(float(x), 5) for x in v] for k, v in self.shapes.items()},
                       "corr": self.corr, "games": self.games, "pooled": self.pooled, "source": self.source,
                       "tail": self.tail, "tail_pooled": self.tail_pooled, "links": self.links,
                       "centers": self.centers}, fh, indent=1)

    @classmethod
    def load(cls, path: str) -> "Profile":
        with open(path) as fh:
            d = json.load(fh)
        if not np.allclose(d["z_grid"], Z_GRID):
            raise ValueError(f"{path} was written on a different grid; refit it")
        return cls(d["edges"], d["shapes"], d["corr"], d["games"], d["pooled"], d.get("source", ""),
                   d.get("tail", {}), d.get("tail_pooled", {}), d.get("links", "tail") if d.get("tail") else "all",
                   d.get("centers", {}))


def _width(floor: np.ndarray, ceiling: np.ndarray) -> np.ndarray:
    return np.maximum(ceiling - floor, 1.0)


# Upper-tail links are measured where both players land above these percentiles of their
# ranges: around the 90th, where a projection's ceiling sits and tournament lineups are won.
TAIL_LEVELS = (0.85, 0.875, 0.90, 0.925, 0.95)


def _tail_table():
    """For a grid of correlations, how often two standard normals both land above each of
    the TAIL_LEVELS (averaged), so a measured rate can be turned back into a correlation."""
    from scipy.stats import multivariate_normal

    grid = np.round(np.arange(-0.9, 0.9001, 0.01), 3)
    t = ndtri(np.array(TAIL_LEVELS))
    rate = np.array([np.mean([1 - 2 * ndtr(x) + multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([x, x]) for x in t])
                     for r in grid])
    return grid, rate


def fit_profile(rows: pd.DataFrame, min_games: int = 300, source: str = "", bands: int = 6) -> Profile:
    """Fit shapes and links from past player-games. `rows` needs game (one id per game),
    team, position, mean, floor, ceiling and actual; roles are worked out per game. A pair
    of roles needs `min_games` games for its own correlation, otherwise it uses the
    figure for its two positions.

    Two links are measured for each pair: the correlation over all outcomes, and the one
    that reproduces how often both players land above their 85th-95th percentiles
    together. Real pairs move together more in their upper tails (a quarterback and his
    top receiver 0.32 overall, 0.36-0.44 above the 90th-97th), and that is where tournament
    lineups are won, so the hybrid simulates with the upper-tail links. Not every pair does:
    a lead back and his own pass catchers move against each other up there (-0.03 to -0.09,
    2017-2025) and not at all over all games, which is why a quarterback, two of his pass
    catchers and his own back rarely all hit together."""
    rows = rows.dropna(subset=["actual", "mean", "floor", "ceiling"]).copy()
    rows["role"] = pd.concat([pd.Series(roles(part), index=part.index) for _, part in rows.groupby("game", sort=False)])
    rows["v"] = (rows["actual"] - rows["floor"]) / _width(rows["floor"].to_numpy(), rows["ceiling"].to_numpy())
    levels = ndtr(Z_GRID)
    # Shapes by projection level: `bands` equal-sized bands per position, each with its typical
    # projection, so a player's shape can be blended between the two nearest (shapes_for). With
    # three broad bands, quarterbacks projected under 8 (backups whose history said little about
    # them) set the tail for every quarterback under 14.9, giving a 14-point starter a 99th
    # percentile 2.9 times his projection; QBs projected 13-15.5 really reach about 2.5 times.
    edges, shapes, centers = {}, {}, {}
    rows["band"] = 0
    for pos, part in rows.groupby("position"):
        cut = np.quantile(part["mean"], np.arange(1, bands) / bands).tolist()
        edges[pos] = cut
        band = np.searchsorted(cut, part["mean"].to_numpy())
        rows.loc[part.index, "band"] = band
        centers[pos] = [float(np.median(part["mean"].to_numpy()[band == b])) for b in range(len(cut) + 1)]
        for b in range(len(cut) + 1):
            shapes[f"{pos}:{b}"] = np.quantile(part["v"].to_numpy()[band == b], levels)
    # Each real outcome on the normal scale of its own role and projection level (ties share a
    # rank). Ranked among everyone at the position instead, the roles do not reach the upper
    # percentiles equally often: lead backs landed above the 85th-95th 12.9% of the time, top
    # tight ends 12.1%, third backs 6.5% (10% if each role were ranked fairly), because the
    # rebuilt projections miss some changes of role (a team's lead back projected under 8 points
    # beat his 90th percentile a third of the time). A link measured from how often two players
    # both land up there then comes out too high for every pair with a lead back in it (the
    # opposing quarterback and lead back +0.21 where +0.12 is right) and far too low for deep
    # backs and receivers (two third backs on a team -0.45 where -0.17 is right).
    rows["level"] = 0
    for _, part in rows.groupby("role"):
        cut = np.quantile(part["mean"], np.arange(1, bands) / bands)
        rows.loc[part.index, "level"] = np.searchsorted(cut, part["mean"].to_numpy())
    rows["z"] = rows.groupby(["role", "level"])["v"].transform(
        lambda v: pd.Series(ndtri((v.rank(method="average").to_numpy() - 0.5) / len(v)), index=v.index))

    # Correlations of z between every pair of players in a game, by role pair.
    cut = ndtri(np.array(TAIL_LEVELS))
    sums: dict = {}
    for _, game in rows.groupby("game", sort=False):
        team, role, z = game["team"].to_numpy(), game["role"].to_numpy(), game["z"].to_numpy()
        high = z[:, None] > cut[None, :]
        n = len(game)
        for i in range(n):
            for j in range(i + 1, n):
                both = np.mean(high[i] & high[j])
                for key in (pair_key(team[i] == team[j], role[i], role[j]),
                            "pos|" + pair_key(team[i] == team[j], position_of(role[i]), position_of(role[j]))):
                    s = sums.setdefault(key, np.zeros(7))
                    s += (1, z[i], z[j], z[i] * z[i], z[j] * z[j], z[i] * z[j], both)
    grid, rate = _tail_table()
    corr, games, pooled, tail, tail_pooled = {}, {}, {}, {}, {}
    for key, (n, a, b, aa, bb, ab, both) in sums.items():
        if n < 30:
            continue
        cov = ab / n - (a / n) * (b / n)
        r = cov / np.sqrt(max(aa / n - (a / n) ** 2, 1e-9) * max(bb / n - (b / n) ** 2, 1e-9))
        upper = float(np.interp(both / n, rate, grid))            # rate rises with the correlation
        if key.startswith("pos|"):
            pooled[key[4:]], tail_pooled[key[4:]] = round(float(r), 4), round(upper, 4)
        elif n >= min_games:
            corr[key], games[key], tail[key] = round(float(r), 4), int(n), round(upper, 4)
    return Profile(edges, {k: np.asarray(v) for k, v in shapes.items()}, corr, games, pooled, source, tail, tail_pooled,
                   centers=centers)


def _ranges(players: pd.DataFrame, profile: Profile, settings: dict):
    """Each player's floor, width and shape, with missing or inconsistent floors and
    ceilings replaced by typical ratios (as the default simulator does)."""
    mean = players["mean"].to_numpy(float)
    floor = players["floor"].to_numpy(float) if "floor" in players else np.full(len(players), np.nan)
    ceil = players["ceiling"].to_numpy(float) if "ceiling" in players else np.full(len(players), np.nan)
    spread = np.maximum(np.abs(mean), 1.0)
    bad = np.isnan(floor) | np.isnan(ceil) | (floor >= mean) | (ceil <= mean)
    floor = np.where(bad, mean - (1 - settings["fallback_floor_ratio"]) * spread, floor)
    ceil = np.where(bad, mean + (settings["fallback_ceiling_ratio"] - 1) * spread, ceil)
    pos = players["position"].to_numpy()
    shape = np.zeros((len(players), len(Z_GRID)))
    for p in np.unique(pos):
        on = pos == p
        shape[on] = profile.shapes_for(p, mean[on])
    lb = players["position"].map(settings["lower_bound"]).to_numpy(float)
    return mean, floor, _width(floor, ceil), shape, lb


def _quantiles(z: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """v at normal scores z (rows of z paired with rows of shape), linear between grid
    points and continuing the last slope beyond them."""
    step = Z_GRID[1] - Z_GRID[0]
    pos = np.clip((z - Z_GRID[0]) / step, 0, len(Z_GRID) - 1.000001)
    lo = pos.astype(int)
    frac = pos - lo
    rows = np.arange(shape.shape[0])[:, None]
    v = shape[rows, lo] * (1 - frac) + shape[rows, lo + 1] * frac
    below, above = z < Z_GRID[0], z > Z_GRID[-1]
    slope_lo = (shape[:, 1] - shape[:, 0])[:, None] / step
    slope_hi = (shape[:, -1] - shape[:, -2])[:, None] / step
    v = np.where(below, shape[:, :1] + slope_lo * (z - Z_GRID[0]), v)
    return np.where(above, shape[:, -1:] + slope_hi * (z - Z_GRID[-1]), v)


def marginal_scores(players: pd.DataFrame, profile: Profile, settings: dict, z: np.ndarray) -> np.ndarray:
    """Turn standard-normal draws (players x sims) into fantasy points: floor + width x shape,
    shifted so each player's average is his projection, never below the lowest possible score."""
    mean, floor, width, shape, lb = _ranges(players, profile, settings)
    base = floor[:, None] + width[:, None] * _quantiles(np.broadcast_to(_QUAD, (len(players), len(_QUAD))), shape)
    shift = np.zeros(len(players))
    for _ in range(20):          # the shift that keeps the average right once the lower bound applies
        avg = np.maximum(base + shift[:, None], lb[:, None]).mean(axis=1)
        shift += mean - avg
    return np.maximum(floor[:, None] + width[:, None] * _quantiles(z, shape) + shift[:, None], lb[:, None])


def game_correlation(game: pd.DataFrame, profile: Profile) -> np.ndarray:
    role = roles(game)
    team = game["team"].to_numpy()
    n = len(game)
    m = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = profile.correlation(team[i] == team[j], role[i], role[j])
    from .qblinks import apply as qb_links
    from .rblinks import apply as rb_links
    return _nearest_valid(rb_links(qb_links(m, game), game))


def simulate_hybrid(players: pd.DataFrame, profile: Profile, settings: dict, n_sims: int,
                    seed: int | None = None, ranges: str = "hybrid", links: str = "hybrid") -> np.ndarray:
    """Scores of shape (players, n_sims), in the order of `players` (which needs a game column).

    ranges and links can each be switched to the default simulator's ("default": two-piece
    normal ranges, the hand-set correlation table), to see which half makes a difference."""
    from .distributions import fit_players, scores_from_normals
    from .simulate import game_correlation as default_correlation

    rng = np.random.default_rng(seed)
    z = np.empty((len(players), n_sims))
    players = players.reset_index(drop=True)
    for _, game in players.groupby("game", sort=False):
        m = game_correlation(game, profile) if links == "hybrid" else default_correlation(game, settings["correlation"])
        z[game.index.to_numpy()] = np.linalg.cholesky(m) @ rng.standard_normal((len(game), n_sims))
    if ranges == "default":
        return scores_from_normals(fit_players(players, settings), z).astype(np.float32)
    return marginal_scores(players, profile, settings, z).astype(np.float32)
