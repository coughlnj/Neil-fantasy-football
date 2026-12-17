"""Players by role, real against simulated (phase 3): `python -m scrimmage players`.

Every regular-season game is replayed with its line and each team's habits (each half-season
with the habits of the other half, as `teams` does), and with the players who played in it
(snap counts). Each player gets the share of the ball they had in the team's other games that
season: targets and designed carries a game over the games they played, with PRIOR_GAMES games
of their position's default (DEFAULT_USAGE) added to steady short records; and their lifts in
each situation (players.SITUATIONS, phase 3 step 2: depth, field zone, down and distance, the
state of the game, personnel and shotgun) and in the play's result (step 4: how a target ended,
what a carry gained): their role's, from the other games of all the seasons, and by depth their
own, from the team's other games that season, shrunk toward their role's (situational_lifts).
The quarterback who throws is the one with the most dropbacks a game.

Players are compared by role, ranked by those shares within each team's game: the
quarterback, running backs 1 and 2 (by touches), wide receivers 1 to 3 and the first tight
end (by targets), and the defence. For each role: DraftKings points (mean, sd, 90th and 99th
percentiles) and the box-score lines behind them, correlations of points between teammates
and with opponents, and each role's share of the team's targets and carries in each situation.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import players as P
from . import teams as T
from .benchmark import team_points
from .models import ENDING_HABITS, ENDING_SD, PERSONNEL
from .realdata import classify, read_looks

PLAY_COLUMNS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "play_type", "play_type_nfl",
                "two_point_attempt", "two_point_conv_result", "qb_spike", "qb_kneel", "sack", "qb_scramble",
                "yardline_100", "yards_gained", "complete_pass", "interception", "fumble_lost", "touchdown", "td_team",
                "air_yards", "passer_player_id", "receiver_player_id", "rusher_player_id", "fumbled_1_player_id",
                "fumbled_1_team", "down", "ydstogo", "qtr", "half_seconds_remaining", "score_differential", "shotgun"]
# A player's targets and designed carries a game before any record of their own: the old
# engine's defaults for a player without history, a quarter of a regular's (a quarterback's
# carries in full).
DEFAULT_USAGE = {"WR": (2.8, 0.05), "TE": (2.0, 0.0), "RB": (1.65, 5.6), "FB": (1.65, 5.6), "QB": (0.0, 1.7)}
DEFAULT_SCALE = {"QB": 1.0}
PRIOR_GAMES = 1.0
USAGE = ["targets", "carries"]
# Who takes over when a regular misses a game (phase 3 step 5). The pick hands an absent player's
# share to all the players of the game in proportion; real teams keep most of it at the absent
# player's position. So where the shares of a position's players in a game add up to less than the
# team's targets (or designed carries) a game to that position in its other games that season,
# FILL_IN of the shortfall goes to them, split by the square root of their shares, at the running
# back, wide receiver and tight end positions (a fullback counts as a back). Fitted on 2021-26 by
# the likelihood of who got each real target and designed carry, the step 2 pick with lifts; a
# backup quarterback's own carries say more than the starter's (none at quarterback).
FILL_IN = 0.6
FILL_IN_POSITIONS = ("RB", "WR", "TE")
# The dimensions where a player's own lifts last from one half of a season to the other, and how
# far they are trusted: a pseudo-count of the targets their base weight gives them there, at their
# role's lift (situational_lifts). On 2021-26 only where a player's targets land by depth lasts;
# in the other dimensions, and for carries, each player gets their role's lifts.
KAPPA = {"targets": {"depth": 10.0}, "carries": {}}
# A role's lift at a level is steadied by this many targets or carries at a lift of 1 (phase 3
# step 4): a role nobody in the fitted games gave the ball at a level would otherwise never get
# it there.
ROLE_PRIOR = 2.0
LIFT_ROUNDS = 3
# How far a game's sacks and scrambles follow its quarterback's own record (phase 3 step 4). The
# replays measure each team's habits on the other half of the season; a game's passer moves the
# team's sack and scramble habits by PASSER_WEIGHT times how far their own rate (their dropbacks
# outside this half-season, with any team, shrunk toward the league's by PASSER_PRIOR dropbacks)
# sits from the team's in the other half (shrunk as its habit is, models.ENDING_SD), in log-odds.
# On 2021-26 a game's rates follow its passer's record over the team's other half; interceptions
# follow neither.
PASSER_WEIGHT = 0.75
PASSER_PRIOR = {"sack": 300.0, "scramble": 100.0}
ROLES = ("QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "DST")
TEAMMATES = [("QB", "RB1"), ("QB", "WR1"), ("QB", "WR2"), ("QB", "WR3"), ("QB", "TE1"), ("RB1", "RB2"),
             ("RB1", "WR1"), ("RB1", "TE1"), ("WR1", "WR2"), ("WR1", "WR3"), ("WR2", "WR3"), ("WR1", "TE1"),
             ("QB", "DST"), ("RB1", "DST"), ("WR1", "DST")]
OPPONENTS = [("QB", "QB"), ("QB", "RB1"), ("QB", "WR1"), ("QB", "TE1"), ("RB1", "RB1"), ("WR1", "WR1"),
             ("RB1", "WR1"), ("QB", "DST"), ("RB1", "DST"), ("WR1", "DST"), ("DST", "DST")]
LINES = ["pass_yards", "pass_td", "interceptions", "carries", "rush_yards", "rush_td", "targets", "receptions",
         "rec_yards", "rec_td", "two_pt"]
SITUATION_ROLES = {"targets": ("RB1", "RB2", "WR1", "WR2", "WR3", "TE1"), "carries": ("QB", "RB1", "RB2")}


# ---------------------------------------------------------------------------------- real games
def read_player_plays(pbp_dir: str = "data/raw/pbp", seasons=None, nflverse_dir: str | None = None) -> pd.DataFrame:
    """Regular-season dropbacks, runs and two-point tries with who threw, was targeted, carried
    and fumbled, and the play's situation; personnel (index in models.PERSONNEL) from the
    participation files in nflverse_dir, NaN where there are none."""
    files = sorted(glob.glob(os.path.join(pbp_dir, "play_by_play_*.csv.gz")))
    if seasons is not None:
        files = [f for f in files if int(f.split("_")[-1].split(".")[0]) in set(seasons)]
    p = pd.concat([pd.read_csv(f, usecols=lambda c: c in PLAY_COLUMNS, low_memory=False) for f in files],
                  ignore_index=True)
    p = p[p["season_type"] == "REG"].reset_index(drop=True)
    event = classify(p)
    keep = np.isin(event, ["pass", "sack", "scramble", "run", "two_point"])
    p, event = p[keep].reset_index(drop=True), event[keep]
    two = event == "two_point"
    # A two-point try is a pass or a run, as listed.
    event = np.where(two, np.where(p["play_type"] == "pass", "two_pass", "two_run"), event)
    scramble = event == "scramble"
    out = pd.DataFrame({
        "game": p["game_id"], "play_id": p["play_id"].astype(float), "season": p["season"], "week": p["week"],
        "team": p["posteam"], "event": event,
        "passer": p["passer_player_id"].where(~scramble, p["rusher_player_id"]),
        "receiver": p["receiver_player_id"], "rusher": p["rusher_player_id"],
        "fumbler": p["fumbled_1_player_id"].where(p["fumbled_1_team"] == p["posteam"]),
        "complete": p["complete_pass"].fillna(0).astype(int), "interception": p["interception"].fillna(0).astype(int),
        "fumble_lost": p["fumble_lost"].fillna(0).astype(int), "yards": p["yards_gained"].fillna(0.0),
        "td": ((p["touchdown"] == 1) & (p["td_team"] == p["posteam"])).astype(int),
        "air_yards": p["air_yards"], "yl": p["yardline_100"],
        "two_good": (two & (p["two_point_conv_result"] == "success").to_numpy()).astype(int),
        "down": p["down"], "togo": p["ydstogo"], "qtr": p["qtr"], "half_sec": p["half_seconds_remaining"],
        "diff": p["score_differential"], "shotgun": p["shotgun"], "personnel": np.nan,
    })
    if nflverse_dir is not None:
        looks = read_looks(nflverse_dir, seasons)
        if "personnel" in looks and len(looks):
            index = {name: float(i) for i, name in enumerate(PERSONNEL)}
            pers = looks.set_index(["game", "play_id"])["personnel"].map(index)
            out["personnel"] = pers.reindex(pd.MultiIndex.from_arrays([out["game"], out["play_id"]])).to_numpy()
    return out


def play_levels(pp: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each real play's level in each situation and result (players.situation)."""
    cols = {k: pp[k].to_numpy() for k in ("air_yards", "yl", "down", "togo", "qtr", "half_sec", "diff", "personnel",
                                          "shotgun", "complete", "yards") if k in pp}
    if "td" in pp:
        cols["scored"] = pp["td"].to_numpy()
    return P.situation(cols, len(pp))


def real_lines(pp: pd.DataFrame) -> pd.DataFrame:
    """Each player's box-score line in each game (players.STATS), credited as players.Box
    credits simulated plays: one row per game, team and player."""
    e = pp["event"]
    passed = e == "pass"
    ran = e.isin(["run", "scramble"])
    parts = []

    def add(mask, who, **values):
        m = mask & pp[who].notna()
        part = pd.DataFrame({"game": pp.loc[m, "game"], "team": pp.loc[m, "team"], "player": pp.loc[m, who]})
        for name, v in values.items():
            part[name] = (v[m] if isinstance(v, pd.Series) else v)
        parts.append(part)

    add(passed, "passer", pass_att=1, completions=pp["complete"], pass_yards=pp["yards"] * pp["complete"],
        pass_td=pp["td"] * pp["complete"], interceptions=pp["interception"])
    add(passed & pp["receiver"].notna(), "receiver", targets=1, receptions=pp["complete"],
        rec_yards=pp["yards"] * pp["complete"], rec_td=pp["td"] * pp["complete"])
    add(ran, "rusher", carries=1, rush_yards=pp["yards"], rush_td=pp["td"])
    add(pp["fumble_lost"] == 1, "fumbler", fumbles_lost=1)
    good = pp["two_good"] == 1
    add(good & (e == "two_pass"), "passer", two_pt=1)
    add(good & (e == "two_pass"), "receiver", two_pt=1)
    add(good & (e == "two_run"), "rusher", two_pt=1)
    lines = pd.concat(parts, ignore_index=True).fillna(0.0)
    lines = lines.groupby(["game", "team", "player"], as_index=False).sum()
    for name in P.STATS:
        if name not in lines:
            lines[name] = 0.0
    return lines


def who_played(nflverse_dir: str = "data/raw/nflverse", seasons=None) -> pd.DataFrame:
    """Players who took an offensive snap in each regular-season game (snap counts), with their
    NFL player IDs and positions (players.csv): one row per game, team and player."""
    files = sorted(glob.glob(os.path.join(nflverse_dir, "snap_counts_*.csv")))
    if seasons is not None:
        files = [f for f in files if int(f.split("_")[-1].split(".")[0]) in set(seasons)]
    snaps = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    snaps = snaps[(snaps["game_type"] == "REG") & (snaps["offense_snaps"] > 0)]
    ids = pd.read_csv(os.path.join(nflverse_dir, "players.csv"), usecols=["gsis_id", "pfr_id", "position"],
                      low_memory=False).dropna(subset=["gsis_id", "pfr_id"])
    snaps = snaps.merge(ids.rename(columns={"position": "listed"}), left_on="pfr_player_id", right_on="pfr_id",
                        how="inner")
    position = snaps["listed"].fillna(snaps["position"]).replace({"HB": "RB"})
    return pd.DataFrame({"game": snaps["game_id"], "season": snaps["season"], "week": snaps["week"],
                         "team": snaps["team"], "player": snaps["gsis_id"], "position": position,
                         "snaps": snaps["offense_snaps"]}).drop_duplicates(["game", "team", "player"])


def _usage_plays(pp: pd.DataFrame, kind: str) -> tuple[pd.DataFrame, str]:
    """The targets (passes thrown to a receiver) or designed carries, and who got each."""
    who = "receiver" if kind == "targets" else "rusher"
    mask = (pp["event"] == ("pass" if kind == "targets" else "run")) & pp[who].notna()
    return pp[mask].reset_index(drop=True), who


def usage_counts(pp: pd.DataFrame) -> pd.DataFrame:
    """Each player's targets, designed carries and dropbacks in each game: one row per game,
    team and player."""
    def rows(frame, who, name):
        return frame[["game", "team", who]].set_axis(["game", "team", "player"], axis=1).assign(**{name: 1})

    parts = [rows(*_usage_plays(pp, kind), kind) for kind in USAGE]
    parts.append(rows(pp[pp["event"].isin(["pass", "sack", "scramble"]) & pp["passer"].notna()], "passer", "db"))
    counts = pd.concat(parts, ignore_index=True).fillna(0.0)
    counts = counts.groupby(["game", "team", "player"], as_index=False).sum()
    for col in USAGE + ["db"]:
        if col not in counts:
            counts[col] = 0.0
    return counts


def expected_usage(roster: pd.DataFrame, counts: pd.DataFrame, prior_games: float = PRIOR_GAMES,
                   fill_in: float = FILL_IN) -> pd.DataFrame:
    """Each player in each game they played (roster: who_played), with what they had a game in
    the team's other games that season (counts: usage_counts), PRIOR_GAMES games of their
    position's default added, and the fill-in for a position short of its usual (FILL_IN); and
    `games`, how many other games that was."""
    r = roster.merge(counts, on=["game", "team", "player"], how="left")
    cols = USAGE + ["db"]
    r[cols] = r[cols].fillna(0.0)
    key = [r["season"], r["team"], r["player"]]
    total = r[cols].groupby(key).transform("sum")
    games = r.groupby(key)["game"].transform("size") - 1
    prior = np.zeros((len(r), len(cols)))
    for position, usage in DEFAULT_USAGE.items():
        m = (r["position"] == position).to_numpy()
        prior[m, :len(USAGE)] = np.asarray(usage) * DEFAULT_SCALE.get(position, 0.25)
    out = (total.to_numpy() - r[cols].to_numpy() + prior_games * prior) / (games.to_numpy()[:, None] + prior_games)
    exp = r[["game", "season", "week", "team", "player", "position", "snaps"]].assign(
        **{c: out[:, i] for i, c in enumerate(cols)}, games=games.to_numpy())
    if fill_in:
        for col in USAGE:
            exp[col] = exp[col] + _fill_in(r, exp[col], col, fill_in)
    return exp


def _fill_in(r: pd.DataFrame, share: pd.Series, col: str, lam: float) -> np.ndarray:
    """What each player of r (players and their counts in each game) gains from FILL_IN: lam of
    their position's shortfall in the game (the team's count a game to the position in its other
    games that season, less the shares there), split by the square root of the shares."""
    pos = r["position"].replace({"FB": "RB", "HB": "RB"})
    game_key = [r["season"], r["team"], r["game"], pos]
    in_game = r[col].groupby(game_key).transform("sum")
    in_season = r[col].groupby([r["season"], r["team"], pos]).transform("sum")
    n_games = r["game"].groupby([r["season"], r["team"]]).transform("nunique")
    usual = (in_season - in_game) / (n_games - 1).where(n_games > 1)
    short = np.clip(usual - share.groupby(game_key).transform("sum"), 0.0, None).fillna(0.0)
    root = np.sqrt(np.clip(share, 0.0, None))
    denom = root.groupby(game_key).transform("sum")
    add = np.where(denom > 0, lam * short * root / denom.where(denom > 0, 1.0), 0.0)
    return np.where(pos.isin(FILL_IN_POSITIONS), add, 0.0)


def assign_roles(exp: pd.DataFrame, starts=None) -> pd.DataFrame:
    """exp with `passer` (the quarterback who throws: the most dropbacks a game, then the most
    games; with `starts`, a boolean for each row, the quarterback known to start first) and
    `role` (QB, RB1, RB2, WR1 to WR3, TE1; "" otherwise)."""
    e = exp.copy()
    is_qb = (e["position"] == "QB").astype(int)
    start = np.zeros(len(e), dtype=bool) if starts is None else np.asarray(starts, dtype=bool) & (is_qb.to_numpy() == 1)
    order = e.assign(_start=start, _qb=is_qb).sort_values(["game", "team", "_start", "_qb", "db", "games"],
                                                          ascending=[True, True, False, False, False, False],
                                                          kind="stable")
    first = order.groupby(["game", "team"]).head(1).index
    e["passer"] = False
    e.loc[first, "passer"] = True
    e["role"] = ""
    e.loc[first, "role"] = "QB"
    touches = e["targets"] + e["carries"]
    for positions, score, names in ((("RB", "FB"), touches, ("RB1", "RB2")),
                                    (("WR",), e["targets"], ("WR1", "WR2", "WR3")),
                                    (("TE",), e["targets"], ("TE1",))):
        part = e[e["position"].isin(positions) & ~e["passer"]].assign(_s=score)
        part = part.sort_values(["game", "team", "_s", "games"], ascending=[True, True, False, False], kind="stable")
        rank = part.groupby(["game", "team"]).cumcount()
        for i, name in enumerate(names):
            e.loc[part.index[rank.to_numpy() == i], "role"] = name
    return e


def real_starters(pp: pd.DataFrame, exp: pd.DataFrame) -> np.ndarray:
    """Whether each row of exp is its team's starting quarterback in that game: the quarterback
    (by exp's position) who passed, was sacked or scrambled on the team's first dropback there
    (pp, read_player_plays). For assign_roles' `starts` where the games are the real ones."""
    qbs = exp.loc[exp["position"] == "QB", ["game", "team", "player"]]
    db = pp.loc[pp["event"].isin(["pass", "sack", "scramble"]), ["game", "team", "play_id", "passer"]]
    db = db.rename(columns={"passer": "player"}).merge(qbs, on=["game", "team", "player"])
    first = db.sort_values(["game", "play_id"], kind="stable").drop_duplicates(["game", "team"])
    keys = pd.MultiIndex.from_frame(first[["game", "team", "player"]])
    return pd.MultiIndex.from_frame(exp[["game", "team", "player"]]).isin(keys)


def role_class(exp: pd.DataFrame) -> np.ndarray:
    """Each player's class for the prior of their lifts: their role (QB, RB1, ...) or, below the
    roles, their position (QBx, RBx, WRx, TEx; OTH for anyone else)."""
    pos = exp["position"].replace({"FB": "RB", "HB": "RB"})
    return np.where(exp["role"] != "", exp["role"], np.where(pos.isin(["QB", "RB", "WR", "TE"]), pos + "x", "OTH"))


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b, and 1 where b is nil."""
    a, b = np.clip(a, 0.0, None), np.clip(b, 0.0, None)
    return np.where(b > 1e-9, a / np.where(b > 1e-9, b, 1.0), 1.0)


def situational_lifts(pp: pd.DataFrame, exp: pd.DataFrame, kappa: dict | None = None,
                      rounds: int = LIFT_ROUNDS, prior: float = ROLE_PRIOR) -> pd.DataFrame:
    """exp with each player's lifts in each game (players.lift_columns), all from other games. A
    target (or designed carry) goes to one of the players of the game (exp) in proportion to their
    base weight (targets or carries a game, as in exp) times their lifts in the play's levels. In
    each level of a dimension a role's lift (role_class) is H / E over the plays of all the teams
    and seasons in pp: H the targets the players in the role got there, and E what the rest of the
    model gives them, steadied by `prior` (ROLE_PRIOR) at a lift of 1: (H + prior) / (E + prior).
    In the dimensions of kappa (KAPPA) a player has their own lift, from the team's other games
    that season: (H + k m) / (E + k), with H and E their own, m their role's lift and k the
    dimension's pseudo-count. The dimensions are fitted in turn, each against the others, over
    `rounds` rounds; in the last, each game's lifts are counted without its plays. The play's
    result (players.situation) is one more dimension, fitted as the situations are."""
    kappa = KAPPA if kappa is None else kappa
    out = exp.reset_index(drop=True).copy()
    cls_names, cls_code = np.unique(role_class(out), return_inverse=True)
    stp = out.groupby(["season", "team", "player"]).ngroup().to_numpy()
    game = out.groupby("game").ngroup().to_numpy()
    n_rows, n_stp, n_cls, n_games = len(out), int(stp.max()) + 1, len(cls_names), int(game.max()) + 1
    for kind in USAGE:
        dims = P.TARGET_DIMS if kind == "targets" else P.CARRY_DIMS
        plays, who = _usage_plays(pp, kind)
        levels = play_levels(plays)
        roster = out.loc[out[kind] > 0, ["game", "team", "player", kind]].assign(row=lambda f: f.index.to_numpy())
        long = plays[["game", "team", who]].assign(play=np.arange(len(plays))).merge(roster, on=["game", "team"])
        play, row = long["play"].to_numpy(), long["row"].to_numpy()
        base = long[kind].to_numpy(float)
        hit = (long["player"] == long[who]).to_numpy(float)
        lv = {d: levels[d][play] for d in dims}
        lift = {d: np.ones(len(long)) for d in dims}

        def shares(w):
            total = np.bincount(play, weights=w, minlength=len(plays))[play]
            return np.where(total > 0, w / np.where(total > 0, total, 1.0), 0.0)

        for r in range(rounds + 1):
            final = r == rounds
            for d in dims:
                n_lv = len(P.SITUATIONS[d])
                pi = shares(base * np.prod([lift[x] for x in dims if x != d], axis=0))
                ok = lv[d] >= 0
                level = lv[d][ok]
                at_cls = cls_code[row[ok]] * n_lv + level
                h_cls = np.bincount(at_cls, weights=hit[ok], minlength=n_cls * n_lv)
                e_cls = np.bincount(at_cls, weights=pi[ok], minlength=n_cls * n_lv)
                k = kappa.get(kind, {}).get(d)
                if k is not None:
                    at = stp[row[ok]] * n_lv + level
                    h_own_season = np.bincount(at, weights=hit[ok], minlength=n_stp * n_lv)
                    e_own_season = np.bincount(at, weights=pi[ok], minlength=n_stp * n_lv)
                if not final:
                    m = _ratio(h_cls + prior, e_cls + prior)[at_cls]
                    new = np.ones(len(long))
                    new[ok] = m if k is None else (h_own_season[at] + k * m) / (e_own_season[at] + k)
                    lift[d] = new
                    continue
                # Each game's lifts from the other games: the totals less the game's own plays (both
                # teams' for a role's lift, the player's for their own).
                in_game = (game[row[ok]] * n_cls + cls_code[row[ok]]) * n_lv + level
                size = n_games * n_cls * n_lv
                h_game = np.bincount(in_game, weights=hit[ok], minlength=size).reshape(n_games, n_cls, n_lv)
                e_game = np.bincount(in_game, weights=pi[ok], minlength=size).reshape(n_games, n_cls, n_lv)
                values = _ratio(h_cls.reshape(n_cls, n_lv)[cls_code] - h_game[game, cls_code] + prior,
                                e_cls.reshape(n_cls, n_lv)[cls_code] - e_game[game, cls_code] + prior)
                if k is not None:
                    own = row[ok] * n_lv + level
                    h_own = np.bincount(own, weights=hit[ok], minlength=n_rows * n_lv).reshape(n_rows, n_lv)
                    e_own = np.bincount(own, weights=pi[ok], minlength=n_rows * n_lv).reshape(n_rows, n_lv)
                    h = np.clip(h_own_season.reshape(n_stp, n_lv)[stp] - h_own, 0.0, None)
                    e = np.clip(e_own_season.reshape(n_stp, n_lv)[stp] - e_own, 0.0, None)
                    values = (h + k * values) / (e + k)
                tag = "t" if kind == "targets" else "c"
                for i in range(n_lv):
                    out[f"{tag}_{d}{i}"] = values[:, i]
    return out


def situation_counts(pp: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """Real targets and designed carries in each level of each situation, by game, team and role
    (QB, RB1, ...; TEAM for the team's): columns 'n' + players.lift_columns."""
    frames = []
    for kind in USAGE:
        plays, who = _usage_plays(pp, kind)
        levels = play_levels(plays)
        role = exp[exp["role"] != ""].set_index(["game", "team", "player"])["role"]
        plays = plays.assign(role=role.reindex(pd.MultiIndex.from_arrays([plays["game"], plays["team"], plays[who]]))
                             .fillna("").to_numpy())
        dims = P.TARGET_DIMS if kind == "targets" else P.CARRY_DIMS
        names = [f"n{c}" for c in P.lift_columns(kind)]
        onehot = np.zeros((len(plays), len(names)))
        col = 0
        for d in dims:
            ok = levels[d] >= 0
            onehot[np.flatnonzero(ok), col + levels[d][ok]] = 1.0
            col += len(P.SITUATIONS[d])
        counts = pd.DataFrame(onehot, columns=names).assign(game=plays["game"], team=plays["team"], role=plays["role"])
        by_role = counts[counts["role"] != ""].groupby(["game", "team", "role"], as_index=False)[names].sum()
        team = counts.groupby(["game", "team"], as_index=False)[names].sum().assign(role="TEAM")
        frames.append(pd.concat([by_role, team], ignore_index=True).set_index(["game", "team", "role"]))
    return pd.concat(frames, axis=1).fillna(0.0).reset_index()


def real_defences(log: pd.DataFrame) -> pd.DataFrame:
    """Each team's defence in each real game, with its DraftKings points (players.defence_points
    over a box score built as the engine keeps one): one row per game and team."""
    games = log.drop_duplicates("game")[["game"]].reset_index(drop=True)
    side = log["home_off"].to_numpy(int)
    off_side = np.where(side == 1, 0, 1)            # 0: home offence, 1: away
    def_side = 1 - off_side
    g = log["game"].map(pd.Series(np.arange(len(games)), index=games["game"])).to_numpy()
    n = len(games)
    kinds = ("sacks", "interceptions", "fumbles_lost", "defence_td", "return_td", "safeties")
    box = {k: np.zeros((2, n)) for k in kinds}
    ev = log["event"].to_numpy()
    scrim = np.isin(ev, ["pass", "sack", "scramble", "run"])
    np.add.at(box["sacks"], (off_side[ev == "sack"], g[ev == "sack"]), 1)
    m = scrim & (log["interception"].to_numpy() == 1)
    np.add.at(box["interceptions"], (off_side[m], g[m]), 1)
    m = scrim & (log["fumble_lost"].to_numpy() == 1)
    np.add.at(box["fumbles_lost"], (off_side[m], g[m]), 1)
    m = scrim & (log["def_td"].to_numpy() == 1)
    np.add.at(box["defence_td"], (def_side[m], g[m]), 1)
    m = ~scrim & (log["def_td"].to_numpy() == 1)
    np.add.at(box["return_td"], (def_side[m], g[m]), 1)
    m = (ev == "kickoff") & (log["touchdown"].to_numpy() == 1)
    np.add.at(box["return_td"], (off_side[m], g[m]), 1)
    m = log["safety"].to_numpy() == 1
    np.add.at(box["safeties"], (def_side[m], g[m]), 1)
    pts = team_points(log).reindex(games["game"])
    box["points"] = np.vstack([pts["home"].to_numpy(float), pts["away"].to_numpy(float)])
    teams = log.assign(_home=np.where(side == 1, log["offence"], log["defence"]),
                       _away=np.where(side == 1, log["defence"], log["offence"]))
    names = teams.groupby("game")[["_home", "_away"]].first().reindex(games["game"])
    return pd.concat([pd.DataFrame({"game": games["game"], "team": names[f"_{s}"].to_numpy(), "role": "DST",
                                    "dk": P.defence_points(box, i)}) for i, s in enumerate(("home", "away"))],
                     ignore_index=True)


def real_roles(exp: pd.DataFrame, lines: pd.DataFrame, defences: pd.DataFrame,
               situations: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each role's real line and DraftKings points in each game: one row per game, team and role;
    with situations (situation_counts), its counts in each situation, and the team's (TEAM rows)."""
    r = exp[exp["role"] != ""][["game", "team", "player", "role"]]
    r = r.merge(lines, on=["game", "team", "player"], how="left").fillna({s: 0.0 for s in P.STATS})
    r["dk"] = P.draftkings({s: r[s].to_numpy(float) for s in P.STATS})
    out = pd.concat([r, defences], ignore_index=True)
    if situations is not None:
        teams = out[["game", "team"]].drop_duplicates()
        s = situations.merge(teams, on=["game", "team"])
        out = out.merge(s[s["role"] != "TEAM"], on=["game", "team", "role"], how="left")
        out = pd.concat([out, s[s["role"] == "TEAM"]], ignore_index=True)
        cols = [c for c in s if c.startswith("n")]
        out[cols] = out[cols].fillna(0.0)
    return out


def dropback_records(pp: pd.DataFrame) -> pd.DataFrame:
    """Each passer's dropbacks, sacks and scrambles with each team in each half-season (`half`:
    odd or even weeks, as replay_players splits them): one row per season, half, team and passer."""
    db = pp[pp["event"].isin(["pass", "sack", "scramble"]) & pp["passer"].notna()]
    out = pd.DataFrame({"season": db["season"], "half": db["week"] % 2, "team": db["team"], "passer": db["passer"],
                        "dropbacks": 1.0, "sack": (db["event"] == "sack").astype(float),
                        "scramble": (db["event"] == "scramble").astype(float)})
    return out.groupby(["season", "half", "team", "passer"], as_index=False).sum()


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def passer_shifts(records: pd.DataFrame, exp: pd.DataFrame, part: pd.DataFrame, season: int,
                  half: int) -> dict[str, np.ndarray]:
    """How far each game's passer (exp's, the quarterback who throws) moves its offence's sack
    and scramble habits, in log-odds, for the games of one half-season (part, as replay_players
    plays them; records: dropback_records): PASSER_WEIGHT times the passer's own rate outside
    this half-season less the team's in the other half, each shrunk toward the league's, the
    passer's by PASSER_PRIOR dropbacks and the team's as the engine shrinks its habits (the
    pseudo-count 1 / (sd^2 p (1 - p)), with sd from models.ENDING_SD and p the league's rate).
    Shape (2, len(part)): home and away."""
    cols = ["dropbacks", "sack", "scramble"]
    total = records[cols].sum()
    here = (records["season"] == season) & (records["half"] == half)
    own = records[~here].groupby("passer")[cols].sum()
    other = records[(records["season"] == season) & (records["half"] != half)].groupby("team")[cols].sum()
    who = exp.loc[exp["passer"].astype(bool)].drop_duplicates(["game", "team"]).set_index(["game", "team"])["player"]
    out = {k: np.zeros((2, len(part))) for k in ("sack", "scramble")}
    for i, side in enumerate(("home_team", "away_team")):
        passer = who.reindex(pd.MultiIndex.from_arrays([part["game"], part[side]])).to_numpy()
        q, t = own.reindex(passer).fillna(0.0), other.reindex(part[side].to_numpy()).fillna(0.0)
        for k, shift in out.items():
            league = total[k] / total["dropbacks"]
            prior = 1.0 / (ENDING_SD[ENDING_HABITS[k]] ** 2 * league * (1.0 - league))
            mine = (q[k] + PASSER_PRIOR[k] * league) / (q["dropbacks"] + PASSER_PRIOR[k])
            team = (t[k] + prior * league) / (t["dropbacks"] + prior)
            shift[i] = PASSER_WEIGHT * (_logit(mine.to_numpy()) - _logit(team.to_numpy()))
    return out


# ---------------------------------------------------------------------------------- replays
def roster_frame(exp: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """The players of each game of `part` (ordered as teams.replay plays them), for players.Rosters."""
    order = pd.Series(np.arange(len(part)), index=part["game"].to_numpy())
    side = pd.concat([pd.Series(0, index=pd.MultiIndex.from_arrays([part["game"], part["home_team"]])),
                      pd.Series(1, index=pd.MultiIndex.from_arrays([part["game"], part["away_team"]]))])
    e = exp[exp["game"].isin(order.index)]
    key = pd.MultiIndex.from_arrays([e["game"], e["team"]])
    lifts = [c for c in P.lift_columns("targets") + P.lift_columns("carries") if c in e]
    return pd.DataFrame({"game": e["game"].map(order).to_numpy(), "side": side.reindex(key).to_numpy(),
                         "player": e["player"].to_numpy(), "position": e["position"].to_numpy(),
                         "passer": e["passer"].to_numpy(), **{c: e[c].to_numpy() for c in USAGE + ["db"] + lifts},
                         "role": e["role"].to_numpy()}).dropna(subset=["side"]).astype({"side": int})


def replay_players(model, real_log: pd.DataFrame, games: pd.DataFrame, exp: pd.DataFrame, seasons, reps: int = 2,
                   seed: int = 0, qmap=None, log=lambda msg: None, passers: pd.DataFrame | None = None,
                   logs: list | None = None) -> pd.DataFrame:
    """Replay each half of each season with every team's habits measured on the other half (as
    tendencies.replay_halves does) and each game's players (exp, with roles); with passers
    (dropback_records), each game's sack and scramble habits moved by its passer's own record
    (passer_shifts). Returns one row per replayed game ('<game>#<rep>'), team and role, with the
    role's line, DraftKings points and counts in each situation (and the team's, as TEAM rows).
    With `logs` (a list), each half's event log is added to it (logging changes no draw)."""
    qmap = qmap or T.QualityMap(model, seed=seed)
    out = []
    for season in seasons:
        for half in (0, 1):
            this = (real_log["season"] == season) & (real_log["week"] % 2 == half)
            other = real_log[(real_log["season"] == season) & ~this]
            part = games[(games["season"] == season) & (games["week"] % 2 == half)]
            part = part.dropna(subset=["spread_line", "total_line"]).reset_index(drop=True)
            if len(part) == 0:
                continue
            coaches = T.head_coaches(part) if "home_coach" in part else None
            style = T.team_style(other, model, history=real_log[~this], coaches=coaches, games=games, qmap=qmap)
            frame = roster_frame(exp, part)
            rosters = P.Rosters.from_frame(frame, len(part)).repeat(reps)
            box = P.Box(rosters, np.random.default_rng([seed, season, half, 7]), track=True)
            shifts = None if passers is None else passer_shifts(passers, exp, part, season, half)
            stats, events = T.replay(model, part, style, reps=reps, seed=seed * 10000 + season * 2 + half, qmap=qmap,
                                     log_games=logs is not None, on_play=box.on_play, on_try=box.on_try, shifts=shifts)
            out.append(_sim_rows(part, frame, rosters, box, stats, reps))
            if logs is not None:
                logs.append(events.assign(season=season, week_half=half))
        log(f"replayed {season}")
    return pd.concat(out, ignore_index=True)


def _sim_rows(part, frame, rosters, box, stats, reps) -> pd.DataFrame:
    role_of = dict(zip(zip(frame["game"], frame["side"], frame["player"]), frame["role"]))
    sit_names = [f"n{c}" for c in P.lift_columns("targets") + P.lift_columns("carries")]
    sit = np.concatenate([box.situations["targets"], box.situations["carries"]], axis=-1)
    g, s, slot = np.nonzero(rosters.player != "")
    player = rosters.player[g, s, slot]
    roles = np.array([role_of.get((gi // reps, si, p), "") for gi, si, p in zip(g, s, player)], dtype=object)
    keep = roles != ""
    g, s, slot, player, roles = g[keep], s[keep], slot[keep], player[keep], roles[keep]
    name = np.char.add(np.char.add(part["game"].to_numpy().astype(str)[g // reps], "#"), (g % reps).astype(str))
    teams = np.where(s == 0, part["home_team"].to_numpy()[g // reps], part["away_team"].to_numpy()[g // reps])
    rows = pd.DataFrame({"game": name, "team": teams, "player": player, "role": roles,
                         **{k: box.stats[k][g, s, slot] for k in P.STATS}})
    rows["dk"] = P.draftkings({k: rows[k].to_numpy(float) for k in P.STATS})
    rows = pd.concat([rows, pd.DataFrame(sit[g, s, slot], columns=sit_names)], axis=1)
    n = len(part) * reps
    gi = np.arange(n)
    names = np.char.add(np.char.add(part["game"].to_numpy().astype(str)[gi // reps], "#"), (gi % reps).astype(str))
    extra = []
    for side, h in ((0, "home"), (1, "away")):
        team = part[f"{h}_team"].to_numpy()[gi // reps]
        extra.append(pd.DataFrame({"game": names, "role": "DST", "dk": P.defence_points(stats, side), "team": team}))
        extra.append(pd.concat([pd.DataFrame({"game": names, "role": "TEAM", "team": team}),
                                pd.DataFrame(sit[:, side].sum(axis=1), columns=sit_names)], axis=1))
    return pd.concat([rows] + extra, ignore_index=True)


# ---------------------------------------------------------------------------------- comparison
def role_table(real: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    """DraftKings points by role, real against simulated: mean, sd, sd over the mean (cv), and
    the 90th and 99th percentiles."""
    rows = []
    for role in ROLES:
        a, b = real[real["role"] == role], sim[sim["role"] == role]
        row = {"role": role, "n_real": len(a), "n_sim": len(b)}
        for label, frame in (("real", a), ("sim", b)):
            dk = frame["dk"].to_numpy(float)
            row.update({f"mean_{label}": dk.mean(), f"sd_{label}": dk.std(), f"cv_{label}": dk.std() / dk.mean(),
                        f"p90_{label}": np.percentile(dk, 90), f"p99_{label}": np.percentile(dk, 99)})
        rows.append(row)
    return pd.DataFrame(rows).set_index("role")


def line_table(real: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    """Each line's mean by role, real and simulated (rows: role and line)."""
    out = []
    for role in ROLES[:-1]:
        a, b = real[real["role"] == role], sim[sim["role"] == role]
        for line in LINES:
            if a[line].mean() == 0 and b[line].mean() == 0:
                continue
            out.append({"role": role, "line": line, "real": a[line].mean(), "sim": b[line].mean(),
                        "sd_real": a[line].std(), "sd_sim": b[line].std()})
    return pd.DataFrame(out).set_index(["role", "line"])


def situation_table(real: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    """Each role's share of its team's targets and designed carries in each level of each
    situation, real against simulated (rows: kind, dimension and level), with the team's count
    a game in that level."""
    rows = []
    for kind, roles in SITUATION_ROLES.items():
        dims = P.TARGET_DIMS if kind == "targets" else P.CARRY_DIMS
        cols = iter(P.lift_columns(kind))
        for d in dims:
            for level in P.SITUATIONS[d]:
                col = f"n{next(cols)}"
                row = {"kind": kind, "dim": d, "level": level}
                for label, frame in (("real", real), ("sim", sim)):
                    if col not in frame:
                        continue
                    team = frame[frame["role"] == "TEAM"]
                    total = team[col].sum()
                    row[f"per_game_{label}"] = total / max(len(team), 1)
                    for role in roles:
                        got = frame.loc[frame["role"] == role, col].sum()
                        row[f"{role}_{label}"] = got / total if total > 0 else np.nan
                rows.append(row)
    return pd.DataFrame(rows).set_index(["kind", "dim", "level"])


def wide(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per game and team: each role's DraftKings points, and the opponent's as o_<role>."""
    w = frame[frame["role"].isin(ROLES)].pivot_table(index=["game", "team"], columns="role", values="dk",
                                                     aggfunc="first")
    w = w.reset_index()
    other = w.rename(columns={r: f"o_{r}" for r in ROLES if r in w}).rename(columns={"team": "o_team"})
    both = w.merge(other, on="game")
    return both[both["team"] != both["o_team"]].reset_index(drop=True)


def _corr(w: pd.DataFrame, a: str, b: str) -> float:
    x = w[[a, b]].dropna()
    return float(np.corrcoef(x[a], x[b])[0, 1]) if len(x) > 2 else np.nan


def pair_table(real: pd.DataFrame, sim: pd.DataFrame, boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Correlations of DraftKings points between roles, real against simulated, with the real
    figure's bootstrap sd (games resampled)."""
    wr, ws = wide(real), wide(sim)
    pairs = [(f"{a}", f"{b}", "teammates") for a, b in TEAMMATES] + [(a, f"o_{b}", "opponents") for a, b in OPPONENTS]
    rng = np.random.default_rng(seed)
    real_games = wr["game"].unique()
    by_game = {g: i for i, g in enumerate(real_games)}
    gi = wr["game"].map(by_game).to_numpy()
    rows_of = [np.flatnonzero(gi == i) for i in range(len(real_games))]
    boots = []
    for _ in range(boot):
        pick = rng.integers(0, len(real_games), len(real_games))
        boots.append(wr.iloc[np.concatenate([rows_of[i] for i in pick])])
    out = []
    for a, b, kind in pairs:
        if a not in wr or b not in wr:
            continue
        out.append({"pair": f"{a} ~ {b.replace('o_', 'opp ')}", "kind": kind, "real": _corr(wr, a, b),
                    "sd": np.std([_corr(x, a, b) for x in boots]), "sim": _corr(ws, a, b)})
    return pd.DataFrame(out).set_index("pair")
