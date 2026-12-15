"""Players by role, real against simulated (phase 3): `python -m scrimmage players`.

Every regular-season game is replayed with its line and each team's habits (each half-season
with the habits of the other half, as `teams` does), and with the players who played in it
(snap counts). Each player gets the share of the ball they had in the team's other games that
season: targets a game at each depth and carries a game outside and inside the 5 over the
games they played, with PRIOR_GAMES games of their position's default (DEFAULT_USAGE) added
to steady short records. The quarterback who throws is the one with the most dropbacks a game.

Players are compared by role, ranked by those shares within each team's game: the
quarterback, running backs 1 and 2 (by touches), wide receivers 1 to 3 and the first tight
end (by targets), and the defence. For each role: DraftKings points (mean, sd, 90th and 99th
percentiles) and the box-score lines behind them, and correlations of points between
teammates and with opponents.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from . import players as P
from . import teams as T
from .benchmark import team_points
from .realdata import classify

PLAY_COLUMNS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "play_type", "play_type_nfl",
                "two_point_attempt", "two_point_conv_result", "qb_spike", "qb_kneel", "sack", "qb_scramble",
                "yardline_100", "yards_gained", "complete_pass", "interception", "fumble_lost", "touchdown", "td_team",
                "air_yards", "passer_player_id", "receiver_player_id", "rusher_player_id", "fumbled_1_player_id",
                "fumbled_1_team"]
# A player's targets a game at each depth and carries a game outside and inside the 5, before
# any record of their own: the old engine's defaults for a player without history, a quarter
# of a regular's (a quarterback's carries in full).
DEFAULT_USAGE = {"WR": ((0.3, 1.5, 1.0), (0.05, 0.0)), "TE": ((0.4, 1.2, 0.4), (0.0, 0.0)),
                 "RB": ((1.2, 0.4, 0.05), (5.0, 0.6)), "FB": ((1.2, 0.4, 0.05), (5.0, 0.6)),
                 "QB": ((0.0, 0.0, 0.0), (1.5, 0.2))}
DEFAULT_SCALE = {"QB": 1.0}
PRIOR_GAMES = 1.0
USAGE = [f"t{b}" for b in range(P.N_AIR)] + [f"r{z}" for z in range(P.N_ZONE)]
ROLES = ("QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "DST")
TEAMMATES = [("QB", "RB1"), ("QB", "WR1"), ("QB", "WR2"), ("QB", "WR3"), ("QB", "TE1"), ("RB1", "RB2"),
             ("RB1", "WR1"), ("RB1", "TE1"), ("WR1", "WR2"), ("WR1", "WR3"), ("WR2", "WR3"), ("WR1", "TE1"),
             ("QB", "DST"), ("RB1", "DST"), ("WR1", "DST")]
OPPONENTS = [("QB", "QB"), ("QB", "RB1"), ("QB", "WR1"), ("QB", "TE1"), ("RB1", "RB1"), ("WR1", "WR1"),
             ("RB1", "WR1"), ("QB", "DST"), ("RB1", "DST"), ("WR1", "DST"), ("DST", "DST")]
LINES = ["pass_yards", "pass_td", "interceptions", "carries", "rush_yards", "rush_td", "targets", "receptions",
         "rec_yards", "rec_td", "two_pt"]


# ---------------------------------------------------------------------------------- real games
def read_player_plays(pbp_dir: str = "data/raw/pbp", seasons=None) -> pd.DataFrame:
    """Regular-season dropbacks, runs and two-point tries with who threw, was targeted, carried
    and fumbled."""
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
    return pd.DataFrame({
        "game": p["game_id"], "season": p["season"], "week": p["week"], "team": p["posteam"], "event": event,
        "passer": p["passer_player_id"].where(~scramble, p["rusher_player_id"]),
        "receiver": p["receiver_player_id"], "rusher": p["rusher_player_id"],
        "fumbler": p["fumbled_1_player_id"].where(p["fumbled_1_team"] == p["posteam"]),
        "complete": p["complete_pass"].fillna(0).astype(int), "interception": p["interception"].fillna(0).astype(int),
        "fumble_lost": p["fumble_lost"].fillna(0).astype(int), "yards": p["yards_gained"].fillna(0.0),
        "td": ((p["touchdown"] == 1) & (p["td_team"] == p["posteam"])).astype(int),
        "air_yards": p["air_yards"], "yl": p["yardline_100"],
        "two_good": (two & (p["two_point_conv_result"] == "success").to_numpy()).astype(int),
    })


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


def usage_counts(pp: pd.DataFrame) -> pd.DataFrame:
    """Each player's targets at each depth, designed carries in each zone and dropbacks in each
    game: one row per game, team and player."""
    e = pp["event"]
    thrown = (e == "pass") & pp["receiver"].notna()
    depth = np.searchsorted(P.AIR_EDGES, pp["air_yards"].fillna(0).to_numpy(), side="left")
    zone = (pp["yl"] <= 5).astype(int).to_numpy()

    def rows(mask, who, name):
        return pp.loc[mask, ["game", "team", who]].set_axis(["game", "team", "player"], axis=1).assign(**{name: 1})

    parts = [rows(thrown & (depth == b), "receiver", f"t{b}") for b in range(P.N_AIR)]
    parts += [rows((e == "run") & pp["rusher"].notna() & (zone == z), "rusher", f"r{z}") for z in range(P.N_ZONE)]
    parts.append(rows(e.isin(["pass", "sack", "scramble"]) & pp["passer"].notna(), "passer", "db"))
    counts = pd.concat(parts, ignore_index=True).fillna(0.0)
    counts = counts.groupby(["game", "team", "player"], as_index=False).sum()
    for col in USAGE + ["db"]:
        if col not in counts:
            counts[col] = 0.0
    return counts


def expected_usage(roster: pd.DataFrame, counts: pd.DataFrame, prior_games: float = PRIOR_GAMES) -> pd.DataFrame:
    """Each player in each game they played (roster: who_played), with what they had a game in
    the team's other games that season (counts: usage_counts), PRIOR_GAMES games of their
    position's default added; and `games`, how many other games that was."""
    r = roster.merge(counts, on=["game", "team", "player"], how="left")
    cols = USAGE + ["db"]
    r[cols] = r[cols].fillna(0.0)
    key = [r["season"], r["team"], r["player"]]
    total = r[cols].groupby(key).transform("sum")
    games = r.groupby(key)["game"].transform("size") - 1
    prior = np.zeros((len(r), len(cols)))
    for position, (tgt, run) in DEFAULT_USAGE.items():
        m = (r["position"] == position).to_numpy()
        prior[m, :len(USAGE)] = np.r_[tgt, run] * DEFAULT_SCALE.get(position, 0.25)
    out = (total.to_numpy() - r[cols].to_numpy() + prior_games * prior) / (games.to_numpy()[:, None] + prior_games)
    return r[["game", "season", "week", "team", "player", "position", "snaps"]].assign(
        **{c: out[:, i] for i, c in enumerate(cols)}, games=games.to_numpy())


def assign_roles(exp: pd.DataFrame) -> pd.DataFrame:
    """exp with `passer` (the quarterback who throws: the most dropbacks a game, then the most
    games) and `role` (QB, RB1, RB2, WR1 to WR3, TE1; "" otherwise)."""
    e = exp.copy()
    is_qb = (e["position"] == "QB").astype(int)
    order = e.assign(_qb=is_qb).sort_values(["game", "team", "_qb", "db", "games"],
                                            ascending=[True, True, False, False, False], kind="stable")
    first = order.groupby(["game", "team"]).head(1).index
    e["passer"] = False
    e.loc[first, "passer"] = True
    e["role"] = ""
    e.loc[first, "role"] = "QB"
    touches = e[USAGE].sum(axis=1)
    targets = e[[f"t{b}" for b in range(P.N_AIR)]].sum(axis=1)
    for positions, score, names in ((("RB", "FB"), touches, ("RB1", "RB2")), (("WR",), targets, ("WR1", "WR2", "WR3")),
                                    (("TE",), targets, ("TE1",))):
        part = e[e["position"].isin(positions) & ~e["passer"]].assign(_s=score)
        part = part.sort_values(["game", "team", "_s", "games"], ascending=[True, True, False, False], kind="stable")
        rank = part.groupby(["game", "team"]).cumcount()
        for i, name in enumerate(names):
            e.loc[part.index[rank.to_numpy() == i], "role"] = name
    return e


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


def real_roles(exp: pd.DataFrame, lines: pd.DataFrame, defences: pd.DataFrame) -> pd.DataFrame:
    """Each role's real line and DraftKings points in each game: one row per game, team and role."""
    r = exp[exp["role"] != ""][["game", "team", "player", "role"]]
    r = r.merge(lines, on=["game", "team", "player"], how="left").fillna({s: 0.0 for s in P.STATS})
    r["dk"] = P.draftkings({s: r[s].to_numpy(float) for s in P.STATS})
    return pd.concat([r, defences], ignore_index=True)


# ---------------------------------------------------------------------------------- replays
def roster_frame(exp: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """The players of each game of `part` (ordered as teams.replay plays them), for players.Rosters."""
    order = pd.Series(np.arange(len(part)), index=part["game"].to_numpy())
    side = pd.concat([pd.Series(0, index=pd.MultiIndex.from_arrays([part["game"], part["home_team"]])),
                      pd.Series(1, index=pd.MultiIndex.from_arrays([part["game"], part["away_team"]]))])
    e = exp[exp["game"].isin(order.index)]
    key = pd.MultiIndex.from_arrays([e["game"], e["team"]])
    return pd.DataFrame({"game": e["game"].map(order).to_numpy(), "side": side.reindex(key).to_numpy(),
                         "player": e["player"].to_numpy(), "position": e["position"].to_numpy(),
                         "passer": e["passer"].to_numpy(), **{c: e[c].to_numpy() for c in USAGE},
                         "role": e["role"].to_numpy()}).dropna(subset=["side"]).astype({"side": int})


def replay_players(model, real_log: pd.DataFrame, games: pd.DataFrame, exp: pd.DataFrame, seasons, reps: int = 2,
                   seed: int = 0, qmap=None, log=lambda msg: None) -> pd.DataFrame:
    """Replay each half of each season with every team's habits measured on the other half (as
    tendencies.replay_halves does) and each game's players (exp, with roles). Returns one row per
    replayed game ('<game>#<rep>'), team and role, with the role's line and DraftKings points."""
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
            box = P.Box(rosters, np.random.default_rng([seed, season, half, 7]))
            stats, _ = T.replay(model, part, style, reps=reps, seed=seed * 10000 + season * 2 + half, qmap=qmap,
                                log_games=False, on_play=box.on_play, on_try=box.on_try)
            out.append(_sim_rows(part, frame, rosters, box, stats, reps))
        log(f"replayed {season}")
    return pd.concat(out, ignore_index=True)


def _sim_rows(part, frame, rosters, box, stats, reps) -> pd.DataFrame:
    role_of = dict(zip(zip(frame["game"], frame["side"], frame["player"]), frame["role"]))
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
    n = len(part) * reps
    gi = np.arange(n)
    names = np.char.add(np.char.add(part["game"].to_numpy().astype(str)[gi // reps], "#"), (gi % reps).astype(str))
    dst = [pd.DataFrame({"game": names, "role": "DST", "dk": P.defence_points(stats, side),
                         "team": part[f"{h}_team"].to_numpy()[gi // reps]}) for side, h in ((0, "home"), (1, "away"))]
    return pd.concat([rows] + dst, ignore_index=True)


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


def wide(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per game and team: each role's DraftKings points, and the opponent's as o_<role>."""
    w = frame.pivot_table(index=["game", "team"], columns="role", values="dk", aggfunc="first")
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
