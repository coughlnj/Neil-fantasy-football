"""How real do simulated games look? Compare event logs of real and simulated games.

Two kinds of check:
  - distributions: the same statistics for real and simulated games side by side;
  - a classifier test: a model is trained to tell real games (or drives) from simulated
    ones. An AUC of 0.5 means it cannot; the features it leans on show what gives the
    simulator away.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .log import RUNNING, SCRIMMAGE, SNAPS, drives

RUSH_OR_PASS = ["pass", "sack", "scramble", "run"]


def play_yards(log: pd.DataFrame) -> pd.Series:
    """Each event's own yards, as the official play-by-play counts them: a real log's `yards`,
    and a simulated snap's `own_yards` (its `yards` run on through a flag after the play)."""
    if "own_yards" not in log:
        return log["yards"]
    return log["own_yards"].where(log["own_yards"].notna(), log["yards"])


def team_points(log: pd.DataFrame) -> pd.DataFrame:
    """Points scored by the home and away team in each game, by half."""
    e = log
    off_pts = (6 * e["touchdown"] + 3 * ((e["event"] == "field_goal") & (e["fg_made"] == 1))
               + ((e["event"] == "extra_point") & (e["xp_good"] == 1))
               + 2 * ((e["event"] == "two_point") & (e["two_pt_good"] == 1)))
    def_pts = 6 * e["def_td"] + 2 * e["safety"]
    home = np.where(e["home_off"] == 1, off_pts, def_pts)
    away = np.where(e["home_off"] == 1, def_pts, off_pts)
    half = np.where(e["qtr"] <= 2, 1, 2)
    frame = pd.DataFrame({"game": e["game"], "half": half, "home": home, "away": away})
    by_half = frame.groupby(["game", "half"])[["home", "away"]].sum().unstack(fill_value=0)
    by_half.columns = [f"{side}_h{h}" for side, h in by_half.columns]
    for col in ("home_h1", "home_h2", "away_h1", "away_h2"):
        if col not in by_half:
            by_half[col] = 0
    by_half["home"] = by_half["home_h1"] + by_half["home_h2"]
    by_half["away"] = by_half["away_h1"] + by_half["away_h2"]
    return by_half


def game_features(log: pd.DataFrame) -> pd.DataFrame:
    """One row per game of statistics that describe how it went."""
    e = log
    g = e.groupby("game")
    scrim = e[e["event"].isin(RUSH_OR_PASS)]
    scrim = scrim.assign(yards=play_yards(scrim))
    sg = scrim.groupby("game")
    pts = team_points(e)
    dr = drives(e)
    dg = dr.groupby("game")
    neutral = scrim[(scrim["late"] == 0) & ((scrim["off_score"] - scrim["def_score"]).abs() <= 8) & scrim["elapsed"].notna()
                    & (scrim["oob"] == 0) & ~((scrim["event"] == "pass") & (scrim["complete"] == 0))
                    & (scrim["touchdown"] == 0) & (scrim["interception"] == 0) & (scrim["fumble_lost"] == 0)]
    count = lambda mask: mask.groupby(e["game"]).sum()
    f = pd.DataFrame({
        "plays": sg.size(),
        "plays_home_share": sg["home_off"].mean(),
        "pass_rate": sg["event"].apply(lambda s: (s != "run").mean()),
        "yards_per_play": sg["yards"].mean(),
        "explosive_plays": scrim.assign(x=scrim["yards"] >= 20).groupby("game")["x"].sum(),
        "points_total": pts["home"] + pts["away"],
        "margin": (pts["home"] - pts["away"]).abs(),
        "home_margin": pts["home"] - pts["away"],
        "points_h1": pts["home_h1"] + pts["away_h1"],
        "drives": dg.size(),
        "three_and_outs": dg.apply(lambda d: ((d["plays"] <= 3) & (d["result"] == "punt")).sum()),
        "touchdowns": dg.apply(lambda d: (d["result"] == "touchdown").sum()),
        "punts": count(e["event"] == "punt"),
        "fg_attempts": count(e["event"] == "field_goal"),
        "turnovers": count((e["interception"] == 1) | (e["fumble_lost"] == 1)),
        "sacks": count(e["event"] == "sack"),
        "penalties": count(e["penalty"] == 1),
        "fourth_down_tries": count(e["event"].isin(RUSH_OR_PASS) & (e["down"] == 4)),
        "two_point_tries": count(e["event"] == "two_point"),
        "timeouts": count(e["event"] == "timeout"),
        "timeouts_h1": count((e["event"] == "timeout") & (e["qtr"] <= 2)),
        "timeouts_last2": count((e["event"] == "timeout") & (e["half_sec"] <= 120) & (e["qtr"] <= 4)),
        "spikes": count(e["event"] == "spike"),
        "kneels": count(e["event"] == "kneel"),
        "snaps_last2_h1": count(e["event"].isin(SNAPS) & (e["qtr"] == 2) & (e["half_sec"] <= 120)),
        "snaps_last2_h2": count(e["event"].isin(SNAPS) & (e["qtr"] == 4) & (e["half_sec"] <= 120)),
        "sec_per_play_neutral": neutral.groupby("game")["elapsed"].mean(),
        "overtime": g["qtr"].max().ge(5).astype(int),
    })
    return f.fillna(0.0)


def drive_features(log: pd.DataFrame) -> pd.DataFrame:
    """One row per drive, indexed by its game."""
    d = drives(log)
    out = d[["half", "start_yl", "start_half_sec", "start_score_diff", "plays", "seconds", "yards", "first_downs",
             "penalties", "points"]].copy()
    for r in ("punt", "touchdown", "field_goal", "missed_fg", "interception", "fumble", "downs", "end_of_half"):
        out[f"result_{r}"] = (d["result"] == r).astype(int)
    out.index = pd.Index(d["game"].to_numpy(), name="game")
    return out


def play_features(log: pd.DataFrame) -> pd.DataFrame:
    """One row per scrimmage play, indexed by its game: the situation, the call, what
    happened, the clock, and the play before it in the drive (its kind, yards and whether it
    moved the chains; none at a drive's first play)."""
    e = log[log["event"].isin(SCRIMMAGE + ["punt", "field_goal"])]
    e = (e.sort_values(["game", "seq"], kind="stable") if "seq" in e else e).copy()
    e["yards"] = play_yards(e)
    prev = e.groupby("game", sort=False).shift(1)
    half = np.minimum((e["qtr"].to_numpy(float) + 1) // 2, 3)
    same = ((prev["home_off"].to_numpy(float) == e["home_off"].to_numpy(float))
            & (np.minimum((prev["qtr"].to_numpy(float) + 1) // 2, 3) == half)
            & prev["event"].isin(SCRIMMAGE).to_numpy() & (prev["touchdown"].to_numpy(float) != 1))
    kind = np.select([prev["event"] == "run", (prev["event"] == "pass") & (prev["complete"] == 1),
                      prev["event"] == "pass", prev["event"] == "sack", prev["event"] == "scramble"],
                     [0, 1, 2, 3, 4], 5).astype(float)
    out = pd.DataFrame({
        "qtr": e["qtr"], "half_sec": e["half_sec"], "down": e["down"], "togo": e["togo"], "yl": e["yl"],
        "score_diff": e["off_score"] - e["def_score"], "off_to": e["off_to"], "def_to": e["def_to"],
        "clock_before": e["clock_before"], "yards": e["yards"], "complete": e["complete"],
        "first_down": e["first_down"], "touchdown": e["touchdown"], "turnover": e["interception"] + e["fumble_lost"],
        "oob": e["oob"], "penalty": e["penalty"], "elapsed": e["elapsed"].fillna(-1),
    })
    for ev in ("pass", "sack", "scramble", "run", "kneel", "spike", "punt", "field_goal"):
        out[f"is_{ev}"] = (e["event"] == ev).astype(int).to_numpy()
    out["prev_kind"] = np.where(same, kind, np.nan)
    out["prev_yards"] = np.where(same, prev["yards"].to_numpy(float), np.nan)
    out["prev_first_down"] = np.where(same, prev["first_down"].to_numpy(float), np.nan)
    out.index = pd.Index(e["game"].to_numpy(), name="game")
    return out


def compare(real: pd.DataFrame, sim: pd.DataFrame) -> pd.DataFrame:
    """Side-by-side mean, spread and range of each column."""
    cols = [c for c in real.columns if c in sim.columns]
    q = lambda d, p: d[cols].quantile(p)
    table = pd.DataFrame({
        "real mean": real[cols].mean(), "sim mean": sim[cols].mean(),
        "real sd": real[cols].std(), "sim sd": sim[cols].std(),
        "real p10": q(real, 0.1), "sim p10": q(sim, 0.1), "real p90": q(real, 0.9), "sim p90": q(sim, 0.9),
    })
    pooled = np.sqrt((table["real sd"] ** 2 + table["sim sd"] ** 2) / 2).replace(0, np.nan)
    table["gap (sd)"] = (table["sim mean"] - table["real mean"]) / pooled
    return table.round(3)


def classifier_test(real: pd.DataFrame, sim: pd.DataFrame, folds: int = 5, seed: int = 0, max_rows: int = 40000,
                    importance: bool = True) -> dict:
    """Train a model to tell real rows from simulated ones. Returns the cross-validated
    AUC (0.5: indistinguishable) and, with `importance`, how much each feature helps it.

    Rows are grouped by their index (the game, for the feature tables above): all rows of
    a game fall in the same fold. Otherwise the model is tested on games it has seen part
    of, and learns to tell them by their own run of scores and clock. Split row by row,
    one simulated replay of 2025-26 against another scores 0.55 at the play level; game
    by game 0.50."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    rng = np.random.default_rng(seed)
    cols = [c for c in real.columns if c in sim.columns]
    n = min(len(real), len(sim), max_rows)
    a = real[cols].iloc[rng.choice(len(real), n, replace=False)]
    b = sim[cols].iloc[rng.choice(len(sim), n, replace=False)]
    x = pd.concat([a, b], ignore_index=True).to_numpy(float)
    y = np.r_[np.ones(n), np.zeros(n)]
    groups = np.r_[np.char.add("real:", np.asarray(a.index).astype(str)),
                   np.char.add("sim:", np.asarray(b.index).astype(str))]
    aucs, imps = [], []
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups):
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                               l2_regularization=1.0, random_state=seed)
        model.fit(x[train], y[train])
        aucs.append(roc_auc_score(y[test], model.predict_proba(x[test])[:, 1]))
        if importance and len(imps) < 2:
            sub = test[rng.choice(len(test), min(len(test), 4000), replace=False)]
            r = permutation_importance(model, x[sub], y[sub], scoring="roc_auc", n_repeats=3, random_state=seed)
            imps.append(r.importances_mean)
    out = {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "rows_each": n}
    if imps:
        out["importance"] = pd.Series(np.mean(imps, axis=0), index=cols).sort_values(ascending=False).round(4)
    return out


def pace_table(log: pd.DataFrame) -> pd.DataFrame:
    """Seconds between snaps by how the clock stood after the play and the situation."""
    e = log[log["event"].isin(SNAPS) & log["elapsed"].notna()].copy()
    after = e.groupby("game")["clock_before"].shift(-1)
    e["after"] = after
    diff = e["off_score"] - e["def_score"]
    e["situation"] = np.select([e["late"] == 0, diff < 0, diff > 0], ["normal", "late, trailing", "late, leading"], "late, tied")
    e = e[e["after"].notna()]
    e["after"] = e["after"].map({0: "stopped", 1: "running", 2: "restarted"})
    return e.groupby(["situation", "after"])["elapsed"].describe(percentiles=[0.1, 0.5, 0.9])[["count", "mean", "10%", "50%", "90%"]].round(1)
