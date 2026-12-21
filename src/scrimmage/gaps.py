"""The known gaps between simulated and real games (docs/simulator_plan.md), measured
the same way on both. `python -m scrimmage check` prints these tables after the classifier.

Each function takes an event log (log.py) and returns one value per row label, so a
table is the real and simulated columns side by side.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from .benchmark import RUSH_OR_PASS, play_yards, team_points
from .log import RESTART, RUNNING, SCRIMMAGE, STOPPED, drives

DROPBACKS = ["pass", "sack", "scramble"]


def _prep(log: pd.DataFrame) -> pd.DataFrame:
    e = log.sort_values(["game", "seq"], kind="stable").reset_index(drop=True)
    nxt = e.groupby("game", sort=False).shift(-1)
    same_q = (nxt["qtr"] == e["qtr"]).to_numpy()
    e["diff"] = e["off_score"] - e["def_score"]
    e["next_event"] = nxt["event"].where(same_q)
    e["next_by_off"] = nxt["by_off"].where(same_q)
    e["next_off"] = nxt["home_off"].where(same_q)
    e["after"] = nxt["clock_before"].where(same_q)       # how the clock stood going into the next event
    e["last_in_q"] = ~same_q
    e["ends_at"] = e["clock"] - M.play_duration(e["event"], play_yards(e), e["complete"])
    e["window"] = M.tempo_window(e["qtr"], e["half_sec"] - (e["clock"] - e["ends_at"]),
                                 e["game_sec"] - (e["clock"] - e["ends_at"]) * (e["qtr"] <= 4))
    return e


def _games(e: pd.DataFrame) -> int:
    return max(e["game"].nunique(), 1)


def plays_and_clock(e: pd.DataFrame) -> pd.Series:
    """Per game: plays, drives and where the clock goes."""
    n = _games(e)
    out = {
        "rush and pass plays (regulation)": (e["event"].isin(RUSH_OR_PASS) & (e["qtr"] <= 4)).sum() / n,
        "drives": len(drives(e)) / n,
        "punts": (e["event"] == "punt").sum() / n,
        "safeties": (e["safety"] == 1).sum() / n,
    }
    last = e[(e["event"] != "timeout") & (e["qtr"] <= 4)].groupby(["game", "qtr"]).tail(1)
    left = last.groupby("qtr")["clock"].mean()
    for q in (1, 2, 3, 4):
        out[f"seconds left at the end of Q{q} (last snap)"] = left.get(q, np.nan)
    out["seconds left at quarter ends, all four"] = last["clock"].sum() / n
    # Near the end of the first and third quarters: snap again, or let the quarter run out?
    moving = (e["event"].isin(RUSH_OR_PASS) & ~((e["event"] == "pass") & (e["complete"] == 0))
              & (e["interception"] == 0) & (e["fumble_lost"] == 0) & (e["touchdown"] == 0) & (e["def_td"] == 0)
              & (e["safety"] == 0) & (e["penalty"] == 0) & e["qtr"].isin([1, 3]) & (e["next_event"] != "timeout"))
    for lo, hi in ((20, 30), (30, 40), (40, 50)):
        c = moving & (e["ends_at"] > lo) & (e["ends_at"] <= hi)
        out[f"Q1/Q3: snap again with {lo}-{hi} s left"] = (~e.loc[c, "last_in_q"]).mean() if c.any() else np.nan
    return pd.Series(out)


def timeouts(e: pd.DataFrame) -> pd.Series:
    """Per game, by when and who; and the seconds a running clock runs before one."""
    n = _games(e)
    t = e[e["event"] == "timeout"]
    window = np.select([(t["qtr"] == 2) & (t["half_sec"] <= 120), (t["qtr"] == 4) & (t["game_sec"] <= 120),
                        (t["qtr"] == 4) & (t["game_sec"] <= 300), t["qtr"] >= 5],
                       ["first half, last 2:00", "Q4 last 2:00", "Q4 5:00-2:00", "overtime"], "earlier")
    caller = np.where(t["by_off"] == 1, "offence", "defence")
    out = {"timeouts (regulation)": (t["qtr"] <= 4).sum() / n}
    for w in ("earlier", "first half, last 2:00", "Q4 5:00-2:00", "Q4 last 2:00", "overtime"):
        for who in ("offence", "defence"):
            out[f"{w}: {who}"] = ((window == w) & (caller == who)).sum() / n
    before = e[e["event"].isin(RUSH_OR_PASS) & (e["next_event"] == "timeout") & (e["after"] != STOPPED)
               & e["elapsed"].notna()]
    runoff = (before["elapsed"] - (before["clock"] - before["ends_at"])).clip(0, 45)
    for label, early in (("first three quarters", True), ("late in a half", False)):
        for who, flag in (("offence", 1), ("defence", 0)):
            sel = ((before["window"] == 0) == early) & (before["next_by_off"] == flag)
            out[f"seconds run before a timeout, {label}: {who}"] = runoff[sel].mean() if sel.any() else np.nan
    return pd.Series(out)


def late_game(e: pd.DataFrame) -> pd.Series:
    """Clock management at the end of halves, kneel-downs, spikes, and how close games are late."""
    n = _games(e)
    out = {}
    dr = drives(e)
    h1 = dr[(dr["half"] == 1) & (dr["start_half_sec"] <= 120)]
    deep = h1[(h1["start_half_sec"] > 45) & (h1["start_yl"] >= 60)]
    out["first-half drives started in the last 2:00"] = len(h1) / n
    out["  of those, field goals"] = (h1["result"] == "field_goal").mean() if len(h1) else np.nan
    out["  started 0:45-2:00 at own 40 or worse: scored"] = (
        deep["result"].isin(["touchdown", "field_goal"]).mean() if len(deep) else np.nan)
    out["  started 0:45-2:00 at own 40 or worse: half ran out"] = (
        (deep["result"] == "end_of_half").mean() if len(deep) else np.nan)
    kneels = e[(e["event"] == "kneel") & e["qtr"].isin([2, 4])]
    out["kneel-downs (Q2, Q4)"] = len(kneels) / n
    out["  followed by a defence timeout"] = (
        ((kneels["next_event"] == "timeout") & (kneels["next_by_off"] == 0)).mean() if len(kneels) else np.nan)
    chances = e[e["event"].isin(SCRIMMAGE + ["punt", "field_goal"]) & (e["clock_before"] == RUNNING)
                & (((e["qtr"] == 2) & (e["half_sec"] <= 120)) | ((e["qtr"] == 4) & (e["game_sec"] <= 120) & (e["diff"] <= 0)))]
    spiked = chances["event"] == "spike"
    out["spikes"] = (e["event"] == "spike").sum() / n
    out["  per chance (running clock, last 2:00)"] = spiked.mean() if len(chances) else np.nan
    none_left = chances["off_to"] == 0
    out["  per chance with no timeouts left"] = spiked[none_left].mean() if none_left.any() else np.nan
    for label, mark in (("5:00", 300), ("2:00", 120)):
        first = e[(e["qtr"] == 4) & (e["game_sec"] <= mark)].groupby("game").head(1)
        out[f"games within 8 points with {label} left"] = (first["diff"].abs() <= 8).mean() if len(first) else np.nan
    return pd.Series(out)


def offence(e: pd.DataFrame) -> pd.Series:
    """Play outcomes, the backed-up zone, no-huddle use and the spread of final scores."""
    out = {}
    neutral = e[e["event"].isin(DROPBACKS) & e["qtr"].isin([1, 2, 3]) & (e["diff"].abs() <= 8)]
    passes = neutral[neutral["event"] == "pass"]
    out["completion rate (Q1-Q3, within 8)"] = passes["complete"].mean()
    out["interceptions per attempt"] = passes["interception"].mean()
    out["sacks per dropback"] = (neutral["event"] == "sack").mean()
    out["yards per attempt"] = play_yards(passes).mean()
    deep = e[e["event"].isin(RUSH_OR_PASS) & (e["yl"] >= 95)]
    out["inside own 5: sacks per snap"] = (deep["event"] == "sack").mean() if len(deep) else np.nan
    out["inside own 5: safeties per snap"] = deep["safety"].mean() if len(deep) else np.nan
    p = e[e["event"].isin(RUSH_OR_PASS) & (e["qtr"] <= 4) & (e["late"] == 0)]
    group = np.select([p["diff"] >= 1, p["diff"] == 0, p["diff"] >= -8], ["ahead", "tied", "down 1-8"], "down 9+")
    for g in ("ahead", "tied", "down 1-8", "down 9+"):
        out[f"no-huddle share, not late: {g}"] = p.loc[group == g, "no_huddle"].mean()
    pts = team_points(e)
    total, margin = pts["home"] + pts["away"], pts["home"] - pts["away"]
    out["game total points, sd"] = total.std()
    out["winning margin, sd"] = margin.std()
    out["correlation of the two teams' points"] = np.corrcoef(pts["home"], pts["away"])[0, 1]
    return pd.Series(out)


def looks(e: pd.DataFrame) -> pd.Series:
    """Shares of shotgun and play-action dropbacks, and of 11 personnel, by situation;
    counted where the data has the tag (play-action from 2022, personnel to the last season
    published)."""
    p = e[e["event"].isin(RUSH_OR_PASS) & (e["qtr"] <= 4)]
    dropback = p["event"].isin(DROPBACKS)
    pa = p["play_action"] if "play_action" in p else pd.Series(np.nan, index=p.index)
    pers = p["personnel"] if "personnel" in p else pd.Series(np.nan, index=p.index)
    late = M.late_situation(p["qtr"], p["half_sec"], p["game_sec"], p["diff"]) > 0
    when = {"all": np.ones(len(p), bool), "no huddle": (p["no_huddle"] == 1).to_numpy(),
            "behind 9+, not late": ((p["diff"] <= -9) & ~late).to_numpy(),
            "ahead 9+, not late": ((p["diff"] >= 9) & ~late).to_numpy(),
            "first quarter, within 8": ((p["qtr"] == 1) & (p["diff"].abs() <= 8)).to_numpy(),
            "late windows": late}
    out = {}
    for label, m in when.items():
        db = m & dropback.to_numpy()
        out[f"shotgun share of dropbacks: {label}"] = p.loc[db, "shotgun"].mean() if db.any() else np.nan
        out[f"shotgun share of runs: {label}"] = p.loc[m & ~dropback.to_numpy(), "shotgun"].mean()
        known = db & pa.notna().to_numpy()
        out[f"play-action share of dropbacks: {label}"] = pa[known].mean() if known.any() else np.nan
        known = m & pers.notna().to_numpy()
        out[f"11 personnel share: {label}"] = (pers[known] == "11").mean() if known.any() else np.nan
        out[f"21 personnel share: {label}"] = (pers[known] == "21").mean() if known.any() else np.nan
    return pd.Series(out)


def endings(e: pd.DataFrame) -> pd.Series:
    """How dropbacks end (models.ENDINGS), as shares of dropbacks, by situation; last-second
    throws from far out left out."""
    d = e[e["event"].isin(DROPBACKS) & (e["qtr"] <= 4) & ~((e["half_sec"] <= 8) & (e["yl"] >= 40)
                                                           & e["qtr"].isin([2, 4]))]
    ending = M.dropback_ending(d["event"], d.get("air_yards", np.nan))
    late = M.late_situation(d["qtr"], d["half_sec"], d["game_sec"], d["diff"]) > 0
    when = {"all": np.ones(len(d), bool), "no huddle": (d["no_huddle"] == 1).to_numpy(),
            "third down": (d["down"] == 3).to_numpy(), "behind 9+, not late": ((d["diff"] <= -9) & ~late).to_numpy(),
            "late windows": late}
    out = {}
    for label, m in when.items():
        for j, name in ((1, "thrown at or behind the line"), (2, "thrown 20+ yards"), (3, "sacks"), (4, "scrambles")):
            out[f"{name}: {label}"] = (ending[m] == j).mean() if m.any() else np.nan
    return pd.Series(out)


def _season(e: pd.DataFrame) -> pd.Series:
    """Each event's season: the log's own, or the one its game's id starts with (replayed games
    are named '<game id>#<rep>'); NaN where neither says (`simulate` numbers its games)."""
    if "season" in e and e["season"].notna().all():
        return e["season"].astype(int)
    year = e["game"].astype(str).str.extract(r"^((?:19|20)\d\d)_", expand=False)
    return pd.to_numeric(year, errors="coerce")


def kickoffs(e: pd.DataFrame) -> pd.Series:
    """Per game: kickoffs and onside kicks, when onside kicks come (by the quarter, the clock and
    the kicking side's score), and how often the kicking side keeps the ball. A kickoff's offence
    is the side receiving it."""
    n = _games(e)
    k = e[e["event"] == "kickoff"]
    onside = k["onside"] == 1 if "onside" in k else pd.Series(False, index=k.index)
    o = k[onside]
    lead = o["def_score"] - o["off_score"]
    out = {"kickoffs": len(k) / n, "onside kicks": len(o) / n}
    some = len(o) > 0
    out["  share in Q1-Q3"] = (o["qtr"] <= 3).mean() if some else np.nan
    out["  share from a side ahead or tied"] = (lead >= 0).mean() if some else np.nan
    out["  share in the last 5:00 of Q4"] = ((o["qtr"] == 4) & (o["game_sec"] <= 300)).mean() if some else np.nan
    out["  share the kicking side kept"] = (o["next_off"].notna() & (o["next_off"] != o["home_off"])).mean() \
        if some else np.nan
    behind = (k["qtr"] == 4) & (k["game_sec"] <= 300) & (k["def_score"] < k["off_score"])
    out["kickoffs in the last 5:00 of Q4 from a side behind: onside share"] = (
        onside[behind].mean() if behind.any() else np.nan)
    return pd.Series(out)


def flags(e: pd.DataFrame) -> pd.Series:
    """Per game: flags (rows with a penalty), by kind, by the side flagged and by season, and how
    the two teams' flags in a game go together (as a crew's own rate would move both). A flag that wipes
    out a kick is a real row of its own ('other'), and one before a try has no down; a kickoff's
    offence is the receiving side."""
    n = _games(e)
    f = e[e["penalty"] == 1]
    wiped = (f["event"] == "penalty") & f["down"].between(1, 4)
    out = {"flags": len(f) / n,
           "  wiping out a scrimmage snap": wiped.sum() / n,
           "    of those, before the snap": (wiped & (f["pre_snap"] == 1)).sum() / n if "pre_snap" in f else np.nan,
           "  on a scrimmage play that counts": f["event"].isin(SCRIMMAGE).sum() / n,
           "  on kicks and tries, or wiping one out": (~f["event"].isin(SCRIMMAGE) & ~wiped).sum() / n,
           "    of those, wiping out a punt or a field goal": (f["event"] == "other").sum() / n,
           "    of those, before a try": ((f["event"] == "penalty") & ~wiped).sum() / n,
           "  against the offence": (f["pen_yards"] < 0).sum() / n,
           "  against the defence": (f["pen_yards"] > 0).sum() / n}
    season = _season(e)
    for s in sorted(season.dropna().unique()):
        out[f"  in {int(s)}"] = (season.loc[f.index] == s).sum() / max(e.loc[season == s, "game"].nunique(), 1)
    sided = f[f["pen_yards"] != 0]
    on_home = (sided["pen_yards"] < 0) == (sided["home_off"] == 1)
    per = pd.DataFrame({"home": on_home.astype(int), "away": (~on_home).astype(int)}).groupby(sided["game"]).sum()
    per = per.reindex(e["game"].unique(), fill_value=0)
    out["the two teams' flags in a game: correlation"] = (
        np.corrcoef(per["home"], per["away"])[0, 1] if len(per) > 2 else np.nan)
    out["flags against both teams in a game: sd"] = (per["home"] + per["away"]).std()
    return pd.Series(out)


SECTIONS = (("plays and the clock", plays_and_clock), ("timeouts", timeouts),
            ("late in halves", late_game), ("offence and final scores", offence), ("looks", looks),
            ("how dropbacks end", endings), ("kickoffs", kickoffs), ("flags", flags))


def report(real: pd.DataFrame, sim: pd.DataFrame) -> dict[str, pd.DataFrame]:
    r, s = _prep(real), _prep(sim)
    return {title: pd.DataFrame({"real": f(r), "simulated": f(s)}) for title, f in SECTIONS}
