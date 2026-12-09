"""Real games from nflverse play-by-play, as event logs (see log.py)."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .log import RESTART, RUNNING, STOPPED, clock_after, late_window
from .models import PRE_SNAP

COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team", "posteam", "defteam", "qtr",
    "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining", "down", "ydstogo", "yardline_100",
    "play_type", "play_type_nfl", "yards_gained", "complete_pass", "incomplete_pass", "interception", "fumble_lost",
    "touchdown", "td_team", "safety", "out_of_bounds", "first_down", "penalty", "penalty_team", "penalty_yards",
    "field_goal_result", "kick_distance", "extra_point_result", "two_point_conv_result", "two_point_attempt",
    "qb_spike", "qb_kneel", "qb_scramble", "sack", "no_huddle", "shotgun", "timeout_team", "posteam_score",
    "defteam_score", "spread_line", "total_line", "air_yards", "pass_attempt", "rush_attempt", "return_touchdown",
    "touchback", "desc", "aborted_play",
]
NOT_EVENTS = ["GAME_START", "END_QUARTER", "END_GAME", "COMMENT"]


def read_pbp(directory: str = "data/raw/pbp", seasons=None) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(directory, "play_by_play_*.csv.gz")))
    if seasons is not None:
        files = [f for f in files if int(f.split("_")[-1].split(".")[0]) in set(seasons)]
    if not files:
        raise FileNotFoundError(f"no play-by-play files in {directory}")
    frames = [pd.read_csv(f, usecols=lambda c: c in COLUMNS, low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True).sort_values(["game_id", "play_id"], kind="stable").reset_index(drop=True)


def classify(p: pd.DataFrame) -> np.ndarray:
    t, pt = p["play_type_nfl"], p["play_type"]
    return np.select(
        [t == "TIMEOUT", t == "KICK_OFF", t == "PUNT", t == "FIELD_GOAL", t == "XP_KICK",
         (t == "PAT2") | (p["two_point_attempt"] == 1), t == "PENALTY", p["qb_spike"] == 1, p["qb_kneel"] == 1,
         p["sack"] == 1, p["qb_scramble"] == 1, pt == "pass", pt == "run", pt == "punt", pt == "field_goal"],
        ["timeout", "kickoff", "punt", "field_goal", "extra_point", "two_point", "penalty", "spike", "kneel",
         "sack", "scramble", "pass", "run", "punt", "field_goal"], "other")


def events_from_pbp(p: pd.DataFrame) -> pd.DataFrame:
    """Turn nflverse rows into the event log. Rows that are not events (game start, end
    of quarter) are dropped; a timeout belongs to the offence of the next snap."""
    p = p[p["play_type_nfl"].notna() & ~p["play_type_nfl"].isin(NOT_EVENTS)].copy()
    p = p[p["qtr"].notna()].reset_index(drop=True)
    event = classify(p)
    timeout = event == "timeout"
    # The offence and the score at a timeout come from the next snap in the same game.
    for col in ("posteam", "defteam", "posteam_score", "defteam_score", "down", "ydstogo", "yardline_100"):
        nxt = p[col].where(~timeout).groupby(p["game_id"]).bfill()
        p[col] = p[col].where(~timeout, nxt)
    # The clock on a timeout row is that of the snap before it; the timeout really came at
    # the clock of the next snap (the clock does not run from a timeout to the snap).
    for col in ("quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining"):
        nxt = p[col].where(~timeout).groupby([p["game_id"], p["qtr"]]).bfill()
        p[col] = p[col].where(~timeout, nxt.fillna(p[col]))
    game = p["game_id"]
    qtr = p["qtr"].clip(upper=5).astype(int)
    half = np.where(qtr <= 2, 1, np.where(qtr <= 4, 2, 3))
    home_off = (p["posteam"] == p["home_team"]).astype(int)

    # Timeouts left before each event: three a half, two in (regular-season) overtime.
    by_home = timeout & (p["timeout_team"] == p["home_team"]).to_numpy()
    by_away = timeout & (p["timeout_team"] == p["away_team"]).to_numpy()
    key = [game, half]
    used_home = pd.Series(by_home.astype(int)).groupby(key).cumsum() - by_home
    used_away = pd.Series(by_away.astype(int)).groupby(key).cumsum() - by_away
    allowed = np.where(half == 3, np.where(p["season_type"] == "POST", 3, 2), 3)
    home_to, away_to = (allowed - used_home).clip(lower=0), (allowed - used_away).clip(lower=0)
    off_to = np.where(home_off == 1, home_to, away_to)
    def_to = np.where(home_off == 1, away_to, home_to)
    by_off = np.where(timeout, ((by_home & (home_off == 1)) | (by_away & (home_off == 0))).astype(float), np.nan)

    pen_signed = np.where(p["penalty_team"] == p["posteam"], -1, 1) * p["penalty_yards"].fillna(0)
    scored_by_off = (p["touchdown"] == 1) & (p["td_team"] == p["posteam"])
    log = pd.DataFrame({
        "game": game, "season": p["season"], "week": p["week"], "season_type": p["season_type"],
        "qtr": qtr, "clock": p["quarter_seconds_remaining"], "half_sec": p["half_seconds_remaining"],
        "game_sec": p["game_seconds_remaining"].where(qtr <= 4, 0), "home_off": home_off,
        "off_score": p["posteam_score"], "def_score": p["defteam_score"], "off_to": off_to, "def_to": def_to,
        "event": event, "by_off": by_off, "down": p["down"], "togo": p["ydstogo"], "yl": p["yardline_100"],
        "yards": p["yards_gained"].fillna(0),
        "complete": p["complete_pass"].fillna(0), "interception": p["interception"].fillna(0),
        "fumble_lost": p["fumble_lost"].fillna(0), "touchdown": scored_by_off.astype(int),
        "def_td": ((p["touchdown"] == 1) & (p["td_team"] == p["defteam"])).astype(int),
        "safety": p["safety"].fillna(0), "oob": p["out_of_bounds"].fillna(0), "first_down": p["first_down"].fillna(0),
        "penalty": p["penalty"].fillna(0), "pen_yards": np.where(p["penalty"] == 1, pen_signed, 0),
        "fg_made": (p["field_goal_result"] == "made").astype(int), "kick_distance": p["kick_distance"],
        "xp_good": (p["extra_point_result"] == "good").astype(int),
        "two_pt_good": (p["two_point_conv_result"] == "success").astype(int),
        "no_huddle": p["no_huddle"].fillna(0), "shotgun": p["shotgun"].fillna(0), "air_yards": p["air_yards"],
        "touchback": p["touchback"].fillna(0),
        "pre_snap": ((event == "penalty") & p["desc"].str.match(PRE_SNAP).fillna(False).to_numpy()).astype(int),
    })
    log["seq"] = log.groupby("game").cumcount()
    same_qtr = log["game"].eq(log["game"].shift(-1)) & log["qtr"].eq(log["qtr"].shift(-1))
    log["elapsed"] = (log["clock"] - log["clock"].shift(-1)).where(same_qtr)

    # How the clock stood before each event: from the event before it in the same quarter.
    late = late_window(log["qtr"], log["half_sec"], log["game_sec"])
    change = log["home_off"].ne(log["home_off"].shift(-1)) & same_qtr & ~log["event"].isin(["kickoff"])
    turnover = (log["interception"] == 1) | (log["fumble_lost"] == 1)
    scored = (log["touchdown"] == 1) | (log["def_td"] == 1) | (log["safety"] == 1) | (log["fg_made"] == 1)
    incomplete = (log["event"] == "pass") & (log["complete"] == 0) & ~turnover
    changed = change & log["event"].isin(["pass", "run", "sack", "scramble"])
    # The two-minute warning stops the clock too.
    crossed = (log["qtr"].isin([2, 4]) & (log["clock"] > 120) & (log["clock"].shift(-1) <= 120))
    prev_same = (log["game"].eq(log["game"].shift()) & log["qtr"].eq(log["qtr"].shift())).to_numpy()
    before = np.full(len(log), STOPPED)
    for _ in range(4):            # a flag's effect depends on the clock before it, so settle in a few passes
        after = clock_after(log["event"], incomplete, log["oob"] == 1, scored, turnover, changed, late, before)
        after = np.where(crossed, STOPPED, after)
        before = np.where(prev_same, np.r_[STOPPED, after[:-1]], STOPPED)
    log["clock_before"] = before.astype(int)
    log["late"] = late.astype(int)
    return log


def games_table(p: pd.DataFrame) -> pd.DataFrame:
    """One row per game: teams, betting lines and the final score."""
    g = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), season_type=("season_type", "first"),
                                 home_team=("home_team", "first"), away_team=("away_team", "first"),
                                 spread_line=("spread_line", "first"), total_line=("total_line", "first"))
    return g.reset_index().rename(columns={"game_id": "game"})


def load_events(directory: str = "data/raw/pbp", seasons=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = read_pbp(directory, seasons)
    return events_from_pbp(p), games_table(p)
