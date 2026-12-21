"""Real games from nflverse play-by-play, as event logs (see log.py)."""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from .log import RESTART, RUNNING, SCRIMMAGE, STOPPED, clock_after, late_window
from .models import PERSONNEL, PRE_SNAP

COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type", "home_team", "away_team", "posteam", "defteam", "qtr",
    "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining", "down", "ydstogo", "yardline_100",
    "play_type", "play_type_nfl", "yards_gained", "complete_pass", "incomplete_pass", "interception", "fumble_lost",
    "touchdown", "td_team", "safety", "out_of_bounds", "first_down", "penalty", "penalty_team", "penalty_yards",
    "penalty_type", "field_goal_result", "kick_distance", "extra_point_result", "two_point_conv_result",
    "two_point_attempt", "qb_spike", "qb_kneel", "qb_scramble", "sack", "no_huddle", "shotgun", "timeout_team",
    "posteam_score", "defteam_score", "spread_line", "total_line", "air_yards", "pass_attempt", "rush_attempt",
    "return_touchdown", "touchback", "desc", "aborted_play", "timeout", "home_coach", "away_coach",
    "receiver_player_id",
]
NOT_EVENTS = ["GAME_START", "END_QUARTER", "END_GAME", "COMMENT"]
# Fouls by the defence that give a first down only when their yards reach the line to gain.
# Every other one gives a first down whatever its yards (2021-26: of the no-play flags against
# the defence that moved the ball short of the line, each of these kinds left the down to play
# every time, and each other kind gave a first down every time).
NO_FIRST_DOWN = ("Defensive Offside", "Neutral Zone Infraction", "Encroachment", "Defensive Too Many Men on Field",
                 "Defensive Delay of Game", "Delay of Game", "Illegal Substitution", "Running Into the Kicker",
                 "Illegal Formation")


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


def place_timeouts(p: pd.DataFrame) -> pd.DataFrame:
    """Put each timeout where it was called.

    nflverse stamps a timeout with the game clock at the moment it was called, but often
    lists it one row late: after the play that was snapped at that very clock. The clock
    cannot run from a timeout to the next snap, so a timeout whose clock equals the
    event listed before it, while the clock then moves before the event after it (or the
    quarter ends: often a timeout before a last-second field goal), was called before
    that event. Such a timeout is moved to just before it. `p` holds one row per event,
    in listed order."""
    timeout = (p["play_type_nfl"] == "TIMEOUT").to_numpy()
    key = [p["game_id"], p["qtr"]]
    clock = p["quarter_seconds_remaining"]
    others = clock.where(~timeout)
    before = others.groupby(key).ffill()        # at a timeout: the clock of the event listed before it
    after = others.groupby(key).bfill().fillna(0.0)   # ... and of the event listed after it (0: none)
    position = pd.Series(np.arange(len(p), dtype=float), index=p.index)
    before_at = position.where(~timeout).groupby(key).ffill()
    late = timeout & (after < clock).to_numpy() & (before == clock).to_numpy()
    order = np.argsort(np.where(late, before_at - 0.5, position), kind="stable")
    return p.iloc[order].reset_index(drop=True)


def events_from_pbp(p: pd.DataFrame) -> pd.DataFrame:
    """Turn nflverse rows into the event log. Rows that are not events (game start, end
    of quarter) are dropped; timeouts are put where they were called, and a timeout
    belongs to the offence of the next snap."""
    p = p[p["play_type_nfl"].notna() & ~p["play_type_nfl"].isin(NOT_EVENTS)].copy()
    p = place_timeouts(p[p["qtr"].notna()].reset_index(drop=True))
    event = classify(p)
    timeout = event == "timeout"
    # The offence and the score at a timeout come from the next snap in the same game.
    for col in ("posteam", "defteam", "posteam_score", "defteam_score", "down", "ydstogo", "yardline_100"):
        nxt = p[col].where(~timeout).groupby(p["game_id"]).bfill()
        p[col] = p[col].where(~timeout, nxt)
    # The clock does not run from a timeout to the next snap: a timeout's clock is that of
    # the next event. Once timeouts are in place this only changes the few left out of step.
    for col in ("quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining"):
        nxt = p[col].where(~timeout).groupby([p["game_id"], p["qtr"]]).bfill()
        p[col] = p[col].where(~timeout, nxt.fillna(p[col]))
    game = p["game_id"]
    qtr = p["qtr"].clip(upper=5).astype(int)
    half = np.where(qtr <= 2, 1, np.where(qtr <= 4, 2, 3))
    home_off = (p["posteam"] == p["home_team"]).astype(int)

    # Timeouts left before each event: three a half, two in (regular-season) overtime. A
    # lost challenge also costs a timeout; it is flagged on the play itself.
    charged = timeout | (p["timeout"] == 1).to_numpy()
    by_home = timeout & (p["timeout_team"] == p["home_team"]).to_numpy()
    by_away = timeout & (p["timeout_team"] == p["away_team"]).to_numpy()
    spent_home = charged & (p["timeout_team"] == p["home_team"]).to_numpy()
    spent_away = charged & (p["timeout_team"] == p["away_team"]).to_numpy()
    key = [game, half]
    used_home = pd.Series(spent_home.astype(int)).groupby(key).cumsum() - spent_home
    used_away = pd.Series(spent_away.astype(int)).groupby(key).cumsum() - spent_away
    allowed = np.where(half == 3, np.where(p["season_type"] == "POST", 3, 2), 3)
    home_to, away_to = (allowed - used_home).clip(lower=0), (allowed - used_away).clip(lower=0)
    off_to = np.where(home_off == 1, home_to, away_to)
    def_to = np.where(home_off == 1, away_to, home_to)
    by_off = np.where(timeout, ((by_home & (home_off == 1)) | (by_away & (home_off == 0))).astype(float), np.nan)

    pen_signed = np.where(p["penalty_team"] == p["posteam"], -1, 1) * p["penalty_yards"].fillna(0)
    # nflverse lists a flag that wipes out a punt or a field goal, or comes before one, as an
    # unspecified play (here "other"), apart from the other flags that wipe out a snap.
    kick_flag = (event == "other") & (p["penalty"] == 1).to_numpy()
    no_play = (event == "penalty") | kick_flag
    scored_by_off = (p["touchdown"] == 1) & (p["td_team"] == p["posteam"])
    # A first down a flag gave whatever its yards: one on the defence of a kind that gives one
    # (NO_FIRST_DOWN), where nflverse counts a first down (none in files without the kind).
    if "penalty_type" in p:
        auto_first = ((p["penalty"] == 1) & (p["penalty_team"] == p["defteam"]) & p["penalty_type"].notna()
                      & ~p["penalty_type"].isin(NO_FIRST_DOWN) & (p["first_down"] == 1)).astype(int)
    else:
        auto_first = pd.Series(np.nan, index=p.index)
    log = pd.DataFrame({
        "game": game, "play_id": p["play_id"], "season": p["season"], "week": p["week"],
        "season_type": p["season_type"], "offence": p["posteam"], "defence": p["defteam"],
        "qtr": qtr, "clock": p["quarter_seconds_remaining"], "half_sec": p["half_seconds_remaining"],
        "game_sec": p["game_seconds_remaining"].where(qtr <= 4, 0), "home_off": home_off,
        "off_score": p["posteam_score"], "def_score": p["defteam_score"], "off_to": off_to, "def_to": def_to,
        "event": event, "by_off": by_off, "down": p["down"], "togo": p["ydstogo"], "yl": p["yardline_100"],
        "yards": p["yards_gained"].fillna(0),
        "complete": p["complete_pass"].fillna(0), "interception": p["interception"].fillna(0),
        "fumble_lost": p["fumble_lost"].fillna(0), "touchdown": scored_by_off.astype(int),
        "def_td": ((p["touchdown"] == 1) & (p["td_team"] == p["defteam"])).astype(int),
        "safety": p["safety"].fillna(0), "oob": p["out_of_bounds"].fillna(0), "first_down": p["first_down"].fillna(0),
        "auto_first": auto_first,
        # Every no-play row is a flag: nflverse leaves offsetting and declined ones unmarked.
        "penalty": np.where(event == "penalty", 1, p["penalty"].fillna(0)),
        "pen_yards": np.where(p["penalty"] == 1, pen_signed, 0),
        "fg_made": (p["field_goal_result"] == "made").astype(int), "kick_distance": p["kick_distance"],
        "xp_good": (p["extra_point_result"] == "good").astype(int),
        "two_pt_good": (p["two_point_conv_result"] == "success").astype(int),
        "no_huddle": p["no_huddle"].fillna(0), "shotgun": p["shotgun"].fillna(0), "air_yards": p["air_yards"],
        "touchback": p["touchback"].fillna(0),
        "onside": ((event == "kickoff")
                   & p["desc"].str.contains("onside", case=False).fillna(False).to_numpy()).astype(int),
        "target": ((event == "pass") & p["receiver_player_id"].notna().to_numpy()).astype(int),
        "pre_snap": (no_play & p["desc"].str.match(PRE_SNAP).fillna(False).to_numpy()).astype(int),
        "kick_formation": np.where(kick_flag, np.select(
            [p["desc"].str.contains("Punt formation|punts", case=False).fillna(False).to_numpy(),
             p["desc"].str.contains("Field Goal formation|field goal", case=False).fillna(False).to_numpy()],
            [1, 2], 0), 0).astype(np.int8),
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
    # A snap that hands the ball over stops it: a kneel on fourth down too.
    changed = change & log["event"].isin(SCRIMMAGE)
    # The two-minute warning stops the clock too.
    crossed = (log["qtr"].isin([2, 4]) & (log["clock"] > 120) & (log["clock"].shift(-1) <= 120))
    prev_same = (log["game"].eq(log["game"].shift()) & log["qtr"].eq(log["qtr"].shift())).to_numpy()
    # A flag in kick formation before the snap is a flag like any other; one after the kick
    # leaves the clock stopped, as the kick would have (2021-26: from such a flag to the next
    # snap, 7.6 seconds when the clock was stopped before it and 8.4 when it was running, about
    # a kick's own time; from one before the snap with the clock running, 8.1: it restarted).
    pre = log["pre_snap"].to_numpy() == 1
    flags, kicks = (log["event"] == "penalty").to_numpy() | (kick_flag & pre), kick_flag & ~pre
    before = np.full(len(log), STOPPED)
    for _ in range(4):            # a flag's effect depends on the clock before it, so settle in a few passes
        after = clock_after(log["event"], incomplete, log["oob"] == 1, scored, turnover, changed, late, before,
                            flag=flags, kick=kicks)
        after = np.where(crossed, STOPPED, after)
        before = np.where(prev_same, np.r_[STOPPED, after[:-1]], STOPPED)
    log["clock_before"] = before.astype(int)
    log["late"] = late.astype(int)
    return log


# Interim head coaches the play-by-play misses: from this week on, the fired coach is still
# listed for the rest of the season.
INTERIM_COACHES = {(2024, "NYJ"): ("Jeff Ulbrich", 6), (2024, "NO"): ("Darren Rizzi", 10)}


def games_table(p: pd.DataFrame) -> pd.DataFrame:
    """One row per game: teams, head coaches and betting lines."""
    coaches = {c: (c, "first") for c in ("home_coach", "away_coach") if c in p}
    g = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), season_type=("season_type", "first"),
                                 home_team=("home_team", "first"), away_team=("away_team", "first"),
                                 spread_line=("spread_line", "first"), total_line=("total_line", "first"), **coaches)
    g = g.reset_index().rename(columns={"game_id": "game"})
    return _interim_coaches(g) if coaches else g


def schedule_games(schedule: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """A week's regular-season games from the nflverse schedule (games.csv, one row per game_id)
    in games_table's columns: for a week the play-by-play doesn't have yet."""
    s = schedule[(schedule["season"] == season) & (schedule["week"] == week) & (schedule["game_type"] == "REG")]
    cols = ["game", "season", "week", "season_type", "home_team", "away_team", "spread_line", "total_line"]
    g = s.rename(columns={"game_id": "game", "game_type": "season_type"})
    coaches = [c for c in ("home_coach", "away_coach") if c in g]
    return _interim_coaches(g[cols + coaches].reset_index(drop=True)) if coaches else g[cols].reset_index(drop=True)


def latest_rosters(roster: pd.DataFrame) -> pd.DataFrame:
    """Each team's latest weekly roster in `roster` (nflverse's weekly rosters leave out a team on
    its bye, so the latest week out can miss some), and each player only on his latest."""
    latest = roster[roster["week"] == roster.groupby("team")["week"].transform("max")]
    latest = latest.sort_values("week", ascending=False, kind="stable")
    return latest[~(latest["gsis_id"].notna() & latest.duplicated("gsis_id"))].sort_index()


def _interim_coaches(g: pd.DataFrame) -> pd.DataFrame:
    for (season, team), (coach, week) in INTERIM_COACHES.items():
        for side in ("home", "away"):
            fix = (g["season"] == season) & (g[f"{side}_team"] == team) & (g["week"] >= week)
            g.loc[fix, f"{side}_coach"] = coach
    return g


def personnel_group(text) -> str | None:
    """The offence's personnel by backs (RB and FB) and tight ends, as one of
    models.PERSONNEL, from nflverse's offense_personnel in either of its formats ("1 RB, 1
    TE, 3 WR" to 2022; every position, linemen and quarterback included, from 2023)."""
    if not isinstance(text, str) or not text.strip():
        return None
    n: dict[str, int] = {}
    for count, pos in re.findall(r"(\d+)\s+([A-Z]+)", text):
        n[pos] = n.get(pos, 0) + int(count)
    group = f"{n.get('RB', 0) + n.get('FB', 0)}{n.get('TE', 0)}"
    return group if group in PERSONNEL else "other"


def read_looks(directory: str = "data/raw/nflverse", seasons=None) -> pd.DataFrame:
    """Play-action (FTN charting, from 2022) and personnel (participation, published after
    each season) by game and play_id, from the files scripts/fetch_nflverse.py downloads.
    Seasons without a file are left out."""
    def season(path):
        return int(re.findall(r"(\d{4})\.csv", path)[0])

    def files(pattern):
        found = sorted(glob.glob(os.path.join(directory, pattern)))
        return [f for f in found if seasons is None or season(f) in set(seasons)]

    parts = []
    for f in files("ftn_charting_*.csv"):
        t = pd.read_csv(f, usecols=["nflverse_game_id", "nflverse_play_id", "is_play_action"], low_memory=False)
        flag = t["is_play_action"].astype(str).str.lower().map({"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0})
        parts.append(pd.DataFrame({"game": t["nflverse_game_id"], "play_id": t["nflverse_play_id"],
                                   "play_action": flag}))
    ftn = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["game", "play_id", "play_action"])
    parts = []
    for f in files("pbp_participation_*.csv"):
        t = pd.read_csv(f, usecols=["nflverse_game_id", "play_id", "offense_personnel"], low_memory=False)
        parts.append(pd.DataFrame({"game": t["nflverse_game_id"], "play_id": t["play_id"],
                                   "personnel": [personnel_group(s) for s in t["offense_personnel"]]}))
    part = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["game", "play_id", "personnel"])
    ftn = ftn.dropna(subset=["play_id"]).drop_duplicates(["game", "play_id"])
    part = part.dropna(subset=["play_id"]).drop_duplicates(["game", "play_id"])
    for t in (ftn, part):
        t["play_id"] = t["play_id"].astype(float)
    return ftn.merge(part, on=["game", "play_id"], how="outer")


def add_looks(events: pd.DataFrame, looks: pd.DataFrame) -> pd.DataFrame:
    """Join play-action (dropbacks only) and personnel (runs and dropbacks) to an event log;
    NaN where the data has none."""
    keys = events[["game", "play_id"]].assign(play_id=events["play_id"].astype(float))
    got = keys.merge(looks, on=["game", "play_id"], how="left") if len(looks) else keys
    dropback = events["event"].isin(["pass", "sack", "scramble"]).to_numpy()
    snap = dropback | (events["event"] == "run").to_numpy()
    pa = got["play_action"].to_numpy(float) if "play_action" in got else np.full(len(events), np.nan)
    pers = got["personnel"].to_numpy(object) if "personnel" in got else np.full(len(events), None, dtype=object)
    return events.assign(play_action=np.where(dropback, pa, np.nan),
                         personnel=pd.Series(np.where(snap, pers, None), index=events.index).where(lambda s: s.notna()))


def load_events(directory: str = "data/raw/pbp", seasons=None, looks_dir: str | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real games as an event log, and one row per game (games_table). Looks (play-action and
    personnel) come from `looks_dir`, by default the nflverse folder next to `directory`."""
    p = read_pbp(directory, seasons)
    looks_dir = looks_dir or os.path.join(os.path.dirname(os.path.normpath(directory)), "nflverse")
    return add_looks(events_from_pbp(p), read_looks(looks_dir, seasons)), games_table(p)
