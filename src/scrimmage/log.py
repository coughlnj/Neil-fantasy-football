"""The event log: one row per snap or timeout, the same for real and simulated games.

Columns
  game, seq          which game, and the order of events within it
  qtr                1-4, 5 for overtime
  clock              seconds left in the quarter when the event happened
  half_sec           seconds left in the half (in overtime: in overtime)
  game_sec           seconds left in regulation (0 in overtime)
  home_off           1 if the home team has the ball (for a kickoff: is receiving it)
  off_score, def_score, off_to, def_to   score and timeouts left before the event
  event              see EVENTS
  by_off             timeouts only: 1 if the offence called it
  down, togo, yl     down, yards to go, yards from the opponent's goal line
  yards              yards gained on the play (simulated: to where the next snap is, a flag
                     after the play included)
  own_yards          simulated snaps only: the play's own yards, to where it ended, as the
                     official play-by-play counts them (a real game's `yards`)
  complete, interception, fumble_lost, touchdown, def_td, safety, oob, first_down,
  penalty, pen_yards (+ helps the offence), fg_made, kick_distance, xp_good, two_pt_good,
  no_huddle, shotgun
  play_action        dropbacks (passes, sacks, scrambles) only: 1 if play-action, 0 if not;
                     NaN on other events, and where the charting is missing
  personnel          dropbacks and runs only: the offence's backs and tight ends ("11", "12",
                     "21", "13" or "other"); None on other events, and where it is missing
  clock_before       how the clock stood before the event: 0 stopped, 1 running,
                     2 restarted on the referee's signal (out of bounds or a penalty early in a half)
  elapsed            seconds off the game clock until the next event in the same quarter
Real games also carry nflverse's play_id, the season, week and season type, and the
offence and defence (team abbreviations); and kick_formation: on an "other" row with a flag
(nflverse's for a flag that wipes out a punt or a field goal, or comes before one), 1 in punt
formation, 2 in field goal formation, else 0 (from the play's text).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENTS = ["kickoff", "pass", "sack", "scramble", "run", "kneel", "spike", "punt", "field_goal", "extra_point",
          "two_point", "penalty", "timeout", "other"]
SCRIMMAGE = ["pass", "sack", "scramble", "run", "kneel", "spike"]
SNAPS = SCRIMMAGE + ["punt", "field_goal", "penalty"]      # downs a drive is made of
STOPPED, RUNNING, RESTART = 0, 1, 2


def late_window(qtr, half_sec, game_sec) -> np.ndarray:
    """Last two minutes of the first half or last five of the second: the clock stays
    stopped after a play out of bounds, and after a penalty."""
    qtr, half_sec, game_sec = (np.asarray(v) for v in (qtr, half_sec, game_sec))
    return ((qtr == 2) & (half_sec <= 120)) | ((qtr == 4) & (game_sec <= 300)) | (qtr >= 5) & (half_sec <= 120)


def clock_after(event, incomplete, oob, scored, turnover, change, late, before=None, flag=None,
                kick=None) -> np.ndarray:
    """How the clock stands after an event: stopped until the next snap, running, or
    restarted on the referee's signal. Same rule for real and simulated games.

    A flag that wipes out the snap (`flag`; by default the penalty events) restarts the clock
    only if it was running before (`before`, the clock state going into the event), and never
    late in a half. A flag in kick formation that wipes out a kick that was made (`kick`) stops
    it, as a kick does."""
    event = np.asarray(event)
    stopped = (np.isin(event, ["kickoff", "punt", "field_goal", "extra_point", "two_point", "timeout", "spike"])
               | np.asarray(incomplete, bool) | np.asarray(scored, bool) | np.asarray(turnover, bool)
               | np.asarray(change, bool))
    if kick is not None:
        stopped = stopped | np.asarray(kick, bool)
    flag = event == "penalty" if flag is None else np.asarray(flag, bool)
    if before is not None:
        stopped = stopped | (flag & (np.asarray(before) == STOPPED))
    out_or_flag = np.asarray(oob, bool) | flag
    return np.where(stopped, STOPPED, np.where(out_or_flag, np.where(late, STOPPED, RESTART), RUNNING))


def drives(log: pd.DataFrame) -> pd.DataFrame:
    """One row per drive: a run of downs by the same offence within a half.

    Columns: game, half, home_off, start_yl, start_half_sec, start_score_diff, plays,
    seconds, yards, first_downs, penalties, result (touchdown, field_goal, missed_fg,
    punt, interception, fumble, downs, safety, end_of_half, other), points."""
    snaps = log[log["event"].isin(SNAPS)].copy()
    half = np.where(snaps["qtr"] <= 2, 1, np.where(snaps["qtr"] <= 4, 2, 3))
    snaps["half"] = half
    new = ((snaps["game"] != snaps["game"].shift()) | (snaps["half"] != snaps["half"].shift())
           | (snaps["home_off"] != snaps["home_off"].shift()))
    snaps["drive"] = new.cumsum()
    last = snaps.groupby("drive").tail(1).set_index("drive")
    first = snaps.groupby("drive").head(1).set_index("drive")
    g = snaps.groupby("drive")
    out = pd.DataFrame({
        "game": first["game"], "half": first["half"], "home_off": first["home_off"], "start_yl": first["yl"],
        "start_half_sec": first["half_sec"], "start_score_diff": first["off_score"] - first["def_score"],
        "plays": g["event"].apply(lambda e: int(e.isin(SCRIMMAGE).sum())),
        "seconds": first["half_sec"] - last["half_sec"] + last["elapsed"].fillna(0),
        "yards": first["yl"] - last["yl"] + np.where(last["event"].isin(SCRIMMAGE), last["yards"].fillna(0), 0),
        "first_downs": g["first_down"].sum(), "penalties": g["penalty"].sum(),
    })
    ev = last["event"]
    result = np.select(
        [last["touchdown"] == 1, (ev == "field_goal") & (last["fg_made"] == 1), ev == "field_goal", ev == "punt",
         last["interception"] == 1, last["fumble_lost"] == 1, last["safety"] == 1,
         (last["down"] == 4) & ev.isin(SCRIMMAGE) & (last["first_down"] != 1)],
        ["touchdown", "field_goal", "missed_fg", "punt", "interception", "fumble", "safety", "downs"], "end_of_half")
    out["result"] = result
    out["points"] = np.select([result == "touchdown", result == "field_goal"], [7, 3], 0)
    return out.reset_index(drop=True)
