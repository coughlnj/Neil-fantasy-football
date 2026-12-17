import numpy as np
import pandas as pd
import pytest

from scrimmage import describe as D
from scrimmage import playbyplay as P
from scrimmage.realdata import COLUMNS, games_table, read_pbp

GAME = "2025_01_KC_DEN#0"           # KC at DEN, the first replay
# A simulated game's events and their texts. DEN has the ball where home_off is 1 (at a kickoff,
# DEN receives); scores and timeouts left are before the event, as the engine logs them.
EVENTS = [
    # A kickoff's down, distance and spot are the last play's in the engine's log.
    (dict(event="kickoff", touchback=1, down=3, togo=7, yl=12),
     "#P kicks 65 yards from KC 35 to end zone, Touchback."),
    # A flag after the play: 12 yards of the play's own, 15 to the next snap.
    (dict(event="pass", yl=75, complete=1, yards=27, own_yards=12, penalty=1, pen_yards=15, first_down=1,
          shotgun=1, air_yards=8, receiver="00-0000001"),
     "(15:00) (Shotgun) #P pass short right to #P to DEN 37 for 12 yards (#P). PENALTY on KC-#P, Unnecessary "
     "Roughness, 15 yards, enforced at DEN 37."),
    (dict(event="timeout", clock=860, yl=48, by_off=0), "Timeout #1 by KC at 14:20."),
    (dict(event="pass", clock=860, yl=48, interception=1, own_yards=0, air_yards=38, def_to=2),
     "(14:20) #P pass deep left intended for #P INTERCEPTED by #P at KC 10. #P to KC 25 for 15 yards (#P)."),
    # DEN, the defence, challenges and loses: a timeout the engine doesn't count.
    (dict(event="run", clock=840, home_off=0, yl=75, yards=6, own_yards=6, off_to=2),
     "(14:00) #P left end to KC 31 for 6 yards (#P). Denver challenged the first down ruling, and the play was "
     "Upheld. The ruling on the field stands. (Timeout #1.)"),
    (dict(event="penalty", clock=800, home_off=0, down=2, togo=4, yl=69, penalty=1, pen_yards=-5, pre_snap=1,
          shotgun=1, off_to=2),
     "(13:20) (Shotgun) PENALTY on KC-#P, False Start, 5 yards, enforced at KC 31 - No Play."),
    # A flag on a punt: the log holds it, the text its team and yards.
    (dict(event="punt", clock=790, home_off=0, down=4, togo=9, yl=74, penalty=1, off_to=2),
     "(13:10) (Punt formation) #P punts 50 yards to DEN 24, Center-#P, fair catch by #P. PENALTY on DEN-#P, Illegal "
     "Block Above the Waist, 10 yards, enforced at DEN 24."),
    (dict(event="sack", clock=780, yl=86, yards=-7, own_yards=-7, shotgun=1, def_to=2),
     "(13:00) (Shotgun) #P sacked at DEN 7 for -7 yards (#P)."),
    (dict(event="scramble", clock=740, down=2, togo=17, yl=93, yards=9, own_yards=9, oob=1, shotgun=1, def_to=2),
     "(12:20) (Shotgun) #P scrambles right end ran ob at DEN 16 for 9 yards (#P)."),
    (dict(event="punt", clock=700, down=4, togo=8, yl=84, def_to=2),
     "(11:40) (Punt formation) #P punts 60 yards to end zone, Center-#P, Touchback."),
    (dict(event="run", clock=690, home_off=0, yl=80, yards=80, own_yards=80, touchdown=1, off_to=2),
     "(11:30) #P right end for 80 yards, TOUCHDOWN."),
    (dict(event="extra_point", clock=680, home_off=0, down=0, togo=0, yl=15, xp_good=1, off_score=6, off_to=2),
     "#P extra point is GOOD, Center-#P, Holder-#P."),
    (dict(event="kickoff", clock=680, def_score=7, down=0, togo=0, yl=15, def_to=2),
     "#P kicks 61 yards from KC 35 to DEN 4. #P to DEN 25 for 21 yards (#P)."),
    # A pick returned for a touchdown, then a two-point run.
    (dict(event="pass", qtr=2, yl=75, interception=1, def_td=1, own_yards=0, def_score=7, def_to=2),
     "(15:00) (Shotgun) #P pass short right intended for #P INTERCEPTED by #P at DEN 30. #P for 30 yards, TOUCHDOWN."),
    (dict(event="two_point", qtr=2, clock=890, home_off=0, down=0, togo=0, yl=2, two_pt_good=1, off_score=13,
          off_to=2), "TWO-POINT CONVERSION ATTEMPT. #P rushes left end. ATTEMPT SUCCEEDS."),
    (dict(event="kickoff", qtr=2, clock=890, def_score=15, def_to=2),
     "#P kicks 65 yards from KC 35 to end zone, Touchback."),
    (dict(event="field_goal", qtr=2, clock=3, down=4, togo=6, yl=34, kick_distance=51, def_score=15, def_to=2),
     "(:03) (Field Goal formation) #P 51 yard field goal is BLOCKED by #P, Center-#P, Holder-#P."),
    (dict(event="kickoff", qtr=3, home_off=0, touchback=1, off_score=15),
     "#P kicks 65 yards from DEN 35 to end zone, Touchback."),
    (dict(event="kneel", qtr=3, clock=880, home_off=0, yl=75, yards=-1, own_yards=-1, off_score=15),
     "(14:40) #P kneels to KC 24 for -1 yards."),
    (dict(event="spike", qtr=4, clock=30, home_off=0, down=2, yl=40, off_score=15),
     "(:30) #P spiked the ball to stop the clock."),
    (dict(event="kickoff", qtr=5, clock=600, touchback=1, def_score=15, off_to=2, def_to=2),
     "#P kicks 65 yards from KC 35 to end zone, Touchback."),
    (dict(event="field_goal", qtr=5, clock=550, down=4, togo=3, yl=20, kick_distance=37, fg_made=1, def_score=15,
          off_to=2, def_to=2), "(9:10) (Field Goal formation) #P 37 yard field goal is GOOD, Center-#P, Holder-#P."),
]
GAMES = pd.DataFrame({"game": ["2025_01_KC_DEN"], "spread_line": [-3.5], "total_line": [47.5],
                      "home_coach": ["Sean Payton"], "away_coach": ["Andy Reid"]})


def game_log() -> pd.DataFrame:
    base = dict(game=GAME, qtr=1, clock=900, home_off=1, off_score=0, def_score=0, off_to=3, def_to=3, by_off=np.nan,
                down=1, togo=10, yl=75, yards=0, own_yards=np.nan, complete=0, interception=0, fumble_lost=0,
                touchdown=0, def_td=0, safety=0, oob=0, first_down=0, penalty=0, pen_yards=0, fg_made=0,
                kick_distance=np.nan, xp_good=0, two_pt_good=0, no_huddle=0, shotgun=0, air_yards=np.nan, touchback=0,
                pre_snap=0, clock_before=0, receiver=None, season_type="REG")
    log = pd.DataFrame([{**base, **row} for row, _ in EVENTS])
    q, c = log["qtr"], log["clock"]
    log["half_sec"] = np.where(q <= 4, c + 900 * q.isin([1, 3]), c)
    log["game_sec"] = np.where(q <= 4, c + 900 * (4 - q), 0)
    return log


def game_texts(log: pd.DataFrame) -> pd.DataFrame:
    off, de = D.sim_teams(log)
    frame = pd.DataFrame({"game": log["game"], "event": log["event"], "offence": off, "defence": de,
                          "qtr": log["qtr"].astype(float), "full": [text for _, text in EVENTS]})
    return D.with_game_rows(frame, ["full"])


def test_a_simulated_game_is_written_in_nflverse_columns():
    log = game_log()
    rows = P.pbp_rows(log, game_texts(log), GAMES)
    assert list(rows.columns) == COLUMNS
    assert (rows["play_id"] == np.arange(1, len(rows) + 1)).all()
    assert rows["game_id"].eq(GAME).all() and rows["season"].eq(2025).all() and rows["week"].eq(1).all()
    assert rows["home_team"].eq("DEN").all() and rows["away_team"].eq("KC").all()
    assert rows["spread_line"].eq(-3.5).all() and rows["home_coach"].eq("Sean Payton").all()
    kinds = rows["play_type_nfl"].tolist()
    assert kinds[0] == "GAME_START" and kinds[-1] == "END_GAME" and kinds.count("END_QUARTER") == 4   # overtime
    e = rows[~rows["play_type_nfl"].isin(["GAME_START", "END_QUARTER", "END_GAME"])].reset_index(drop=True)
    assert e["desc"].tolist() == [text for _, text in EVENTS]
    assert e["play_type_nfl"].tolist() == [
        "KICK_OFF", "PASS", "TIMEOUT", "INTERCEPTION", "RUSH", "PENALTY", "PUNT", "SACK", "RUSH", "PUNT", "RUSH",
        "XP_KICK", "KICK_OFF", "INTERCEPTION", "PAT2", "KICK_OFF", "FIELD_GOAL", "KICK_OFF", "RUSH", "PASS",
        "KICK_OFF", "FIELD_GOAL"]
    assert e["play_type"].tolist() == [
        "kickoff", "pass", "no_play", "pass", "run", "no_play", "punt", "pass", "run", "punt", "run", "extra_point",
        "kickoff", "pass", "run", "kickoff", "field_goal", "kickoff", "qb_kneel", "qb_spike", "kickoff", "field_goal"]
    # A kickoff: the receiving side has the ball, from where it was kicked; no down.
    ko = e.loc[0]
    assert (ko["posteam"], ko["defteam"], ko["yardline_100"], ko["ydstogo"], ko["kick_distance"]) == \
        ("DEN", "KC", 35.0, 0.0, 65.0)
    assert np.isnan(ko["down"]) and ko["touchback"] == 1
    # The play's own yards; the flag after it is KC's 15.
    p = e.loc[1]
    assert (p["yards_gained"], p["penalty_team"], p["penalty_yards"], p["receiver_player_id"]) == \
        (12.0, "KC", 15.0, "00-0000001")
    assert (p["complete_pass"], p["incomplete_pass"], p["pass_attempt"], p["rush_attempt"]) == (1, 0, 1, 0)
    # A timeout: no side with the ball, score, down or spot; who called it.
    t = e.loc[2]
    assert t["timeout"] == 1 and t["timeout_team"] == "KC" and pd.isna(t["posteam"])
    assert np.isnan(t["posteam_score"]) and np.isnan(t["down"]) and np.isnan(t["yardline_100"])
    assert e.loc[3, "incomplete_pass"] == 0 and e.loc[3, "interception"] == 1
    # The lost challenge costs DEN a timeout, on the play.
    assert (e.loc[4, "timeout"], e.loc[4, "timeout_team"]) == (1, "DEN")
    assert (e.loc[5, "penalty_team"], e.loc[5, "penalty_yards"]) == ("KC", 5.0)
    # Kicks: the flag's team and yards, the length and the touchback from the text.
    assert (e.loc[6, "penalty_team"], e.loc[6, "penalty_yards"], e.loc[6, "kick_distance"], e.loc[6, "touchback"]) == \
        ("DEN", 10.0, 50.0, 0)
    assert (e.loc[9, "kick_distance"], e.loc[9, "touchback"]) == (60.0, 1)
    assert (e.loc[7, "sack"], e.loc[7, "pass_attempt"], e.loc[7, "yards_gained"]) == (1, 1, -7.0)
    assert (e.loc[8, "qb_scramble"], e.loc[8, "rush_attempt"], e.loc[8, "out_of_bounds"]) == (1, 1, 1)
    # Touchdowns: the offence's, then a pick returned by the defence.
    assert (e.loc[10, "touchdown"], e.loc[10, "td_team"], e.loc[10, "return_touchdown"]) == (1, "KC", 0)
    assert (e.loc[13, "touchdown"], e.loc[13, "td_team"], e.loc[13, "return_touchdown"]) == (1, "KC", 1)
    # Tries: no down; an extra point is 18 yards past its spot; a two-point run gains 2.
    xp, two = e.loc[11], e.loc[14]
    assert np.isnan(xp["down"]) and (xp["yardline_100"], xp["kick_distance"], xp["extra_point_result"]) == \
        (15.0, 33.0, "good")
    assert np.isnan(two["down"]) and (two["rush_attempt"], two["yards_gained"], two["two_point_conv_result"]) == \
        (1, 2.0, "success")
    assert (e.loc[16, "field_goal_result"], e.loc[16, "kick_distance"]) == ("blocked", 51.0)
    assert (e.loc[19, "qb_spike"], e.loc[19, "incomplete_pass"], e.loc[19, "pass_attempt"]) == (1, 1, 1)
    # Overtime: the game's seconds are the period's.
    ot = e[e["qtr"] == 5]
    assert (ot["game_seconds_remaining"] == ot["quarter_seconds_remaining"]).all()
    # The game's own rows: the side that keeps the ball into the next quarter, none at the half,
    # and the final score.
    ends = rows[rows["play_type_nfl"] == "END_QUARTER"]
    assert ends["qtr"].tolist() == [1, 2, 3, 4] and ends["quarter_seconds_remaining"].eq(0).all()
    assert ends["posteam"].tolist()[0] == "DEN" and pd.isna(ends["posteam"].tolist()[1])
    assert ends["posteam"].tolist()[2] == "KC"
    last = rows.iloc[-1]
    assert (last["desc"], last["posteam"], last["posteam_score"], last["defteam_score"]) == ("END GAME", "DEN", 3, 15)


def test_the_files_read_back_as_the_games_log(tmp_path):
    log = game_log()
    rows = P.pbp_rows(log, game_texts(log), GAMES)
    assert P.write_files(rows, str(tmp_path)) == [str(tmp_path / "play_by_play_2025.csv.gz")]
    read = P.read_back(str(tmp_path))
    assert read["event"].tolist() == log["event"].tolist()
    # A timeout takes the side with the ball, the down and the spot of the next snap.
    assert (read.loc[2, "offence"], read.loc[2, "down"], read.loc[2, "yl"], read.loc[2, "by_off"]) == ("DEN", 1, 48, 0)
    # The yards are the play's own; a flag's go for the offence or against it.
    assert read["yards"].tolist()[:2] == [0.0, 12.0] and read["pen_yards"].tolist()[1] == 15
    assert read.loc[5, "pen_yards"] == -5 and read.loc[5, "pre_snap"] == 1
    assert read.loc[6, "pen_yards"] == 10                      # DEN's, on KC's punt
    assert read.loc[10, "touchdown"] == 1 and (read.loc[13, "def_td"], read.loc[13, "touchdown"]) == (1, 0)
    assert read.loc[13, "offence"] == "DEN" and read.loc[14, "offence"] == "KC"
    # The lost challenge counts against DEN's timeouts for the rest of the half.
    assert read.loc[5, "def_to"] == 2 and log.loc[5, "def_to"] == 3
    assert read.loc[7, "off_to"] == 2 and read.loc[13, "off_to"] == 2 and read.loc[18, "def_to"] == 3
    trip = P.round_trip(log, read)
    assert trip.loc["events", "share"] == 1
    differ = trip.index[trip["share"] < 1].tolist()
    assert set(differ) <= {"off_to", "def_to", "clock_before"}
    # DEN's timeouts after the challenge, in the first half: five events on defence, seven with the ball.
    assert trip.loc["def_to", "cells"] - trip.loc["def_to", "same"] == 5
    assert trip.loc["off_to", "cells"] - trip.loc["off_to", "same"] == 7
    # The games read as real ones do: their lines and head coaches.
    g = games_table(read_pbp(str(tmp_path)))
    assert g.loc[0, ["game", "spread_line", "total_line", "home_coach", "away_coach"]].tolist() == \
        [GAME, -3.5, 47.5, "Sean Payton", "Andy Reid"]


def test_texts_must_be_the_logs():
    log = game_log()
    texts = game_texts(log)
    with pytest.raises(ValueError):
        P.pbp_rows(log.iloc[1:], texts)
