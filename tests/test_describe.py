import os

import numpy as np
import pandas as pd
import pytest

from scrimmage import describe as D
from scrimmage import names as Nm

REAL_DATA = "data/raw/pbp"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REAL_DATA, "play_by_play_2025.csv.gz")),
                                reason="needs downloaded play-by-play")


def test_spots_yards_and_clocks():
    # The log's yl is yards to the defence's goal line.
    assert [D.spot(y, "BUF", "MIA") for y in (10, 50, 63, 103)] == ["MIA 10", "50", "BUF 37", "BUF -3"]
    assert [D.yl_of(s, "BUF", "MIA") for s in ("MIA 10", "50", "BUF 37", "end zone")] == [10.0, 50.0, 63.0, 0.0]
    assert np.isnan(D.yl_of("NYJ 20", "BUF", "MIA"))
    assert [D.yards_text(y) for y in (0, 1, -1, 12)] == ["no gain", "1 yard", "-1 yards", "12 yards"]
    assert D.yards_text(0, "0 yards") == "0 yards"
    assert [D.clock_text(s) for s in (754, 60, 59, 5)] == ["(12:34)", "(1:00)", "(:59)", "(:05)"]


LOG = ["event", "clock", "qtr", "yl", "yards", "complete", "interception", "fumble_lost", "touchdown", "def_td",
       "safety", "oob", "penalty", "pen_yards", "kick_distance", "fg_made", "xp_good", "two_pt_good", "touchback",
       "by_off", "off_to", "def_to", "air_yards"]
# Real descriptions, the log of each and its offence and defence (at a kickoff, the receiving
# side has the ball).
PLAYS = [
    ("(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards (23-T.Smith).",
     dict(event="pass", clock=754, yl=63, yards=8, complete=1), "BUF", "MIA"),
    ("(5:17) (Shotgun) 17-J.Allen pass incomplete short left to 13-G.Davis (21-J.Doe).",
     dict(event="pass", clock=317, yl=63), "BUF", "MIA"),
    ("(2:11) 17-J.Allen pass deep left intended for 13-G.Davis INTERCEPTED by 21-J.Doe at MIA 10. "
     "21-J.Doe to MIA 35 for 25 yards (13-G.Davis).", dict(event="pass", clock=131, yl=40, interception=1),
     "BUF", "MIA"),
    ("(9:28) (No Huddle, Shotgun) 4-J.Cook left tackle pushed ob at MIA 47 for 1 yard (55-X.Yu).",
     dict(event="run", clock=568, yl=48, yards=1, oob=1), "BUF", "MIA"),
    ("(14:26) 4-J.Cook right guard for 18 yards, TOUCHDOWN.",
     dict(event="run", clock=866, yl=18, yards=18, touchdown=1), "BUF", "MIA"),
    ("(8:05) (Shotgun) 17-J.Allen sacked at BUF 30 for -8 yards (sack split by 91-A.Bee and 92-C.Dee).",
     dict(event="sack", clock=485, yl=62, yards=-8), "BUF", "MIA"),
    ("(11:35) 33-J.Williams up the middle tackled in End Zone for -1 yards, SAFETY (94-D.Payne, 55-J.Martin).",
     dict(event="run", clock=695, yl=99, yards=-1, safety=1), "BUF", "MIA"),
    ("(:41) 17-J.Allen kneels to BUF 46 for no gain.", dict(event="kneel", clock=41, yl=54), "BUF", "MIA"),
    ("(:12) (No Huddle) 17-J.Allen spiked the ball to stop the clock.", dict(event="spike", clock=12, yl=54),
     "BUF", "MIA"),
    ("(12:34) 8-S.Martin punts 50 yards to MIA 19, Center-46-R.Ferguson, fair catch by 4-G.Dortch.",
     dict(event="punt", clock=754, yl=69), "BUF", "MIA"),
    ("(11:39) 8-S.Martin punts 60 yards to MIA 16, Center-46-R.Ferguson. 22-R.Shaheed to MIA 23 for 7 yards "
     "(27-A.Davis-Gaither; 84-E.Higgins).", dict(event="punt", clock=699, yl=76), "BUF", "MIA"),
    ("(1:49) 8-S.Martin punts 43 yards to MIA 15, Center-46-R.Ferguson, downed by BUF-21-J.Doe.",
     dict(event="punt", clock=109, yl=58), "BUF", "MIA"),
    ("5-T.Bass kicks 65 yards from BUF 35 to end zone, Touchback to the MIA 35.",
     dict(event="kickoff", clock=900, yl=35, touchback=1), "MIA", "BUF"),
    ("5-T.Bass kicks 62 yards from BUF 35 to MIA 3. 5-K.Miller to MIA 25 for 22 yards (44-O.Pappoe; 27-A.Davis).",
     dict(event="kickoff", clock=900, yl=35), "MIA", "BUF"),
    ("(4:40) 5-T.Bass 46 yard field goal is No Good, Wide Right, Center-46-R.Ferguson, Holder-8-S.Martin.",
     dict(event="field_goal", clock=280, yl=28, kick_distance=46), "BUF", "MIA"),
    ("5-T.Bass extra point is GOOD, Center-46-R.Ferguson, Holder-8-S.Martin.",
     dict(event="extra_point", clock=300, yl=15, xp_good=1), "BUF", "MIA"),
    ("TWO-POINT CONVERSION ATTEMPT. 17-J.Allen pass to 13-G.Davis is incomplete. ATTEMPT FAILS.",
     dict(event="two_point", clock=300, yl=2), "BUF", "MIA"),
    ("Timeout #2 by MIA at 01:45.", dict(event="timeout", clock=105, qtr=4, by_off=0, off_to=3, def_to=2),
     "BUF", "MIA"),
    ("(8:05) (Shotgun) PENALTY on BUF-74-D.Dawkins, False Start, 5 yards, enforced at MIA 34 - No Play.",
     dict(event="penalty", clock=485, yl=34, penalty=1, pen_yards=-5), "BUF", "MIA"),
    ("(3:39) (No Huddle, Shotgun) 17-J.Allen pass short left to 13-G.Davis pushed ob at MIA 48 for 1 yard "
     "(24-K.Kohou; 0-B.Hill). PENALTY on BUF-74-D.Dawkins, Offensive Holding, 10 yards, enforced at MIA 49 - "
     "No Play.", dict(event="penalty", clock=219, yl=49, penalty=1, pen_yards=-10), "BUF", "MIA"),
    # The log's yards run to where the ball ended up; the text's first part has its own.
    ("(1:51) (Shotgun) 7-C.Stroud pass short right to 33-D.Ogunbowale to LA 18 for 7 yards (53-N.Landman). "
     "FUMBLES (53-N.Landman), RECOVERED by LA-55-B.Fiske at LA 24.",
     dict(event="pass", clock=111, yl=25, yards=1, complete=1, fumble_lost=1), "HOU", "LA"),
    ("(15:00) (Shotgun) 1-T.Tagovailoa pass short left to 6-M.Washington to BUF 43 for 3 yards. Lateral to "
     "28-D.Achane to BUF 36 for 7 yards (27-T.White; 24-C.Bishop).",
     dict(event="pass", clock=900, yl=46, yards=10, complete=1), "MIA", "BUF"),
]


def log_of(rows) -> pd.DataFrame:
    return pd.DataFrame([{**dict.fromkeys(LOG, 0), "qtr": 1, "kick_distance": np.nan, "air_yards": np.nan, **r}
                         for r in rows])


def test_real_descriptions_are_written_back_from_their_log_and_details():
    log = log_of([row for _, row, _, _ in PLAYS])
    off, de = [o for *_, o, _ in PLAYS], [e for *_, e in PLAYS]
    details = [D.parse(desc, o, e) for (desc, *_), o, e in zip(PLAYS, off, de)]
    assert all(not d["other"] for d in details)                 # every sentence read
    for (desc, *_), text in zip(PLAYS, D.write(log, details, off, de)):
        assert text == desc


def test_what_the_log_holds_comes_from_the_log():
    desc, row, off, de = PLAYS[0]
    # The same catch from farther out: the spot moves with the log.
    text = D.write(log_of([{**row, "yl": 73}]), [D.parse(desc, off, de)], [off], [de])[0]
    assert text == "(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 35 for 8 yards (23-T.Smith)."
    # A timeout's number is the caller's timeouts used in the half.
    desc, row, off, de = PLAYS[17]
    assert D.write(log_of([{**row, "def_to": 1}]), [D.parse(desc, off, de)], [off], [de])[0] == \
        "Timeout #3 by MIA at 01:45."


def test_a_log_alone():
    log = log_of([
        dict(event="pass", clock=754, yl=63, yards=25, complete=1, air_yards=20, shotgun=1, no_huddle=1),
        dict(event="pass", clock=700, yl=38, interception=1, air_yards=8),
        dict(event="run", clock=650, yl=60, yards=-2, home_off=1),
        dict(event="punt", clock=600, yl=62, home_off=1),
        dict(event="run", clock=590, yl=70, yards=5),
        dict(event="penalty", clock=560, yl=65, penalty=1, pen_yards=5),
        dict(event="run", clock=540, yl=60, yards=3, penalty=1, pen_yards=0),
        dict(event="penalty", clock=500, yl=57, penalty=0, pen_yards=0, shotgun=1),
    ]).assign(game="g")
    log["home_off"] = [0, 0, 1, 1, 0, 0, 0, 0]
    off, de = np.where(log["home_off"] == 1, "MIA", "BUF"), np.where(log["home_off"] == 1, "BUF", "MIA")
    text = D.write(log, D.log_details(log), off, de)
    assert text[0] == "(12:34) (No Huddle, Shotgun) #P pass deep to #P to MIA 38 for 25 yards."
    # Intercepted at the target's depth (MIA 30); the next snap is MIA's from its own 40.
    assert text[1] == "(11:40) #P pass short intended for #P INTERCEPTED by #P at MIA 30. #P to MIA 40 for 10 yards."
    assert text[2] == "(10:50) #P to MIA 38 for -2 yards."
    # The punt's length isn't in the log: the return ends where BUF snaps next.
    assert text[3] == "(10:00) #P punts, Center-#P. #P to BUF 30."
    assert text[5] == "(9:20) PENALTY on MIA, 5 yards, enforced at BUF 35 - No Play."
    # A flag of no yards is declined on a play; one that undoes the play was offset (as the
    # official text has them, "Penalty"), even where the play-by-play doesn't mark the flag.
    assert text[6] == "(9:00) #P to BUF 43 for 3 yards. Penalty, declined."
    assert text[7] == "(8:20) (Shotgun) Penalty, offsetting, enforced at BUF 43 - No Play."


def test_mask():
    text = "(1:49) 8-S.Martin punts 43 yards to MIA 15, Center-46-R.Ferguson, downed by BUF-21-A.St. Brown."
    assert D.mask(text, "BUF", "MIA") == "(1:49) #P punts 43 yards to DEF 15, Center-#P, downed by OFF-#P."
    assert D.mask("8-C.Williams to LAC 20 for 3 yards.", "LA", "LAC") == "#P to DEF 20 for 3 yards."


def test_text_classifier_tells_apart_only_what_differs():
    rng = np.random.default_rng(0)
    yards = rng.integers(1, 20, 600)
    a = [f"#P to DEF {y} for {y} yards." for y in yards]
    b = [f"#P to DEF {y} for {y} yards." for y in rng.integers(1, 20, 600)]       # drawn alike, apart
    c = [f"#P left end to DEF {y} for {y} yards." for y in yards]
    games = np.arange(600) // 10
    assert abs(D.text_test(a, b, games, games + 1000)["auc"] - 0.5) < 0.08
    out = D.text_test(a, c, games, games + 1000)
    assert out["auc"] > 0.99 and "left" in out["b"][0]


@needs_data
def test_real_2025_descriptions_come_back():
    from scrimmage.realdata import events_from_pbp, read_pbp
    p = read_pbp(REAL_DATA, [2025])
    p = p[p["season_type"] == "REG"]
    log = events_from_pbp(p).merge(p[["game_id", "play_id", "desc"]].rename(columns={"game_id": "game"}),
                                   on=["game", "play_id"])
    log = log[log["offence"].notna() & log["event"].ne("other")].reset_index(drop=True)
    off, de = log["offence"].to_numpy(), log["defence"].to_numpy()
    details = [D.parse(s, o, e) for s, o, e in zip(log["desc"], off, de)]
    text = D.write(log, details, off, de)
    same = np.array([D.mask(a, o, e) == D.mask(b, o, e) for a, b, o, e in zip(log["desc"], text, off, de)])
    read = np.array([not d["other"] for d in details])
    # Every sentence of nine events in ten is read (the rest: injuries, replays, linemen
    # reporting as eligible), and nearly all of those come back word for word.
    assert read.mean() > 0.9
    assert same[read].mean() > 0.998
    by_event = pd.Series(same[read]).groupby(log["event"][read].to_numpy()).mean()
    assert by_event.min() > 0.99


# Real plays the simulated events below drew (PLAYS, and a snap the parser doesn't read),
# by their number in the simulated log's `source`.
UNREAD = ("(8:04) (Shotgun) 10-M.Jones Aborted. 65-M.Morse FUMBLES at JAX 25, recovered by JAX-10-M.Jones at JAX 25.",
          dict(event="run", clock=484, yl=75, yards=0), "JAX", "TEN")
# A shared tackle as 2021's official text wrote it; 2025's writes it "(A; B)".
SHARED = ("(5:00) 4-J.Cook left end to MIA 40 for 5 yards (23-T.Smith, 55-X.Yu).",
          dict(event="run", clock=300, yl=45, yards=5), "BUF", "MIA")
SOURCES = PLAYS + [UNREAD, SHARED]
SEASONS = [2024 if i == 6 else 2025 for i in range(len(PLAYS))] + [2025, 2021]


def sources_of(plays, seasons) -> pd.DataFrame:
    return log_of([row for _, row, _, _ in plays]).assign(
        desc=[p[0] for p in plays], offence=[p[2] for p in plays], defence=[p[3] for p in plays],
        game=[f"real{i}" for i in range(len(plays))], season=seasons)


# A simulated game of KC at DEN: each event's log, the real play it drew (None: the engine
# played it from a model) and its text. DEN has the ball unless home_off is 0 (at a kickoff,
# DEN receives).
SIMULATED = [
    # Drawn ten yards farther out: the spots move, the rest is the real play's.
    (0, dict(event="pass", clock=720, yl=73, yards=8, own_yards=8, complete=1, no_huddle=1),
     "(12:00) (No Huddle, Shotgun) #P pass short right to #P to DEN 35 for 8 yards (#P)."),
    # A real touchdown from the 18, drawn at the 30, stopped short: a tackler now.
    (4, dict(event="run", clock=700, yl=30, yards=25, own_yards=25),
     "(11:40) #P right guard to KC 5 for 25 yards (#P)."),
    # An 8-yard catch drawn at the 6 scores.
    (0, dict(event="pass", clock=680, yl=6, yards=6, own_yards=6, complete=1, touchdown=1),
     "(11:20) (Shotgun) #P pass short right to #P for 6 yards, TOUCHDOWN."),
    # Intercepted: the engine snaps next where the real play's next snap was (KC's 35), so the
    # pick and the return stay where they were.
    (2, dict(event="pass", clock=660, yl=45, interception=1),
     "(11:00) #P pass deep left intended for #P INTERCEPTED by #P at KC 10. #P to KC 35 for 25 yards (#P)."),
    (None, dict(event="run", clock=650, yl=65, yards=3, own_yards=3, home_off=0), "(10:50) #P to KC 38 for 3 yards."),
    # A punt from six yards farther back lands where the real one did.
    (9, dict(event="punt", clock=600, yl=75), "(10:00) #P punts 56 yards to KC 19, Center-#P, fair catch by #P."),
    (13, dict(event="kickoff", clock=900, yl=35),
     "#P kicks 62 yards from KC 35 to DEN 3. #P to DEN 25 for 22 yards (#P; #P)."),
    # A flag keeps its kind, who committed it and the formation (the hurry is the simulated
    # offence's); the play it wiped out moves to the simulated spot.
    (19, dict(event="penalty", clock=540, yl=20, penalty=1, pen_yards=-10),
     "(9:00) (Shotgun) #P pass short left to #P pushed ob at KC 19 for 1 yard (#P; #P). PENALTY on DEN-#P, "
     "Offensive Holding, 10 yards, enforced at KC 20 - No Play."),
    # Near a goal line the yards are the simulated game's...
    (18, dict(event="penalty", clock=520, yl=97, penalty=1, pen_yards=-2),
     "(8:40) (Shotgun) PENALTY on DEN-#P, False Start, 2 yards, enforced at DEN 3 - No Play."),
    # ...and a play wiped out at the 1 would have scored.
    (19, dict(event="penalty", clock=500, yl=1, penalty=1, pen_yards=-10),
     "(8:20) (Shotgun) #P pass short left to #P for 1 yard, TOUCHDOWN NULLIFIED by Penalty. PENALTY on DEN-#P, "
     "Offensive Holding, 10 yards, enforced at KC 1 - No Play."),
    # The parser doesn't read it: written from the log alone.
    (len(PLAYS), dict(event="run", clock=480, yl=50, yards=2, own_yards=2), "(8:00) #P to KC 48 for 2 yards."),
    (len(PLAYS) + 1, dict(event="run", clock=470, yl=45, yards=5, own_yards=5),
     "(7:50) #P left end to KC 40 for 5 yards (#P; #P)."),
    # Played from models: a real one's of the same kind and result.
    (None, dict(event="field_goal", clock=240, yl=28, kick_distance=45),
     "(4:00) #P 45 yard field goal is No Good, Wide Right, Center-#P, Holder-#P."),
    (None, dict(event="extra_point", clock=230, yl=15, xp_good=1), "#P extra point is GOOD, Center-#P, Holder-#P."),
    (None, dict(event="two_point", clock=230, yl=2), "TWO-POINT CONVERSION ATTEMPT. #P pass to #P is incomplete. "
     "ATTEMPT FAILS."),
    (None, dict(event="spike", clock=30, yl=40), "(:30) (No Huddle) #P spiked the ball to stop the clock."),
]


def simulated_log() -> pd.DataFrame:
    log = log_of([{"home_off": 1, "own_yards": np.nan, "no_huddle": 0, **row} for _, row, _ in SIMULATED])
    return log.assign(game="2025_01_KC_DEN#0", source=[np.nan if s is None else s for s, _, _ in SIMULATED])


def test_simulated_events_are_written_from_the_real_plays_behind_them():
    log, sources = simulated_log(), sources_of(SOURCES, SEASONS)
    off, de = D.sim_teams(log)
    counts: dict = {}
    text = D.write(log, D.sim_details(log, sources, seed=0, counts=counts), off, de)
    for got, (_, _, want) in zip(text, SIMULATED):
        assert got == want
    assert counts[("pass", "as drawn")] == 2 and counts[("pass", "told from the log")] == 1
    assert counts[("run", "unread")] == 1 and counts[("field_goal", "like a real one")] == 1
    # A real play the parser doesn't read is written from its log alone on the real side too.
    real = D.real_texts(sources_of([UNREAD, PLAYS[0]], [2025, 2025]).assign(home_off=1))
    assert list(real["full"]) == ["(8:04) #P to JAX 25 for no gain.",
                                  "(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards "
                                  "(23-T.Smith)."]
    # The same seed, the same text (the measure masks its own copy).
    again = D.sim_texts(log, sources, seed=0)
    assert list(again["full"]) == text
    assert again["full"][0] == "(12:00) (No Huddle, Shotgun) #P pass short right to #P to DEN 35 for 8 yards (#P)."
    # The real game behind each, for the measure's folds (none for what the log alone wrote).
    assert list(again["real_game"][[0, 3, 4, 10, 12]].fillna("-")) == ["real0", "real2", "-", "-", "real14"]


def names_of(rows) -> Nm.Names:
    """Names from (game, team, player, official name, group, depth[, PR, KR, KO ranks]) rows."""
    cols = ["game", "team", "player", "text", "group", "depth", "pr_rank", "kr_rank", "ko_rank"]
    tab = pd.DataFrame([dict(zip(cols, r + (0,) * (len(cols) - len(r)))) for r in rows])
    resolved = pd.DataFrame(columns=["game", "token", "team", "player"])
    return Nm.Names(tab.assign(off=1.0, **{"def": 1.0}, st=1.0), resolved)


# The players of four of the real plays' games, and of the simulated game.
REAL_PLAYERS = [
    ("real0", "BUF", "allen", "17-J.Allen", "QB", 1), ("real0", "BUF", "coleman", "0-K.Coleman", "WR", 2),
    ("real0", "MIA", "smith", "23-T.Smith", "S", 1),
    ("real2", "BUF", "allen", "17-J.Allen", "QB", 1), ("real2", "BUF", "davis", "13-G.Davis", "WR", 1),
    ("real2", "MIA", "doe", "21-J.Doe", "CB", 1),
    ("real13", "BUF", "bass", "5-T.Bass", "K", 1, 0, 0, 1), ("real13", "BUF", "pappoe", "44-O.Pappoe", "LB", 2),
    ("real13", "BUF", "adavis", "27-A.Davis", "CB", 2), ("real13", "MIA", "miller", "5-K.Miller", "WR", 3, 0, 1),
    ("real19", "BUF", "allen", "17-J.Allen", "QB", 1), ("real19", "BUF", "davis", "13-G.Davis", "WR", 1),
    ("real19", "BUF", "dawkins", "74-D.Dawkins", "OL", 3), ("real19", "MIA", "kohou", "24-K.Kohou", "CB", 3),
    ("real19", "MIA", "hill", "0-B.Hill", "S", 2)]
SIM_GAME = "2025_01_KC_DEN"
SIM_PLAYERS = [(SIM_GAME, team, player, text, group, depth, *ranks) for team, player, text, group, depth, *ranks in [
    ("DEN", "q", "10-Q.Back", "QB", 1), ("DEN", "w1", "14-W.One", "WR", 1), ("DEN", "w2", "11-W.Two", "WR", 2),
    ("DEN", "w3", "15-W.Three", "WR", 3, 0, 1), ("DEN", "r1", "33-R.Unner", "RB", 1),
    ("DEN", "o3", "78-O.Three", "OL", 3), ("DEN", "k", "3-K.Icker", "K", 1), ("DEN", "p", "9-P.Unter", "P", 1),
    ("DEN", "ls", "41-L.Snapper", "LS", 1),
    ("KC", "s1", "20-S.One", "S", 1), ("KC", "s2", "22-S.Two", "S", 2), ("KC", "c1", "24-C.One", "CB", 1),
    ("KC", "c2", "25-C.Two", "CB", 2), ("KC", "c3", "26-C.Three", "CB", 3), ("KC", "l1", "50-L.One", "LB", 1),
    ("KC", "l2", "51-L.Two", "LB", 2), ("KC", "kp", "8-M.Punter", "P", 1, 0, 0, 1),
    ("KC", "kk", "7-H.Kicker", "K", 1, 0, 0, 2)]]


def test_simulated_events_name_the_simulated_games_players():
    log, sources = simulated_log(), sources_of(SOURCES, SEASONS)
    # The player layer's picks: passer, receiver (of a thrown pass), carrier.
    picks = {0: ("q", "w1", "w1"), 1: ("q", None, "r1"), 2: ("q", "w2", "w2"), 3: ("q", "w2", None)}
    for i, col in enumerate(("passer", "receiver", "carrier")):
        log[col] = [picks[j][i] if j in picks else None for j in range(len(log))]
    names = names_of(REAL_PLAYERS + SIM_PLAYERS)
    off, de = D.sim_teams(log)
    text = D.write(log, D.sim_details(log, sources, seed=0, names=names), off, de)
    assert text[0] == "(12:00) (No Huddle, Shotgun) 10-Q.Back pass short right to 14-W.One to DEN 35 for 8 yards " \
                      "(20-S.One)."
    # The intended receiver who makes the tackle after the pick is the same player.
    assert text[3] == "(11:00) 10-Q.Back pass deep left intended for 11-W.Two INTERCEPTED by 24-C.One at KC 10. " \
                      "24-C.One to KC 35 for 25 yards (11-W.Two)."
    # Kickoff kicker and returner by their order (KC kicks off with its punter), tacklers by role.
    assert text[6] == "8-M.Punter kicks 62 yards from KC 35 to DEN 3. 15-W.Three to DEN 25 for 22 yards " \
                      "(51-L.Two; 25-C.Two)."
    # Without picks (a flag): the quarterback in throws; the target, tacklers and the player
    # flagged by role.
    assert text[7] == "(9:00) (Shotgun) 10-Q.Back pass short left to 14-W.One pushed ob at KC 19 for 1 yard " \
                      "(26-C.Three; 22-S.Two). PENALTY on DEN-78-O.Three, Offensive Holding, 10 yards, enforced at " \
                      "KC 20 - No Play."
    # No real player's name is left; the same seed writes the same text.
    sim_names = {r[3] for r in SIM_PLAYERS} | {D.UNKNOWN}
    assert set(D.PLAYER.findall(" ".join(text))) <= sim_names
    assert list(D.sim_texts(log, sources, seed=0, names=names)["full"]) == text
