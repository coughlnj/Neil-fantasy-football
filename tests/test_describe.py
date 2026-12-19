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
    # Every sentence of nearly every event is read (injuries, replays and linemen reporting as
    # eligible too; not a note of who is in at quarterback), and nearly all of those come back
    # word for word: every kind of play, and timeouts but where the officials' count or clock
    # differs from the log's.
    assert read.mean() > 0.998
    assert same[read].mean() > 0.999
    by_event = pd.Series(same[read]).groupby(log["event"][read].to_numpy()).mean()
    assert by_event.drop("timeout").min() > 0.9995 and by_event["timeout"] > 0.99


# Real plays the simulated events below drew (PLAYS, and a snap the parser doesn't read),
# by their number in the simulated log's `source`.
UNREAD = ("(8:04) 11-J.Dobbs in at QB. (Shotgun) 4-A.Gibson right guard to JAX 25 for no gain (97-B.Brown).",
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
    # A real play the parser doesn't read is written from its log alone on the real side too (and
    # each game's text starts and ends with its own rows).
    real = D.real_texts(sources_of([UNREAD, PLAYS[0]], [2025, 2025]).assign(home_off=1))
    assert list(real["full"]) == ["GAME", "(8:04) #P to JAX 25 for no gain.", "END GAME", "GAME",
                                  "(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards "
                                  "(23-T.Smith).", "END GAME"]
    assert list(real["official"])[:3] == ["GAME", UNREAD[0], "END GAME"]
    # The same seed, the same text (the measure masks its own copy).
    again = D.sim_texts(log, sources, seed=0)
    assert list(again["full"]) == ["GAME"] + text + ["END GAME"]
    assert again["full"][1] == "(12:00) (No Huddle, Shotgun) #P pass short right to #P to DEN 35 for 8 yards (#P)."
    # The real game behind each, for the measure's folds (none for what the log alone wrote, or
    # for the game's own rows).
    assert list(again["real_game"][[0, 1, 4, 5, 11, 13]].fillna("-")) == ["-", "real0", "real2", "-", "-", "real14"]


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
    assert list(D.sim_texts(log, sources, seed=0, names=names)["full"]) == ["GAME"] + text + ["END GAME"]


# Real plays with the game's own sentences (step 4): before the play (linemen reporting as
# eligible, a direct snap, an aborted snap) and after it (an injury, a player back, replay
# reviews and challenges, a timeout a lost challenge cost, a measurement).
OWN = [
    ("(14:22) 59-V.Lowe reported in as eligible. 10-D.Maye pass incomplete short right.",
     dict(event="pass", clock=862, yl=4), "NE", "CAR"),
    ("(3:42) Direct snap to 27-J.Mason. 27-J.Mason left end for 1 yard, TOUCHDOWN.",
     dict(event="run", clock=222, yl=1, yards=1, touchdown=1), "MIN", "PHI"),
    ("(8:57) (Shotgun) 10-D.Maye Aborted. 65-G.Bradbury FUMBLES at NE 17, recovered by NE-10-D.Maye at NE 8.",
     dict(event="run", clock=537, yl=79), "NE", "MIA"),
    ("(5:25) 10-D.Maye pass incomplete short right. ATL-56-L.Floyd was injured during the play.",
     dict(event="pass", clock=325, yl=11), "NE", "ATL"),
    ("(:51) 11-J.Dobbs kneels to NE 17 for no gain. ** Injury Update: NE-37-J.Westover has returned to the game.",
     dict(event="kneel", clock=51, yl=83), "NE", "NYJ"),
    ("(1:55) 1-C.Ward up the middle to LA 36 for 1 yard (90-T.Davis). The Replay Official reviewed the first down "
     "ruling, and the play was Upheld. The ruling on the field stands.",
     dict(event="run", clock=115, yl=37, yards=1), "TEN", "LA"),
    ("(2:14) 5-T.Huntley left end to GB 25 for 6 yards (96-C.Wooden). Green Bay challenged the first down ruling, and "
     "the play was Upheld. The ruling on the field stands. (Timeout #3.)",
     dict(event="run", clock=134, yl=31, yards=6), "BAL", "GB"),
    ("(3:51) (Shotgun) 4-J.Cook left guard to NE 1 for 2 yards (21-J.Hawkins). Buffalo challenged the short of the "
     "goal line ruling, and the play was REVERSED. (Shotgun) 4-J.Cook left guard for 3 yards, TOUCHDOWN.",
     dict(event="run", clock=231, yl=3, yards=3, touchdown=1), "BUF", "NE"),
    ("(5:34) 14-Q.Ewers up the middle to CIN 47 for no gain (95-H.Cross). (Virtual Measurement).",
     dict(event="run", clock=334, yl=47), "MIA", "CIN"),
]


def test_the_games_own_sentences_are_read_and_written_back():
    log = log_of([row for _, row, _, _ in OWN])
    off, de = [o for *_, o, _ in OWN], [e for *_, e in OWN]
    details = [D.parse(desc, o, e) for (desc, *_), o, e in zip(OWN, off, de)]
    assert all(not d["other"] for d in details)
    for (desc, *_), text in zip(OWN, D.write(log, details, off, de)):
        assert text == desc
    assert details[0]["pre"] == [("eligible", {"who": "59-V.Lowe"})]
    assert details[1]["pre"] == [("direct", {"to": "27-J.Mason"})]
    assert details[2]["pre"] == [("aborted", {"passer": "10-D.Maye"})] and details[2]["play"]["kind"] == "aborted"
    assert details[3]["after"] == [("injury", {"side": "def", "player": "56-L.Floyd"})]
    assert details[4]["after"] == [("returned", {"side": "off", "player": "37-J.Westover"})]
    assert details[5]["after"][0] == ("review", {"challenger": None, "ruling": "first down", "result": "Upheld"})
    # A challenge names its team in full; a lost one costs a timeout.
    assert details[6]["after"][0] == ("review", {"challenger": "def", "ruling": "first down", "result": "Upheld"})
    assert details[6]["after"][-1] == ("charged", {"n": 3})
    # A reversed ruling: the play as first ruled is kept whole, the play as ruled after the review follows.
    over = details[7]["overruled"]
    assert over["play"]["kind"] == "run" and over["play"]["yards"] == 2 and over["tag"] == "Shotgun"
    review = {"challenger": "off", "ruling": "short of the goal line", "result": "REVERSED"}
    assert over["after"] == [("review", review)]
    assert details[7]["play"]["td"] and details[7]["tag"] == "Shotgun"
    assert details[8]["after"] == [("measured", {})]


def test_game_rows_and_drives():
    frame = pd.DataFrame({
        "game": ["g1"] * 8 + ["g2"] * 4,
        "qtr": [1, 1, 2, 2, 3, 4, 4, 5, 1, 2, 3, 4],
        "event": ["kickoff", "run", "pass", "timeout", "kickoff", "run", "punt", "pass", "kickoff", "run", "run",
                  "pass"],
        "offence": ["A", "A", "A", "B", "B", "B", "B", "A", "A", "A", "B", "B"],
        "defence": ["B", "B", "B", "A", "A", "A", "A", "B", "B", "B", "A", "A"],
        "text": [f"t{i}" for i in range(12)], "key": [f"k{i}" for i in range(12)]})
    out = D.with_game_rows(frame, ["text"])
    assert list(out["text"]) == ["GAME", "t0", "t1", "END QUARTER 1", "t2", "t3", "END QUARTER 2", "t4",
                                 "END QUARTER 3", "t5", "t6", "END QUARTER 4", "t7", "END GAME",
                                 "GAME", "t8", "END QUARTER 1", "t9", "END QUARTER 2", "t10", "END QUARTER 3", "t11",
                                 "END GAME"]
    assert out["key"].isna().sum() == 11 and set(out["event"][out["key"].isna()]) == set(D.GAME_ROWS)
    # A drive: a run of one offence's events in a half; a timeout and the game's own rows go with
    # the drive under way.
    ids = D.drive_ids(out)
    assert list(ids) == [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5]
    drives = D.drive_texts(out, ["text"])
    assert list(drives["text"])[:3] == ["GAME t0 t1 END QUARTER 1 t2 t3 END QUARTER 2", "t4 END QUARTER 3 t5 t6 "
                                        "END QUARTER 4", "t7 END GAME"]
    assert drives["keys"][0] == {"k0", "k1", "k2", "k3"} and list(drives["rows"]) == [7, 5, 2, 5, 4]


def test_the_ball_starts_each_play_where_the_last_one_left_it():
    rows = [
        ("DEN", "(15:00) 10-Q.Back pass short right to 14-W.One to DEN 35 for 10 yards (20-S.One).", "pass"),
        ("DEN", "(14:30) 10-Q.Back pass incomplete short left to 14-W.One.", "pass"),
        ("DEN", "Timeout #1 by KC at 14:26.", "timeout"),
        ("DEN", "(14:25) (Shotgun) PENALTY on DEN-78-O.Three, False Start, 5 yards, enforced at DEN 35 - No Play.",
         "penalty"),
        ("DEN", "(14:10) 33-R.Unner left end to DEN 34 for 4 yards (50-L.One).", "run"),
        ("DEN", "(13:30) 9-P.Unter punts 46 yards to KC 20, Center-41-L.Snapper. 24-C.One to KC 30 for 10 yards "
                "(11-W.Two).", "punt"),
        ("KC", "(13:20) 15-K.Qb pass short left to 87-T.End to KC 38 for 8 yards (50-D.Back).", "pass"),
        ("KC", "(12:50) 15-K.Qb sacked at KC 30 for -5 yards (99-D.Line).", "sack"),
    ]
    frame = pd.DataFrame({"game": "2025_01_KC_DEN", "offence": [o for o, _, _ in rows],
                          "defence": ["KC" if o == "DEN" else "DEN" for o, _, _ in rows],
                          "text": [t for _, t, _ in rows], "event": [e for _, _, e in rows]})
    path = D.ball_path(frame, "text")
    # Yards from DEN's goal line (the home side's): the sack started at KC 35, not where the catch ended.
    assert list(path["start"].fillna(-1)) == [25, -1, -1, 35, 30, 34, 70, 65]
    assert list(path["end"].fillna(-1)) == [35, 35, 35, 30, 34, 70, 62, 70]
    assert list(path["continues"].fillna(-1)) == [-1, -1, -1, 1, 1, 1, 1, 0]
    table = D.continuity(frame, "text")
    assert table.loc["all", "told"] == 5 and table.loc["all", "continue"] == 0.8
    # A text not read through leaves the ball unknown; offsetting flags enforced at a spot
    # leave it there.
    more = [
        ("KC", "(12:20) #P to KC 33 for 3 yards.", "run"),
        ("KC", "(11:50) 22-R.Back left end to KC 40 for 7 yards (50-D.Back).", "run"),
        ("DEN", "3-K.Icker kicks 63 yards from KC 35 to DEN 2. 29-T.Ret to DEN 33 for 31 yards (53-J.Cov). Penalty "
                "on DEN-44-C.Back, Offensive Holding, offsetting, enforced at DEN 29. Penalty on KC-53-J.Cov, Face "
                "Mask, offsetting.", "kickoff"),
        ("DEN", "(11:30) (Shotgun) 44-C.Back right end to DEN 29 for no gain (28-M.Hook).", "run"),
    ]
    frame = pd.concat([frame, pd.DataFrame({"game": "2025_01_KC_DEN", "offence": [o for o, _, _ in more],
                                            "defence": ["KC" if o == "DEN" else "DEN" for o, _, _ in more],
                                            "text": [t for _, t, _ in more], "event": [e for _, _, e in more]})],
                      ignore_index=True)
    path = D.ball_path(frame, "text")
    assert list(path["start"].fillna(-1))[8:] == [-1, 67, -1, 29]
    assert list(path["end"].fillna(-1))[8:] == [-1, 60, 29, 29]
    assert list(path["continues"].fillna(-1))[8:] == [-1, -1, -1, 1]


def test_the_games_own_rows_and_injuries_are_counted():
    texts = ["GAME", "(15:00) 10-Q.Back pass incomplete short left to 14-W.One. KC-50-L.One was injured during the "
             "play.", "(14:55) 33-R.Unner left end to DEN 34 for 4 yards (51-L.Two).", "Timeout #1 by KC at 14:50.",
             "(14:50) 33-R.Unner left end to DEN 38 for 4 yards (51-L.Two). ** Injury Update: KC-50-L.One has "
             "returned to the game.", "(14:20) 33-R.Unner left end to DEN 39 for 1 yard (50-L.One). The Replay "
             "Official reviewed the first down ruling, and the play was Upheld. The ruling on the field stands.",
             "END QUARTER 1", "(15:00) 77-O.Line reported in as eligible. 10-Q.Back pass incomplete short left to "
             "14-W.One. DEN-14-W.One was injured during the play.", "(14:55) 10-Q.Back pass incomplete short left to "
             "14-W.One.", "END GAME"]
    events = ["game_start", "pass", "run", "timeout", "run", "run", "end_quarter", "pass", "pass", "game_end"]
    frame = pd.DataFrame({"game": "g", "event": events, "offence": "DEN", "defence": "KC", "text": texts})
    rows = D.own_rows(frame, "text")
    assert rows["quarter ends"] == 1 and rows["timeouts"] == 1 and rows["injuries"] == 2 and rows["returns"] == 1
    assert rows["replay reviews"] == 1 and rows["challenges"] == 0 and rows["eligible"] == 1
    hurt = D.injuries(frame, "text")
    # KC's linebacker came back three events later and wasn't named until then; DEN's receiver
    # didn't come back, but is named again.
    assert hurt["a game"] == 2 and hurt["come back"] == 0.5 and hurt["events until back (median)"] == 3
    assert hurt["named while out"] == 0.5


# A run with none of them (as OWN[5], without its review).
PLAIN = ("(1:55) 1-C.Ward up the middle to LA 36 for 1 yard (90-T.Davis).",
         dict(event="run", clock=115, yl=37, yards=1), "TEN", "LA")


def own_sources() -> pd.DataFrame:
    return sources_of(OWN + [PLAIN], [2025] * (len(OWN) + 1))


def sim_log(rows) -> pd.DataFrame:
    log = log_of([{"home_off": 1, "own_yards": np.nan, "no_huddle": 0, "off_to": 3, "def_to": 3, **row}
                  for _, row in rows])
    return log.assign(game="2025_01_KC_DEN#0", source=[np.nan if s is None else s for s, _ in rows])


def test_simulated_challenges_need_a_timeout_and_a_lost_one_costs_it():
    rows = [
        # KC, the defence, challenges as GB did and loses: its first timeout of the half.
        (6, dict(event="run", clock=600, yl=40, yards=6, own_yards=6)),
        # The engine doesn't count it: KC's next timeout is its second.
        (None, dict(event="timeout", clock=590, by_off=0)),
        # Inside the last two minutes of a half the replay official reviews the call instead,
        # and a team without a timeout left can't challenge.
        (6, dict(event="run", clock=100, qtr=2, yl=40, yards=6, own_yards=6)),
        (6, dict(event="run", clock=600, qtr=3, yl=40, yards=6, own_yards=6, def_to=0)),
        (5, dict(event="run", clock=100, qtr=2, yl=37, yards=1, own_yards=1)),
        # DEN wins its challenge: the play as first ruled, then as ruled after the review.
        (7, dict(event="run", clock=500, qtr=3, yl=3, yards=3, own_yards=3, touchdown=1)),
    ]
    log = sim_log(rows)
    off, de = D.sim_teams(log)
    counts: dict = {}
    text = D.write(log, D.sim_details(log, own_sources(), seed=0, counts=counts), off, de)
    assert text == [
        "(10:00) #P left end to KC 34 for 6 yards (#P). Kansas City challenged the first down ruling, and the play "
        "was Upheld. The ruling on the field stands. (Timeout #1.)",
        "Timeout #2 by KC at 09:50.",
        "(1:40) #P left end to KC 34 for 6 yards (#P). The Replay Official reviewed the first down ruling, and the "
        "play was Upheld. The ruling on the field stands.",
        "(10:00) #P left end to KC 34 for 6 yards (#P).",
        "(1:40) #P up the middle to KC 36 for 1 yard (#P). The Replay Official reviewed the first down ruling, and the "
        "play was Upheld. The ruling on the field stands.",
        "(8:20) (Shotgun) #P left guard to KC 1 for 2 yards (#P). Denver challenged the short of the goal line ruling, "
        "and the play was REVERSED. (Shotgun) #P left guard for 3 yards, TOUCHDOWN."]
    assert counts[("run", "as drawn")] == 5


SIM_DEFENCE = [("real9", "LA", "davis", "90-T.Davis", "LB", 1), ("real3", "ATL", "floyd", "56-L.Floyd", "LB", 1),
               ("real3", "NE", "maye", "10-D.Maye", "QB", 1)]


def test_a_turnover_reads_to_where_the_simulated_game_snaps_next():
    """A pick or a lost fumble as drawn keeps the real one's recovery and return, which end
    where the real play's next snap was and the engine snaps next. Where the engine didn't know
    that (a timeout or the end of a half came next in the real game) it snaps at the turnover's
    spot, and the play is told from the log, to there."""
    rows = [
        (2, dict(event="pass", clock=660, yl=45, interception=1)),
        (None, dict(event="run", clock=650, yl=65, yards=3, own_yards=3, home_off=0)),
        (2, dict(event="pass", clock=600, yl=45, interception=1)),
        (None, dict(event="run", clock=590, yl=55, yards=3, own_yards=3, home_off=0)),
        (20, dict(event="pass", clock=500, yl=25, yards=1, own_yards=7, complete=1, fumble_lost=1)),
        (None, dict(event="run", clock=490, yl=76, yards=3, own_yards=3, home_off=0)),
        (20, dict(event="pass", clock=400, yl=25, yards=7, own_yards=7, complete=1, fumble_lost=1)),
        (None, dict(event="run", clock=390, yl=82, yards=3, own_yards=3, home_off=0)),
    ]
    log = log_of([{"home_off": 1, "own_yards": np.nan, "no_huddle": 0, **row} for _, row in rows]).assign(
        game="2025_01_KC_DEN#0", source=[np.nan if s is None else s for s, _ in rows])
    off, de = D.sim_teams(log)
    counts: dict = {}
    text = D.write(log, D.sim_details(log, sources_of(SOURCES, SEASONS), counts=counts), off, de)
    assert text[0] == "(11:00) #P pass deep left intended for #P INTERCEPTED by #P at KC 10. #P to KC 35 for 25 " \
        "yards (#P)."
    assert text[2] == "(10:00) #P pass deep left intended for #P INTERCEPTED by #P at KC 45. #P to KC 45 for no gain."
    assert text[4] == "(8:20) (Shotgun) #P pass short right to #P to KC 18 for 7 yards (#P). FUMBLES (#P), " \
        "RECOVERED by KC-#P at KC 24."
    assert text[6] == "(6:40) (Shotgun) #P pass short right to #P to KC 18 for 7 yards (#P). FUMBLES (#P), " \
        "RECOVERED by KC-#P at KC 18."
    assert counts[("pass", "as drawn")] == 2 and counts[("pass", "told from the log")] == 2


# A real snap aborted and lost, and run back (BAL's ball, CIN's 39).
ABORTED_LOST = ("(6:37) (Shotgun) 8-L.Jackson FUMBLES (Aborted) at CIN 44, touched at CIN 43, RECOVERED by "
                "CIN-57-G.Pratt at BAL 47. 57-G.Pratt to BAL 38 for 9 yards (70-R.Rosengarten; 42-P.Ricard).",
                dict(event="run", clock=397, yl=39, fumble_lost=1), "BAL", "CIN")


def test_a_snap_aborted_and_lost_reads_as_the_real_one_did():
    """The fumble moves with the line, and the recovery and the return stay where they were,
    as after any turnover. Where the engine snaps elsewhere next it is told from the log: as
    far behind the line, recovered there (or where the other side snaps next, if that is
    nearer the defence's goal) and run back to the next snap; a lost fumble downed where the
    next snap is has no return, as real ones mostly don't."""
    rows = [
        (0, dict(event="run", clock=600, yl=39, own_yards=0, fumble_lost=1)),
        (None, dict(event="run", clock=590, yl=38, yards=3, own_yards=3, home_off=0)),
        (0, dict(event="run", clock=500, yl=42, own_yards=0, fumble_lost=1)),
        (None, dict(event="run", clock=490, yl=38, yards=3, own_yards=3, home_off=0)),
        (0, dict(event="run", clock=400, yl=39, own_yards=0, fumble_lost=1)),
        (None, dict(event="run", clock=390, yl=61, yards=3, own_yards=3, home_off=0)),
        (0, dict(event="run", clock=300, yl=39, own_yards=0, fumble_lost=1)),
        (None, dict(event="run", clock=290, yl=55, yards=3, own_yards=3, home_off=0)),
    ]
    log = sim_log(rows)
    off, de = D.sim_teams(log)
    counts: dict = {}
    text = D.write(log, D.sim_details(log, sources_of([ABORTED_LOST], [2025]), counts=counts), off, de)
    assert text[0] == "(10:00) (Shotgun) #P FUMBLES (Aborted) at KC 44, touched at KC 43, RECOVERED by KC-#P at " \
        "DEN 47. #P to DEN 38 for 9 yards (#P; #P)."
    assert text[2] == "(8:20) (Shotgun) #P FUMBLES (Aborted) at KC 47, touched at KC 46, RECOVERED by KC-#P at " \
        "DEN 47. #P to DEN 38 for 9 yards (#P; #P)."
    assert text[4] == "(6:40) (Shotgun) #P FUMBLES (Aborted) at KC 39, RECOVERED by KC-#P at KC 39."
    assert text[6] == "(5:00) (Shotgun) #P FUMBLES (Aborted) at KC 44, RECOVERED by KC-#P at KC 44. #P to KC 45 " \
        "for 1 yard."
    assert counts[("run", "as drawn")] == 2 and counts[("run", "told from the log")] == 2
    # Each play starts where the last one left the ball.
    path = D.ball_path(D.sim_texts(log, sources_of([ABORTED_LOST], [2025])), "full")
    assert path["continues"].dropna().eq(1).all()


def test_added_notes_come_where_the_official_text_puts_them():
    """An injury goes after the play's own parts and before its flags and the replay's notes;
    a return after those and the injuries."""
    after = [("carry", {}), ("fumble", {}), ("flag", {}), ("review", {})]
    hurt = D._placed(after, ("injury", {}), D.PLAY_PARTS + ("injury",))
    assert [k for k, _ in hurt] == ["carry", "fumble", "injury", "flag", "review"]
    back = D._placed(hurt, ("returned", {}), D.PLAY_PARTS + ("injury", "returned"))
    assert [k for k, _ in back] == ["carry", "fumble", "injury", "returned", "flag", "review"]
    # A regular the player layer takes out on a play the replay official reviewed.
    log = sim_log([(5, dict(event="run", clock=900, yl=37, yards=1, own_yards=1))])
    log = log.assign(receiver=[None], carrier=["r1"], passer="q", left=["w1"])
    off, de = D.sim_teams(log)
    text = D.write(log, D.sim_details(log, own_sources(), names=names_of(SIM_PLAYERS + SIM_DEFENCE)), off, de)
    assert text[0] == "(15:00) 33-R.Unner up the middle to KC 36 for 1 yard (50-L.One). DEN-14-W.One was injured " \
        "during the play. The Replay Official reviewed the first down ruling, and the play was Upheld. The ruling " \
        "on the field stands."


def test_a_hurried_play_keeps_a_huddled_ones_eligible_report_as_often_as_real_ones_have_it():
    """Linemen report as eligible in the huddle. A drawn huddled play with a report that the
    simulated offence hurried keeps it about as often as real hurried plays have one; played
    from a huddle, it always does."""
    n = 400
    rows = [(0, dict(event="pass", clock=900 - k, yl=4, no_huddle=k % 2)) for k in range(n)]
    log = sim_log(rows)
    off, de = D.sim_teams(log)
    text = D.write(log, D.sim_details(log, own_sources(), seed=3), off, de)
    reported = np.array(["reported in as eligible" in t for t in text])
    hurried = np.arange(n) % 2 == 1
    assert reported[~hurried].all()
    assert all(t.startswith("(") and "(No Huddle) " in t for t in np.array(text)[hurried])
    assert 0.06 < reported[hurried].mean() < 0.2           # ELIGIBLE_HURRIED under center: 0.12


def test_simulated_injuries_take_players_out_and_bring_some_back():
    """An injury on a drawn play falls to the simulated player of the real one's role, who is out
    from the next event: their role goes to the next player. Some come back, with a note at the
    end of the event they come back on. A regular the player layer takes out (`left`) was
    injured on their last play, and is out for good."""
    names = names_of(SIM_PLAYERS + SIM_DEFENCE)
    n = 60
    rows = [(3, dict(event="pass", clock=900, yl=11))] + \
        [(len(OWN), dict(event="run", clock=890 - 10 * k, yl=37, yards=1, own_yards=1)) for k in range(n)]
    log = sim_log(rows)
    log["receiver"] = [None] * len(log)
    log["carrier"] = [None] + ["r1"] * n
    log["passer"] = "q"
    log["left"] = [None] * len(log)
    log.loc[2, "left"] = "w1"
    off, de = D.sim_teams(log)
    came_back = set()
    for seed in range(8):
        text = D.write(log, D.sim_details(log, own_sources(), seed=seed, names=names), off, de)
        assert text[0] == "(15:00) 10-Q.Back pass incomplete short right. KC-50-L.One was injured during the play."
        assert "(51-L.Two). DEN-14-W.One was injured during the play." in text[2]
        back = [i for i, t in enumerate(text) if "** Injury Update: KC-50-L.One has returned to the game." in t]
        assert len(back) <= 1 and not any("Injury Update: DEN-14-W.One" in t for t in text)
        until = back[0] if back else len(text)
        # Out: the linebacker's tackles go to the next one, until the event they come back on.
        assert all(t.startswith(f"({D.clock_text(890 - 10 * (k - 1))[1:-1]}) 33-R.Unner up the middle to KC 36 for 1 "
                                f"yard (51-L.Two).") for k, t in enumerate(text[1:until + 1], start=1))
        assert all(t.endswith("(50-L.One).") for t in text[until + 1:])
        came_back.add(bool(back))
    assert came_back == {True, False}


# A sack in the end zone that a flag wiped out (2025's only one).
WIPED_SAFETY = ("(5:41) (Shotgun) 6-J.Browning sacked in End Zone for -7 yards, SAFETY NULLIFIED by Penalty "
                "(sack split by 97-A.Hutchinson and 51-R.Lopez). PENALTY on DET-6-T.Arnold, Defensive Holding, 5 "
                "yards, enforced at CIN 7 - No Play.",
                dict(event="penalty", clock=341, yl=93, penalty=1, pen_yards=5), "CIN", "DET")


def test_a_safety_a_flag_wiped_out_moves_with_the_play():
    """A flag's text keeps the play it wiped out, so that it reads as after the snap. A sack
    in the end zone whose safety the flag wiped out is read and written back word for word;
    drawn farther out it is a sack in the field, and drawn nearer its own goal line it is
    still in the end zone."""
    desc, row, off, de = WIPED_SAFETY
    d = D.parse(desc, off, de)
    assert not d["other"] and d["play"]["kind"] == "sack" and d["play"]["safety"] and d["play"]["null"]
    assert D.write(log_of([row]), [d], [off], [de])[0] == desc
    log = log_of([{"home_off": 1, "own_yards": np.nan, "no_huddle": 0, **row, "yl": yl, "clock": clock}
                  for yl, clock in ((41, 341), (96, 300))]).assign(game="2025_01_KC_DEN#0", source=[0, 0])
    sim_off, sim_de = D.sim_teams(log)
    text = D.write(log, D.sim_details(log, sources_of([WIPED_SAFETY], [2025]), seed=0), sim_off, sim_de)
    assert text == ["(5:41) (Shotgun) #P sacked at KC 48 for -7 yards (sack split by #P and #P). PENALTY on KC-#P, "
                    "Defensive Holding, 5 yards, enforced at KC 41 - No Play.",
                    "(5:00) (Shotgun) #P sacked in End Zone for -4 yards, SAFETY NULLIFIED by Penalty (sack split "
                    "by #P and #P). PENALTY on KC-#P, Defensive Holding, 5 yards, enforced at DEN 4 - No Play."]
