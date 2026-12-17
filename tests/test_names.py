"""Players as the official play-by-play names them, and who plays each role (scrimmage.names)."""
import numpy as np
import pandas as pd

from scrimmage import names as Nm

# MIA at BUF in week 1 (g1), NYJ at BUF in week 2 (g2).
GAMES = pd.DataFrame({"game": ["g1", "g2"], "season": 2025, "week": [1, 2], "home_team": "BUF",
                      "away_team": ["MIA", "NYJ"]})
# player, team, jersey in weeks 1 and 2 (None: not on that week's roster), position, first and last name.
PEOPLE = [("allen", "BUF", 17, 17, "QB", "Josh", "Allen"), ("coleman", "BUF", 13, 0, "WR", "Keon", "Coleman"),
          ("shakir", "BUF", 10, 10, "WR", "Khalil", "Shakir"), ("third", "BUF", 84, 84, "WR", "Pat", "Third"),
          ("bass", "BUF", 2, 2, "K", "Tyler", "Bass"), ("martin", "BUF", 8, 8, "P", "Sam", "Martin"),
          ("tsmith", "MIA", 23, 23, "SS", "Tyrel", "Smith"), ("jsmith", "MIA", 21, 21, "CB", "Jordan", "Smith"),
          ("late", "MIA", None, 99, "OLB", "Zach", "Late"), ("adams", "NYJ", 17, 17, "WR", "Davante", "Adams")]
# Each game's plays: text, who returned a punt, who kicked off.
PLAYS = [("g1", "(12:34) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards (23-T.Smith).", None, None),
         ("g1", "(4:00) 17-J.Allen pass short middle to 10-K.Shakir to MIA 40 for 5 yards (99-Z.Late). FUMBLES "
                "(J.Smith), touched by 4-X.Nobody.", None, None),
         ("g1", "(3:00) 84-P.Third to BUF 30 for 10 yards.", "third", None),
         ("g1", "(2:00) 84-P.Third to BUF 25 for 2 yards.", "third", None),
         ("g1", "2-T.Bass kicks 65 yards.", None, "bass"), ("g1", "2-T.Bass kicks 65 yards.", None, "bass"),
         ("g2", "(9:00) 17-J.Allen pass short left to 17-D.Adams.", None, None),
         ("g2", "(8:00) 10-K.Shakir to BUF 31 for 6 yards.", "shakir", None),
         ("g2", "kicks 65 yards.", None, "martin"), ("g2", "kicks 60 yards.", None, "martin")]
# Snaps: offence, defence, kicking units.
SNAPS = {"g1": {"allen": (60, 0, 0), "coleman": (50, 0, 0), "shakir": (40, 0, 0), "third": (0, 0, 10),
                "bass": (0, 0, 8), "martin": (0, 0, 6), "tsmith": (0, 60, 0), "jsmith": (0, 55, 0)},
         "g2": {"allen": (62, 0, 0), "coleman": (10, 0, 0), "shakir": (55, 0, 0), "third": (30, 0, 0),
                "bass": (0, 0, 3), "martin": (0, 0, 9), "adams": (58, 0, 0)}}


def inputs():
    team = {p[0]: p[1] for p in PEOPLE}
    roster = pd.DataFrame([{"season": 2025, "week": w, "team": t, "player": p, "jersey": j, "position": pos,
                            "depth_chart_position": pos, "first_name": first, "last_name": last,
                            "football_name": first, "status": "ACT"}
                           for p, t, j1, j2, pos, first, last in PEOPLE for w, j in ((1, j1), (2, j2))
                           if j is not None])
    people = pd.DataFrame([{"player": p, "short_name": f"{first[0]}.{last}", "first_name": first, "last_name": last,
                            "football_name": first, "position": pos, "jersey_number": j2}
                           for p, _, _, j2, pos, first, last in PEOPLE])
    snaps = pd.DataFrame([{"game": g, "season": 2025, "week": 1 if g == "g1" else 2, "team": team[p], "player": p,
                           "spos": None, "off": o, "def": d, "st": s}
                          for g, by in SNAPS.items() for p, (o, d, s) in by.items()])
    text = pd.DataFrame([{"game": g, "play_id": i, "desc": desc, "punt_returner_player_id": pr,
                          "kickoff_returner_player_id": None, "kicker_player_id": ko,
                          "play_type": "kickoff" if ko else "pass"} for i, (g, desc, pr, ko) in enumerate(PLAYS)])
    text = text.merge(GAMES, on="game")
    return text, snaps, roster, people


def test_names_in_the_text_are_its_games_players():
    text, snaps, roster, _ = inputs()
    tokens = Nm.text_names(text)
    assert set(tokens.loc[tokens["game"] == "g1", "token"]) == {"17-J.Allen", "0-K.Coleman", "23-T.Smith",
                                                                "10-K.Shakir", "99-Z.Late", "J.Smith", "4-X.Nobody",
                                                                "84-P.Third", "2-T.Bass"}
    assert tokens.set_index(["game", "token"])["count"][("g1", "17-J.Allen")] == 2
    got = Nm.resolve(tokens, GAMES, roster, snaps)
    found = dict(zip(zip(got["game"], got["token"]), zip(got["team"], got["player"])))
    # By the jersey and surname that week; by the surname and initial when the jersey changed
    # (or the text gives none); by the season's roster for one not on that week's; the other
    # team's 17 is told apart by the surname.
    assert found == {("g1", "17-J.Allen"): ("BUF", "allen"), ("g1", "0-K.Coleman"): ("BUF", "coleman"),
                     ("g1", "23-T.Smith"): ("MIA", "tsmith"), ("g1", "10-K.Shakir"): ("BUF", "shakir"),
                     ("g1", "99-Z.Late"): ("MIA", "late"), ("g1", "J.Smith"): ("MIA", "jsmith"),
                     ("g1", "84-P.Third"): ("BUF", "third"), ("g1", "2-T.Bass"): ("BUF", "bass"),
                     ("g2", "17-J.Allen"): ("BUF", "allen"), ("g2", "17-D.Adams"): ("NYJ", "adams"),
                     ("g2", "10-K.Shakir"): ("BUF", "shakir")}


def test_the_table_orders_players_by_earlier_games():
    text, snaps, roster, people = inputs()
    tokens = Nm.text_names(text)
    resolved = Nm.resolve(tokens, GAMES, roster, snaps)
    tab = Nm.table(text, snaps, roster, people, tokens, resolved).set_index(["game", "player"])
    # Depth: those who played in the unit first, by their earlier games' snaps (this game's
    # without any): Coleman stays first in week 2 though he left early.
    assert [tab.loc[("g1", p), "depth"] for p in ("coleman", "shakir", "third")] == [1, 2, 3]
    assert [tab.loc[("g2", p), "depth"] for p in ("coleman", "shakir", "third")] == [1, 2, 3]
    assert tab.loc[("g1", "tsmith"), "group"] == "S" and tab.loc[("g1", "jsmith"), "group"] == "CB"
    # A player the text names who isn't in the snap counts is in the table too.
    assert tab.loc[("g1", "late"), "group"] == "LB" and tab.loc[("g1", "late"), "team"] == "MIA"
    # Returners and kickoff kickers: those who did it in this game first, then by earlier games.
    assert tab.loc[("g1", "third"), "pr_rank"] == 1 and tab.loc[("g1", "shakir"), "pr_rank"] == 0
    assert tab.loc[("g2", "shakir"), "pr_rank"] == 1 and tab.loc[("g2", "third"), "pr_rank"] == 2
    assert tab.loc[("g1", "bass"), "ko_rank"] == 1 and tab.loc[("g1", "martin"), "ko_rank"] == 0
    assert tab.loc[("g2", "martin"), "ko_rank"] == 1 and tab.loc[("g2", "bass"), "ko_rank"] == 2
    # Official names: the game's own; else the week's jersey and the spelling of other games;
    # else the short name.
    assert tab.loc[("g1", "coleman"), "text"] == "0-K.Coleman" and tab.loc[("g2", "coleman"), "text"] == "0-K.Coleman"
    assert tab.loc[("g2", "third"), "text"] == "84-P.Third"
    assert tab.loc[("g1", "martin"), "text"] == "8-S.Martin" and tab.loc[("g2", "adams"), "text"] == "17-D.Adams"


def names_of(rows, tacklers=None) -> Nm.Names:
    """Names from (game, team, player, official name, group, depth[, PR, KR, KO ranks]) rows."""
    cols = ["game", "team", "player", "text", "group", "depth", "pr_rank", "kr_rank", "ko_rank"]
    tab = pd.DataFrame([dict(zip(cols, r + (0,) * (len(cols) - len(r)))) for r in rows])
    tab = tab.assign(off=1.0, **{"def": 1.0}, st=1.0)
    return Nm.Names(tab, pd.DataFrame(columns=["game", "token", "team", "player"]), tacklers)


# A real game (BUF with the ball against MIA) and a simulated one (DEN with the ball against KC).
REAL = [("r", "BUF", "allen", "17-J.Allen", "QB", 1), ("r", "BUF", "davis", "13-G.Davis", "WR", 1),
        ("r", "BUF", "coleman", "0-K.Coleman", "WR", 2), ("r", "BUF", "dortch", "4-G.Dortch", "WR", 4, 2),
        ("r", "BUF", "bass", "5-T.Bass", "K", 1, 0, 0, 1), ("r", "MIA", "smith", "23-T.Smith", "S", 1),
        ("r", "MIA", "doe", "21-J.Doe", "CB", 1), ("r", "MIA", "kohou", "24-K.Kohou", "CB", 3)]
SIM = [("s", "DEN", "q", "10-Q.Back", "QB", 1), ("s", "DEN", "w1", "14-W.One", "WR", 1),
       ("s", "DEN", "w2", "11-W.Two", "WR", 2, 1), ("s", "DEN", "w3", "15-W.Three", "WR", 3, 2),
       ("s", "DEN", "k", "3-K.Icker", "K", 1), ("s", "KC", "s1", "20-S.One", "S", 1),
       ("s", "KC", "c1", "24-C.One", "CB", 1), ("s", "KC", "c2", "25-C.Two", "CB", 2),
       ("s", "KC", "l1", "50-L.One", "LB", 1), ("s", "KC", "l2", "51-L.Two", "LB", 2),
       ("s", "KC", "kp", "8-M.Punter", "P", 1, 0, 0, 1), ("s", "KC", "kk", "7-H.Kicker", "K", 1, 0, 0, 2)]


def test_each_name_is_the_simulated_player_of_the_same_role():
    n = names_of(REAL + SIM, tacklers=[(("LB", 2), 1.0)])
    assert n.resolve("r", "21-J.Doe") == ("MIA", "doe") and n.role("r", "MIA", "kohou") == ("CB", 3)
    assert n.returner("r", "BUF", "dortch", "PR") == 2 and n.returner("r", "BUF", "bass", "KO") == 1

    def cast(names, seeds=None, real=("BUF", "MIA"), rng=None):
        return n.cast("r", real, "s", ("DEN", "KC"), names, seeds, rng)
    # The player layer's picks, and the rest by role.
    play = [("17-J.Allen", "passer", 0, None), ("0-K.Coleman", "target", 0, None), ("23-T.Smith", "tk", 1, None)]
    assert cast(play, {"17-J.Allen": "q", "0-K.Coleman": "w1"}) == {
        "17-J.Allen": "10-Q.Back", "0-K.Coleman": "14-W.One", "23-T.Smith": "20-S.One"}
    assert cast(play)["0-K.Coleman"] == "11-W.Two"
    # Two names are never one player: the next deeper one plays the role.
    got = cast([("13-G.Davis", "target", 0, None), ("0-K.Coleman", "carrier", 0, None)], {"13-G.Davis": "w2"})
    assert got == {"13-G.Davis": "11-W.Two", "0-K.Coleman": "15-W.Three"}
    # The deepest of a short group, then the related groups.
    assert cast([("24-K.Kohou", "tk", 1, None)]) == {"24-K.Kohou": "25-C.Two"}
    assert n.player("s", "KC", "CB", 1, taken={"c1", "c2"}) == "s1"
    # Returners and kickoff kickers by their order (at a kickoff the receiving side has the
    # ball); a field goal's kicker by position.
    assert cast([("4-G.Dortch", "carrier", 0, "PR")]) == {"4-G.Dortch": "15-W.Three"}
    assert cast([("5-T.Bass", "kicker", 1, "KO")], real=("MIA", "BUF")) == {"5-T.Bass": "8-M.Punter"}
    assert cast([("5-T.Bass", "kicker", 0, None)]) == {"5-T.Bass": "3-K.Icker"}
    # A name no table holds: the role its field gives; an unnamed tackler: a real tackler's role.
    assert cast([("99-N.Body", "tk", 1, None), ("1-F.Catch", "fc", 0, "PR")]) == {
        "99-N.Body": "50-L.One", "1-F.Catch": "11-W.Two"}
    assert cast([(Nm.UNKNOWN, "tk", 1, None)], rng=np.random.default_rng(0)) == {Nm.UNKNOWN: "51-L.Two"}
