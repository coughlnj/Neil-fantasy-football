"""Descriptions in the official play-by-play's style (phase 5).

The official play-by-play (nflverse's `desc`) describes each play in a line of set phrases:
"(12:34) (Shotgun) 17-J.Allen pass short right to 0-K.Coleman to BUF 45 for 8 yards
(23-T.Smith)." The event log (log.py) holds the numbers behind it: the clock, the spot, the
yards and how the play ended. It doesn't hold the rest:

- the formation the officials print (Shotgun, No Huddle, Punt formation...);
- the players: passer, target, ball carrier, tacklers, the defenders who hit the quarterback
  or defended the pass, the interceptor, kicker, punter, long snapper, holder, returners and
  the players flagged;
- a pass's length and direction, a run's or a scramble's direction, and how a ball carrier
  went out of bounds;
- where a kick landed, how it ended and its return; fumbles, laterals and muffs;
- each flag's kind, team, player, yards, where it was enforced, and whether it was declined
  or offset.

`parse` reads those details from a real description, sentence by sentence: the play, then
what followed it (a fumble, a return, a lateral, a muff, a flag). `write` turns events back into
the official text: the numbers the log holds from the log, the rest from the details. An event
without details is written from its log alone (`log_details`), and what the log doesn't hold
is left out. `mask` takes out names and team codes.

A simulated event is written with the details of the real play the engine drew it from
(`sim_details`), its players the simulated game's: the passer, target and ball carrier the
player layer picked, and everyone else the simulated side's player of the real one's role
(names.Names.cast).

Spots are kept in the log's frame: yards from the goal line the side with the ball (at a
kickoff, the receiving side) is heading for, as the log's `yl` is.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NAME = r"(?:\d{1,2}-)?[A-Z][a-z]{0,2}\.(?:St\. |Van |Vander |De |)[A-Z][A-Za-z'\-]*(?: (?:III|II|IV)(?![A-Za-z]))?"
TEAM = r"[A-Z]{2,3}"
SPOT = r"(?:[A-Z]{2,3} -?\d{1,2}|50)"
YARDS = r"(?:no gain|-?\d+ yards?)"
DIRECTIONS = ("left end", "left tackle", "left guard", "up the middle", "right guard", "right tackle", "right end")
DIR = "|".join(DIRECTIONS)
TAGS = ("No Huddle, Shotgun", "Shotgun", "No Huddle", "Punt formation", "Field Goal formation", "Run formation",
        "Pass formation", "Kick formation")
DEEP = 15                       # air yards beyond this are "deep", as the official text has it
UNKNOWN = "#P"                  # a player the log doesn't name
NO_CLOCK = ("kickoff", "extra_point", "two_point", "timeout")
SNAPS = ("pass", "run", "sack", "scramble", "kneel", "spike")
# Flags that wipe out the snap: as nflverse lists them, "other" for one in punt or field goal
# formation (realdata; phase 9 step 3).
NO_PLAYS = ("penalty", "other")

HEAD = re.compile(r"^(?:\((?P<clock>\d*:\d\d)\) )?(?:\((?P<tag>" + "|".join(map(re.escape, TAGS)) + r")\) )?")
SENTENCE = re.compile(r"(?<!\bSt\.)(?<=\.)\s+")
# How a carry ends: a catch, a run, a scramble, a return or an advance.
END = (rf"(?: (?P<ob>pushed ob|ran ob) at (?P<obspot>{SPOT})| to (?P<spot>{SPOT}|end zone)|"
       rf" (?P<ez>tackled in End Zone))?(?: for (?P<yards>{YARDS}))?"
       rf"(?P<td>, TOUCHDOWN(?P<null> NULLIFIED by Penalty)?)?"
       rf"(?P<sf>, SAFETY)?"
       rf"(?: \((?P<tk>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])?\.$")
AIM = r"(?: (?P<length>short|deep) (?P<side>left|middle|right))?"
RECOVERY = rf"(?P<cap>RECOVERED|recovered) by (?P<team>{TEAM})-(?P<by>{NAME}) at (?P<at>{SPOT}|end zone)"
# A snap fumbled before the play could start: the play itself, its recovery and any advance after.
ABORTED = re.compile(rf"^(?P<carrier>{NAME}) FUMBLES(?P<ab> \(Aborted\))? at (?P<fat>{SPOT})"
                     rf"(?:, touched at (?P<touched>{SPOT}))?(?:, ball out of bounds at (?P<out>{SPOT}))?"
                     rf"(?:, (?:{RECOVERY}|and recovers at (?P<own>{SPOT}|end zone)))?\.$")
PLAYS = {
    "catch": re.compile(rf"^(?P<passer>{NAME}) pass{AIM} to (?P<target>{NAME})" + END),
    "incomplete": re.compile(rf"^(?P<passer>{NAME}) pass incomplete{AIM}(?: to (?P<target>{NAME}))?"
                             rf"(?: \((?P<defended>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])?\.$"),
    "pick": re.compile(rf"^(?P<passer>{NAME}) pass{AIM}(?: intended for (?P<target>{NAME}))? INTERCEPTED by "
                       rf"(?P<interceptor>{NAME})(?: \((?P<defended>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])? at "
                       rf"(?P<at>{SPOT}|end zone)\.$"),
    "scramble": re.compile(rf"^(?P<carrier>{NAME}) scrambles(?: (?P<dir>{DIR}))?" + END),
    "sack": re.compile(rf"^(?P<passer>{NAME}) sacked(?P<sob> ob)? (?:at (?P<spot>{SPOT})|in End Zone) for "
                       rf"(?P<yards>{YARDS})(?P<sf>, SAFETY(?P<null> NULLIFIED by Penalty)?)?"
                       rf"(?: \((?P<tk>[^()]*)\))?\.$"),
    "kneel": re.compile(rf"^(?P<passer>{NAME}) kneels to (?P<spot>{SPOT}) for (?P<yards>{YARDS})\.$"),
    "spike": re.compile(rf"^(?P<passer>{NAME}) spiked the ball to stop the clock\.$"),
    "punt": re.compile(rf"^(?P<punter>{NAME}) punts (?P<dist>-?\d+) yards? (?:from (?P<kfrom>{SPOT}) )?to "
                       rf"(?P<land>{SPOT}|end zone)(?:, impetus ends at (?P<impetus>{SPOT}))?"
                       rf"(?:, Center-(?P<center>{NAME}))?"
                       rf"(?:, (?P<res>fair catch by (?P<fc>{NAME})|out of bounds|downed by (?P<downed>{TEAM})-"
                       rf"(?P<downer>{NAME})|Touchback))?\.$"),
    "blocked_punt": re.compile(rf"^(?P<punter>{NAME}) punt is BLOCKED by (?P<blocker>{NAME}), Center-(?P<center>{NAME})"
                               rf"(?:, {RECOVERY})?(?P<tb>, Touchback)?\.$"),
    "kickoff": re.compile(rf"^(?P<kicker>{NAME}) kicks (?P<onside>onside )?(?P<dist>-?\d+) yards? from "
                          rf"(?P<kfrom>{SPOT}) to (?P<land>landing zone to end zone|end zone|{SPOT})"
                          rf"(?:, impetus ends at (?P<impetus>{SPOT}))?(?P<short>, short of landing zone)?"
                          rf"(?:, (?P<res>Touchback to the (?P<tbspot>{SPOT})|Touchback|out of bounds|"
                          rf"fair catch by (?P<fc>{NAME})))?\.$"),
    "field_goal": re.compile(rf"^(?P<kicker>{NAME}) (?P<dist>\d+) yard field goal is (?P<res>GOOD(?:, NULLIFIED by "
                             rf"Penalty)?|No Good, [A-Za-z ]+|BLOCKED(?: \([^()]*\))?), Center-(?P<center>{NAME}), "
                             rf"Holder-(?P<holder>{NAME})(?:, {RECOVERY})?\.$"),
    "extra_point": re.compile(rf"^(?P<kicker>{NAME}) extra point is (?P<res>GOOD|No Good, [A-Za-z ]+|"
                              rf"Blocked(?: \([^()]*\))?|Aborted), Center-(?P<center>{NAME}), "
                              rf"Holder-(?P<holder>{NAME})\.$"),
    "timeout": re.compile(rf"^Timeout #(?P<n>\d) by (?P<team>{TEAM}) at (?P<at>\d\d:\d\d)\.$"),
    "aborted": ABORTED,
    # Last: anyone carrying the ball (a run, or a fake kick).
    "run": re.compile(rf"^(?P<carrier>{NAME})(?: (?P<dir>{DIR}))?" + END),
}
TRIES = {
    "pass": re.compile(rf"^(?P<passer>{NAME}) pass(?: to (?P<target>{NAME}))? is "
                       rf"(?P<ended>complete|incomplete|intercepted)\.$"),
    "run": re.compile(rf"^(?P<carrier>{NAME}) rushes(?: (?P<dir>{DIR}))?\.$"),
    "sack": re.compile(rf"^(?P<passer>{NAME}) is sacked\.$"),
    "scramble": re.compile(rf"^(?P<passer>{NAME}) scrambles(?: (?P<dir>{DIR}))?\.$"),
}
AFTER = {
    "fumble": re.compile(rf"^(?:(?P<carrier>{NAME}) )?FUMBLES(?: \((?P<forced>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])?"
                         rf"(?:, touched at (?P<touched>{SPOT}))?(?:, ball out of bounds at (?P<out>{SPOT}))?"
                         rf"(?:, (?:{RECOVERY}|and recovers at (?P<own>{SPOT}|end zone)))?"
                         rf"(?:, ball out of bounds at (?P<out2>{SPOT}))?(?P<sf>, SAFETY)?(?P<tb>, Touchback)?\.$"),
    "muff": re.compile(rf"^(?P<muffer>{NAME}) MUFFS catch(?:, touched at (?P<touched>{SPOT}))?, "
                       rf"(?:{RECOVERY}|and recovers at (?P<own>{SPOT}|end zone)|"
                       rf"ball out of bounds at (?P<out>{SPOT}))\.$"),
    "lateral": re.compile(rf"^Lateral to (?P<carrier>{NAME})" + END),
    "touchback": re.compile(r"^Touchback\.$"),
    "carry": re.compile(rf"^(?P<carrier>{NAME})(?P<stay> \(didn't try to advance\))?" + END),
}
FLAG = re.compile(rf"^(?P<cap>PENALTY|Penalty) on (?P<team>{TEAM})(?:-(?P<player>{NAME}))?, (?P<kind>[^,]+), "
                  rf"(?P<how>declined|offsetting(?:, enforced at (?P<oat>{SPOT}))?|"
                  rf"(?P<y>\d+) yards?, enforced (?:at (?P<at>{SPOT})|"
                  rf"(?P<where>between downs|in End Zone))(?P<sf>, SAFETY)?|placed at (?P<placed>{SPOT}))"
                  rf"(?P<noplay> - No Play)?\.$")
# Before the play: linemen reporting as eligible, a direct snap, a snap the quarterback aborted.
PRE = {
    "eligible": re.compile(rf"^(?P<who>{NAME}(?:, {NAME})*(?: and {NAME})?) reported in as eligible\.$"),
    "direct": re.compile(rf"^Direct snap to (?P<to>{NAME})\.$"),
    "aborted": re.compile(rf"^(?P<passer>{NAME}) Aborted\.$"),
}
# The game's own notes on a play, read wherever they come: injuries, replay reviews and challenges,
# a timeout a lost challenge cost, measurements and runoffs, and a defensive try.
NOTES = {
    "injury": re.compile(rf"^(?P<team>{TEAM})-(?P<player>{NAME}) was injured during the play\.$"),
    "returned": re.compile(rf"^\*\* Injury Update: (?P<team>{TEAM})-(?P<player>{NAME}) has returned to the game\.$"),
    "review": re.compile(r"^(?:The Replay Official reviewed|(?P<team>[A-Z][A-Za-z ]+) challenged) the "
                         r"(?P<ruling>[A-Za-z ]+) ruling, and the play was (?P<result>Upheld|REVERSED)\.$"),
    "stands": re.compile(r"^The ruling on the field stands\.$"),
    "charged": re.compile(r"^\(Timeout #(?P<n>\d)\.\)$"),
    "assisted": re.compile(r"^The (?P<what>[a-z ]+) was assisted by replay\.$"),
    "measured": re.compile(r"^\(Virtual Measurement\)\.$"),
    "runoff": re.compile(r"^(?P<secs>\d+)-second runoff(?: (?P<how>avoided|declined))?\.$"),
    "scored": re.compile(r"^TOUCHDOWN\.$"),
    "dtry": re.compile(r"^DEFENSIVE TWO-POINT ATTEMPT\.$"),
    "dtry_play": re.compile(rf"^(?P<player>{NAME}) (?P<how>intercepted the try attempt|recovered the blocked kick|"
                            rf"recovered a fumble)\.$"),
    "try_result": re.compile(r"^ATTEMPT (?P<result>SUCCEEDS|FAILS)\.$"),
}
TRY = "TWO-POINT CONVERSION ATTEMPT."
# The teams as the official text names a team that challenged a ruling.
TEAM_NAMES = {"ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BUF": "Buffalo", "CAR": "Carolina",
              "CHI": "Chicago", "CIN": "Cincinnati", "CLE": "Cleveland", "DAL": "Dallas", "DEN": "Denver",
              "DET": "Detroit", "GB": "Green Bay", "HOU": "Houston", "IND": "Indianapolis", "JAX": "Jacksonville",
              "KC": "Kansas City", "LV": "Las Vegas", "LAC": "Los Angeles Chargers", "LA": "Los Angeles Rams",
              "MIA": "Miami", "MIN": "Minnesota", "NE": "New England", "NO": "New Orleans", "NYG": "New York Giants",
              "NYJ": "New York Jets", "PHI": "Philadelphia", "PIT": "Pittsburgh", "SF": "San Francisco",
              "SEA": "Seattle", "TB": "Tampa Bay", "TEN": "Tennessee", "WAS": "Washington"}
TEAM_CODES = {v: k for k, v in TEAM_NAMES.items()}
MASK_NAME = re.compile(NAME)


# ------------------------------------------------------------------------------------ numbers
def spot(yl: float, off: str, de: str) -> str:
    """A spot in the official form, from yards to the defence's goal line (the log's yl)."""
    yl = int(round(yl))
    if yl == 50:
        return "50"
    return f"{de} {yl}" if yl < 50 else f"{off} {100 - yl}"


def yl_of(text: str | None, off: str, de: str) -> float:
    """The log's yl of a spot in the official form (NaN if it names neither team; the
    defence's end zone is 0)."""
    if text is None:
        return np.nan
    if text == "50":
        return 50.0
    if text == "end zone":
        return 0.0
    team, _, n = text.rpartition(" ")
    return float(n) if team == de else 100.0 - float(n) if team == off else np.nan


def clock_text(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"({m}:{s:02d})" if m else f"(:{s:02d})"


def yards_text(y: float, zero: str = "no gain") -> str:
    y = int(round(y))
    return zero if y == 0 else "1 yard" if y == 1 else f"{y} yards"


def yards_of(text: str | None) -> float:
    return 0.0 if text in ("no gain", None) else float(text.split()[0])


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE.split(text.strip()) if s]


# ------------------------------------------------------------------------------------- parse
def parse(desc: str, off: str, de: str) -> dict:
    """The details of a real description. `off` and `de` are its log's offence and defence
    (at a kickoff the receiving side has the ball). Returns {"tag", "pre": [(kind, fields)] for
    what came before the play (linemen reporting as eligible, a direct snap, an aborted snap),
    "play": the play's kind and fields, "after": [(kind, fields)] for what followed it, in order
    (fumbles, returns, flags, and the game's notes: injuries, reviews...), "other": [sentences
    not read]}. A review or challenge that reversed the ruling ends the play as first ruled,
    kept whole as "overruled" ({"tag", "pre", "play", "after"}, the review last); the play as
    ruled then follows, with its own formation."""
    d: dict = {"tag": None, "pre": [], "play": None, "after": [], "other": []}
    if not isinstance(desc, str):
        return d
    head = HEAD.match(desc)
    d["tag"], d["clock"] = head.group("tag"), head.group("clock") is not None
    parts = sentences(desc[head.end():])
    i, restated = 0, False
    while i < len(parts):
        s = parts[i]
        i += 1
        if restated:                        # the play as ruled after a reversal: its own formation
            h = HEAD.match(s)
            d["tag"], s, restated = h.group("tag"), s[h.end():], False
        if d["play"] is None:
            if s == TRY:
                d["play"] = _try(parts[i:i + 2])
                i += 2
                continue
            pre = _pre(s)
            if pre is not None:
                d["pre"].append(pre)
                continue
            play = _play(s, off, de)
            if play is not None:
                d["play"] = play
                continue
        m = FLAG.match(s)
        if m:
            d["after"].append(("flag", _flag(m, off, de)))
            continue
        note = _note(s, off, de)
        if note is not None:
            d["after"].append(note)
            if note[0] == "review" and note[1]["result"] == "REVERSED":
                d["overruled"] = {k: d[k] for k in ("tag", "pre", "play", "after")}
                d.update(tag=None, pre=[], play=None, after=[])
                restated = True
            continue
        clause = _after(s, off, de) if d["play"] is not None else None
        if clause is not None:
            d["after"].append(clause)
        else:
            d["other"].append(s)
    return d


def _side(team: str | None, off: str, de: str):
    """"off" or "def" for a team code (the code itself if it's neither side's)."""
    return "off" if team == off else "def" if team == de else team


def _pre(s: str) -> tuple[str, dict] | None:
    for kind, pattern in PRE.items():
        m = pattern.match(s)
        if m:
            return kind, _fields(m)
    return None


def _note(s: str, off: str, de: str) -> tuple[str, dict] | None:
    for kind, pattern in NOTES.items():
        m = pattern.match(s)
        if m is None:
            continue
        g = _fields(m)
        if kind in ("injury", "returned"):
            return kind, {"side": _side(g["team"], off, de), "player": g["player"]}
        if kind == "review":
            who = None                      # the replay official; else the side that challenged
            if "team" in g:
                who = _side(TEAM_CODES[g["team"]], off, de) if g["team"] in TEAM_CODES else g["team"]
            return kind, {"challenger": who, "ruling": g["ruling"], "result": g["result"]}
        if kind == "charged":
            return kind, {"n": int(g["n"])}
        if kind == "runoff":
            return kind, {"secs": int(g["secs"]), "how": g.get("how")}
        if kind == "try_result":
            return kind, {"good": g["result"] == "SUCCEEDS"}
        return kind, g
    return None


def _fields(m: re.Match) -> dict:
    return {k: v for k, v in m.groupdict().items() if v is not None}


def _carry_fields(g: dict, off: str, de: str) -> dict:
    out = {k: g[k] for k in ("passer", "target", "carrier", "length", "side", "dir", "ob", "tk", "hit") if k in g}
    out.update(yards=yards_of(g.get("yards")), has_yards="yards" in g, td="td" in g, safety="sf" in g, null="null" in g,
               stay="stay" in g, end=100.0 if "ez" in g else yl_of(g.get("obspot", g.get("spot")), off, de))
    return out


def _recovery(g: dict, off: str, de: str) -> dict:
    """A recovery's side and spot: RECOVERED by T-#P at SPOT, or "and recovers at SPOT"."""
    out = {k: g[k] for k in ("cap", "by") if k in g}
    if "team" in g:
        out.update(side="off" if g["team"] == off else "def", at=yl_of(g["at"], off, de), at_text=g["at"])
    elif "own" in g:
        out.update(side="self", at=yl_of(g["own"], off, de), at_text=g["own"])
    return out


def _play(s: str, off: str, de: str) -> dict | None:
    for kind, pattern in PLAYS.items():
        m = pattern.match(s)
        if m is None:
            continue
        g = _fields(m)
        if kind in ("catch", "run", "scramble"):
            return {"kind": kind, **_carry_fields(g, off, de)}
        if kind == "sack":
            return {"kind": kind, "passer": g["passer"], "tk": g.get("tk"), "ob": "sob" in g,
                    "yards": yards_of(g["yards"]), "safety": "sf" in g, "null": "null" in g,
                    "end": 100.0 if "spot" not in g else yl_of(g["spot"], off, de)}
        if kind == "kneel":
            return {"kind": kind, "passer": g["passer"], "yards": yards_of(g["yards"]),
                    "end": yl_of(g["spot"], off, de)}
        if kind == "pick":
            return {**g, "kind": kind, "at": yl_of(g["at"], off, de), "at_text": g["at"]}
        if kind in ("punt", "kickoff"):
            out = {**g, "kind": kind, "dist": float(g["dist"]), "onside": "onside" in g, "short": "short" in g}
            if "downed" in g:
                out["downed"] = "def" if g["downed"] == de else "off"
            for k in ("kfrom", "impetus", "tbspot", "land"):
                if k in g:
                    out[k] = g[k] if g[k] in ("end zone", "landing zone to end zone") else yl_of(g[k], off, de)
            return out
        if kind in ("blocked_punt", "field_goal"):
            out = {k: g[k] for k in ("punter", "blocker", "center", "kicker", "holder", "res") if k in g}
            out.update(kind=kind, tb="tb" in g, recovery=_recovery(g, off, de) if "team" in g else None)
            if "dist" in g:
                out["dist"] = float(g["dist"])
            return out
        if kind == "timeout":
            return {"kind": kind, "n": int(g["n"]), "side": "off" if g["team"] == off else "def", "at": g["at"]}
        if kind == "aborted":
            out = {"kind": kind, "carrier": g["carrier"], "ab": "ab" in g, "at": yl_of(g["fat"], off, de),
                   "recovery": _recovery(g, off, de) if ("team" in g or "own" in g) else None}
            for k in ("touched", "out"):
                if k in g:
                    out[k] = yl_of(g[k], off, de)
            return out
        return {**g, "kind": kind}
    return None


def _try(parts: list[str]) -> dict:
    out = {"kind": "two_point"}
    if parts:
        for how, pattern in TRIES.items():
            m = pattern.match(parts[0])
            if m:
                out.update(how=how, **_fields(m))
                break
    if len(parts) > 1:
        out["good"] = parts[1] == "ATTEMPT SUCCEEDS."
    return out


def _after(s: str, off: str, de: str) -> tuple[str, dict] | None:
    for kind, pattern in AFTER.items():
        m = pattern.match(s)
        if m is None:
            continue
        g = _fields(m)
        if kind in ("lateral", "carry"):
            return kind, _carry_fields(g, off, de)
        if kind in ("fumble", "muff"):
            out = {k: g[k] for k in ("carrier", "forced", "hit", "muffer") if k in g}
            for k in ("touched", "out", "out2"):
                if k in g:
                    out[k] = yl_of(g[k], off, de)
            out.update(recovery=_recovery(g, off, de) if ("team" in g or "own" in g) else None,
                       safety="sf" in g, tb="tb" in g)
            return kind, out
        return kind, g
    return None


def _flag(m: re.Match, off: str, de: str) -> dict:
    g = m.groupdict()
    f = {"cap": g["cap"], "side": "off" if g["team"] == off else "def" if g["team"] == de else g["team"],
         "player": g["player"], "kind": g["kind"], "noplay": bool(g["noplay"])}
    if g["how"].startswith(("declined", "offsetting")):
        f["how"] = g["how"].split(",")[0]
        if g["oat"]:
            f["at"] = yl_of(g["oat"], off, de)
    elif g["placed"]:
        f.update(how="placed", at=yl_of(g["placed"], off, de))
    else:
        f.update(how="enforced", y=int(g["y"]), where=g["where"], safety=bool(g["sf"]), at=yl_of(g["at"], off, de))
    return f


# ------------------------------------------------------------------------------------- write
COLUMNS = ["event", "clock", "qtr", "yl", "yards", "own_yards", "complete", "interception", "fumble_lost",
           "touchdown", "def_td", "safety", "oob", "penalty", "pen_yards", "kick_distance", "fg_made", "xp_good",
           "two_pt_good", "touchback", "by_off", "off_to", "def_to", "air_yards", "pre_snap"]


def write(log: pd.DataFrame, details: list[dict], off, de) -> list[str]:
    """Each event of `log` in the official style: the numbers its log holds (clock, spot,
    yards, how it ended, timeouts) from the log, the rest from its details (`parse`, or
    `log_details` for a log alone). `off` and `de` are each event's offence and defence (team
    codes, as in the log: the receiving side has the ball at a kickoff)."""
    rows = log.reindex(columns=COLUMNS).to_dict("records")
    return [_write(r, d, o, e) for r, d, o, e in zip(rows, details, off, de)]


def _name(x) -> str:
    return x if isinstance(x, str) and x else UNKNOWN


def _num(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def _write(r: dict, d: dict, off: str, de: str) -> str:
    event = r["event"]
    if event == "timeout":
        return " ".join([_timeout(r, off, de, d.get("lost_challenges", 0))] +
                        [_after_text(k, f, off, de) for k, f in d.get("after", [])])
    over = d.get("overruled")
    kind = ((over or d).get("play") or {}).get("kind")
    clock = d.get("clock", event not in NO_CLOCK and kind not in ("kickoff", "two_point"))
    parts = [clock_text(r["clock"])] if clock else []
    if over:
        # The play as first ruled, with its own numbers, then the play as ruled after the review.
        parts += [f"({over['tag']})"] if over.get("tag") else []
        parts += _part(r, over, off, de, own=True)
    parts += [f"({d['tag']})"] if d.get("tag") else []
    parts += _part(r, d, off, de)
    return " ".join(p for p in parts if p).strip()


def _part(r: dict, d: dict, off: str, de: str, own: bool = False) -> list:
    """What came before the play, the play and what followed it. With `own`, the play's yards
    and how it ended are its details' own (a ruling a review reversed), not the log's."""
    event = r["event"]
    play = d.get("play") or {}
    kind = play.get("kind")
    parts = [_pre_text(k, f) for k, f in d.get("pre", [])]
    if event == "two_point" or kind == "two_point":
        parts.append(_two_point(r, play, "overruled" if own else event))
    elif kind in ("catch", "incomplete", "pick", "run", "scramble", "sack", "kneel", "spike"):
        # A fumble, a lateral or a flag enforced where it was committed moves the ball after
        # the play's first part: the log's yards are then to where it ended up, and the
        # details have the first part's own.
        parts.append(_snap(r, play, off, de, kind, event, own or _moves(d.get("after", []))))
    elif kind in ("punt", "blocked_punt"):
        parts.append(_punt(r, play, off, de))
    elif kind == "kickoff":
        parts.append(_kickoff(play, off, de))
    elif kind == "field_goal":
        parts.append(_field_goal(r, play, off, de))
    elif kind == "extra_point":
        res = play.get("res") or ("GOOD" if r["xp_good"] == 1 else "No Good")
        parts.append(f"{_name(play.get('kicker'))} extra point is {res}, Center-{_name(play.get('center'))}, "
                     f"Holder-{_name(play.get('holder'))}.")
    elif kind == "aborted":
        parts.append(_aborted(play, off, de))
    for kind_after, fields in d.get("after", []):
        parts.append(_after_text(kind_after, fields, off, de))
    return parts


def _pre_text(kind: str, f: dict) -> str:
    if kind == "eligible":
        return f"{f.get('who') or UNKNOWN} reported in as eligible."
    if kind == "direct":
        return f"Direct snap to {_name(f.get('to'))}."
    if kind == "aborted":
        return f"{_name(f.get('passer'))} Aborted."
    return ""


def _aborted(p: dict, off: str, de: str) -> str:
    """A snap fumbled before the play could start, and its recovery."""
    text = f"{_name(p.get('carrier'))} FUMBLES{' (Aborted)' if p.get('ab') else ''} at {spot(p['at'], off, de)}"
    text += f", touched at {spot(p['touched'], off, de)}" if "touched" in p else ""
    text += f", ball out of bounds at {spot(p['out'], off, de)}" if "out" in p else ""
    return text + (f", {_recovery_text(p['recovery'], off, de)}." if p.get("recovery") else ".")


def _end_text(end: float, yards: float, c: dict, off: str, de: str) -> str:
    """How a carry ends, from where it ended (the log's yl) and its yards: " to BUF 45 for
    8 yards (23-T.Smith)." and its variants."""
    tk = f" ({c['tk']})" if c.get("tk") else ""
    hit = f" [{c['hit']}]" if c.get("hit") else ""
    gain = f" for {yards_text(yards)}" if c.get("has_yards", True) else ""
    if c.get("td"):
        return f"{gain}, TOUCHDOWN{' NULLIFIED by Penalty' if c.get('null') else ''}{tk}{hit}."
    if c.get("safety"):
        return f" tackled in End Zone{gain}, SAFETY{tk}{hit}."
    if c.get("ob") in ("pushed ob", "ran ob"):
        return f" {c['ob']} at {spot(end, off, de)}{gain}{tk}{hit}."
    if not np.isfinite(end):
        return f"{gain}{tk}{hit}."
    return f" to {spot(end, off, de)}{gain}{tk}{hit}."


def _aim(p: dict) -> str:
    aim = " ".join(p[k] for k in ("length", "side") if p.get(k))
    return f" {aim}" if aim else ""


def _at(at: float, text: str | None, off: str, de: str) -> str:
    return "end zone" if text == "end zone" or (np.isfinite(at) and at <= 0 and text is None) else spot(at, off, de)


def _snap(r: dict, p: dict, off: str, de: str, kind: str, event: str, moved: bool = False) -> str:
    passer = _name(p.get("passer"))
    if kind == "pick":
        text = f"{passer} pass{_aim(p)}"
        text += f" intended for {_name(p.get('target'))}" if p.get("target") or "passer" not in p else ""
        text += f" INTERCEPTED by {_name(p.get('interceptor'))}"
        text += f" ({p['defended']})" if p.get("defended") else ""
        text += f" [{p['hit']}]" if p.get("hit") else ""
        at = p.get("at", np.nan)
        return text + (f" at {_at(at, p.get('at_text'), off, de)}." if np.isfinite(at) else ".")
    if kind == "incomplete":
        text = f"{passer} pass incomplete{_aim(p)}"
        text += f" to {_name(p.get('target'))}" if p.get("target") or "passer" not in p else ""
        text += f" ({p['defended']})" if p.get("defended") else ""
        text += f" [{p['hit']}]" if p.get("hit") else ""
        return text + "."
    if kind == "spike":
        return f"{passer} spiked the ball to stop the clock."
    # The yards and how the play ended are the log's; a flag that wiped the play out leaves
    # the log without them, and the details have them then (and when the ball moved on).
    if event == "penalty" or (moved and "yards" in p):
        yards, td, safety = p.get("yards", 0.0), p.get("td", False), p.get("safety", False)
    else:
        own = _num(r.get("own_yards"))
        yards = own if np.isfinite(own) else _num(r["yards"])
        yards = yards if np.isfinite(yards) else 0.0
        td, safety = r["touchdown"] == 1, r["safety"] == 1
    end = r["yl"] - yards
    c = {**p, "td": td, "safety": safety}
    if kind == "catch":
        return f"{passer} pass{_aim(p)} to {_name(p.get('target'))}" + _end_text(end, yards, c, off, de)
    if kind == "run":
        way = f" {p['dir']}" if p.get("dir") else ""
        return f"{_name(p.get('carrier'))}{way}" + _end_text(end, yards, c, off, de)
    if kind == "scramble":
        way = f" {p['dir']}" if p.get("dir") else ""
        return f"{_name(p.get('carrier'))} scrambles{way}" + _end_text(end, yards, c, off, de)
    if kind == "sack":
        tk = f" ({p['tk']})" if p.get("tk") else ""
        ob = " ob" if p.get("ob") else ""
        if safety:
            null = " NULLIFIED by Penalty" if event == "penalty" and p.get("null") else ""
            return f"{passer} sacked{ob} in End Zone for {yards_text(yards, '0 yards')}, SAFETY{null}{tk}."
        return f"{passer} sacked{ob} at {spot(end, off, de)} for {yards_text(yards, '0 yards')}{tk}."
    return f"{passer} kneels to {spot(end, off, de)} for {yards_text(yards)}."


def _recovery_text(rec: dict, off: str, de: str) -> str:
    where = _at(rec.get("at", np.nan), rec.get("at_text"), off, de)
    if rec.get("side") == "self":
        return f"and recovers at {where}"
    team = off if rec.get("side") == "off" else de
    return f"{rec.get('cap', 'RECOVERED')} by {team}-{_name(rec.get('by'))} at {where}"


def _punt(r: dict, p: dict, off: str, de: str) -> str:
    if p.get("kind") == "blocked_punt":
        text = f"{_name(p.get('punter'))} punt is BLOCKED by {_name(p.get('blocker'))}, Center-{_name(p.get('center'))}"
        text += f", {_recovery_text(p['recovery'], off, de)}" if p.get("recovery") else ""
        return text + (", Touchback." if p.get("tb") else ".")
    text = f"{_name(p.get('punter'))} punts"
    if "dist" in p:
        text += f" {yards_text(p['dist'], '0 yards')}"
    if "kfrom" in p:
        text += f" from {spot(p['kfrom'], off, de)}"
    land = p.get("land")
    if land is not None:
        text += f" to {land if isinstance(land, str) else spot(land, off, de)}"
    if "impetus" in p:
        text += f", impetus ends at {spot(p['impetus'], off, de)}"
    text += f", Center-{_name(p.get('center'))}"
    res = p.get("res")
    if res and res.startswith("downed by"):
        res = f"downed by {de if p.get('downed') == 'def' else off}-{_name(p.get('downer'))}"
    elif res and res.startswith("fair catch by"):
        res = f"fair catch by {_name(p.get('fc'))}"
    return text + (f", {res}." if res else ".")


def _kickoff(p: dict, off: str, de: str) -> str:
    # The receiving side has the ball in the log: the kick goes from the kicking side's 35
    # (yl 35) toward the receiving side's goal line, up the log's frame.
    text = f"{_name(p.get('kicker'))} kicks{' onside' if p.get('onside') else ''}"
    if "dist" in p:
        text += f" {yards_text(p['dist'], '0 yards')}"
    text += f" from {spot(p.get('kfrom', 35.0), off, de)}"
    land = p.get("land")
    if land is not None:
        text += f" to {land if isinstance(land, str) else spot(land, off, de)}"
    if "impetus" in p:
        text += f", impetus ends at {spot(p['impetus'], off, de)}"
    text += ", short of landing zone" if p.get("short") else ""
    res = p.get("res")
    if res and res.startswith("Touchback to the"):
        res = f"Touchback to the {spot(p['tbspot'], off, de)}"
    elif res and res.startswith("fair catch by"):
        res = f"fair catch by {_name(p.get('fc'))}"
    return text + (f", {res}." if res else ".")


def _field_goal(r: dict, p: dict, off: str, de: str) -> str:
    res = p.get("res") or ("GOOD" if r["fg_made"] == 1 else "No Good")
    # The log's length; a kick a flag wiped out has its details' own.
    dist = _num(r["kick_distance"])
    dist = dist if np.isfinite(dist) else p.get("dist", r["yl"] + 17)
    text = (f"{_name(p.get('kicker'))} {int(round(dist))} yard field goal is {res}, Center-{_name(p.get('center'))}, "
            f"Holder-{_name(p.get('holder'))}")
    text += f", {_recovery_text(p['recovery'], off, de)}" if p.get("recovery") else ""
    return text + "."


def _after_text(kind: str, c: dict, off: str, de: str) -> str:
    if kind == "flag":
        return _flag_text(c, off, de)
    if kind == "touchback":
        return "Touchback."
    if kind in ("carry", "lateral"):
        lead = "Lateral to " if kind == "lateral" else ""
        stay = " (didn't try to advance)" if c.get("stay") else ""
        end = _end_text(c.get("end", np.nan), c.get("yards", 0.0), c, off, de)
        return f"{lead}{_name(c.get('carrier'))}{stay}{end}"
    if kind == "fumble":
        text = f"{c['carrier']} FUMBLES" if c.get("carrier") else "FUMBLES"
        text += f" ({c['forced']})" if c.get("forced") else ""
        text += f" [{c['hit']}]" if c.get("hit") else ""
        text += f", touched at {spot(c['touched'], off, de)}" if "touched" in c else ""
        text += f", ball out of bounds at {spot(c['out'], off, de)}" if "out" in c else ""
        text += f", {_recovery_text(c['recovery'], off, de)}" if c.get("recovery") else ""
        text += f", ball out of bounds at {spot(c['out2'], off, de)}" if "out2" in c else ""
        text += ", SAFETY" if c.get("safety") else ""
        text += ", Touchback" if c.get("tb") else ""
        return text + "."
    if kind == "muff":
        text = f"{_name(c.get('muffer'))} MUFFS catch"
        text += f", touched at {spot(c['touched'], off, de)}" if "touched" in c else ""
        text += f", ball out of bounds at {spot(c['out'], off, de)}" if "out" in c else ""
        return text + (f", {_recovery_text(c['recovery'], off, de)}." if c.get("recovery") else ".")
    return _note_text(kind, c, off, de)


def _team(side, off: str, de: str) -> str:
    return off if side == "off" else de if side == "def" else str(side)


def _note_text(kind: str, c: dict, off: str, de: str) -> str:
    if kind == "injury":
        return f"{_team(c.get('side'), off, de)}-{_name(c.get('player'))} was injured during the play."
    if kind == "returned":
        return f"** Injury Update: {_team(c.get('side'), off, de)}-{_name(c.get('player'))} has returned to the game."
    if kind == "review":
        by = c.get("challenger")
        who = "The Replay Official reviewed" if by is None else \
            f"{TEAM_NAMES.get(_team(by, off, de), _team(by, off, de))} challenged"
        return f"{who} the {c['ruling']} ruling, and the play was {c['result']}."
    if kind == "stands":
        return "The ruling on the field stands."
    if kind == "charged":
        return f"(Timeout #{c['n']}.)"
    if kind == "assisted":
        return f"The {c['what']} was assisted by replay."
    if kind == "measured":
        return "(Virtual Measurement)."
    if kind == "runoff":
        return f"{c['secs']}-second runoff" + (f" {c['how']}." if c.get("how") else ".")
    if kind == "scored":
        return "TOUCHDOWN."
    if kind == "dtry":
        return "DEFENSIVE TWO-POINT ATTEMPT."
    if kind == "dtry_play":
        return f"{_name(c.get('player'))} {c['how']}."
    if kind == "try_result":
        return f"ATTEMPT {'SUCCEEDS' if c.get('good') else 'FAILS'}."
    return ""


def _two_point(r: dict, p: dict, event: str = "two_point") -> str:
    good = r["two_pt_good"] == 1 if event == "two_point" else p.get("good", False)
    how = p.get("how")
    if how == "pass":
        ended = p.get("ended") or ("complete" if good else "incomplete")
        to = f" to {_name(p.get('target'))}" if p.get("target") or "passer" not in p else ""
        body = f"{_name(p.get('passer'))} pass{to} is {ended}"
    elif how == "run":
        body = f"{_name(p.get('carrier'))} rushes" + (f" {p['dir']}" if p.get("dir") else "")
    elif how == "sack":
        body = f"{_name(p.get('passer'))} is sacked"
    elif how == "scramble":
        body = f"{_name(p.get('passer'))} scrambles" + (f" {p['dir']}" if p.get("dir") else "")
    else:
        body = f"{UNKNOWN} pass to {UNKNOWN} is {'complete' if good else 'incomplete'}"
    return f"TWO-POINT CONVERSION ATTEMPT. {body}. ATTEMPT {'SUCCEEDS' if good else 'FAILS'}."


def _timeout(r: dict, off: str, de: str, lost: int = 0) -> str:
    """Timeout #n by TEAM at MM:SS: numbered by the caller's timeouts used in the half (and
    `lost`, those lost challenges cost it that its log doesn't count)."""
    by_off = r["by_off"] == 1
    left = _num(r["off_to"] if by_off else r["def_to"])
    allowed = 2 if r["qtr"] >= 5 else 3
    n = int(allowed - left + 1 + lost) if np.isfinite(left) else 1 + lost
    m, s = divmod(int(round(r["clock"])), 60)
    return f"Timeout #{n} by {off if by_off else de} at {m:02d}:{s:02d}."


def _flag_text(f: dict, off: str, de: str) -> str:
    team = off if f["side"] == "off" else de if f["side"] == "def" else f["side"]
    who = f" on {team}-{f['player']}" if f.get("player") else f" on {team}" if team else ""
    kind = f", {f['kind']}" if f.get("kind") else ""
    how = f["how"]
    if how == "flagged":
        return f"{f['cap']}{who}."
    if how in ("declined", "offsetting"):
        text = f"{f['cap']}{who}{kind}, {how}"
        text += f", enforced at {spot(f['at'], off, de)}" if np.isfinite(f.get("at", np.nan)) else ""
    elif how == "placed":
        text = f"{f['cap']}{who}{kind}, placed at {spot(f['at'], off, de)}"
    else:
        at = f.get("at", np.nan)
        where = f.get("where") or (f"at {spot(at, off, de)}" if np.isfinite(at) else None)
        text = f"{f['cap']}{who}{kind}, {yards_text(f['y'], '0 yards')}" + (f", enforced {where}" if where else "")
        text += ", SAFETY" if f.get("safety") else ""
    return text + (" - No Play." if f.get("noplay") else ".")


# ------------------------------------------------------------------------------------ inputs
def log_details(log: pd.DataFrame) -> list[dict]:
    """What a log alone says about each event beyond its numbers: the formation (shotgun, no
    huddle), a pass's length (from its air yards), and what the next event shows of a return
    or a change of possession. Names, directions, tacklers, kicks' lengths and flags' kinds
    are left out."""
    n = len(log)

    def col(c, fill=np.nan):
        return log[c].to_numpy(float) if c in log else np.full(n, fill)

    shotgun, hurry = col("shotgun", 0) == 1, col("no_huddle", 0) == 1
    tags = np.where(shotgun & hurry, "No Huddle, Shotgun",
                    np.where(shotgun, "Shotgun", np.where(hurry, "No Huddle", "")))
    event = log["event"].to_numpy()
    there, flipped = _next_snap(log)
    yl, air = col("yl"), col("air_yards")
    own = col("own_yards") if "own_yards" in log else col("yards")
    complete, pick, fumble = col("complete", 0) == 1, col("interception", 0) == 1, col("fumble_lost", 0) == 1
    td, def_td, touchback = col("touchdown", 0) == 1, col("def_td", 0) == 1, col("touchback", 0) == 1
    onside = col("onside", 0) == 1
    penalty, pen, oob = col("penalty", 0) == 1, col("pen_yards", 0), col("oob", 0) == 1
    kick_tag = np.select([col("kick_formation", 0) == 1, col("kick_formation", 0) == 2],
                         ["Punt formation", "Field Goal formation"], "")
    out = []
    for i in range(n):
        ev = event[i]
        after: list = []
        play: dict | None = None
        if ev == "pass":
            length = ("deep" if air[i] > DEEP else "short") if np.isfinite(air[i]) else None
            play = {"kind": "pick" if pick[i] else "catch" if complete[i] else "incomplete", "length": length}
            if pick[i]:
                play["at"] = yl[i] - (air[i] if np.isfinite(air[i]) else 0.0)
                after += _return(play["at"], there[i], def_td[i])
        elif ev in ("run", "scramble", "sack", "kneel", "spike"):
            play = {"kind": ev}
        if play is not None and play["kind"] in ("catch", "run", "scramble"):
            play["ob"] = "ran ob" if oob[i] else None
        if play is not None and play["kind"] in ("catch", "run", "scramble", "sack") and fumble[i]:
            end = yl[i] - own[i]
            after.append(("fumble", {"recovery": {"side": "def", "at": end}}))
            after += _return(end, there[i], def_td[i], downed=True)
        if ev == "punt":
            play = {"kind": "punt"}
            if def_td[i]:
                after.append(("carry", {"td": True, "has_yards": False}))
            elif flipped[i] and np.isfinite(there[i]):
                after.append(("carry", {"has_yards": False, "end": there[i]}))
        elif ev == "kickoff":
            play = {"kind": "kickoff", "onside": bool(onside[i]), "res": "Touchback" if touchback[i] else None}
            if td[i]:
                after.append(("carry", {"td": True, "has_yards": False}))
            elif not touchback[i] and np.isfinite(there[i]):
                after.append(("carry", {"has_yards": False, "end": there[i]}))
        elif ev in ("field_goal", "extra_point"):
            play = {"kind": ev}
        if ev in NO_PLAYS or (penalty[i] and ev in SNAPS + ("punt", "kickoff")):
            side = "def" if pen[i] > 0 else "off" if pen[i] < 0 else ""
            flag = {"cap": "PENALTY", "side": side, "noplay": ev in NO_PLAYS}
            if ev in ("punt", "kickoff"):         # a simulated kick's log has its flag, not its yards
                flag.update(side="", how="flagged")
            elif side:
                flag.update(how="enforced", y=int(abs(pen[i])), at=yl[i] if ev in NO_PLAYS else np.nan)
            elif ev in NO_PLAYS:                  # undoes the play and moves nothing: offset, mostly
                flag.update(cap="Penalty", how="offsetting", at=yl[i])
            else:
                flag.update(cap="Penalty", how="declined")
            after.append(("flag", flag))
        tag = (tags[i] or None) if ev in SNAPS + ("penalty",) else (kick_tag[i] or None) if ev == "other" else None
        out.append({"tag": tag, "play": play, "after": after})
    return out


def _next_snap(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Where the next event of each event's game is, in this event's frame (NaN after a game's
    last), and whether the other side has the ball then."""
    same = log["game"].eq(log["game"].shift(-1)).to_numpy()
    next_yl = np.where(same, log["yl"].shift(-1).to_numpy(float), np.nan)
    flipped = same & (log["home_off"].shift(-1).to_numpy(float) != log["home_off"].to_numpy(float))
    return np.where(flipped, 100 - next_yl, next_yl), flipped


def _return(at: float, there: float, scored: bool, downed: bool = False) -> list:
    """A return after a turnover at `at` (this event's frame) to where the next snap is: run
    back toward the offence's own goal line, up the frame. With `downed` (a fumble), none where
    the next snap is where it was recovered: 2024-26's lost fumbles read so 501 times, and "for
    no gain" 46 times (picks: 15 times, and 330)."""
    if scored:
        return [("carry", {"td": True, "yards": 100.0 - at, "has_yards": bool(np.isfinite(at))})]
    if not (np.isfinite(at) and np.isfinite(there)) or (downed and abs(there - at) < 0.5):
        return []
    return [("carry", {"yards": there - at, "end": there})]


# --------------------------------------------------------------------------- simulated events
# A simulated snap, flag, punt or kickoff was drawn from a real one (the log's `source`, a row
# of `sources`): it is written with that play's details, moved to where the simulated game
# had it. Field goals, tries, kneels and spikes, which the engine plays from models, take the
# details of a real one of the same kind and result.
KINDS = {"pass": ("catch", "incomplete", "pick"), "run": ("run", "aborted"), "sack": ("sack",),
         "scramble": ("scramble",), "punt": ("punt", "blocked_punt"), "kickoff": ("kickoff",)}
MODELLED = ("field_goal", "extra_point", "two_point", "kneel", "spike")
SOURCE_COLUMNS = ["game", "play_id", "season", "event", "offence", "defence", "yl", "yards", "touchdown", "safety",
                  "fg_made", "kick_distance", "xp_good", "two_pt_good", "desc"]
NAMED = ("passer", "target", "carrier", "interceptor", "kicker", "punter", "center", "holder", "fc", "downer",
         "blocker", "by", "muffer", "player", "to")
FREE = ("tk", "hit", "defended", "forced", "res", "who")   # free text that may name players
PLAYER = re.compile(rf"{NAME}|{UNKNOWN}")                   # a player named in free text, or one left out
RETURN_KIND = {"punt": "PR", "kickoff": "KR"}
SPOT_KEYS = ("end", "at", "touched", "out", "out2", "kfrom", "impetus", "tbspot", "land")
PLAIN_TAGS = (None, "Shotgun", "No Huddle", "No Huddle, Shotgun")
SHORTEST_PUNT = 10              # a punt moved shorter than this (and than it was) is written from the log
# Two tacklers after a play's yards, "for 3 yards (A; B)". Since 2025 the official text
# writes them "(A, B)" after a loss and "(A; B)" otherwise; before, either way.
TWO_TACKLERS = re.compile(rf"for (-?)(?:\d+ yards?|no gain) \({NAME}([;,]) {NAME}")


def _unnamed(x):
    """Details with the real play's players left out (#P): a simulated game has its own."""
    if isinstance(x, dict):
        return {k: UNKNOWN if k in NAMED and isinstance(v, str) else MASK_NAME.sub(UNKNOWN, v)
                if k in FREE and isinstance(v, str) else _unnamed(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_unnamed(v) for v in x)
    return x


def _spot_key(k, v) -> bool:
    return k in SPOT_KEYS and isinstance(v, (int, float, np.floating)) and not isinstance(v, bool)


def _shifted(x, delta: float):
    """Details with every spot moved `delta` yards along the log's frame."""
    if isinstance(x, (list, tuple)):
        return type(x)(_shifted(v, delta) for v in x)
    if not isinstance(x, dict):
        return x
    out = {k: v + delta if _spot_key(k, v) else _shifted(v, delta) for k, v in x.items()}
    if delta and "at_text" in out:
        out["at_text"] = None                 # written from the spot again ("end zone" when in it)
    return out


def _spots(x) -> list:
    if isinstance(x, (list, tuple)):
        return [s for v in x for s in _spots(v)]
    if not isinstance(x, dict):
        return []
    return [float(v) for k, v in x.items() if _spot_key(k, v)] + [s for v in x.values() for s in _spots(v)]


def _tag(real: str | None, hurry: bool) -> str | None:
    """A simulated snap's formation: whether the real play was in the shotgun, and whether
    the simulated offence hurried. A kick's formation and the rarer ones stay as they were."""
    if real not in PLAIN_TAGS:
        return real
    gun = real in ("Shotgun", "No Huddle, Shotgun")
    return "No Huddle, Shotgun" if gun and hurry else "Shotgun" if gun else "No Huddle" if hurry else None


def _moves(after: list) -> bool:
    """Whether the ball moved after the play's first part (as `_write` has it)."""
    return any(k in ("fumble", "lateral", "muff")
               or (k == "flag" and f.get("how") == "enforced" and np.isfinite(f.get("at", np.nan))) for k, f in after)


def _read(event: str, d: dict, complete: float = np.nan, pick: float = np.nan) -> bool:
    """Whether a real play's details (`parse`) read as an event of its kind: a flag on a
    flag, and a pass that ended as its log has it (`complete`, `pick`). An event whose real
    play doesn't is written from its log alone, real or simulated, so that what the reader
    misses reads alike on both sides of the measure."""
    if event in NO_PLAYS:
        return any(k == "flag" for k, _ in d["after"])
    if event not in KINDS and event not in MODELLED:
        return True                                     # timeouts are written from the log
    p = d["play"]
    if p is None or p["kind"] not in KINDS.get(event, (event,)):
        return False
    return event != "pass" or p["kind"] == ("pick" if pick == 1 else "catch" if complete == 1 else "incomplete")


def _current_passer(log: pd.DataFrame) -> np.ndarray:
    """Each event's offence's quarterback: the passer the player layer last had in on that
    side's snaps in the game (the next one's before its first; None with none)."""
    if "passer" not in log:
        return np.full(len(log), None, dtype=object)
    side = log["game"].astype(str) + "|" + log["home_off"].astype(str)
    passer = log["passer"].where(log["passer"].map(lambda x: isinstance(x, str) and bool(x)))
    current = passer.groupby(side).ffill().fillna(passer.groupby(side).bfill())
    return np.array([x if isinstance(x, str) else None for x in current], dtype=object)


def _players_in(d: dict) -> list:
    """The players a play's details name, in order (each field's name before free text's):
    [(name, field, side, returns)], side 0 the offence and 1 the defence as the field has it
    (the real game's rosters settle it where they can) and returns "PR" or "KR" for the
    returner of a punt or a kickoff, "KO" for a kickoff's kicker. A player left out (UNKNOWN)
    is one too. A ruling a review reversed comes first, as in the text."""
    out: list = []
    for part in (d.get("overruled"), d):
        if part:
            out += _players_of(part)
    return out


def _players_of(d: dict) -> list:
    out: list = []
    p = d.get("play") or {}
    returns = RETURN_KIND.get(p.get("kind"))
    kicking = 1 if p.get("kind") == "kickoff" else 0          # at a kickoff the receiving side has the ball
    receiving = 1 - kicking

    def scan(x, side, returner=False):
        if not isinstance(x, dict):
            return
        for k in NAMED:
            v = x.get(k)
            if not (isinstance(v, str) and v):
                continue
            s, r = side, None
            if k in ("interceptor", "blocker"):
                s = 1 - side
            elif k in ("fc", "muffer"):
                s, r = receiving, returns
            elif k == "downer":
                s = 1 if x.get("downed") == "def" else 0
            elif k == "carrier" and returner:
                r = returns
            elif k == "kicker" and x.get("kind") == "kickoff":
                r = "KO"
            out.append((v, k, s, r))
        for k in FREE:
            v = x.get(k)
            if isinstance(v, str):
                out.extend((m, k, 1 - side, None) for m in PLAYER.findall(v))
        rec = x.get("recovery")
        if isinstance(rec, dict) and isinstance(rec.get("by"), str) and rec["by"]:
            out.append((rec["by"], "by", 0 if rec.get("side") == "off" else 1 if rec.get("side") == "def" else side,
                        None))

    for kind, f in d.get("pre", []):
        if kind == "eligible":
            out.extend((m, "who", 0, None) for m in PLAYER.findall(f.get("who") or ""))
        else:
            scan(f, 0)
    scan(p, kicking)
    first = True
    for kind, f in d.get("after", []):
        if kind == "flag":
            if isinstance(f.get("player"), str) and f["player"]:
                out.append((f["player"], "player", 0 if f.get("side") == "off" else 1, None))
        elif kind in ("carry", "lateral", "fumble", "muff"):
            side = receiving if returns else 1 if p.get("kind") == "pick" else 0
            scan(f, side, returner=bool(returns) and first and kind == "carry")
            first = first and kind not in ("carry", "muff")
        elif kind in ("injury", "returned", "dtry_play") and isinstance(f.get("player"), str) and f["player"]:
            out.append((f["player"], "player", 0 if f.get("side") == "off" else 1, None))
    return out


def _renamed(x, names: dict):
    """Details with each player named as `names` has them (UNKNOWN for one it doesn't)."""
    if isinstance(x, dict):
        return {k: names.get(v, UNKNOWN) if k in NAMED and isinstance(v, str) and v else
                PLAYER.sub(lambda m: names.get(m.group(0), UNKNOWN), v) if k in FREE and isinstance(v, str) else
                _renamed(v, names) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_renamed(v, names) for v in x)
    return x


def _cast(d: dict, names, real_game: str, real_teams: tuple, sim_game: str, sim_teams: tuple, picks,
          current, rng: np.random.Generator, out=(), ids: dict | None = None) -> dict:
    """A simulated event's details (from a real play in `real_game`) with the simulated game's
    players: the play's passer, target and ball carrier those the player layer picked (`picks`:
    passer, receiver, carrier; the passer `current` where it has none), everyone else the
    simulated side's player of the real one's role (names.Names.cast), none of those `out` of
    the game. `ids`, when given, gets each real name's simulated (team, player)."""
    found = _players_in(d)
    if not found:
        return d
    p = d.get("play") or {}
    passer, receiver, carrier = (x if isinstance(x, str) and x else None for x in picks)
    seeds: dict = {}
    for field, pick in (("passer", passer or (current if isinstance(current, str) else None)),
                        ("target", receiver), ("carrier", carrier)):
        name = p.get(field)
        if isinstance(name, str) and name and name != UNKNOWN and pick:
            seeds.setdefault(name, pick)
    return _renamed(d, names.cast(real_game, real_teams, sim_game, sim_teams, found, seeds, rng, out, ids))


def sim_details(log: pd.DataFrame, sources: pd.DataFrame, seed: int = 0, counts: dict | None = None,
                names=None) -> list[dict]:
    """The details of each simulated event (a simulated log with `source`) from the real one
    behind it. `sources` holds the real events by their number in `source` (model.sources
    joined to the real log and its play-by-play's `desc`, SOURCE_COLUMNS).

    - A snap keeps its real play's details, moved to the simulated spot. From a turnover on,
      the engine snaps where the real play's next snap was, so what followed the turnover
      stays where it was. A play that ended differently (a touchdown from farther out, one
      stopped short, a safety) keeps the play's look (direction, length, the hits) and is
      told from the log.
    - A flag keeps its kind, who committed it and the formation; the play it wiped out moves
      to the simulated spot (a touchdown if it now reaches the goal line).
    - A punt lands where the real one did, from the simulated line; a kickoff is the real one
      (the simulated game snaps where it did), and a free kick after a safety is a real one,
      moved to where the simulated game snaps next.
    - Field goals, tries, kneels and spikes take a real one's of the same kind and result
      (and a field goal's of about the same length) from the simulated game's season, drawn
      with `seed`.
    - The game's notes: a play keeps the replay's notes, and the ruling a review reversed,
      only where it went as drawn, and a challenge only where the team could make it
      (_Timeouts); linemen reporting as eligible on a play the simulated offence hurried as
      often as real hurried plays have them (_huddled); and with `names`, injuries and
      returns to the game as the simulated game has them (_Absences).

    Two tacklers are written "(A, B)" or "(A; B)" as the simulated game's season writes them
    (after a loss or not). An event whose real play isn't read, or doesn't match the log, is
    written from its log alone (log_details), as a real one is (`_read`). Each event's details
    name the real event they come from ("source", a row of `sources`). `counts`, when given,
    gathers how each event was written.

    With `names` (names.Names), the players are the simulated game's (`_cast`): the passer,
    target and ball carrier the player layer picked (the log's `passer`, `receiver` and
    `carrier`; the offence's quarterback in, on an event without its picks), everyone else
    the simulated side's player of the real one's role. A successful two-point try is a real
    one of the kind the player layer played (a pass or a run). Without, every player is
    UNKNOWN."""
    log = log.reset_index(drop=True)
    n = len(log)
    base = log_details(log)

    def col(c, fill=np.nan):
        return log[c].to_numpy(float) if c in log else np.full(n, fill)

    event, source = log["event"].to_numpy(), col("source")
    # A try's or field goal's flag that the kick stood through: its yards (-1: none).
    flag_yards = np.where(col("penalty", 0) == 1, np.rint(np.abs(np.nan_to_num(col("pen_yards", 0)))), -1).astype(int)
    there, _ = _next_snap(log)
    rows = log.reindex(columns=["yl", "own_yards", "touchdown", "safety", "complete", "interception", "fumble_lost",
                                "def_td", "pen_yards", "no_huddle", "fg_made", "kick_distance", "xp_good",
                                "two_pt_good"]).to_numpy(float)
    # A kickoff right after a safety is the free kick (timeouts between them aside).
    plays = log[log["event"] != "timeout"]
    after_safety = plays["game"].eq(plays["game"].shift(1)) & plays["safety"].shift(1).eq(1)
    free_kick = np.zeros(n, dtype=bool)
    free_kick[plays.index[after_safety.to_numpy() & (plays["event"] == "kickoff").to_numpy()]] = True

    real = sources.reindex(columns=SOURCE_COLUMNS)
    real_event, real_yl = real["event"].to_numpy(), real["yl"].to_numpy(float)
    real_yards, real_td = real["yards"].to_numpy(float), real["touchdown"].to_numpy(float) == 1
    real_sf = real["safety"].to_numpy(float) == 1
    desc, off, de = real["desc"].to_numpy(), real["offence"].to_numpy(), real["defence"].to_numpy()
    # Each simulated game's season (the latest real one after it), and how each season wrote
    # two tacklers.
    real_season = real["season"].to_numpy(float)
    latest = np.nanmax(real_season) if np.isfinite(real_season).any() else np.nan
    season = pd.to_numeric(log["game"].astype(str).str.split("_").str[0], errors="coerce").to_numpy(float)
    season = np.fmin(season, latest)
    style = _tackle_style(real)
    parsed: dict = {}
    keep = names is not None
    if keep:
        sim_game = log["game"].astype(str).str.split("#").str[0].to_numpy()
        sim_off, sim_de = sim_teams(log)
        picks = np.column_stack([log[c].to_numpy(object) if c in log else np.full(n, None, dtype=object)
                                 for c in ("passer", "receiver", "carrier")])
        current = _current_passer(log)
        real_game = real["game"].to_numpy(object)

    def details(j):
        if j not in parsed:
            d = parse(desc[j], off[j], de[j])
            parsed[j] = d if keep else _unnamed(d)
        return parsed[j]

    rng = np.random.default_rng(seed)
    hurried = np.random.default_rng([seed, 5])
    pools = _real_tries(real, keep) if np.isin(event, MODELLED).any() or free_kick.any() else {}
    timeouts = _Timeouts(log)
    if keep:
        absent = _Absences(log, names, sim_game, sim_off, np.random.default_rng([seed, 4]))
    out = []
    for i in range(n):
        ev, how, d = event[i], "log", None
        (yl, own, td, sf, complete, pick, fumble, def_td, pen, hurry, fg_made, kick_distance, xp_good,
         two_pt_good) = rows[i]
        j = int(source[i]) if np.isfinite(source[i]) else -1
        if 0 <= j < len(real) and real_event[j] == ev and isinstance(desc[j], str):
            r = details(j)
            p = r["play"]
            head = {"tag": _tag(r["tag"], hurry == 1), "clock": r.get("clock", True)}
            delta = yl - real_yl[j]
            # A ruling a review reversed reads only where the play still is as it was.
            over = r.get("overruled") if _overruled_ok(r.get("overruled"), delta) else None
            if not _read(ev, r, complete, pick):
                how = "unread"
            elif ev in ("pass", "run", "sack", "scramble"):
                if p["kind"] == "aborted":
                    # A snap aborted: as drawn where it ended as the real one did.
                    if pick != 1 and fumble != 1 and td == real_td[j] and sf == real_sf[j] and np.isfinite(own) \
                            and np.isfinite(real_yards[j]) and round(own) == round(real_yards[j]):
                        d, how = {**head, **_shifted(_drawn(r, over), delta)}, "as drawn"
                    elif fumble == 1 and pick != 1:
                        # Lost: the fumble moves with the line, and the recovery and what followed
                        # stay where they were (as after any turnover), unless that isn't where the
                        # simulated game snaps next.
                        moved = {**p, **{k: p[k] + delta for k in ("at", "touched", "out") if k in p}}
                        d = {**head, **_drawn(r, over if delta == 0 else None), "play": moved}
                        left = _end_of(d, yl)
                        if not all(1 <= moved[k] <= 99 for k in ("at", "touched", "out") if k in moved) or (
                                def_td != 1 and np.isfinite(left) and np.isfinite(there[i])
                                and abs(left - there[i]) >= 0.5):
                            d, how = _told_from_log(r, rows[i], head, delta, there[i]), "told from the log"
                        else:
                            how = "as drawn"
                    else:
                        how = "unread"
                elif pick == 1 or fumble == 1:
                    # The engine snaps next where the real play's next snap was: what followed
                    # the turnover stays where it was, and only the play's first part moves.
                    # Where the real one's next snap isn't known the engine snaps at the
                    # turnover's spot, and the play is told from the log.
                    if p["kind"] == "pick" or 0 < yl - p.get("yards", 0.0) < 100:
                        d, how = {**head, **_drawn(r, over if delta == 0 else None)}, "as drawn"
                        left = _end_of(d, yl)
                        if def_td != 1 and np.isfinite(left) and np.isfinite(there[i]) and abs(left - there[i]) >= 0.5:
                            d = None
                    if d is None:
                        d, how = _told_from_log(r, rows[i], head, delta, there[i]), "told from the log"
                else:
                    moved = _moves(r["after"])
                    if td == real_td[j] and sf == real_sf[j] and (
                            (td == 1 and not moved) or (np.isfinite(own) and np.isfinite(real_yards[j])
                                                        and round(own) == round(real_yards[j]))):
                        d = {**head, **_shifted(_drawn(r, over), delta)}
                        if all(0 <= s <= 100 for s in _spots(d["after"]) if np.isfinite(s)):
                            how = "as drawn"
                        else:
                            d = None
                    if d is None:
                        d, how = _told_from_log(r, rows[i], head, delta, there[i]), "told from the log"
            elif ev in NO_PLAYS:
                d, how = _flag_from(_drawn(r, over if delta == 0 else None), head, yl, delta, pen), "as drawn"
            elif ev == "punt":
                if p["kind"] == "punt" and p["dist"] + delta < min(SHORTEST_PUNT, p["dist"]):
                    how = "punt too short"
                else:
                    if p["kind"] == "punt":
                        p = {**p, "dist": p["dist"] + delta}
                    d = {"tag": r["tag"], "clock": r.get("clock", True),
                         **_drawn(r, over if delta == 0 else None), "play": p}
                    how = "as drawn"
            elif ev == "kickoff":
                if free_kick[i]:
                    d = _free_kick(pools.get("free_kick"), there[i], td == 1, rng)
                    how = "free kick" if d is not None else "log"
                    if d is None and base[i]["play"] is not None:      # from the 20, as the log has it
                        d = {**base[i], "play": {**base[i]["play"], "kfrom": 20.0}}
                else:
                    d, how = {"tag": r["tag"], "clock": r.get("clock", False), **_drawn(r, r.get("overruled"))}, \
                        "as drawn"
        elif ev in MODELLED and pools.get(ev):
            result = {"field_goal": fg_made, "extra_point": xp_good, "two_point": two_pt_good}.get(ev, 1.0)
            kind = None
            if keep and ev == "two_point" and result == 1:
                # As the player layer played it: a pass, or a run.
                kind = "pass" if isinstance(picks[i, 1], str) else "run" if isinstance(picks[i, 2], str) else None
            d = _like(pools[ev], result == 1, kick_distance if ev == "field_goal" else np.nan, season[i], rng, kind,
                      flag=int(flag_yards[i]))
            how = "like a real one" if d is not None else "log"
        if how in ("as drawn", "told from the log"):
            d = {**d, "source": j}
            if hurry == 1 and ev in SNAPS + ("penalty",):
                d = _huddled(d, details(j).get("tag"), hurried)
        if d is not None and d.get("overruled") and ev in SNAPS + ("penalty",):
            d = {**d, "overruled": {**d["overruled"], "tag": _tag(d["overruled"].get("tag"), hurry == 1)}}
        if d is not None:
            d = timeouts.challenge(i, _sim_notes(d, how == "as drawn"))
        elif ev == "timeout":
            d = timeouts.numbered(i, base[i])
        if d is not None and "source" in d and style:
            d = _restyled(d, style, real_season[d["source"]], season[i], rng)
        ids: dict = {}
        if keep and d is not None and "source" in d:
            s = d["source"]
            d = _cast(d, names, real_game[s], (off[s], de[s]), sim_game[i], (sim_off[i], sim_de[i]), picks[i],
                      current[i], rng, absent.out(i), ids)
        if keep:
            d = absent.notes(i, d if d is not None else base[i], ids)
        if counts is not None:
            counts[(ev, how)] = counts.get((ev, how), 0) + 1
        out.append(d if d is not None else base[i])
    return out


# Linemen report as eligible in the huddle: 2021-26's hurried snaps have a report 0.12 times as
# often as huddled ones under center (0.66% against 5.51%), and 0.29 times in the shotgun (0.17%
# against 0.59%).
ELIGIBLE_HURRIED = {False: 0.12, True: 0.29}


def _huddled(d: dict, real_tag: str | None, rng: np.random.Generator) -> dict:
    """A drawn play the simulated offence hurried to the line: if the real one was huddled, its
    linemen's report as eligible is kept as often as real hurried plays have one
    (ELIGIBLE_HURRIED, by whether it is in the shotgun)."""
    if "No Huddle" in (real_tag or "") or not any(k == "eligible" for k, _ in d.get("pre", [])):
        return d
    if rng.random() < ELIGIBLE_HURRIED["Shotgun" in (d.get("tag") or "")]:
        return d
    return {**d, "pre": [(k, f) for k, f in d["pre"] if k != "eligible"]}


def _drawn(r: dict, over=None) -> dict:
    """The parts of a real play a simulated one keeps: what came before the play, the play,
    what followed it and, with `over`, the ruling a review reversed."""
    d = {"pre": r.get("pre", []), "play": r["play"], "after": r["after"]}
    if over:
        d["overruled"] = over
    return d


def _overruled_ok(over, delta: float) -> bool:
    """Whether a ruling a review reversed still reads where the simulated game has the play:
    where the real one was, or moved and still in the field, and neither a score nor a
    touchback."""
    if not over:
        return False
    if delta == 0:
        return True
    p = over.get("play") or {}
    ended = [p] + [f for _, f in over.get("after", []) if isinstance(f, dict)]
    if any(x.get("td") or x.get("safety") or x.get("tb") for x in ended) or \
            any(k in ("touchback", "scored") for k, _ in over.get("after", [])):
        return False
    return all(1 <= s + delta <= 99 for s in _spots(over) if np.isfinite(s))


REVIEW_NOTES = ("review", "stands", "charged", "assisted")


def _sim_notes(d: dict, keep_review: bool) -> dict:
    """A drawn play's notes as a simulated game has them: the real players' returns to the game
    and the runoffs left out (the simulated game has its own), and the replay's notes and the
    ruling a review reversed only where the play went as drawn."""
    drop = ("returned", "runoff") + (() if keep_review else REVIEW_NOTES)
    out = {**d, "after": [(k, f) for k, f in d.get("after", []) if k not in drop]}
    over = out.pop("overruled", None)
    if over and keep_review:
        out["overruled"] = {**over, "after": [(k, f) for k, f in over.get("after", [])
                                              if k not in ("returned", "runoff")]}
    return out


class _Timeouts:
    """Each simulated game's timeouts as the officials number them. A challenge a drawn play
    brings is kept where the team could have made it: with a timeout left and, if the challenge
    failed, one to spare for those it calls later in the half. In the last two minutes of a half
    and in overtime the replay official reviews the call instead. A failed challenge costs a
    timeout, numbered as the next one of the half ("(Timeout #n.)"), and the team's later
    timeouts in the half are numbered on past it."""

    def __init__(self, log: pd.DataFrame):
        n = len(log)

        def col(c, fill=np.nan):
            return log[c].to_numpy(float) if c in log else np.full(n, fill)

        self.game = log["game"].astype(str).to_numpy()
        self.qtr, self.clock = col("qtr"), col("clock")
        self.half = np.where(self.qtr <= 2, 1, np.where(self.qtr <= 4, 2, 3))
        self.home_off = col("home_off", 0) == 1
        self.off_to, self.def_to = col("off_to"), col("def_to")
        self.by_off = col("by_off", 0) == 1
        called = log["event"].to_numpy() == "timeout"
        key = pd.Series(self.game) + "|" + pd.Series(self.half).astype(str)
        # The timeouts each team calls after each event in the same half.
        self.later = {}
        for home in (True, False):
            mine = pd.Series((called & ((self.home_off == self.by_off) == home)).astype(int))
            self.later[home] = (mine[::-1].groupby(key[::-1]).cumsum()[::-1] - mine).to_numpy()
        self.lost: dict = {}

    def challenge(self, i: int, d: dict) -> dict:
        over = d.get("overruled") or {}
        found = [("after", f) for k, f in d.get("after", []) if k == "review" and f.get("challenger") is not None]
        found += [("overruled", f) for k, f in over.get("after", [])
                  if k == "review" and f.get("challenger") is not None]
        if not found:
            return d
        part, f = found[0]
        failed = any(k == "charged" for k, _ in (d.get("after", []) if part == "after" else over.get("after", [])))
        q = self.qtr[i]
        if q >= 5 or (q in (2, 4) and self.clock[i] <= 120):
            # The replay official reviews every call there: no challenge, and no timeout lost.
            def booth(after):
                return [(k, {**x, "challenger": None} if k == "review" else x) for k, x in after if k != "charged"]
            if part == "overruled":
                return {**d, "overruled": {**over, "after": booth(over.get("after", []))}}
            return {**d, "after": booth(d["after"])}
        ok = f["challenger"] in ("off", "def")
        if ok:
            home = bool(self.home_off[i]) == (f["challenger"] == "off")
            key = (self.game[i], self.half[i], home)
            left = (self.off_to[i] if f["challenger"] == "off" else self.def_to[i]) - self.lost.get(key, 0)
            ok = left >= 1 and (not failed or left - 1 >= self.later[home][i])
        if not ok:
            if part == "overruled":
                return {k: v for k, v in d.items() if k != "overruled"}
            return {**d, "after": [(k, x) for k, x in d["after"] if k not in ("review", "stands", "charged")]}
        if failed and part == "after":
            n = int((2 if self.qtr[i] >= 5 else 3) - left + 1)
            self.lost[key] = self.lost.get(key, 0) + 1
            d = {**d, "after": [(k, {"n": n} if k == "charged" else x) for k, x in d["after"]]}
        return d

    def numbered(self, i: int, d: dict) -> dict:
        """A timeout's details: the timeouts lost challenges cost its team in the half before it."""
        lost = self.lost.get((self.game[i], self.half[i], bool(self.home_off[i]) == bool(self.by_off[i])), 0)
        return {**d, "lost_challenges": lost} if lost else d


# Injuries (step 4). In 2025-26's text 57% of the players injured on a play came back later in
# the game (a note at the end of a later play), 62% of the defence's and 51% of the offence's,
# after a median of 9 events (RETURN_AFTER: the share of returns by then, events after the
# injury). A return that would come after the game's last event isn't written; before that the
# chances are 66% and 54% (RETURN_CHANCE). A quarterback the player layer takes out
# (players.QB_EXIT) was injured with the chance a team play of real ones' injuries that kept
# them out (2.4% of their games, about 63 team plays each: QB_HURT) over the chance of leaving
# there; benched or rested otherwise.
RETURN_CHANCE = {"off": 0.54, "def": 0.66}
RETURN_AFTER = ((0.0, 1), (0.05, 2), (0.1, 2), (0.2, 3), (0.3, 5), (0.4, 7), (0.5, 9), (0.6, 12), (0.7, 15),
                (0.8, 19), (0.9, 26), (0.95, 37), (0.99, 60), (1.0, 81))
QB_HURT = 0.00038


class _Absences:
    """Who is out of each simulated game, event by event, and the notes that say so.

    - A player injured on a drawn play (the simulated player of the real one's role) is out
      from the next event, and comes back as real players do (RETURN_CHANCE, RETURN_AFTER):
      a note at the end of the event they come back on. They are back before the player layer
      next has them on the ball; one who wasn't to come back at all, but whom the layer has
      play on, wasn't injured: the injury isn't written.
    - A player the layer takes out (the log's `left`, and a quarterback the relief replaced)
      was injured on their last play, a quarterback with the chance QB_HURT gives; they are
      out for good.

    A player out plays no role in the drawn plays (names.Names.cast)."""

    def __init__(self, log: pd.DataFrame, names, sim_game, sim_off, rng: np.random.Generator):
        self.names, self.sim_game, self.sim_off, self.rng = names, sim_game, sim_off, rng
        n = len(log)
        self.game = log["game"].astype(str).to_numpy()
        self.last = pd.Series(np.arange(n)).groupby(self.game).transform("max").to_numpy()
        seen: dict = {}
        for c in ("passer", "receiver", "carrier"):
            if c in log:
                for i, pid in enumerate(log[c].to_numpy(object)):
                    if isinstance(pid, str) and pid:
                        seen.setdefault((self.game[i], pid), set()).add(i)
        self.seen = {k: np.array(sorted(v)) for k, v in seen.items()}
        self.away: dict = {}          # game -> {player: (team, injured at, back at: the event of the note)}
        self.back: dict = {}          # event -> [(team, player)] coming back at its end
        self.exits = self._exits(log)

    def _exits(self, log: pd.DataFrame) -> dict:
        from .players import QB_EXIT, qb_exit_cell
        out: dict = {}
        if "left" in log:
            for i, v in enumerate(log["left"].to_numpy(object)):
                if isinstance(v, str) and v:
                    out.setdefault(i, []).extend((pid, True) for pid in v.split(";"))
        if "passer" not in log:
            return out
        passer = log["passer"].to_numpy(object)
        rate = np.asarray(QB_EXIT, dtype=float).ravel()
        diff = (log["off_score"] - log["def_score"]).to_numpy(float) if "off_score" in log else np.zeros(len(log))
        side = log["game"].astype(str) + "|" + log["home_off"].astype(str)
        for _, rows in pd.Series(np.arange(len(log))).groupby(side.to_numpy()):
            thrown = [(i, passer[i]) for i in rows if isinstance(passer[i], str) and passer[i]]
            if not thrown:
                continue
            starter = thrown[0][1]
            last = max(i for i, x in thrown if x == starter)
            relief = [i for i, x in thrown if i > last]
            if not relief:
                continue
            j = relief[0]
            cell = qb_exit_cell({"qtr": log["qtr"].to_numpy(float)[j:j + 1],
                                 "half_sec": log["half_sec"].to_numpy(float)[j:j + 1], "diff": diff[j:j + 1]}, 1)[0]
            chance = min(1.0, QB_HURT / rate[cell]) if cell >= 0 and rate[cell] > 0 else 1.0
            out.setdefault(last, []).append((starter, bool(self.rng.random() < chance)))
        return out

    def out(self, i: int) -> set:
        """The players out of event i's game during it."""
        return {pid for pid, (_, start, until) in self.away.get(self.game[i], {}).items() if start < i <= until}

    def _delay(self) -> int:
        q, v = zip(*RETURN_AFTER)
        return max(1, int(round(np.interp(self.rng.random(), q, v))))

    def _hurt(self, i: int, team: str, pid: str) -> bool:
        """A drawn injury: when the player comes back (False: not written)."""
        away = self.away.setdefault(self.game[i], {})
        if pid in away and away[pid][1] < i <= away[pid][2]:
            return False
        side = "off" if team == self.sim_off[i] else "def"
        until = i + self._delay() if self.rng.random() < RETURN_CHANCE[side] else np.inf
        seen = self.seen.get((self.game[i], pid))
        later = seen[seen > i] if seen is not None else []
        if len(later) and later[0] <= until:
            if not np.isfinite(until) or later[0] - 1 <= i:
                return False
            until = later[0] - 1
        if until > self.last[i]:
            until = np.inf
        away[pid] = (team, i, until)
        if np.isfinite(until):
            self.back.setdefault(int(until), []).append((team, pid))
        return True

    def _for_good(self, i: int, pid: str):
        away = self.away[self.game[i]]
        team, start, until = away[pid]
        if np.isfinite(until) and (team, pid) in self.back.get(int(until), []):
            self.back[int(until)].remove((team, pid))
        away[pid] = (team, start, np.inf)

    def notes(self, i: int, d: dict, ids: dict) -> dict:
        """Event i's details with its injuries and returns as the simulated game has them (`ids`:
        each real name's simulated (team, player), from the cast)."""
        game = self.game[i]
        away = self.away.setdefault(game, {})
        texts = {self.names.text(self.sim_game[i], team, pid): (team, pid) for team, pid in ids.values()}
        after = []
        for k, f in d.get("after", []):
            if k == "injury":
                found = texts.get(f.get("player"))
                if found is None or not self._hurt(i, *found):
                    continue
            after.append((k, f))
        for pid, hurt in self.exits.get(i, []):
            team = self.sim_off[i]
            if pid in away and away[pid][1] <= i <= away[pid][2]:
                self._for_good(i, pid)              # already out (or hurt on this play): for good now
                continue
            away[pid] = (team, i, np.inf)
            text = self.names.text(self.sim_game[i], team, pid) if hurt else None
            if text:
                after = _placed(after, ("injury", {"side": "off", "player": text}), PLAY_PARTS + ("injury",))
        for team, pid in self.back.pop(i, []):
            text = self.names.text(self.sim_game[i], team, pid)
            if text:
                side = "off" if team == self.sim_off[i] else "def"
                after = _placed(after, ("returned", {"side": side, "player": text}),
                                PLAY_PARTS + ("injury", "returned"))
        if after == list(d.get("after", [])):
            return d
        return {**d, "after": after}


# The official text writes an injury after the play's own parts (returns, fumbles, laterals, a
# touchback) and before its flags and the replay's notes (99% of 2025-26's), and a player's
# return after those and the injuries.
PLAY_PARTS = ("carry", "lateral", "fumble", "muff", "touchback")


def _placed(after: list, part: tuple, before: tuple) -> list:
    """`part` put into a play's `after` past its leading parts of the kinds `before`."""
    i = 0
    while i < len(after) and after[i][0] in before:
        i += 1
    return after[:i] + [part] + after[i:]


def _tackle_style(real: pd.DataFrame) -> dict:
    """By (season, after a loss), the share of two tacklers the official text wrote "(A, B)"
    rather than "(A; B)"."""
    m = (real["desc"].notna() & real["season"].notna()).to_numpy()
    found = real["desc"][m].str.extractall(TWO_TACKLERS)
    if found.empty:
        return {}
    seasons = real["season"][m].astype(float).reindex(found.index.get_level_values(0)).to_numpy()
    table = pd.DataFrame({"season": seasons, "loss": found[0].eq("-").to_numpy(), "comma": found[1].eq(",").to_numpy()})
    return table.groupby(["season", "loss"])["comma"].mean().to_dict()


def _restyled(d: dict, style: dict, then: float, now: float, rng: np.random.Generator) -> dict:
    """A real play's two tacklers (and its returners') written "(A, B)" or "(A; B)" as often
    as the simulated season writes them, after a loss or not (`style`, _tackle_style); `then`
    is the real play's season, `now` the simulated game's."""
    def fix(x):
        tk = x.get("tk") if isinstance(x, dict) else None
        if not isinstance(tk, str) or not ("; " in tk or ", " in tk):
            return x
        loss = _num(x.get("yards")) < 0
        a, b = style.get((then, loss), np.nan), style.get((now, loss), np.nan)
        comma = ", " in tk
        # Of those written one way then, the share the simulated season writes the other way.
        if comma and b < a:
            flip = 1 - b / a
        elif not comma and b > a:
            flip = (b - a) / (1 - a)
        else:
            flip = 0.0
        if not flip > 0 or rng.random() >= flip:
            return x
        return {**x, "tk": tk.replace(", ", "; ") if comma else tk.replace("; ", ", ")}

    if not (np.isfinite(then) and np.isfinite(now)) or then == now:
        return d
    return {**d, "play": fix(d.get("play")),
            "after": [(k, fix(f) if k in ("carry", "lateral") else f) for k, f in d.get("after", [])]}


def _told_from_log(r: dict, row, head: dict, delta: float, there: float) -> dict:
    """A simulated snap that ended unlike the real play it drew (a touchdown from farther
    out, one stopped short, a safety): the play's look from the real one (its kind, length,
    side, direction, hits and passes defended, how it went out of bounds), how it ended from
    the log, a tackler where the ball carrier was stopped in the field, and the real flags
    that still fall in the field; linemen reporting as eligible, a direct snap and injuries
    as the real play had them. A snap aborted and lost is fumbled as far behind the line as
    the real one, recovered there by the defence and run back to where it snaps next."""
    yl, own, td, sf, _, _, fumble, def_td = row[:8]
    p = r["play"]
    if p["kind"] == "aborted":
        at = float(np.clip(p["at"] + delta, 1, 99))
        if np.isfinite(there) and 1 <= there < at and def_td != 1:
            at = there                  # recovered where the other side snaps next, not run back toward its goal
        play = {"kind": "aborted", "carrier": p.get("carrier"), "ab": p.get("ab", False), "at": at,
                "recovery": {"side": "def", "cap": "RECOVERED", "at": at, "by": UNKNOWN}}
        after = [(k, {**f, "carrier": UNKNOWN}) for k, f in _return(at, there, def_td == 1, downed=True)]
        after += [(k, f) for k, f in r["after"] if k == "injury"]
        pre = [(k, f) for k, f in r.get("pre", []) if k in ("eligible", "direct", "aborted")]
        return {**head, "pre": pre, "play": play, "after": after}
    play = {k: p[k] for k in ("kind", "passer", "target", "carrier", "interceptor", "length", "side", "dir", "hit",
                              "defended") if k in p}
    end = yl - own
    after = []
    if p["kind"] == "pick" and np.isfinite(there) and 1 <= there <= 99 and def_td != 1:
        # Picked off where the other side snaps next, and downed there.
        play["at"] = there
        after += [(k, {**f, "carrier": play.get("interceptor")}) for k, f in _return(there, there, False)]
    if p["kind"] in ("catch", "run", "scramble", "sack"):
        play.update(yards=own, td=td == 1, safety=sf == 1)
        if td != 1:
            # Stopped short of the goal line: by a tackler, unless the carrier ran out of bounds.
            play["ob"] = p.get("ob")
            alone = play["ob"] and sf != 1 and p["kind"] != "sack"
            play["tk"] = p.get("tk") or (None if alone else UNKNOWN)
    if fumble == 1:
        # Recovered and run back by a defender the real play doesn't name (UNKNOWN: one with names).
        lost = next((f for k, f in r["after"] if k == "fumble"), {})
        after.append(("fumble", {**{k: lost[k] for k in ("carrier", "forced", "hit") if k in lost},
                                 "recovery": {"side": "def", "cap": "RECOVERED", "at": end, "by": UNKNOWN}}))
        after += [(k, {**f, "carrier": UNKNOWN}) for k, f in _return(end, there, def_td == 1, downed=True)]
    for k, f in r["after"]:
        if k == "flag":
            # A flag enforced at a spot moved the ball after a play that didn't score.
            f = _shifted(f, delta)
            if not np.isfinite(f.get("at", np.nan)) or (1 <= f["at"] <= 99 and td != 1):
                after.append(("flag", f))
        elif k == "injury":
            after.append((k, f))
    pre = [(k, f) for k, f in r.get("pre", []) if k in ("eligible", "direct")]
    return {**head, "pre": pre, "play": play, "after": after}


def _flag_from(r: dict, head: dict, yl: float, delta: float, pen: float) -> dict:
    """A simulated flag from the real one: its kind, who committed it, whether it was declined
    or offset, and the play it wiped out, moved to the simulated spot. The yards are the
    simulated game's where it moved the ball otherwise (near a goal line)."""
    d = {**head, **_shifted({k: r[k] for k in ("pre", "play", "after", "overruled") if k in r}, delta)}
    p = d["play"]
    if p is not None and p["kind"] == "field_goal" and "dist" in p:
        d["play"] = {**p, "dist": p["dist"] + delta}
    if p is not None and p["kind"] in ("catch", "run", "scramble", "sack", "kneel"):
        yards = p.get("yards", 0.0)
        if p["kind"] != "sack" and yl - yards <= 0:
            # It would have reached the goal line from here.
            d["play"] = {**{k: v for k, v in p.items() if k not in ("tk", "ob")}, "yards": yl, "td": True, "null": True}
        elif p.get("td"):
            # A touchdown from closer in, wiped out: from here it stops short.
            d["play"] = {**p, "td": False, "null": False, "tk": p.get("tk") or UNKNOWN}
        elif p.get("safety"):
            # A safety wiped out (a sack in the end zone): from here it reaches the end zone, or
            # stops short of it.
            d["play"] = {**p, "yards": yl - 100, "end": 100.0} if yl - yards >= 100 else \
                {**p, "safety": False, "null": False, "end": yl - yards}
        elif yl - yards >= 100:
            d["play"] = {**p, "yards": yl - 99}
    elif p is not None and p["kind"] == "pick" and np.isfinite(p.get("at", np.nan)):
        d["play"] = {**p, "at": min(p["at"], 99.0)}
    after, enforced = [], []
    for k, f in d["after"]:
        if k == "flag":
            f = dict(f)
            if f.get("where") == "in End Zone" or f.get("safety"):
                f.update(where=None, safety=False, at=yl)          # the engine has no safety from a flag
            if np.isfinite(f.get("at", np.nan)):
                f["at"] = float(np.clip(f["at"], 1, 99))
            if f.get("how") == "enforced":
                enforced.append(f)
        elif k in ("carry", "lateral") and np.isfinite(f.get("end", np.nan)):
            f = {**f, "end": float(np.clip(f["end"], 1, 99))}
        after.append((k, f))
    moved = int(round(abs(pen)))
    if len(enforced) == 1 and moved and enforced[0]["y"] != moved:
        enforced[0]["y"] = moved
    d["after"] = after
    return d


def _real_tries(real: pd.DataFrame, named: bool = False) -> dict:
    """Real field goals, tries, kneels and spikes read whole (every sentence; after the play
    only flags that didn't move the ball), by kind: their details, result (made, good), a
    field goal's length, how a two-point try was played and the flags it enforced; and the real
    free kicks after a safety that were returned (no flag, no muff), with the return's end.
    Their players are UNKNOWN unless `named`."""
    pools: dict = {}
    events = real["event"].to_numpy()
    for ev in MODELLED:
        idx = np.flatnonzero(events == ev)
        keep, result, dist, seasons, kinds, flags = [], [], [], [], [], []
        for j in idx:
            d = parse(real["desc"].iat[j], real["offence"].iat[j], real["defence"].iat[j])
            d = d if named else _unnamed(d)
            p = d["play"]
            # Read whole, and nothing after the play but flags that didn't move the ball.
            still = all(k == "flag" and not f.get("noplay") and not np.isfinite(f.get("at", np.nan))
                        for k, f in d["after"])
            if p is None or p["kind"] != ev or d["other"] or not still or p.get("recovery"):
                continue
            if ev == "field_goal":
                made = real["fg_made"].iat[j] == 1
                if made != (p.get("res") == "GOOD"):
                    continue
            elif ev == "extra_point":
                made = real["xp_good"].iat[j] == 1
                if made != (p.get("res") == "GOOD"):
                    continue
            elif ev == "two_point":
                made = real["two_pt_good"].iat[j] == 1
                if made != p.get("good", not made) or "how" not in p:
                    continue
            else:
                made = True
            keep.append({"tag": d["tag"], "clock": d.get("clock", ev not in NO_CLOCK), "play": p,
                         "after": d["after"], "source": int(j)})
            result.append(made)
            dist.append(float(real["kick_distance"].iat[j]) if ev == "field_goal" else np.nan)
            seasons.append(float(real["season"].iat[j]))
            kinds.append(p.get("how"))
            # The yards of the flags enforced (as the log's penalty yards have them; -1: none, a
            # declined one is no penalty in the log).
            enforced = [int(f.get("y", 0)) for k, f in d["after"] if k == "flag" and f.get("how") == "enforced"]
            flags.append(sum(enforced) if enforced else -1)
        pools[ev] = (keep, np.array(result, dtype=bool), np.array(dist), np.array(seasons),
                     np.array(kinds, dtype=object), np.array(flags, dtype=np.int64))
    kicks, ends = [], []
    for j in np.flatnonzero(events == "kickoff"):
        d = parse(real["desc"].iat[j], real["offence"].iat[j], real["defence"].iat[j])
        d = d if named else _unnamed(d)
        p = d["play"]
        if (p is None or p["kind"] != "kickoff" or p.get("kfrom") != 20 or p.get("onside") or p.get("res")
                or d["other"] or [k for k, _ in d["after"]] != ["carry"]):
            continue
        c = d["after"][0][1]
        if c.get("td") or not np.isfinite(c.get("end", np.nan)) or not isinstance(p.get("land"), float):
            continue
        kicks.append({**d, "source": int(j)})
        ends.append(c["end"])
    pools["free_kick"] = (kicks, np.array(ends))
    return pools


def _like(pool, result: bool, dist: float, season: float, rng: np.random.Generator,
          kind: str | None = None, flag: int | None = None) -> dict | None:
    """A real one's details, of the same result, with a flag as `flag` asks (None: either way;
    -1: none enforced; else one enforced for that many yards, or any where none is), and from
    `season`, each where it has any (and, for a field goal, about as long; for a two-point
    try, played as `kind` where it has any)."""
    keep, results, dists, seasons, kinds, flags = pool
    idx = np.flatnonzero(results == result)
    if flag is not None:
        for want in ((flags[idx] == -1,) if flag < 0 else (flags[idx] == flag, flags[idx] >= 0)):
            if want.any():
                idx = idx[want]
                break
    if kind is not None and (kinds[idx] == kind).any():
        idx = idx[kinds[idx] == kind]
    if (seasons[idx] == season).any():
        idx = idx[seasons[idx] == season]
    if np.isfinite(dist):
        for width in (2, 4, 8, 16):
            near = idx[np.abs(dists[idx] - dist) <= width]
            if len(near):
                idx = near
                break
    return keep[int(rng.choice(idx))] if len(idx) else None


def _free_kick(pool, there: float, scored: bool, rng: np.random.Generator) -> dict | None:
    """A free kick after a safety: a real one returned, moved to where the simulated game snaps
    next (the engine plays it as a kickoff landing 12 yards farther downfield)."""
    if pool is None or not len(pool[0]) or scored or not np.isfinite(there):
        return None
    kicks, ends = pool
    j = int(rng.integers(len(kicks)))
    move = there - ends[j]
    d = kicks[j]
    p = {**d["play"], **{k: d["play"][k] + move for k in ("land", "impetus") if k in d["play"]}}
    p["dist"] = p["land"] - p["kfrom"]
    if not (SHORTEST_PUNT <= p["dist"] and p["land"] < 100):
        return None
    return {"tag": d["tag"], "clock": d.get("clock", False), "play": p, "after": _shifted(d["after"], move),
            "source": d["source"]}


def mask(text: str, off: str, de: str) -> str:
    """A description with its players' names and jersey numbers taken out (#P) and its team
    codes made OFF and DEF, for the measure."""
    text = MASK_NAME.sub(UNKNOWN, text)
    if not (isinstance(off, str) and isinstance(de, str)):
        return text
    return re.sub(rf"\b({re.escape(off)}|{re.escape(de)})\b", lambda m: "OFF" if m.group(1) == off else "DEF", text)


# ------------------------------------------------------------------------------------ measure
GROUPS = {"passes": ("pass", "spike"), "runs": ("run", "kneel"), "sacks and scrambles": ("sack", "scramble"),
          "punts": ("punt",), "kickoffs": ("kickoff",), "kicks and tries": ("field_goal", "extra_point", "two_point"),
          "flags": ("penalty",), "timeouts": ("timeout",)}
COMPARISONS = {"A": ("official", "full"), "B": ("full", "full"), "C": ("official", "full")}


def sim_teams(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each simulated event's offence and defence, from its game's id
    ('<season>_<week>_<away>_<home>#<rep>') and which side had the ball."""
    parts = log["game"].astype(str).str.split("#").str[0].str.split("_")
    away, home = parts.str[2].to_numpy(), parts.str[3].to_numpy()
    at_home = log["home_off"].to_numpy() == 1
    return np.where(at_home, home, away), np.where(at_home, away, home)


def _keys(game, play_id) -> np.ndarray:
    """Each real event's key, "<game>|<play id>" (None without either)."""
    play = pd.to_numeric(pd.Series(play_id), errors="coerce").to_numpy(float)
    return np.array([f"{g}|{int(p)}" if isinstance(g, str) and np.isfinite(p) else None
                     for g, p in zip(game, play)], dtype=object)


def real_texts(log: pd.DataFrame) -> pd.DataFrame:
    """Real events (a log with `offence`, `defence` and the official `desc`, each game's in
    order) as text: the official description, the writer's from the log and the details the
    description holds ('full'; from the log alone where the play isn't read, as for a simulated
    event: `_read`), and the writer's from the log alone ('log'), with each event's offence,
    defence, quarter and key (its game and play id); and each game's own rows (with_game_rows)."""
    log = log[log["offence"].notna() & log["defence"].notna()].reset_index(drop=True)
    off, de = log["offence"].to_numpy(), log["defence"].to_numpy()
    base = log_details(log)
    ended = [log[c].to_numpy(float) if c in log else np.full(len(log), np.nan) for c in ("complete", "interception")]
    details = [parse(s, o, e) for s, o, e in zip(log["desc"], off, de)]
    details = [d if _read(ev, d, c, k) else b for d, b, ev, c, k in zip(details, base, log["event"], *ended)]
    out = pd.DataFrame({"game": log["game"], "event": log["event"], "offence": off, "defence": de,
                        "qtr": log["qtr"].to_numpy(float),
                        "official": [s if isinstance(s, str) else "" for s in log["desc"]],
                        "full": write(log, details, off, de), "log": write(log, base, off, de)})
    if "play_id" in log:
        out["key"] = _keys(log["game"], log["play_id"])
    return with_game_rows(out, ("official", "full", "log"))


def sim_texts(log: pd.DataFrame, sources: pd.DataFrame | None = None, seed: int = 0,
              counts: dict | None = None, names=None) -> pd.DataFrame:
    """Simulated events as text: the writer's from their log and the real plays behind them
    ('full', with `sources`: sim_details, its players the simulated game's with `names`;
    'real_game' the game of the real play each one's details come from, 'key' that play's),
    and from their log alone ('log'), with each event's offence, defence and quarter; and each
    game's own rows (with_game_rows)."""
    log = log.reset_index(drop=True)
    off, de = sim_teams(log)
    out = {"game": log["game"], "event": log["event"], "offence": off, "defence": de,
           "qtr": log["qtr"].to_numpy(float), "log": write(log, log_details(log), off, de)}
    if sources is not None:
        details = sim_details(log, sources, seed, counts, names)
        out["full"] = write(log, details, off, de)
        drawn = np.array([d.get("source", -1) for d in details])
        at = np.maximum(drawn, 0)
        games = sources.reindex(columns=["game"])["game"].to_numpy(object)
        out["real_game"] = np.where(drawn >= 0, games[at], None)
        if "play_id" in sources:
            out["key"] = np.where(drawn >= 0, _keys(sources["game"], sources["play_id"])[at], None)
    out = pd.DataFrame(out)
    return with_game_rows(out, [c for c in ("full", "log") if c in out])


# ------------------------------------------------------------------------ game rows and drives
GAME_ROWS = ("game_start", "end_quarter", "game_end")


def with_game_rows(frame: pd.DataFrame, cols) -> pd.DataFrame:
    """Texts (each game's events in order, with their quarter, `qtr`) with the rows the official
    play-by-play has besides its events: "GAME" before a game's first, "END QUARTER n" after
    each quarter's last (the fourth's only before overtime) and "END GAME" after its last. Each
    text column of `cols` reads the row's text; the row's other columns are those of the event
    before it ("GAME": after it), but it tells no real play ('key', 'real_game')."""
    frame = frame.reset_index(drop=True)
    n = len(frame)
    if n == 0:
        return frame
    game, qtr = frame["game"].astype(str).to_numpy(), frame["qtr"].to_numpy(float)
    first = np.r_[True, game[1:] != game[:-1]]
    last = np.r_[game[1:] != game[:-1], True]
    nxt = np.r_[qtr[1:], np.nan]
    quarter = ~last & (nxt != qtr) & ((qtr <= 3) | ((qtr == 4) & (nxt >= 5)))
    parts = [frame.assign(_at=np.arange(n), _order=1)]
    for at, kind, order in ((first, "game_start", 0), (quarter, "end_quarter", 2), (last, "game_end", 3)):
        where = np.flatnonzero(at)
        rows = frame.iloc[where].copy()
        rows["event"] = kind
        text = ["GAME" if kind == "game_start" else "END GAME" if kind == "game_end" else f"END QUARTER {int(q)}"
                for q in qtr[where]]
        for c in cols:
            rows[c] = text
        for c in ("key", "real_game"):
            if c in rows:
                rows[c] = None
        parts.append(rows.assign(_at=where, _order=order))
    out = pd.concat(parts, ignore_index=True).sort_values(["_at", "_order"], kind="stable")
    return out.drop(columns=["_at", "_order"]).reset_index(drop=True)


def drive_ids(frame: pd.DataFrame) -> np.ndarray:
    """Each row's drive (texts in order, with_game_rows): a new one with each change of offence
    (at a kickoff the receiving side has the ball) and each half. A timeout and a game's own
    rows go with the drive under way ("GAME" with the first)."""
    n = len(frame)
    game = frame["game"].astype(str).to_numpy()
    q = frame["qtr"].to_numpy(float)
    half = np.where(q <= 2, 1, np.where(q <= 4, 2, 3))
    off = frame["offence"].astype(str).to_numpy()
    event = frame["event"].to_numpy()
    idx = np.flatnonzero(~np.isin(event, ("timeout",) + GAME_ROWS))
    g, h, o = game[idx], half[idx], off[idx]
    ids = np.full(n, np.nan)
    ids[idx] = np.cumsum(np.r_[True, (g[1:] != g[:-1]) | (h[1:] != h[:-1]) | (o[1:] != o[:-1])])
    by = pd.Series(game)
    ids = pd.Series(ids)
    back = ids.groupby(by).bfill()
    filled = ids.groupby(by).ffill().where(event != "game_start", back).fillna(back)
    return filled.fillna(0).to_numpy().astype(int)


def drive_texts(frame: pd.DataFrame, cols) -> pd.DataFrame:
    """Whole drives' texts (drive_ids): for each text column of `cols`, the drive's rows joined in
    order; with each drive's game, its number of rows and the real plays they tell ('keys', a
    set: a real event's own, the play behind a simulated one)."""
    f = frame.assign(_drive=drive_ids(frame))
    grouped = f.groupby("_drive", sort=False)
    out = grouped.agg(game=("game", "first"), rows=("event", "size"))
    for c in cols:
        out[c] = grouped[c].agg(lambda t: " ".join(x for x in t if isinstance(x, str) and x))
    if "key" in f:
        out["keys"] = grouped["key"].agg(lambda k: frozenset(x for x in k if isinstance(x, str) and x))
    return out.reset_index(drop=True)


def text_test(a, b, groups_a, groups_b, folds: int = 5, seed: int = 0, max_rows: int = 20000, paired: bool = False,
              top: int = 5, keys_a=None, keys_b=None) -> dict:
    """Train a text classifier to tell texts `a` from texts `b`: logistic regression on words
    and their pairs and triples (tf-idf), every group's texts in one fold. Returns the
    cross-validated AUC (0.5: can't tell), its sd over folds, the rows on each side, and the
    word sequences that most point to each side. With `paired`, a[i] and b[i] describe the
    same event and are drawn together. With `keys_a` and `keys_b` (the real play each text
    tells, or the set of them: a drive's), a fold's texts are left out of the others' training
    where they tell a real play its texts tell: a copy is never learned on one side and met
    again on the other."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    n = min(len(a), len(b), max_rows)
    if n < 20 * folds:
        return {"auc": np.nan, "auc_sd": np.nan, "rows_each": n, "a": [], "b": []}
    rng = np.random.default_rng(seed)
    ia = rng.choice(len(a), n, replace=False)
    ib = ia if paired else rng.choice(len(b), n, replace=False)
    x = np.r_[a[ia], b[ib]]
    y = np.r_[np.ones(n), np.zeros(n)]
    groups = np.r_[np.asarray(groups_a, dtype=object)[ia], np.asarray(groups_b, dtype=object)[ib]].astype(str)
    keys = None
    if keys_a is not None and keys_b is not None:
        keys = np.r_[np.asarray(keys_a, dtype=object)[ia], np.asarray(keys_b, dtype=object)[ib]]
        keys = np.array([frozenset([k]) if isinstance(k, str) and k else frozenset(k)
                         if isinstance(k, (set, frozenset)) else frozenset() for k in keys], dtype=object)

    def fit(rows):
        vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), lowercase=False, min_df=2, sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(vec.fit_transform(x[rows]), y[rows])
        return vec, clf

    aucs = []
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups):
        if keys is not None:
            told = frozenset().union(*keys[test])
            train = train[np.array([not (k & told) for k in keys[train]], dtype=bool)]
        vec, clf = fit(train)
        aucs.append(roc_auc_score(y[test], clf.predict_proba(vec.transform(x[test]))[:, 1]))
    vec, clf = fit(np.arange(len(x)))
    names, coef = vec.get_feature_names_out(), clf.coef_[0]
    order = np.argsort(coef)
    return {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "rows_each": n,
            "a": list(names[order[::-1][:top]]), "b": list(names[order[:top]])}


def measure(real: pd.DataFrame, sim: pd.DataFrame, folds: int = 5, seed: int = 0, max_rows: int = 20000,
            masked: bool = False, log=lambda msg: None) -> tuple[pd.DataFrame, dict]:
    """The three comparisons by event group, and on whole drives (real_texts, sim_texts):

    - A: official descriptions against the writer's text of the same real events, from their
      log and their details: what the writer misses;
    - B: the writer's text of real events against its text of simulated ones, each from its
      log and the details of the real play (for a simulated event, the one behind it): what
      the engine misses, as the text shows it;
    - C: official descriptions against the writer's text of simulated events: both together.

    Names and team codes are left in (`masked`: taken out, `mask`). Each real game's texts are
    kept in one fold with its replays', which name the same players; and a fold's texts are
    left out of the others' training where they tell the same real play (`key`): a real play
    is never learned on one side and met again, copied, on the other. Simulated texts without
    the real plays behind them are compared as written from their logs alone (B against the
    real ones written so too). Whole drives (drive_texts) are each drive's rows joined, its
    timeouts and the game's own rows among them. Returns a table of AUCs (and their sd over
    folds) by group, and the word sequences that most tell each side apart, by (group,
    comparison)."""
    def texts(frame, cols):
        out = frame.copy()
        if masked:
            for c in cols:
                out[c] = [mask(t, o, e) for t, o, e in zip(frame[c], frame["offence"], frame["defence"])]
        return out

    real = texts(real, [c for c in ("official", "full", "log") if c in real])
    sim = texts(sim, [c for c in ("full", "log") if c in sim])
    full = "full" in sim
    rows, words = [], {}

    def compare(group, r, s, key):
        row = {"group": group, "real": len(r), "sim": len(s)}
        fold = s["game"].astype(str).str.split("#").str[0]          # the real game it replays
        keys = (r[key], s[key]) if key in r and key in s else (None, None)
        for name, (left, right) in COMPARISONS.items():
            if name == "A":
                out = text_test(r[left], r[right], r["game"], r["game"], folds, seed, max_rows, paired=True)
            else:
                if not full:
                    left, right = ("log" if left == "full" else left), "log"
                out = text_test(r[left], s[right], r["game"].astype(str), fold, folds, seed, max_rows,
                                keys_a=keys[0], keys_b=keys[1])
            row[name], row[f"{name}_sd"] = out["auc"], out["auc_sd"]
            words[(group, name)] = (out["a"], out["b"])
        rows.append(row)
        log(f"{group}: A {row['A']:.3f}, B {row['B']:.3f}, C {row['C']:.3f}")

    for group, events in GROUPS.items():
        compare(group, real[real["event"].isin(events)], sim[sim["event"].isin(events)], "key")
    if "qtr" in real and "qtr" in sim:
        # Whole drives: each drive's rows joined in order, its timeouts and the game's own rows
        # among them.
        compare("whole drives", drive_texts(real, [c for c in ("official", "full", "log") if c in real]),
                drive_texts(sim, [c for c in ("full", "log") if c in sim]), "keys")
    return pd.DataFrame(rows).set_index("group"), words


# ------------------------------------------------------------------------------- the ball's path
def ball_path(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Where each play started and where it left the ball, as the texts of `column` read them
    (`frame`: texts in order, with_game_rows), in yards from the home side's goal line (NaN
    where the text doesn't say), and whether each started where the texts before it in its
    game had left the ball ('continues': 1 or 0; NaN where either isn't known). A text says
    where a play started by its spot and yards (a carry's, a sack's, a kneel's), a punt's
    length and landing spot, or where a flag that undid the play was enforced; and where it
    left the ball by the same, a recovery, a return, a touchback or a flag's yards from where
    it was enforced (offsetting flags: where they were enforced, or where the play started if
    it was no play). A score, a kickoff without a return, a missed field goal and the end of a
    half leave it unknown until the next text that says, as does a text not read through."""
    rows = []
    ball, at_game = np.nan, None
    for game, event, off, de, text in zip(frame["game"].astype(str), frame["event"], frame["offence"],
                                          frame["defence"], frame[column]):
        if game != at_game:
            ball, at_game = np.nan, game
        if event in GAME_ROWS or event == "timeout" or not isinstance(text, str):
            if event == "end_quarter" and text in ("END QUARTER 2", "END QUARTER 4"):
                ball = np.nan
            rows.append((np.nan, ball, np.nan))
            continue
        home = game.split("#")[0].split("_")[-1]
        d = parse(text, off, de)
        if d["other"]:
            # A text not read through: where it left the ball is not known.
            ball = np.nan
            rows.append((np.nan, ball, np.nan))
            continue
        start = _start_of(d)
        end = _end_of(d, start if np.isfinite(start) else (ball if off != home else 100 - ball)
                      if np.isfinite(ball) else np.nan)

        def x(yl):                      # the log's yl (to the defence's goal line) from the home goal line
            return yl if off != home else 100 - yl

        sx = x(start) if np.isfinite(start) else np.nan
        cont = float(abs(sx - ball) < 0.5) if np.isfinite(sx) and np.isfinite(ball) else np.nan
        ball = x(end) if np.isfinite(end) else np.nan
        rows.append((sx, ball, cont))
    return pd.DataFrame(rows, columns=["start", "end", "continues"], index=frame.index)


def continuity(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """By event group (GROUPS), the plays whose start the texts of `column` tell, and the share
    of them that started where the texts before them had left the ball (ball_path)."""
    c = ball_path(frame, column)["continues"]
    group = frame["event"].map({e: g for g, events in GROUPS.items() for e in events})
    told = c.notna()
    table = pd.DataFrame({"group": group[told], "continues": c[told]}).groupby("group")["continues"] \
        .agg(["size", "mean"]).rename(columns={"size": "told", "mean": "continue"})
    table.loc["all"] = [told.sum(), c[told].mean()]
    return table


def _start_of(d: dict) -> float:
    """Where a play started (the log's yl), as its text says: a carry's, a sack's or a kneel's
    spot and yards, a punt's landing spot and length, or the spot a flag that undid a play
    with no other spot was enforced at."""
    p = d.get("play") or {}
    kind = p.get("kind")
    y = p.get("yards", np.nan)
    if kind in ("catch", "run", "scramble", "sack", "kneel") and p.get("has_yards", True) and np.isfinite(y):
        if p.get("td"):
            return y
        if p.get("safety"):
            return 100.0 + y
        if np.isfinite(p.get("end", np.nan)):
            return p["end"] + y
    if kind == "punt" and isinstance(p.get("land"), float) and np.isfinite(p["land"]) and "dist" in p:
        return p["land"] + p["dist"]
    if kind is None:
        for k, f in d.get("after", []):
            if k == "flag" and f.get("noplay") and f.get("how") in ("enforced", "offsetting") \
                    and f.get("where") is None and np.isfinite(f.get("at", np.nan)):
                return f["at"]
    return np.nan


def _end_of(d: dict, start: float) -> float:
    """Where a play left the ball (the log's yl), from where it started (`start`, NaN if not
    known)."""
    p = d.get("play") or {}
    kind = p.get("kind")
    ball = np.nan
    if kind in ("catch", "run", "scramble", "sack", "kneel"):
        if not ((p.get("td") or p.get("safety")) and not p.get("null")):
            ball = p.get("end", np.nan)
            if p.get("null"):
                ball = start
    elif kind in ("incomplete", "spike") or kind is None:
        ball = start
    elif kind == "pick":
        ball = p.get("at", np.nan)
    elif kind == "punt":
        land = p.get("land")
        ball = 20.0 if p.get("res") == "Touchback" else land if isinstance(land, float) else np.nan
    elif kind == "kickoff":
        ball = p.get("tbspot", np.nan) if "tbspot" in p else np.nan
        if not p.get("res") and isinstance(p.get("land"), float):
            ball = p["land"]
    elif kind in ("blocked_punt", "field_goal", "aborted"):
        rec = p.get("recovery") or {}
        ball = rec.get("at", np.nan) if not p.get("tb") else np.nan
        if kind == "aborted" and np.isfinite(p.get("out", np.nan)):
            ball = p["out"]
    for k, f in d.get("after", []):
        if k in ("carry", "lateral"):
            ball = np.nan if (f.get("td") and not f.get("null")) or f.get("safety") else f.get("end", np.nan)
        elif k in ("fumble", "muff"):
            rec = f.get("recovery") or {}
            ball = next((v for v in (f.get("out2", np.nan), rec.get("at", np.nan), f.get("out", np.nan))
                         if np.isfinite(v)), np.nan)
            if f.get("safety"):
                ball = np.nan
            elif f.get("tb"):
                ball = 20.0
        elif k == "touchback":
            ball = 20.0 if kind in ("pick", "punt", "blocked_punt") else np.nan
        elif k == "flag":
            how = f.get("how")
            if how == "enforced":
                at = f.get("at", np.nan)
                if f.get("where") or f.get("safety") or f.get("side") not in ("off", "def") or not np.isfinite(at):
                    ball = np.nan
                else:
                    ball = at + f["y"] if f["side"] == "off" else at - f["y"]
            elif how == "placed":
                ball = f.get("at", np.nan)
            elif how == "offsetting" and f.get("noplay"):
                ball = start
            elif how == "offsetting" and np.isfinite(f.get("at", np.nan)):
                ball = f["at"]
    return ball


# ------------------------------------------------------------------------- the game's own rows
ROW_KINDS = ("games", "quarter ends", "timeouts", "timeouts #3", "timeouts #4", "injuries", "returns",
             "replay reviews", "challenges", "reversed", "timeouts charged", "eligible", "direct snaps",
             "aborted snaps", "measurements", "runoffs")


def own_rows(frame: pd.DataFrame, column: str) -> pd.Series:
    """How often a game's texts (`column` of real_texts or sim_texts) have each of the rows and
    sentences besides the plays themselves (ROW_KINDS), a game."""
    counts = dict.fromkeys(ROW_KINDS, 0.0)
    for event, off, de, text in zip(frame["event"], frame["offence"], frame["defence"], frame[column]):
        if not isinstance(text, str):
            continue
        if event in GAME_ROWS:
            counts["games"] += event == "game_start"
            counts["quarter ends"] += event == "end_quarter"
            continue
        d = parse(text, off, de)
        p = d.get("play") or {}
        if event == "timeout" or p.get("kind") == "timeout":
            counts["timeouts"] += 1
            n = re.match(r"^Timeout #(\d)", text)
            counts["timeouts #3"] += bool(n) and n.group(1) == "3"
            counts["timeouts #4"] += bool(n) and n.group(1) == "4"
        for part in (d.get("overruled"), d):
            if not part:
                continue
            q = part.get("play") or {}
            counts["aborted snaps"] += q.get("kind") == "aborted" or any(k == "aborted" for k, _ in part.get("pre", []))
            counts["eligible"] += sum(k == "eligible" for k, _ in part.get("pre", []))
            counts["direct snaps"] += sum(k == "direct" for k, _ in part.get("pre", []))
            for k, f in part.get("after", []):
                if k == "review":
                    counts["challenges" if f.get("challenger") is not None else "replay reviews"] += 1
                    counts["reversed"] += f.get("result") == "REVERSED"
                counts["injuries"] += k == "injury"
                counts["returns"] += k == "returned"
                counts["timeouts charged"] += k == "charged"
                counts["measurements"] += k == "measured"
                counts["runoffs"] += k == "runoff"
    games = max(counts["games"], 1.0)
    return pd.Series({k: v / games for k, v in counts.items() if k != "games"}).rename_axis("row")


INJURED = re.compile(rf"[A-Z]{{2,3}}-({NAME}) was injured during the play\.")
NOTE_SENTENCES = re.compile(rf"[A-Z]{{2,3}}-{NAME} was injured during the play\.|"
                            rf"\*\* Injury Update: [A-Z]{{2,3}}-{NAME} has returned to the game\.")


def injuries(frame: pd.DataFrame, column: str) -> pd.Series:
    """Injuries as the texts of `column` tell them: a game, the share of the players injured who
    come back later in the game ("** Injury Update"), the median events until they do, and the
    share named in a play after their injury and before they come back (or the game ends)."""
    rows = []
    for game, part in frame.groupby(frame["game"].astype(str), sort=False):
        texts = [t if isinstance(t, str) else "" for t in part[column]]
        events = part["event"].to_numpy()
        hurt = [(i, m.group(1)) for i, t in enumerate(texts) for m in INJURED.finditer(t)]
        plays = [NOTE_SENTENCES.sub("", t) for t in texts]
        for i, who in hurt:
            back = next((j for j in range(i + 1, len(texts)) if f"-{who} has returned to the game." in texts[j]), None)
            until = back if back is not None else len(texts)
            named = any(re.search(rf"(?<![\w-]){re.escape(who)}(?![\w'-])", plays[j]) for j in range(i + 1, until))
            gap = sum(events[j] not in GAME_ROWS for j in range(i + 1, back + 1)) if back is not None else np.nan
            rows.append((game, back is not None, gap, named))
    t = pd.DataFrame(rows, columns=["game", "back", "gap", "named"])
    games = frame["game"].astype(str).nunique()
    return pd.Series({"a game": len(t) / max(games, 1), "come back": t["back"].mean() if len(t) else np.nan,
                      "events until back (median)": t["gap"].median() if len(t) else np.nan,
                      "named while out": t["named"].mean() if len(t) else np.nan})


# ---------------------------------------------------------------------------- defenders' lines
LINES = ("tackles", "sacks", "passes defended", "interceptions")


def credits(frame: pd.DataFrame, column: str, names) -> pd.DataFrame:
    """What each text of `frame` (real_texts or sim_texts) credits each defender with, as its
    text reads: a tackle for each tackler named after a run, a catch, a scramble or a return,
    a sack (shared out among those named), a pass defended and an interception. Each credit
    has the player's team and role (position group and depth; names.Names) in the game, the
    real one a simulated game replays; a name the game's players don't have has none."""
    rows = []
    for game, o, e, text in zip(frame["game"].astype(str), frame["offence"], frame["defence"], frame[column]):
        if not isinstance(text, str) or not text:
            continue
        d = parse(text, o, e)
        p = d["play"] or {}
        found = []
        kind = p.get("kind")
        if kind == "sack":
            who = MASK_NAME.findall(p.get("tk") or "")
            found += [(w, "sacks", 1.0 / len(who)) for w in who]
        elif kind in ("catch", "run", "scramble"):
            found += [(w, "tackles", 1.0) for w in MASK_NAME.findall(p.get("tk") or "")]
        if kind in ("incomplete", "pick"):
            found += [(w, "passes defended", 1.0) for w in MASK_NAME.findall(p.get("defended") or "")]
        if kind == "pick" and isinstance(p.get("interceptor"), str):
            found.append((p["interceptor"], "interceptions", 1.0))
        for k, f in d["after"]:
            if k in ("carry", "lateral"):
                found += [(w, "tackles", 1.0) for w in MASK_NAME.findall(f.get("tk") or "")]
        real_game = game.split("#")[0]
        for who, line, value in found:
            at = names.resolve(real_game, who)
            role = names.role(real_game, *at) if at else None
            rows.append((game, at[0] if at else None, role[0] if role else None, role[1] if role else np.nan,
                         line, value))
    return pd.DataFrame(rows, columns=["game", "team", "group", "depth", "line", "value"])


def defender_lines(real: pd.DataFrame, sim: pd.DataFrame, names, column: str = "full", top: int = 4) -> pd.DataFrame:
    """Defenders' lines by role, real against simulated: each line (LINES) a team-game for each
    defensive role (group and depth, the first `top` of each group; deeper ones together), from
    the official text of the real games and the writer's of the simulated ones."""
    out = {}
    for side, frame, col in (("real", real, "official"), ("sim", sim, column)):
        c = credits(frame, col, names)
        team_games = 2 * frame["game"].nunique()
        c = c[c["group"].isin(["DL", "LB", "CB", "S"])]
        role = c["group"] + np.where(c["depth"] <= top, c["depth"].fillna(0).astype(int).astype(str), f"{top + 1}+")
        out[side] = c.assign(role=role).pivot_table(index="role", columns="line", values="value", aggfunc="sum",
                                                    fill_value=0.0) / team_games
    table = pd.concat(out, axis=1).fillna(0.0)
    table = table.reindex(columns=pd.MultiIndex.from_product([("real", "sim"), LINES]), fill_value=0.0)
    table = table.swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
    return table.reindex(columns=[(line, side) for line in LINES for side in ("real", "sim")]) \
        .sort_values(("tackles", "real"), ascending=False)
