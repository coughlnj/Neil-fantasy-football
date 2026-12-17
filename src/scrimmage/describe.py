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

NAME = r"(?:\d{1,2}-)?[A-Z][a-z]{0,2}\.(?:St\. |Van |)[A-Z][A-Za-z'\-]*(?: (?:III|II|IV)(?![A-Za-z]))?"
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
PLAYS = {
    "catch": re.compile(rf"^(?P<passer>{NAME}) pass{AIM} to (?P<target>{NAME})" + END),
    "incomplete": re.compile(rf"^(?P<passer>{NAME}) pass incomplete{AIM}(?: to (?P<target>{NAME}))?"
                             rf"(?: \((?P<defended>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])?\.$"),
    "pick": re.compile(rf"^(?P<passer>{NAME}) pass{AIM}(?: intended for (?P<target>{NAME}))? INTERCEPTED by "
                       rf"(?P<interceptor>{NAME})(?: \((?P<defended>[^()]*)\))?(?: \[(?P<hit>[^\]]*)\])? at "
                       rf"(?P<at>{SPOT}|end zone)\.$"),
    "scramble": re.compile(rf"^(?P<carrier>{NAME}) scrambles(?: (?P<dir>{DIR}))?" + END),
    "sack": re.compile(rf"^(?P<passer>{NAME}) sacked(?P<sob> ob)? (?:at (?P<spot>{SPOT})|in End Zone) for "
                       rf"(?P<yards>{YARDS})(?P<sf>, SAFETY)?(?: \((?P<tk>[^()]*)\))?\.$"),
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
    "field_goal": re.compile(rf"^(?P<kicker>{NAME}) (?P<dist>\d+) yard field goal is (?P<res>GOOD|No Good, "
                             rf"[A-Za-z ]+|BLOCKED(?: \([^()]*\))?), Center-(?P<center>{NAME}), "
                             rf"Holder-(?P<holder>{NAME})(?:, {RECOVERY})?\.$"),
    "extra_point": re.compile(rf"^(?P<kicker>{NAME}) extra point is (?P<res>GOOD|No Good, [A-Za-z ]+|"
                              rf"Blocked(?: \([^()]*\))?|Aborted), Center-(?P<center>{NAME}), "
                              rf"Holder-(?P<holder>{NAME})\.$"),
    "timeout": re.compile(rf"^Timeout #(?P<n>\d) by (?P<team>{TEAM}) at (?P<at>\d\d:\d\d)\.$"),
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
REVERSED = re.compile(r"the play was REVERSED\.$")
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
    (at a kickoff the receiving side has the ball). Returns {"tag", "play": the play's kind and
    fields, "after": [(kind, fields)] for what followed it, "other": [sentences not read]}."""
    d: dict = {"tag": None, "play": None, "after": [], "other": []}
    if not isinstance(desc, str):
        return d
    head = HEAD.match(desc)
    d["tag"], d["clock"] = head.group("tag"), head.group("clock") is not None
    parts = sentences(desc[head.end():])
    if parts[:1] == ["TWO-POINT CONVERSION ATTEMPT."]:
        d["play"] = _try(parts[1:3])
        parts = parts[3:]
    reversed_ = False
    for s in parts:
        if REVERSED.search(s):              # a challenge or a review changed the ruling: the play follows
            d["play"], d["after"], reversed_ = None, [], True
            d["other"].append(s)
            continue
        if d["play"] is None:
            play = _play(s[HEAD.match(s).end():] if reversed_ else s, off, de)
            if play is not None:
                d["play"] = play
                continue
        m = FLAG.match(s)
        if m:
            d["after"].append(("flag", _flag(m, off, de)))
            continue
        clause = _after(s, off, de) if d["play"] is not None else None
        if clause is not None:
            d["after"].append(clause)
        else:
            d["other"].append(s)
    return d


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
                    "yards": yards_of(g["yards"]), "safety": "sf" in g}
        if kind == "kneel":
            return {"kind": kind, "passer": g["passer"], "yards": yards_of(g["yards"])}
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
            return out
        if kind == "timeout":
            return {"kind": kind, "n": int(g["n"]), "side": "off" if g["team"] == off else "def", "at": g["at"]}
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
    play = d.get("play") or {}
    if event == "timeout":
        return _timeout(r, off, de)
    kind = play.get("kind")
    clock = d.get("clock", event not in NO_CLOCK and kind not in ("kickoff", "two_point"))
    head = clock_text(r["clock"]) + " " if clock else ""
    if d.get("tag"):
        head += f"({d['tag']}) "
    parts = []
    if event == "two_point" or kind == "two_point":
        parts.append(_two_point(r, play, event))
    elif kind in ("catch", "incomplete", "pick", "run", "scramble", "sack", "kneel", "spike"):
        # A fumble, a lateral or a flag enforced where it was committed moves the ball after
        # the play's first part: the log's yards are then to where it ended up, and the
        # details have the first part's own.
        parts.append(_snap(r, play, off, de, kind, event, _moves(d.get("after", []))))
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
    for kind_after, fields in d.get("after", []):
        parts.append(_after_text(kind_after, fields, off, de))
    return (head + " ".join(p for p in parts if p)).strip()


def _end_text(end: float, yards: float, c: dict, off: str, de: str) -> str:
    """How a carry ends, from where it ended (the log's yl) and its yards: " to BUF 45 for
    8 yards (23-T.Smith)." and its variants."""
    tk = f" ({c['tk']})" if c.get("tk") else ""
    hit = f" [{c['hit']}]" if c.get("hit") else ""
    gain = f" for {yards_text(yards)}" if c.get("has_yards", True) else ""
    if c.get("td"):
        return f"{gain}, TOUCHDOWN{' NULLIFIED by Penalty' if c.get('null') else ''}{tk}{hit}."
    if c.get("safety") or end >= 100:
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
        if safety or end >= 100:
            return f"{passer} sacked{ob} in End Zone for {yards_text(yards, '0 yards')}, SAFETY{tk}."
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
    dist = _num(r["kick_distance"])
    dist = dist if np.isfinite(dist) else r["yl"] + 17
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
    return ""


def _two_point(r: dict, p: dict, event: str = "two_point") -> str:
    good = r["two_pt_good"] == 1 if event == "two_point" else p.get("good", False)
    how = p.get("how")
    if how == "pass":
        ended = p.get("ended") or ("complete" if good else "incomplete")
        body = f"{_name(p.get('passer'))} pass to {_name(p.get('target'))} is {ended}"
    elif how == "run":
        body = f"{_name(p.get('carrier'))} rushes" + (f" {p['dir']}" if p.get("dir") else "")
    elif how == "sack":
        body = f"{_name(p.get('passer'))} is sacked"
    elif how == "scramble":
        body = f"{_name(p.get('passer'))} scrambles" + (f" {p['dir']}" if p.get("dir") else "")
    else:
        body = f"{UNKNOWN} pass to {UNKNOWN} is {'complete' if good else 'incomplete'}"
    return f"TWO-POINT CONVERSION ATTEMPT. {body}. ATTEMPT {'SUCCEEDS' if good else 'FAILS'}."


def _timeout(r: dict, off: str, de: str) -> str:
    """Timeout #n by TEAM at MM:SS: numbered by the caller's timeouts used in the half."""
    by_off = r["by_off"] == 1
    left = _num(r["off_to"] if by_off else r["def_to"])
    allowed = 2 if r["qtr"] >= 5 else 3
    n = int(allowed - left + 1) if np.isfinite(left) else 1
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
    penalty, pen, oob = col("penalty", 0) == 1, col("pen_yards", 0), col("oob", 0) == 1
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
            after += _return(end, there[i], def_td[i])
        if ev == "punt":
            play = {"kind": "punt"}
            if def_td[i]:
                after.append(("carry", {"td": True, "has_yards": False}))
            elif flipped[i] and np.isfinite(there[i]):
                after.append(("carry", {"has_yards": False, "end": there[i]}))
        elif ev == "kickoff":
            play = {"kind": "kickoff", "res": "Touchback" if touchback[i] else None}
            if td[i]:
                after.append(("carry", {"td": True, "has_yards": False}))
            elif not touchback[i] and np.isfinite(there[i]):
                after.append(("carry", {"has_yards": False, "end": there[i]}))
        elif ev in ("field_goal", "extra_point"):
            play = {"kind": ev}
        if ev == "penalty" or (penalty[i] and ev in SNAPS + ("punt", "kickoff")):
            side = "def" if pen[i] > 0 else "off" if pen[i] < 0 else ""
            flag = {"cap": "PENALTY", "side": side, "noplay": ev == "penalty"}
            if ev in ("punt", "kickoff"):         # a simulated kick's log has its flag, not its yards
                flag.update(side="", how="flagged")
            elif side:
                flag.update(how="enforced", y=int(abs(pen[i])), at=yl[i] if ev == "penalty" else np.nan)
            elif ev == "penalty":                 # undoes the play and moves nothing: offset, mostly
                flag.update(cap="Penalty", how="offsetting", at=yl[i])
            else:
                flag.update(cap="Penalty", how="declined")
            after.append(("flag", flag))
        out.append({"tag": (tags[i] or None) if ev in SNAPS + ("penalty",) else None, "play": play, "after": after})
    return out


def _next_snap(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Where the next event of each event's game is, in this event's frame (NaN after a game's
    last), and whether the other side has the ball then."""
    same = log["game"].eq(log["game"].shift(-1)).to_numpy()
    next_yl = np.where(same, log["yl"].shift(-1).to_numpy(float), np.nan)
    flipped = same & (log["home_off"].shift(-1).to_numpy(float) != log["home_off"].to_numpy(float))
    return np.where(flipped, 100 - next_yl, next_yl), flipped


def _return(at: float, there: float, scored: bool) -> list:
    """A return after a turnover at `at` (this event's frame) to where the next snap is: run
    back toward the offence's own goal line, up the frame."""
    if scored:
        return [("carry", {"td": True, "yards": 100.0 - at, "has_yards": bool(np.isfinite(at))})]
    if not (np.isfinite(at) and np.isfinite(there)):
        return []
    return [("carry", {"yards": there - at, "end": there})]


# --------------------------------------------------------------------------- simulated events
# A simulated snap, flag, punt or kickoff was drawn from a real one (the log's `source`, a row
# of `sources`): it is written with that play's details, moved to where the simulated game
# had it. Field goals, tries, kneels and spikes, which the engine plays from models, take the
# details of a real one of the same kind and result.
KINDS = {"pass": ("catch", "incomplete", "pick"), "run": ("run",), "sack": ("sack",), "scramble": ("scramble",),
         "punt": ("punt", "blocked_punt"), "kickoff": ("kickoff",)}
MODELLED = ("field_goal", "extra_point", "two_point", "kneel", "spike")
SOURCE_COLUMNS = ["game", "play_id", "season", "event", "offence", "defence", "yl", "yards", "touchdown", "safety",
                  "fg_made", "kick_distance", "xp_good", "two_pt_good", "desc"]
NAMED = ("passer", "target", "carrier", "interceptor", "kicker", "punter", "center", "holder", "fc", "downer",
         "blocker", "by", "muffer", "player")
FREE = ("tk", "hit", "defended", "forced", "res")          # free text that may name players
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
    if event == "penalty":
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
    is one too."""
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
    return out


def _renamed(x, names: dict):
    """Details with each player named as `names` has him (UNKNOWN for one it doesn't)."""
    if isinstance(x, dict):
        return {k: names.get(v, UNKNOWN) if k in NAMED and isinstance(v, str) and v else
                PLAYER.sub(lambda m: names.get(m.group(0), UNKNOWN), v) if k in FREE and isinstance(v, str) else
                _renamed(v, names) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_renamed(v, names) for v in x)
    return x


def _cast(d: dict, names, real_game: str, real_teams: tuple, sim_game: str, sim_teams: tuple, picks,
          current, rng: np.random.Generator) -> dict:
    """A simulated event's details (from a real play in `real_game`) with the simulated game's
    players: the play's passer, target and ball carrier those the player layer picked (`picks`:
    passer, receiver, carrier; the passer `current` where it has none), everyone else the
    simulated side's player of the real one's role (names.Names.cast)."""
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
    return _renamed(d, names.cast(real_game, real_teams, sim_game, sim_teams, found, seeds, rng))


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
    pools = _real_tries(real, keep) if np.isin(event, MODELLED).any() or free_kick.any() else {}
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
            if not _read(ev, r, complete, pick):
                how = "unread"
            elif ev in ("pass", "run", "sack", "scramble"):
                if pick == 1 or fumble == 1:
                    # The engine snaps next where the real play's next snap was: what followed
                    # the turnover stays where it was, and only the play's first part moves.
                    if p["kind"] == "pick" or 0 < yl - p.get("yards", 0.0) < 100:
                        d, how = {**head, "play": p, "after": r["after"]}, "as drawn"
                    else:
                        d, how = _told_from_log(r, rows[i], head, delta, there[i]), "told from the log"
                else:
                    moved = _moves(r["after"])
                    if td == real_td[j] and sf == real_sf[j] and (
                            (td == 1 and not moved) or (np.isfinite(own) and np.isfinite(real_yards[j])
                                                        and round(own) == round(real_yards[j]))):
                        d = {**head, **_shifted({"play": p, "after": r["after"]}, delta)}
                        if all(0 <= s <= 100 for s in _spots(d["after"]) if np.isfinite(s)):
                            how = "as drawn"
                        else:
                            d = None
                    if d is None:
                        d, how = _told_from_log(r, rows[i], head, delta, there[i]), "told from the log"
            elif ev == "penalty":
                d, how = _flag_from(r, head, yl, delta, pen), "as drawn"
            elif ev == "punt":
                if p["kind"] == "punt" and p["dist"] + delta < min(SHORTEST_PUNT, p["dist"]):
                    how = "punt too short"
                else:
                    if p["kind"] == "punt":
                        p = {**p, "dist": p["dist"] + delta}
                    d = {"tag": r["tag"], "clock": r.get("clock", True), "play": p, "after": r["after"]}
                    how = "as drawn"
            elif ev == "kickoff":
                if free_kick[i]:
                    d = _free_kick(pools.get("free_kick"), there[i], td == 1, rng)
                    how = "free kick" if d is not None else "log"
                    if d is None and base[i]["play"] is not None:      # from the 20, as the log has it
                        d = {**base[i], "play": {**base[i]["play"], "kfrom": 20.0}}
                else:
                    d, how = {"tag": r["tag"], "clock": r.get("clock", False), "play": p, "after": r["after"]}, \
                        "as drawn"
        elif ev in MODELLED and pools.get(ev):
            result = {"field_goal": fg_made, "extra_point": xp_good, "two_point": two_pt_good}.get(ev, 1.0)
            kind = None
            if keep and ev == "two_point" and result == 1:
                # As the player layer played it: a pass, or a run.
                kind = "pass" if isinstance(picks[i, 1], str) else "run" if isinstance(picks[i, 2], str) else None
            d = _like(pools[ev], result == 1, kick_distance if ev == "field_goal" else np.nan, season[i], rng, kind)
            how = "like a real one" if d is not None else "log"
        if how in ("as drawn", "told from the log"):
            d = {**d, "source": j}
        if d is not None and "source" in d and style:
            d = _restyled(d, style, real_season[d["source"]], season[i], rng)
        if keep and d is not None and "source" in d:
            s = d["source"]
            d = _cast(d, names, real_game[s], (off[s], de[s]), sim_game[i], (sim_off[i], sim_de[i]), picks[i],
                      current[i], rng)
        if counts is not None:
            counts[(ev, how)] = counts.get((ev, how), 0) + 1
        out.append(d if d is not None else base[i])
    return out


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
    that still fall in the field."""
    yl, own, td, sf, _, _, fumble, def_td = row[:8]
    p = r["play"]
    play = {k: p[k] for k in ("kind", "passer", "target", "carrier", "interceptor", "length", "side", "dir", "hit",
                              "defended") if k in p}
    end = yl - own
    if p["kind"] in ("catch", "run", "scramble", "sack"):
        play.update(yards=own, td=td == 1, safety=sf == 1)
        if td != 1:
            # Stopped short of the goal line: by a tackler, unless he ran out of bounds.
            play["ob"] = p.get("ob")
            alone = play["ob"] and sf != 1 and p["kind"] != "sack"
            play["tk"] = p.get("tk") or (None if alone else UNKNOWN)
    after = []
    if fumble == 1:
        # Recovered and run back by a defender the real play doesn't name (UNKNOWN: one with names).
        lost = next((f for k, f in r["after"] if k == "fumble"), {})
        after.append(("fumble", {**{k: lost[k] for k in ("carrier", "forced", "hit") if k in lost},
                                 "recovery": {"side": "def", "cap": "RECOVERED", "at": end, "by": UNKNOWN}}))
        after += [(k, {**f, "carrier": UNKNOWN}) for k, f in _return(end, there, def_td == 1)]
    for k, f in r["after"]:
        if k == "flag":
            # A flag enforced at a spot moved the ball after a play that didn't score.
            f = _shifted(f, delta)
            if not np.isfinite(f.get("at", np.nan)) or (1 <= f["at"] <= 99 and td != 1):
                after.append(("flag", f))
    return {**head, "play": play, "after": after}


def _flag_from(r: dict, head: dict, yl: float, delta: float, pen: float) -> dict:
    """A simulated flag from the real one: its kind, who committed it, whether it was declined
    or offset, and the play it wiped out, moved to the simulated spot. The yards are the
    simulated game's where it moved the ball otherwise (near a goal line)."""
    d = {**head, **_shifted({"play": r["play"], "after": r["after"]}, delta)}
    p = d["play"]
    if p is not None and p["kind"] in ("catch", "run", "scramble", "sack", "kneel"):
        yards = p.get("yards", 0.0)
        if p["kind"] != "sack" and yl - yards <= 0:
            # It would have reached the goal line from here.
            d["play"] = {**{k: v for k, v in p.items() if k not in ("tk", "ob")}, "yards": yl, "td": True, "null": True}
        elif p.get("td"):
            # A touchdown from closer in, wiped out: from here it stops short.
            d["play"] = {**p, "td": False, "null": False, "tk": p.get("tk") or UNKNOWN}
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
    field goal's length and how a two-point try was played; and the real free kicks after a
    safety that were returned (no flag, no muff), with the return's end. Their players are
    UNKNOWN unless `named`."""
    pools: dict = {}
    events = real["event"].to_numpy()
    for ev in MODELLED:
        idx = np.flatnonzero(events == ev)
        keep, result, dist, seasons, kinds = [], [], [], [], []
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
        pools[ev] = (keep, np.array(result, dtype=bool), np.array(dist), np.array(seasons),
                     np.array(kinds, dtype=object))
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
          kind: str | None = None) -> dict | None:
    """A real one's details, of the same result and from `season` where it has any (and, for
    a field goal, about as long; for a two-point try, played as `kind` where it has any)."""
    keep, results, dists, seasons, kinds = pool
    idx = np.flatnonzero(results == result)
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
    """Real events (a log with `offence`, `defence` and the official `desc`) as text: the
    official description, the writer's from the log and the details the description holds
    ('full'; from the log alone where the play isn't read, as for a simulated event: `_read`),
    and the writer's from the log alone ('log'), with each event's offence, defence and key
    (its game and play id)."""
    log = log[log["offence"].notna() & log["defence"].notna()].reset_index(drop=True)
    off, de = log["offence"].to_numpy(), log["defence"].to_numpy()
    base = log_details(log)
    ended = [log[c].to_numpy(float) if c in log else np.full(len(log), np.nan) for c in ("complete", "interception")]
    details = [parse(s, o, e) for s, o, e in zip(log["desc"], off, de)]
    details = [d if _read(ev, d, c, k) else b for d, b, ev, c, k in zip(details, base, log["event"], *ended)]
    out = pd.DataFrame({"game": log["game"], "event": log["event"], "offence": off, "defence": de,
                        "official": [s if isinstance(s, str) else "" for s in log["desc"]],
                        "full": write(log, details, off, de), "log": write(log, base, off, de)})
    if "play_id" in log:
        out["key"] = _keys(log["game"], log["play_id"])
    return out


def sim_texts(log: pd.DataFrame, sources: pd.DataFrame | None = None, seed: int = 0,
              counts: dict | None = None, names=None) -> pd.DataFrame:
    """Simulated events as text: the writer's from their log and the real plays behind them
    ('full', with `sources`: sim_details, its players the simulated game's with `names`;
    'real_game' the game of the real play each one's details come from, 'key' that play's),
    and from their log alone ('log'), with each event's offence and defence."""
    log = log.reset_index(drop=True)
    off, de = sim_teams(log)
    out = {"game": log["game"], "event": log["event"], "offence": off, "defence": de,
           "log": write(log, log_details(log), off, de)}
    if sources is not None:
        details = sim_details(log, sources, seed, counts, names)
        out["full"] = write(log, details, off, de)
        drawn = np.array([d.get("source", -1) for d in details])
        at = np.maximum(drawn, 0)
        games = sources.reindex(columns=["game"])["game"].to_numpy(object)
        out["real_game"] = np.where(drawn >= 0, games[at], None)
        if "play_id" in sources:
            out["key"] = np.where(drawn >= 0, _keys(sources["game"], sources["play_id"])[at], None)
    return pd.DataFrame(out)


def text_test(a, b, groups_a, groups_b, folds: int = 5, seed: int = 0, max_rows: int = 20000, paired: bool = False,
              top: int = 5, keys_a=None, keys_b=None) -> dict:
    """Train a text classifier to tell texts `a` from texts `b`: logistic regression on words
    and their pairs and triples (tf-idf), every group's texts in one fold. Returns the
    cross-validated AUC (0.5: can't tell), its sd over folds, the rows on each side, and the
    word sequences that most point to each side. With `paired`, a[i] and b[i] describe the
    same event and are drawn together. With `keys_a` and `keys_b` (the real play each text
    tells), a fold's texts are left out of the others' training where they tell the same real
    play: a copy is never learned on one side and met again on the other."""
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
        keys = np.array([k if isinstance(k, str) else "" for k in keys])

    def fit(rows):
        vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), lowercase=False, min_df=2, sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(vec.fit_transform(x[rows]), y[rows])
        return vec, clf

    aucs = []
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups):
        if keys is not None:
            told = np.unique(keys[test])
            train = train[~np.isin(keys[train], told[told != ""])]
        vec, clf = fit(train)
        aucs.append(roc_auc_score(y[test], clf.predict_proba(vec.transform(x[test]))[:, 1]))
    vec, clf = fit(np.arange(len(x)))
    names, coef = vec.get_feature_names_out(), clf.coef_[0]
    order = np.argsort(coef)
    return {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "rows_each": n,
            "a": list(names[order[::-1][:top]]), "b": list(names[order[:top]])}


def measure(real: pd.DataFrame, sim: pd.DataFrame, folds: int = 5, seed: int = 0, max_rows: int = 20000,
            masked: bool = False, log=lambda msg: None) -> tuple[pd.DataFrame, dict]:
    """The three comparisons by event group (real_texts, sim_texts):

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
    real ones written so too). Returns a table of AUCs (and their sd over folds) by group, and
    the word sequences that most tell each side apart, by (group, comparison)."""
    def texts(frame, cols):
        out = frame.copy()
        if masked:
            for c in cols:
                out[c] = [mask(t, o, e) for t, o, e in zip(frame[c], frame["offence"], frame["defence"])]
        return out

    real = texts(real, [c for c in ("official", "full", "log") if c in real])
    sim = texts(sim, [c for c in ("full", "log") if c in sim])
    rows, words = [], {}
    full = "full" in sim
    for group, events in GROUPS.items():
        r, s = real[real["event"].isin(events)], sim[sim["event"].isin(events)]
        row = {"group": group, "real": len(r), "sim": len(s)}
        fold = s["game"].astype(str).str.split("#").str[0]          # the real game it replays
        keys = (r["key"], s["key"]) if "key" in r and "key" in s else (None, None)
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
    return pd.DataFrame(rows).set_index("group"), words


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
