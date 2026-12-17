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
is left out. `mask` takes out names and team codes for the measure.

Spots are kept in the log's frame: yards from the goal line the side with the ball (at a
kickoff, the receiving side) is heading for, as the log's `yl` is.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

NAME = r"(?:\d{1,2}-)?[A-Z][a-z]{0,2}\.(?:St\. |Van |)[A-Z][A-Za-z'\-]*"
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
        moved = any(k in ("fumble", "lateral", "muff")
                    or (k == "flag" and f.get("how") == "enforced" and np.isfinite(f.get("at", np.nan)))
                    for k, f in d.get("after", []))
        parts.append(_snap(r, play, off, de, kind, event, moved))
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
    same = log["game"].eq(log["game"].shift(-1)).to_numpy()
    next_yl = np.where(same, log["yl"].shift(-1).to_numpy(float), np.nan)
    flipped = same & (log["home_off"].shift(-1).to_numpy(float) != col("home_off"))
    there = np.where(flipped, 100 - next_yl, next_yl)       # the next snap, in this event's frame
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


def _return(at: float, there: float, scored: bool) -> list:
    """A return after a turnover at `at` (this event's frame) to where the next snap is: run
    back toward the offence's own goal line, up the frame."""
    if scored:
        return [("carry", {"td": True, "yards": 100.0 - at, "has_yards": bool(np.isfinite(at))})]
    if not (np.isfinite(at) and np.isfinite(there)):
        return []
    return [("carry", {"yards": there - at, "end": there})]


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
COMPARISONS = {"A": ("official", "full"), "B": ("log", "log"), "C": ("official", "log")}


def sim_teams(log: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each simulated event's offence and defence, from its game's id
    ('<season>_<week>_<away>_<home>#<rep>') and which side had the ball."""
    parts = log["game"].astype(str).str.split("#").str[0].str.split("_")
    away, home = parts.str[2].to_numpy(), parts.str[3].to_numpy()
    at_home = log["home_off"].to_numpy() == 1
    return np.where(at_home, home, away), np.where(at_home, away, home)


def real_texts(log: pd.DataFrame) -> pd.DataFrame:
    """Real events (a log with `offence`, `defence` and the official `desc`) as text, names and
    teams masked: the official description, the writer's from the log and the details the
    description holds ('full'), and the writer's from the log alone ('log')."""
    log = log[log["offence"].notna() & log["defence"].notna()].reset_index(drop=True)
    off, de = log["offence"].to_numpy(), log["defence"].to_numpy()
    full = write(log, [parse(s, o, e) for s, o, e in zip(log["desc"], off, de)], off, de)
    alone = write(log, log_details(log), off, de)
    official = [mask(s if isinstance(s, str) else "", o, e) for s, o, e in zip(log["desc"], off, de)]
    return pd.DataFrame({"game": log["game"], "event": log["event"], "official": official,
                         "full": [mask(s, o, e) for s, o, e in zip(full, off, de)],
                         "log": [mask(s, o, e) for s, o, e in zip(alone, off, de)]})


def sim_texts(log: pd.DataFrame) -> pd.DataFrame:
    """Simulated events as the writer has them from their log alone, names and teams masked."""
    log = log.reset_index(drop=True)
    off, de = sim_teams(log)
    alone = write(log, log_details(log), off, de)
    return pd.DataFrame({"game": log["game"], "event": log["event"],
                         "log": [mask(s, o, e) for s, o, e in zip(alone, off, de)]})


def text_test(a, b, groups_a, groups_b, folds: int = 5, seed: int = 0, max_rows: int = 20000, paired: bool = False,
              top: int = 5) -> dict:
    """Train a text classifier to tell texts `a` from texts `b`: logistic regression on words
    and their pairs and triples (tf-idf), every game's texts in one fold. Returns the
    cross-validated AUC (0.5: can't tell), its sd over folds, the rows on each side, and the
    word sequences that most point to each side. With `paired`, a[i] and b[i] describe the
    same event and are drawn together."""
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

    def fit(rows):
        vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), lowercase=False, min_df=2, sublinear_tf=True)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(vec.fit_transform(x[rows]), y[rows])
        return vec, clf

    aucs = []
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups):
        vec, clf = fit(train)
        aucs.append(roc_auc_score(y[test], clf.predict_proba(vec.transform(x[test]))[:, 1]))
    vec, clf = fit(np.arange(len(x)))
    names, coef = vec.get_feature_names_out(), clf.coef_[0]
    order = np.argsort(coef)
    return {"auc": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "rows_each": n,
            "a": list(names[order[::-1][:top]]), "b": list(names[order[:top]])}


def measure(real: pd.DataFrame, sim: pd.DataFrame, folds: int = 5, seed: int = 0, max_rows: int = 20000,
            log=lambda msg: None) -> tuple[pd.DataFrame, dict]:
    """The three comparisons by event group (real_texts, sim_texts):

    - A: official descriptions against the writer's text of the same real events, from their
      log and their details: what the writer misses;
    - B: the writer's text of real events against its text of simulated ones, both from
      their logs alone: what the engine misses, as the text shows it;
    - C: official descriptions against the writer's text of simulated events: both together.

    Returns a table of AUCs (and their sd over folds) by group, and the word sequences that
    most tell each side apart, by (group, comparison)."""
    rows, words = [], {}
    for group, events in GROUPS.items():
        r, s = real[real["event"].isin(events)], sim[sim["event"].isin(events)]
        row = {"group": group, "real": len(r), "sim": len(s)}
        for name, (left, right) in COMPARISONS.items():
            if name == "A":
                out = text_test(r[left], r[right], r["game"], r["game"], folds, seed, max_rows, paired=True)
            else:
                b = s if right in s else r
                out = text_test(r[left], b[right], "real:" + r["game"].astype(str), "sim:" + b["game"].astype(str),
                                folds, seed, max_rows)
            row[name], row[f"{name}_sd"] = out["auc"], out["auc_sd"]
            words[(group, name)] = (out["a"], out["b"])
        rows.append(row)
        log(f"{group}: A {row['A']:.3f}, B {row['B']:.3f}, C {row['C']:.3f}")
    return pd.DataFrame(rows).set_index("group"), words
