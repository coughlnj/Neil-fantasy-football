"""Simulated games as nflverse play-by-play files (phase 5 step 5).

nflverse publishes each season's play-by-play with one row per play: the official description
(`desc`) and the numbers behind it. `pbp_rows` writes simulated games the same way: each event's
description (describe.sim_texts) and every column realdata.events_from_pbp reads
(realdata.COLUMNS), with the rows the files have besides plays ("GAME", "END QUARTER n" and
"END GAME"). `write_files` saves them under nflverse's file names (play_by_play_<season>.csv.gz),
so whatever reads real games reads simulated ones: realdata.read_pbp and events_from_pbp give a
simulated game's event log again (`round_trip` counts how much of it).

The columns hold what the log holds, as nflverse holds it:
- `yards_gained` is the play's own yards (the log's `own_yards`): nflverse leaves a flag after
  the play out of them (they are its `penalty_yards`), where the log's `yards` run to the next
  snap; a two-point try that succeeds gains 2;
- kickoffs, tries, flags before tries and timeouts have no down and 0 to go (the log gives a
  try and a flag before one down 0); a timeout has no side with the ball, score or yard line
  (events_from_pbp takes them from the next snap), and a kickoff's yard line is where it was
  kicked from; in overtime the game's seconds are the period's;
- a flag's yards are counted against `penalty_team`: the side they go against;
- `touchdown` is any touchdown on the play and `td_team` whose it was; `return_touchdown` one
  scored on a return (a kickoff's, a punt's, an interception's or a fumble's);
- interceptions are INTERCEPTION, sacks SACK, runs, scrambles and kneels RUSH, spikes PASS (as
  `play_type_nfl` has them), and a spike is an incomplete pass.

Where the log holds nothing, the file holds what the text tells, as real files do: a kickoff's
spot and length, a punt's length and touchback, the kind of each flag (`penalty_type`) and the
team and yards of one on a kick, a kick blocked, a two-point try's play, a snap aborted, and a
challenge lost: `timeout` and `timeout_team` on the play, as on a real one. The log doesn't
count those timeouts (the engine plays no challenges: the known gaps), so the timeouts left
read back one fewer after a lost challenge. An extra point's length is 18 yards past its spot,
as nflverse has it.

Each game's betting lines and head coaches are those of the real game it replays (its id before
"#") in `games` (realdata.games_table)."""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from . import describe as D
from .log import SCRIMMAGE
from .realdata import COLUMNS, events_from_pbp, read_pbp

# Each event's play_type and play_type_nfl.
TYPES = {"kickoff": ("kickoff", "KICK_OFF"), "pass": ("pass", "PASS"), "sack": ("pass", "SACK"),
         "scramble": ("run", "RUSH"), "run": ("run", "RUSH"), "kneel": ("qb_kneel", "RUSH"),
         "spike": ("qb_spike", "PASS"), "punt": ("punt", "PUNT"), "field_goal": ("field_goal", "FIELD_GOAL"),
         "extra_point": ("extra_point", "XP_KICK"), "two_point": ("pass", "PAT2"), "penalty": ("no_play", "PENALTY"),
         "timeout": ("no_play", "TIMEOUT"), "other": ("no_play", "UNSPECIFIED")}
GAME_TYPES = {"game_start": "GAME_START", "end_quarter": "END_QUARTER", "game_end": "END_GAME"}
NO_DOWN = ("kickoff", "extra_point", "two_point", "timeout")
KICKS = ("kickoff", "punt", "field_goal", "extra_point", "two_point")
XP_BEYOND = 18                  # an extra point's length past its spot, as nflverse has it

KICKED = re.compile(rf"kicks (?:onside )?(?:(?P<dist>-?\d+) yards? )?from (?P<at>{D.SPOT})")
PUNTED = re.compile(r"punts (-?\d+) yards?")
FLAGGED = re.compile(r"(?:PENALTY|Penalty) on (?P<team>[A-Z]{2,3})(?:-[^,]+)?, (?:(?!\d+ yards?,)(?P<kind>[^,]+), )?"
                     r"(?:(?P<y>\d+) yards?, enforced)?")
YARDS_NOTE = re.compile(r" \(\d+ Yards\)$")   # "Face Mask (15 Yards)": nflverse's kind is "Face Mask"
CHALLENGE_LOST = re.compile(r"(?P<team>[A-Z][A-Za-z ]+?) challenged the [A-Za-z ]+ ruling, and the play was Upheld\. "
                            r"The ruling on the field stands\. \(Timeout #\d\.\)")


def _game_parts(game: pd.Series) -> pd.DataFrame:
    """Season, week, away and home team from simulated game ids ('<season>_<week>_<away>_<home>#<rep>')."""
    parts = game.astype(str).str.split("#").str[0].str.split("_", expand=True).reindex(columns=range(4))
    return pd.DataFrame({"season": pd.to_numeric(parts[0], errors="coerce"),
                         "week": pd.to_numeric(parts[1], errors="coerce"), "away": parts[2], "home": parts[3]})


def _first_flag(text: str) -> tuple:
    """The team, yards and kind of the flag a text tells first (an accepted one before any
    other; 0 yards for one declined, offset or placed), or (None, nan, None). The kind is
    nflverse's `penalty_type` (2021-26: on 99.99% of real flags)."""
    found = list(FLAGGED.finditer(text)) if isinstance(text, str) else []
    if not found:
        return None, np.nan, None
    m = next((f for f in found if f["y"]), found[0])
    return m["team"], float(m["y"]) if m["y"] else 0.0, YARDS_NOTE.sub("", m["kind"]) if m["kind"] else None


def pbp_rows(log: pd.DataFrame, texts: pd.DataFrame | None = None, games: pd.DataFrame | None = None,
             column: str | None = None) -> pd.DataFrame:
    """Simulated games as nflverse play-by-play rows (realdata.COLUMNS), in order: each
    event's row and each game's own rows. `texts` are the log's descriptions with the game
    rows (describe.sim_texts of the same log; written from the log alone if None), `column`
    the one to use ('full' where there is one), and `games` a games table (realdata.games_table)
    with each real game's lines and head coaches."""
    log = log.reset_index(drop=True)
    if texts is None:
        texts = D.sim_texts(log)
    column = column or ("full" if "full" in texts else "log")
    t = texts.reset_index(drop=True)
    kind = t["event"].to_numpy(object)
    own = np.isin(kind, D.GAME_ROWS)
    n, rows = len(log), len(t)
    if int((~own).sum()) != n:
        raise ValueError(f"{int((~own).sum())} texts for {n} events")
    seen = np.cumsum(~own)
    # Each row's event: its own; for "GAME" the game's first, for the others the event before.
    at = np.clip(np.where(kind == "game_start", seen, seen - 1), 0, max(n - 1, 0))
    L = log.iloc[at].reset_index(drop=True)
    desc = t[column].where(t[column].notna(), "").astype(str).to_numpy(object)
    if (L["game"].astype(str).to_numpy()[~own] != t["game"].astype(str).to_numpy()[~own]).any():
        raise ValueError("the texts' games aren't the log's")

    def num(c, fill=np.nan):
        return L[c].to_numpy(float) if c in L else np.full(rows, fill)

    event = np.where(own, None, L["event"].to_numpy(object))
    is_ = {e: (event == e) for e in TYPES}
    game = L["game"].astype(str)
    parts = _game_parts(game)
    off, de = D.sim_teams(L)
    off, de = off.astype(object), de.astype(object)
    qtr, clock = num("qtr"), num("clock")
    yl = num("yl")
    text = pd.Series(desc)

    # The kickoff's spot and length, a punt's length, and an extra point's.
    kicked = text.str.extract(KICKED)
    kick_from = np.array([D.yl_of(s, o, d) if isinstance(s, str) else np.nan
                          for s, o, d in zip(kicked["at"], off, de)])
    kick_from = np.where(np.isfinite(kick_from), kick_from, 35.0)
    distance = np.select([is_["field_goal"], is_["kickoff"], is_["punt"], is_["extra_point"]],
                         [num("kick_distance"), pd.to_numeric(kicked["dist"], errors="coerce").to_numpy(float),
                          pd.to_numeric(text.str.extract(PUNTED)[0], errors="coerce").to_numpy(float),
                          yl + XP_BEYOND], np.nan)

    # Flags: from the log's yards (+ helps the offence), and on a kick (where the log holds none)
    # or one that moved nothing from the text.
    flagged = (num("penalty", 0) == 1) & ~own
    pen = num("pen_yards", 0)
    from_text = flagged & (np.isin(event, KICKS) | (pen == 0))
    told = [_first_flag(s) if f else (None, np.nan, None) for s, f in zip(desc, flagged)]
    told_team = np.array([x[0] for x in told], dtype=object)
    pen_kind = np.array([x[2] for x in told], dtype=object)
    pen_team = np.where(pen > 0, de, np.where(pen < 0, off, None)).astype(object)
    pen_team = np.where(from_text, told_team, pen_team)
    pen_size = np.where(np.isin(event, KICKS) & flagged, np.array([x[1] for x in told]), np.abs(pen))
    pen_team = np.where(flagged, pen_team, None)
    pen_size = np.where(flagged, pen_size, np.nan)

    # A challenge lost: a timeout charged on the play, to the team that challenged.
    lost = text.str.extract(CHALLENGE_LOST)["team"].map(D.TEAM_CODES).to_numpy(object)
    lost = np.where(own | is_["timeout"], None, lost)
    by_off = num("by_off") == 1
    timeout_team = np.where(is_["timeout"], np.where(by_off, off, de), lost).astype(object)

    blocked = text.str.contains("BLOCKED", regex=False).to_numpy()
    complete, pick = num("complete", 0), num("interception", 0)
    scored, house = num("touchdown", 0) == 1, num("def_td", 0) == 1
    good_xp, good_two = num("xp_good", 0) == 1, num("two_pt_good", 0) == 1
    two_pass = is_["two_point"] & ~text.str.contains(r" (?:rushes|scrambles)\b").to_numpy()
    own_yards = num("own_yards")
    gained = np.where(np.isin(event, SCRIMMAGE), np.where(np.isfinite(own_yards), own_yards, num("yards", 0)),
                      np.where(is_["two_point"], 2.0 * good_two, 0.0))
    play_type = np.array([TYPES[e][0] if e is not None else None for e in event], dtype=object)
    play_type = np.where(is_["two_point"] & ~two_pass, "run", play_type)
    play_type_nfl = np.array([TYPES[e][1] if e is not None else GAME_TYPES[k] for e, k in zip(event, kind)],
                             dtype=object)
    play_type_nfl = np.where(is_["pass"] & (pick == 1), "INTERCEPTION", play_type_nfl)
    halftime = (kind == "end_quarter") & np.isin(qtr, [2, 4])
    no_team = is_["timeout"] | (kind == "game_start") | halftime

    out = pd.DataFrame({
        "game_id": game.to_numpy(object),
        "play_id": t.groupby(game.to_numpy()).cumcount().to_numpy() + 1,
        "season": parts["season"].fillna(L["season"] if "season" in L else np.nan).to_numpy(float),
        "week": parts["week"].fillna(L["week"] if "week" in L else np.nan).to_numpy(float),
        "season_type": L["season_type"].to_numpy(object) if "season_type" in L else "REG",
        "home_team": parts["home"].to_numpy(object), "away_team": parts["away"].to_numpy(object),
        "posteam": np.where(no_team, None, off), "defteam": np.where(no_team, None, de),
        "qtr": qtr,
        "quarter_seconds_remaining": clock, "half_seconds_remaining": num("half_sec"),
        "game_seconds_remaining": np.where(qtr <= 4, num("game_sec"), clock),
        "down": np.where(np.isin(event, NO_DOWN) | own | (num("down") == 0), np.nan, num("down")),
        "ydstogo": np.where(np.isin(event, NO_DOWN) | own, 0.0, num("togo")),
        "yardline_100": np.select([is_["kickoff"], is_["timeout"] | own], [kick_from, np.nan], yl),
        "play_type": play_type, "play_type_nfl": play_type_nfl,
        "yards_gained": gained,
        "complete_pass": np.where(is_["pass"], complete, 0.0),
        "incomplete_pass": ((is_["pass"] & (complete == 0) & (pick == 0)) | is_["spike"]).astype(float),
        "interception": pick, "fumble_lost": num("fumble_lost", 0),
        "touchdown": (scored | house).astype(float),
        "td_team": np.where(scored, off, np.where(house, de, None)),
        "safety": num("safety", 0), "out_of_bounds": num("oob", 0), "first_down": num("first_down", 0),
        "penalty": flagged.astype(float), "penalty_team": pen_team, "penalty_yards": pen_size, "penalty_type": pen_kind,
        "field_goal_result": np.where(is_["field_goal"], np.where(num("fg_made", 0) == 1, "made",
                                                                  np.where(blocked, "blocked", "missed")), None),
        "kick_distance": distance,
        "extra_point_result": np.where(is_["extra_point"], np.where(good_xp, "good",
                                                                    np.where(blocked, "blocked", "failed")), None),
        "two_point_conv_result": np.where(is_["two_point"], np.where(good_two, "success", "failure"), None),
        "two_point_attempt": is_["two_point"].astype(float),
        "qb_spike": is_["spike"].astype(float), "qb_kneel": is_["kneel"].astype(float),
        "qb_scramble": is_["scramble"].astype(float), "sack": is_["sack"].astype(float),
        "no_huddle": num("no_huddle", 0), "shotgun": num("shotgun", 0),
        "timeout_team": timeout_team,
        "posteam_score": np.where(no_team, np.nan, num("off_score")),
        "defteam_score": np.where(no_team, np.nan, num("def_score")),
        "spread_line": np.nan, "total_line": np.nan,
        "air_yards": num("air_yards"),
        "pass_attempt": (is_["pass"] | is_["sack"] | is_["spike"] | (is_["two_point"] & two_pass)).astype(float),
        "rush_attempt": (is_["run"] | is_["scramble"] | is_["kneel"] | (is_["two_point"] & ~two_pass)).astype(float),
        "return_touchdown": ((is_["kickoff"] & scored) | house).astype(float),
        "touchback": np.where(is_["punt"], text.str.contains("Touchback", regex=False).to_numpy().astype(float),
                              num("touchback", 0)),
        "desc": desc,
        "aborted_play": text.str.contains("(Aborted)", regex=False).to_numpy().astype(int),
        "timeout": pd.notna(timeout_team).astype(float),
        "home_coach": None, "away_coach": None,
        "receiver_player_id": np.where(is_["pass"] | is_["two_point"], L["receiver"].to_numpy(object)
                                       if "receiver" in L else None, None),
    })

    # The game's own rows: "GAME" before its first event, "END QUARTER n" at 0:00 of quarter n
    # (with the side that keeps the ball into the next, as nflverse has it; none at the half),
    # "END GAME" with the final score.
    start, ends, last = kind == "game_start", kind == "end_quarter", kind == "game_end"
    out.loc[start, ["qtr", "quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining"]] = \
        [1.0, 900.0, 1800.0, 3600.0]
    q = qtr[ends]
    out.loc[ends, "quarter_seconds_remaining"] = 0.0
    out.loc[ends, "half_seconds_remaining"] = np.where(np.isin(q, [1, 3]), 900.0, 0.0)
    out.loc[ends, "game_seconds_remaining"] = np.clip(900.0 * (4 - q), 0, None)
    following = np.clip(seen, 0, max(n - 1, 0))     # the event after a quarter's end
    nxt = log.iloc[following[ends]].reset_index(drop=True)
    carry = np.isin(q, [1, 3])
    for c, v in (("posteam_score", "off_score"), ("defteam_score", "def_score")):
        out.loc[ends, c] = np.where(carry, nxt[v].to_numpy(float), np.nan)
    nxt_off, nxt_de = D.sim_teams(nxt)
    out.loc[ends, "posteam"] = np.where(carry, nxt_off, None)
    out.loc[ends, "defteam"] = np.where(carry, nxt_de, None)
    final_off, final_def = _final_score(L.loc[last])
    out.loc[last, ["quarter_seconds_remaining", "half_seconds_remaining", "game_seconds_remaining"]] = [0.0, 0.0, 0.0]
    out.loc[last, "posteam_score"], out.loc[last, "defteam_score"] = final_off, final_def
    for c in ("yards_gained", "complete_pass", "incomplete_pass", "interception", "fumble_lost", "touchdown", "safety",
              "first_down", "penalty", "two_point_attempt", "qb_spike", "qb_kneel", "qb_scramble", "sack",
              "pass_attempt", "rush_attempt", "return_touchdown", "timeout", "air_yards"):
        out.loc[own, c] = np.nan
    for c in ("out_of_bounds", "no_huddle", "shotgun", "touchback", "aborted_play"):
        out.loc[own, c] = 0

    if games is not None and len(games):
        g = games.drop_duplicates("game").set_index("game")
        real = game.str.split("#").str[0]
        for c in ("spread_line", "total_line", "home_coach", "away_coach"):
            if c in g:
                out[c] = real.map(g[c]).to_numpy(object if c.endswith("coach") else float)
    return out[COLUMNS]


def _final_score(last: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The score of the side with the ball at a game's last event, and of the other side, after it."""
    def col(c):
        return last[c].to_numpy(float) if c in last else np.zeros(len(last))
    event = last["event"].to_numpy(object)
    off_pts = (6 * col("touchdown") + 3 * ((event == "field_goal") & (col("fg_made") == 1))
               + ((event == "extra_point") & (col("xp_good") == 1))
               + 2 * ((event == "two_point") & (col("two_pt_good") == 1)))
    def_pts = 6 * col("def_td") + 2 * col("safety")
    return col("off_score") + off_pts, col("def_score") + def_pts


def write_files(rows: pd.DataFrame, directory: str) -> list[str]:
    """Save play-by-play rows as nflverse names its files, one a season
    (play_by_play_<season>.csv.gz), for realdata.read_pbp. Returns the paths."""
    os.makedirs(directory, exist_ok=True)
    paths = []
    for season, part in rows.groupby("season", sort=True):
        path = os.path.join(directory, f"play_by_play_{int(season)}.csv.gz")
        part.to_csv(path, index=False)
        paths.append(path)
    return paths


def read_back(directory: str, seasons=None) -> pd.DataFrame:
    """The event log of the games in a folder of play-by-play files, as real games are read
    (realdata.read_pbp and events_from_pbp)."""
    return events_from_pbp(read_pbp(directory, seasons))


# The cells of a log column the engine leaves unset, by event: a kickoff's down, distance and spot
# are the last play's and a try's down is 0, where the file has nflverse's; kicks' flag yards and
# lengths, a punt's touchback and a try's yards are the text's or nflverse's (see above).
UNSET = {"down": ("kickoff", "extra_point", "two_point"), "togo": ("kickoff",), "yl": ("kickoff",),
         "yards": ("two_point",), "pen_yards": KICKS, "kick_distance": ("kickoff", "punt", "extra_point"),
         "touchback": ("punt",)}
# Columns events_from_pbp makes that the engine's log doesn't have, from what it has instead.
DERIVED = ("offence", "defence", "season", "week", "target")


def round_trip(log: pd.DataFrame, read: pd.DataFrame) -> pd.DataFrame:
    """How much of simulated games' event log their play-by-play files give back (`read`:
    read_back of the files `pbp_rows` wrote): for each column, the cells compared (each game's
    events matched in order; those the engine leaves unset left out: UNSET), how many come back
    the same and the events where they don't. `yards` is compared with the play's own yards
    (the log's `own_yards`, as nflverse counts them) where the log has them; offence and defence
    with the game's id and the side with the ball, and `target` with a pass's receiver."""
    a = log.reset_index(drop=True).copy()
    a["seq"] = a.groupby("game").cumcount()
    a["down"] = a["down"].where(a["down"] != 0)          # a flag before a try: none in the file
    b = read.copy()
    b["seq"] = b.groupby("game").cumcount()
    off, de = D.sim_teams(a)
    parts = _game_parts(a["game"])
    a = a.assign(offence=off, defence=de, season=parts["season"].fillna(a["season"] if "season" in a else np.nan),
                 week=parts["week"],
                 target=((a["event"] == "pass") & a["receiver"].notna()).astype(int) if "receiver" in a else np.nan)
    if "own_yards" in a:
        a["yards"] = a["own_yards"].where(a["own_yards"].notna(), a["yards"])
    m = a.merge(b, on=["game", "seq"], how="outer", suffixes=("", "_read"), indicator=True)
    rows = {"events": {"cells": len(m), "same": int((m["_merge"] == "both").sum()),
                       "differ where": dict(m.loc[m["_merge"] != "both", "_merge"].astype(str).value_counts())}}
    m = m[m["_merge"] == "both"]
    for c in [c for c in b.columns if c in a.columns and c not in ("game", "seq")]:
        x, y = m[c], m[f"{c}_read"]
        keep = ~m["event"].isin(UNSET.get(c, ()))
        x, y, ev = x[keep], y[keep], m.loc[keep, "event"]
        try:
            same = np.isclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True)
        except (TypeError, ValueError):
            same = ((x.astype(object) == y.astype(object)) | (x.isna() & y.isna())).to_numpy()
        rows[c] = {"cells": int(keep.sum()), "same": int(same.sum()),
                   "differ where": dict(ev[~same].value_counts().head(4))}
    out = pd.DataFrame(rows).T
    out["share"] = out["same"].astype(float) / out["cells"].astype(float).clip(lower=1)
    return out[["cells", "same", "share", "differ where"]]
