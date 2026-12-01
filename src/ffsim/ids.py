"""Exact player identities: match the names on a slate (DraftKings, projections) to the
NFL's player IDs (gsis_id), which the play-by-play data and the other nflverse tables use.

Names are compared after removing punctuation and suffixes, against both a player's full
name and the name he goes by, within his team and position first; looser matches are only
taken when they point at exactly one player. Defences have no ID and are left out.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
TEAM_CODES = {"LA": "LAR", "WSH": "WAS", "JAC": "JAX"}     # spellings that differ between sources


def normalise(name: str) -> str:
    """Lower case, no punctuation, no suffix: 'Kenneth Walker III' -> 'kenneth walker',
    "Ja'Marr Chase" -> 'jamarr chase', 'D.J. Moore' -> 'dj moore'."""
    name = re.sub(r"[.'’`]", "", str(name).lower()).replace("-", " ")
    parts = [p for p in re.sub(r"[^a-z ]", " ", name).split() if p not in SUFFIXES]
    return " ".join(parts)


def match_players(slate: pd.DataFrame, roster: pd.DataFrame) -> pd.DataFrame:
    """For each slate row (name, position, team), the matching roster player. Returns a
    frame indexed like the slate with gsis_id (NaN when there is no safe match) and how it
    was matched. `roster` needs gsis_id, full_name, team and position, and optionally
    football_name and last_name (the name a player goes by)."""
    r = roster.dropna(subset=["gsis_id"]).copy()
    r["team"] = r["team"].replace(TEAM_CODES)
    r["position"] = r["position"].replace({"FB": "RB"})
    r = r.drop_duplicates("gsis_id", keep="last")
    keys = [r["full_name"].map(normalise)]
    if {"football_name", "last_name"} <= set(r.columns):
        keys.append((r["football_name"].fillna("") + " " + r["last_name"].fillna("")).map(normalise))
    names = pd.concat([r.assign(key=k) for k in keys], ignore_index=True).drop_duplicates(["gsis_id", "key"])
    names["last"] = names["key"].str.split().str[-1]

    def unique(frame: pd.DataFrame, by: list[str]) -> dict:
        counts = frame.groupby(by)["gsis_id"].nunique()
        frame = frame.set_index(by)
        good = counts[counts == 1].index
        return frame.loc[frame.index.isin(good), "gsis_id"].groupby(level=list(range(len(by)))).first().to_dict()

    full = unique(names, ["key", "team", "position"])
    team_last = unique(names, ["last", "team", "position"])
    anywhere = unique(names, ["key", "position"])
    out = []
    for name, pos, team in zip(slate["name"], slate["position"], slate["team"].replace(TEAM_CODES)):
        if pos == "DST":
            out.append((np.nan, "defence"))
            continue
        key = normalise(name)
        last = key.split()[-1] if key else ""
        for how, table, k in (("name and team", full, (key, team, pos)),
                              ("surname and team", team_last, (last, team, pos)),
                              ("name, other team", anywhere, (key, pos))):
            if k in table:
                out.append((table[k], how))
                break
        else:
            out.append((np.nan, "no match"))
    return pd.DataFrame(out, columns=["gsis_id", "matched_by"], index=slate.index)
