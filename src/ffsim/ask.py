"""Ask the simulator a question about lineup construction.

Each construction ("Joe Burrow with one pass catcher", "...with two", "with a bring-back",
"without Ja'Marr Chase") gets a few hundred lineups built the same way apart from that one
difference: drawn around projected ownership, each the highest-projected of several draws,
inside the salary rules, and then kept only if they meet the construction exactly. Every
lineup is graded against the same simulated slates and the same opponent fields, so the
constructions are compared like for like.

A construction is written as key=value pairs:

    qb=Joe Burrow          the quarterback
    stack=2                exactly this many of his own receivers and tight ends
    bringback=yes          at least one pass catcher from the opposing team (no: none)
    with=Ja'Marr Chase, Chase Brown     players every lineup must have
    without=Tee Higgins    players no lineup may have
    label=Burrow double    a name for the table
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .field import LineupSampler, target_ownership
from .ids import normalise

KEYS = ("qb", "stack", "bringback", "with", "without", "label")


def parse(spec: str) -> dict:
    """'qb=Joe Burrow stack=2 bringback=yes' -> {'qb': 'Joe Burrow', 'stack': 2, 'bringback': True}."""
    found = re.findall(r"(\w+)\s*=\s*(.*?)(?=\s+\w+\s*=|$)", spec.strip())
    if not found:
        raise ValueError(f"'{spec}': expected key=value pairs, e.g. 'qb=Joe Burrow stack=2'")
    out: dict = {}
    for key, value in found:
        key, value = key.lower(), value.strip()
        if key not in KEYS:
            raise ValueError(f"'{spec}': unknown key '{key}' (use {', '.join(KEYS)})")
        if key == "stack":
            out[key] = int(value)
        elif key == "bringback":
            if value.lower() not in ("yes", "no", "y", "n", "true", "false"):
                raise ValueError(f"'{spec}': bringback must be yes or no")
            out[key] = value.lower() in ("yes", "y", "true")
        elif key in ("with", "without"):
            out[key] = [v.strip() for v in value.split(",") if v.strip()]
        else:
            out[key] = value
    return out


def describe(spec: dict) -> str:
    if spec.get("label"):
        return spec["label"]
    parts = [spec.get("qb", "any QB")]
    if "stack" in spec:
        parts.append({0: "no pass catcher"}.get(spec["stack"], f"{spec['stack']} pass catcher" + ("s" if spec["stack"] > 1 else "")))
    if "bringback" in spec:
        parts.append("bring-back" if spec["bringback"] else "no bring-back")
    if spec.get("with"):
        parts.append("with " + ", ".join(spec["with"]))
    if spec.get("without"):
        parts.append("without " + ", ".join(spec["without"]))
    return ", ".join(parts)


def find(players: pd.DataFrame, name: str) -> int:
    exact = np.flatnonzero(players["name"].str.strip().str.lower().to_numpy() == name.strip().lower())
    if len(exact) == 1:
        return int(exact[0])
    key = normalise(name)
    names = players["name"].map(normalise)
    hit = np.flatnonzero(names.to_numpy() == key)
    if len(hit) == 0:
        hit = np.flatnonzero(names.str.contains(re.escape(key)).to_numpy())
    if len(hit) != 1:
        options = ", ".join(players["name"].to_numpy()[hit][:5]) if len(hit) else "nobody"
        raise ValueError(f"'{name}' matches {options}; use the name as it appears in the projections")
    return int(hit[0])


def stack_classes(spec: dict, settings: dict) -> np.ndarray:
    """Shares of the five stack types (none, single, single + bring-back, double, double +
    bring-back) to draw from for this construction; unset parts follow the candidate mix."""
    mix, bb = settings["candidates"]["stack_mix"], settings["candidates"]["bringback_rate"]
    if spec.get("bringback") is True:
        bb = 1.0
    elif spec.get("bringback") is False:
        bb = 0.0
    none, single, double = mix["none"], mix["single"], mix["double"]
    if "stack" in spec:
        none, single, double = (1.0, 0.0, 0.0) if spec["stack"] == 0 else (0.0, 1.0, 0.0) if spec["stack"] == 1 else (0.0, 0.0, 1.0)
    if spec.get("bringback") is True:
        none = 0.0        # a bring-back needs a stack to bring back to
    classes = np.array([none, single * (1 - bb), single * bb, double * (1 - bb), double * bb])
    if classes.sum() == 0:
        raise ValueError(f"'{describe(spec)}': no stack type fits that construction")
    return classes / classes.sum()


def meets(lineups: np.ndarray, players: pd.DataFrame, spec: dict, qb: int | None, need: list[int], ban: list[int]) -> np.ndarray:
    """Which lineups meet the construction exactly."""
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))
    ok = np.ones(len(lineups), dtype=bool)
    if qb is not None:
        ok &= (lineups == qb).any(axis=1)
    for i in need:
        ok &= (lineups == i).any(axis=1)
    for i in ban:
        ok &= ~(lineups == i).any(axis=1)
    lp, lt, lo = pos[lineups], team[lineups], opp[lineups]
    is_qb = lp == "QB"
    q_team = np.where(is_qb, lt, "").max(axis=1)[:, None]
    q_opp = np.where(is_qb, lo, "").max(axis=1)[:, None]
    catcher = np.isin(lp, ["WR", "TE"])
    mates = (catcher & (lt == q_team)).sum(axis=1)
    bring = (catcher & (lt == q_opp)).any(axis=1)
    if "stack" in spec:
        ok &= mates == spec["stack"]
    if spec.get("bringback") is True:
        ok &= bring
    elif spec.get("bringback") is False:
        ok &= ~bring
    return ok


def build(players: pd.DataFrame, settings: dict, spec: dict, n: int, quality: float, rng: np.random.Generator,
          common: dict | None = None) -> np.ndarray:
    """Up to n distinct lineups (sorted player indices) that meet the construction."""
    spec = {**(common or {}), **spec, "with": (common or {}).get("with", []) + spec.get("with", []),
            "without": (common or {}).get("without", []) + spec.get("without", [])}
    qb = find(players, spec["qb"]) if spec.get("qb") else None
    if qb is not None and players["position"].iloc[qb] != "QB":
        raise ValueError(f"{spec['qb']} is not a quarterback")
    need = [find(players, n_) for n_ in spec["with"]]
    ban = [find(players, n_) for n_ in spec["without"]]
    cfg = settings["candidates"]
    sampler_cfg = {
        "min_salary": cfg["min_salary"], "stack_mix": cfg["stack_mix"], "bringback_rate": cfg["bringback_rate"],
        "flex_weight": cfg["flex_weight"], "dst_vs_qb_penalty": 1.0 if cfg["allow_dst_vs_qb"] else 0.0,
        # three of the quarterback's pass catchers are rare unless asked for
        "pairing": {"third_pass_catcher": 50.0 if spec.get("stack", 0) >= 3 else 1.0},
    }
    sampler = LineupSampler(players, settings, sampler_cfg)
    own = target_ownership(players, settings)
    logw = np.where(own > 0, np.log(np.where(own > 0, own, 1.0)), -np.inf)
    pos = players["position"].to_numpy()
    if qb is not None:
        logw[(pos == "QB") & (np.arange(len(players)) != qb)] = -np.inf
        logw[qb] = max(logw[qb], np.log(0.01))
    for i in need:
        logw[i] = max(logw[i], np.log(0.01)) + 30.0
    logw[ban] = -np.inf
    classes = stack_classes(spec, settings)
    value = players["mean"].to_numpy(float)
    tilted = sampler.salary_tilt(logw, rng, classes)
    kept: dict = {}
    for _ in range(12):
        drawn = sampler.sample(tilted, max(2 * n, 200), rng, classes, quality, value)
        for row in drawn[meets(drawn, players, spec, qb, need, ban)]:
            kept.setdefault(tuple(np.sort(row)), None)
        if len(kept) >= n:
            break
    return np.array(list(kept)[:n], dtype=int).reshape(-1, drawn.shape[1])


def compare(table: pd.DataFrame) -> pd.DataFrame:
    """Each construction's averages, with two standard errors on the averages. adj_roi_pct
    (the steadier ROI the weekly run ranks by, leaning on finish rates) is about three
    times as precise as the raw ROI, which a handful of simulated first places can swing."""
    def summary(g: pd.DataFrame) -> pd.Series:
        n = max(len(g), 2)
        se2 = lambda c: 2 * g[c].std(ddof=1) / np.sqrt(n)
        return pd.Series({
            "lineups": len(g), "adj_roi_pct": g["adj_roi_pct"].mean(), "adj_roi_2se": se2("adj_roi_pct"),
            "roi_pct": g["roi_pct"].mean(), "roi_2se": se2("roi_pct"),
            "top1_pct": g["top1_pct"].mean(), "top1_2se": se2("top1_pct"), "top01_pct": g["top01_pct"].mean(),
            "win_pct": g["win_pct"].mean(), "cash_pct": g["cash_pct"].mean(), "projection": g["projection"].mean(),
            "ownership": g["total_ownership_pct"].mean(), "salary": g["salary"].mean(),
        })
    order = list(dict.fromkeys(table["construction"]))
    return table.groupby("construction", sort=False).apply(summary).loc[order]


def verdict(summary: pd.DataFrame, base: str, other: str) -> str:
    """How `other` compares with `base`: clear when both the adjusted ROI and the top-1%
    rate differ by more than their combined two standard errors in the same direction."""
    d_roi = summary.loc[other, "adj_roi_pct"] - summary.loc[base, "adj_roi_pct"]
    e_roi = np.hypot(summary.loc[other, "adj_roi_2se"], summary.loc[base, "adj_roi_2se"])
    d_top = summary.loc[other, "top1_pct"] - summary.loc[base, "top1_pct"]
    e_top = np.hypot(summary.loc[other, "top1_2se"], summary.loc[base, "top1_2se"])
    up, down = d_roi > e_roi and d_top > e_top, d_roi < -e_roi and d_top < -e_top
    call = "clearly better" if up else "clearly worse" if down else (
        "better on ROI, not on top-1% finishes" if d_roi > e_roi else "worse on ROI, not on top-1% finishes" if d_roi < -e_roi
        else "too close to call")
    return (f"{other} against {base}: adjusted ROI {d_roi:+.1f} points (± {e_roi:.1f}), top-1% rate {d_top:+.2f} "
            f"points (± {e_top:.2f}): {call}.")
