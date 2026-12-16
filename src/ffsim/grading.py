"""Grade lineups against a sampled opponent field, and compare lineup sets fairly.

A grade depends on the opponent field it is measured against, and every grading without a
seed samples a field of its own: grading the same 150 lineups twice moved their average by
up to 16 points on the 13 December 2026 slate. So sets are compared by grading them together,
on each simulator's slates against one field from one seed (`compare_sets`): every set then
meets the same opponents on the same slates, with prizes calibrated and adjusted ROIs fitted
once for all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contest import Contest
from .draftkings import LINEUP_SLOTS
from .field import FieldScenarios, sample_field
from .roi import adjust_roi, calibrate, calibration_factor, calibration_lineups, describe_lineups, evaluate
from .simulate import load_simulation

# The roster slots of a portfolio or graded file (roi.describe_lineups), in DraftKings' upload order.
SLOT_COLUMNS = ["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]


@dataclass
class Graded:
    """What grade_lineups finds. `table` is what 'ffsim grade' writes: each lineup by slot,
    with its adjusted ROI and its finish rates; `results` the unrounded ROI and finish rates;
    `payouts` each lineup's prize in every slate; `factor` the calibration every prize was
    divided by (roi.calibration_factor)."""

    table: pd.DataFrame
    results: pd.DataFrame
    payouts: np.ndarray
    factor: float


def grade_lineups(lineups: np.ndarray, players: pd.DataFrame, scores: np.ndarray, contest: Contest, settings: dict,
                  field_size: int, seed: int | None = None, cache_dir: str | None = None, log=print) -> Graded:
    """Grade lineups (rows of player numbers) on the simulated slates `scores` against
    opponent fields of `field_size` lineups, one for each version of the field's ownership,
    the slates shared out between them. Prizes are calibrated so that a typical opponent
    lineup averages the rake. Lineups graded together meet the same opponents on the same
    slates, and their adjusted ROIs come from one fit (roi.adjust_roi). With a seed the
    fields are the same for every grading of the same players, and with `cache_dir` they
    are kept on disk for the next one."""
    lineups = np.asarray(lineups)
    pending = FieldScenarios(players, settings, field_size, seed, cache_dir=cache_dir, calibration=True)
    try:
        _, realised = sample_field(players, settings, field_size, seed)
        log(f"Grading {len(lineups):,} lineups against {field_size:,} opponent lineups over "
            f"{scores.shape[1]:,} simulated slates...")
        graders = pending.fields()
    except BaseException:
        pending.cancel()
        raise
    if len(graders) > 1:
        log(f"The slates are shared between {len(graders)} versions of the field's ownership.")
    calib = calibration_lineups(players, settings, graders, seed)
    graded, payouts = evaluate(lineups if calib is None else np.vstack([lineups, calib]), graders, scores, contest,
                               keep_payouts=True)
    factor = calibration_factor(None if calib is None else graded.iloc[len(lineups):], contest)
    results = calibrate(graded.iloc[: len(lineups)].reset_index(drop=True), factor)
    table = describe_lineups(lineups, players, realised)
    table["adj_roi_pct"] = adjust_roi(results, table[["projection", "total_ownership_pct"]]).round(2)
    table = pd.concat([table, results.round(3)], axis=1)
    return Graded(table, results, payouts[: len(lineups)] / factor, factor)


def portfolio_lineups(path: str, players: pd.DataFrame) -> np.ndarray:
    """A portfolio file (a portfolio.csv or a graded file: players as "Name (TEAM)" in the
    slots QB to DST) as rows of player numbers into `players`, in the file's order."""
    picked = pd.read_csv(path)
    labels = (players["name"] + " (" + players["team"] + ")").tolist()
    number = {label: i for i, label in enumerate(labels)}
    missing = sorted({str(v) for v in picked[SLOT_COLUMNS].to_numpy().ravel() if v not in number})
    if missing:
        raise SystemExit(f"{path}: not in the simulation: {', '.join(missing[:8])}")
    if len(number) < len(labels):
        twice = sorted({label for label in labels if labels.count(label) > 1})
        raise SystemExit(f"Two players on this slate share a name and team, so {path} is ambiguous: {', '.join(twice)}")
    return np.array([sorted(number[v] for v in row) for row in picked[SLOT_COLUMNS].to_numpy()])


@dataclass
class Comparison:
    """What compare_sets finds. `table`: each set's mean adjusted ROI (%) on each
    simulator's slates, one row per set, and their average across the simulators.
    `graded[(set, simulator)]`: the set's graded table on that simulator, in the set's own
    order. `factors[simulator]`: the calibration on that simulator's slates.
    `players[simulator]`: that simulator's player table."""

    table: pd.DataFrame
    graded: dict
    factors: dict
    players: dict

    def lineup_grades(self, name: str) -> pd.DataFrame:
        """Each lineup of a set (in its order): its adjusted ROI on each simulator, and their average."""
        out = pd.DataFrame({sim: self.graded[(name, sim)]["adj_roi_pct"].to_numpy() for sim in self.table.columns
                            if sim != "average"})
        out["average"] = out.mean(axis=1)
        return out


def compare_sets(sets: dict, simulations: dict, contest: Contest, settings: dict, field_size: int, seed: int | None,
                 cache_dir: str | None = None, log=print) -> Comparison:
    """Grade every set (name -> portfolio file) on every simulator's slates (name ->
    simulation.npz), all the sets together on each, against opponent fields from one seed.
    On each simulator every set meets the same field on the same slates; simulators with
    the same players (the default and hybrid ones simulate the same projections) share the
    same field too."""
    graded, factors, tables = {}, {}, {}
    for sim, path in simulations.items():
        players, scores = load_simulation(path)
        tables[sim] = players
        parts = {name: portfolio_lineups(file, players) for name, file in sets.items()}
        sizes = " and ".join(f"the {name} set ({len(rows)} lineups)" for name, rows in parts.items())
        log(f"\n{sim}: grading {sizes}")
        result = grade_lineups(np.vstack(list(parts.values())), players, scores, contest, settings, field_size, seed,
                               cache_dir, log)
        factors[sim] = result.factor
        start = 0
        for name, rows in parts.items():
            graded[(name, sim)] = result.table.iloc[start:start + len(rows)].reset_index(drop=True)
            start += len(rows)
    table = pd.DataFrame({sim: [graded[(name, sim)]["adj_roi_pct"].mean() for name in sets] for sim in simulations},
                         index=list(sets))
    table["average"] = table.mean(axis=1)
    return Comparison(table, graded, factors, tables)


def rank_set(comparison: Comparison, name: str) -> pd.DataFrame:
    """A set's lineups ranked by their average adjusted ROI across the simulators, best
    first: the nine players in DraftKings' upload order (QB, RB, RB, WR, WR, WR, TE, FLEX,
    DST) as DraftKings IDs when the slate has them, else as "Name (TEAM)"; each simulator's
    adjusted ROI; the average; the lineup's row in its portfolio file (from 1); and its
    quarterback. Ties keep the portfolio's order."""
    sim = comparison.table.columns[0]
    first, players = comparison.graded[(name, sim)], comparison.players[sim]
    slots = first[SLOT_COLUMNS]
    if "dk_id" in players.columns:
        ids = dict(zip(players["name"] + " (" + players["team"] + ")", players["dk_id"].astype(str)))
        slots = slots.apply(lambda column: column.map(ids))
    grades = comparison.lineup_grades(name)
    out = pd.DataFrame(slots.to_numpy(), columns=LINEUP_SLOTS)
    for sim in grades.columns[:-1]:
        out[f"adj_roi_{sim}"] = grades[sim].round(2)
    out["avg_adj_roi"] = grades["average"].round(2)
    out["portfolio_row"] = np.arange(1, len(out) + 1)
    out["QB_name"] = first["QB"].to_numpy()
    order = np.argsort(-grades["average"].to_numpy(), kind="stable")
    return out.iloc[order].reset_index(drop=True)
