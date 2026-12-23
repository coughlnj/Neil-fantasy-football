"""Grade candidate lineups against a simulated field."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .contest import Contest

SLOTS = ["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]


def lineup_scores(lineups: np.ndarray, scores: np.ndarray) -> np.ndarray:
    total = np.zeros((len(lineups), scores.shape[1]), dtype=np.float32)
    for slot in range(lineups.shape[1]):
        total += scores[lineups[:, slot]]
    return total


def _columns(xp, lineups):
    """A lineup array's roster slots as separate index arrays, ready for take()."""
    lineups = np.asarray(lineups)
    return [xp.asarray(np.ascontiguousarray(lineups[:, slot], dtype=np.intp)) for slot in range(lineups.shape[1])]


def _totals(xp, slates, columns):
    """Each lineup's score in each slate, shape (slates, lineups). `slates` is (slates,
    players) and `columns` the lineups' slots (see _columns). Summed slot by slot in
    float32, exactly as lineup_scores does. On the processor one slate at a time, so the
    running totals stay in its cache (twice as fast as the whole batch at once)."""
    total = xp.zeros((slates.shape[0], len(columns[0])), dtype=xp.float32)
    if xp is np:
        for row, slate in zip(total, slates):
            for column in columns:
                row += slate[column]
        return total
    for column in columns:
        total += xp.take(slates, column, axis=1)
    return total


def _sort_keys(xp, values):
    """Unsigned 32-bit keys that sort in the same order as the float32 values."""
    bits = (values.astype(xp.float32, copy=False) + xp.float32(0.0)).view(xp.uint32)   # -0.0 counts as 0.0
    sign = xp.uint32(0x80000000)
    return xp.where(bits >= sign, ~bits, bits | sign)


def _place_by_row(xp, top, values, everyone: bool):
    """Where the (slate, candidate) pairs that reach the sorted top of the field fall in
    it. top: (slates, width), each row sorted ascending; values: (slates, candidates).
    With `everyone` (top is the whole field), every pair counts. Returns the pairs' flat
    indices into values, the field scores above each, and those level with it. Row by
    row, which suits a processor's cache."""
    n_rows, n_cand = values.shape
    width = top.shape[1]
    found, above, tied = [], [], []
    for r in range(n_rows):
        row, mine = top[r], values[r]
        live = np.arange(n_cand) if everyone else np.flatnonzero(mine >= row[0])
        if len(live):
            right = np.searchsorted(row, mine[live], side="right")
            found.append(live + r * n_cand)
            above.append(width - right)
            tied.append(right - np.searchsorted(row, mine[live], side="left"))
    if not found:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty, empty
    return np.concatenate(found), np.concatenate(above), np.concatenate(tied)


def _place_at_once(xp, top, values, everyone: bool):
    """The same as _place_by_row in one search over every row, for the graphics card:
    each row's keys are put in their own range by the row number."""
    n_rows, n_cand = values.shape
    width = top.shape[1]
    found = xp.arange(values.size) if everyone else xp.flatnonzero(values >= top[:, :1])
    row = found // n_cand
    shift = xp.uint64(32)
    flat = ((xp.arange(n_rows, dtype=xp.uint64) << shift)[:, None] | _sort_keys(xp, top).astype(xp.uint64)).ravel()
    query = (row.astype(xp.uint64) << shift) | _sort_keys(xp, values.ravel()[found]).astype(xp.uint64)
    start = row.astype(xp.int64) * width
    right = xp.searchsorted(flat, query, side="right") - start
    left = xp.searchsorted(flat, query, side="left") - start
    return found, width - right, right - left


_PLACE_AT_ONCE = False      # tests set this to check the graphics-card method on the processor


def evaluate(
    candidates: np.ndarray, field: np.ndarray, scores: np.ndarray, contest: Contest, chunk: int = 200,
    keep_payouts: bool = False, threads: int | None = None,
):
    """Expected ROI and finish rates for each candidate, over every simulated slate.
    With keep_payouts, also returns every candidate's prize in every slate.

    `field` is one array of opponent lineups, or a list of equally sized ones (ownership
    scenarios); the simulated slates are then shared out between them in turn, `chunk`
    slates at a time.

    Each candidate is placed among the field slate by slate. Only the top of the field
    can matter (a lineup with more opponents ahead than are paid wins nothing and is not
    in the top 1%), so only that part is sorted, and ties at its edge are counted over
    the whole field. Slates are graded on several processor threads, or on the graphics
    card (see backend.py), with the same answers as placing every candidate in the whole
    sorted field one slate at a time."""
    from concurrent.futures import ThreadPoolExecutor

    from . import backend

    xp = backend.xp()
    fields = [field] if isinstance(field, np.ndarray) else list(field)
    if len({len(f) for f in fields}) != 1:
        raise ValueError("opponent fields must all be the same size")
    n_field, n_sims, n_cand = len(fields[0]), scores.shape[1], len(candidates)
    scale = (contest.entries - 1) / (n_field + 1)
    paid = len(contest.payouts)
    # With this many opponents ahead a lineup wins nothing and finishes outside the top 1%.
    cutoff = int(np.ceil(max(paid, 0.01 * contest.entries) / scale)) + 1
    keep = min(n_field, cutoff + 1)           # how much of the top of the field is sorted
    cum = xp.asarray(np.concatenate([[0.0], np.cumsum(contest.payouts)]))
    places = xp.arange(len(cum), dtype=xp.float64)
    field_columns = [_columns(xp, f) for f in fields]
    place = _place_at_once if (xp is not np or _PLACE_AT_ONCE) else _place_by_row
    payouts = np.zeros((n_cand, n_sims), dtype=np.float32) if keep_payouts else None
    chunk = min(chunk, max(1, -(-n_sims // len(fields))))      # every scenario gets its share of slates
    group = max(1, 4_000_000 // chunk)      # candidates at a time, to keep each step's arrays small

    def grade(turn: int, start: int):
        block = np.ascontiguousarray(scores[:, start : start + chunk].T)
        n_slates = block.shape[0]
        slates = xp.asarray(block)
        field_scores = _totals(xp, slates, field_columns[turn % len(fields)])
        if keep < n_field and xp is np:
            top = np.sort(np.partition(field_scores, n_field - keep, axis=1)[:, n_field - keep :], axis=1)
        else:
            top = xp.sort(field_scores, axis=1)[:, n_field - keep :]
        sums = np.zeros((6, n_cand))
        dupes = np.zeros(n_cand) if start == 0 else None
        for lo in range(0, n_cand, group):
            members = candidates[lo : lo + group]
            size = len(members)
            mine = _totals(xp, slates, _columns(xp, members))
            found, above, tied = place(xp, top, mine, keep == n_field)
            if keep < n_field and len(found):
                # Level with the lowest sorted score: more of the same score may sit below it.
                slate_of, cand_of = found // size, found % size
                edge = backend.to_host(xp.flatnonzero((mine.ravel()[found] == top[slate_of, 0]) & (above < cutoff)))
                for k in edge.tolist():
                    s, c = int(slate_of[k]), int(cand_of[k])
                    tied[k] = int((field_scores[s] == mine[s, c]).sum())
            cand = found % size
            first, last = above * scale, (above + tied + 1) * scale
            prize = (xp.interp(last, places, cum) - xp.interp(first, places, cum)) / (last - first)
            rank = (above + 0.5) * scale + 1
            weights = [prize, prize**2, (above == 0) / xp.maximum((tied + 1) * scale, 1.0),
                       rank <= 0.01 * contest.entries, rank <= 0.001 * contest.entries, rank <= paid]
            for k, w in enumerate(weights):
                sums[k, lo : lo + size] = backend.to_host(xp.bincount(cand, weights=w.astype(xp.float64), minlength=size))
            if keep_payouts:
                block_pay = np.zeros((size, n_slates), dtype=np.float32)
                block_pay[backend.to_host(cand), backend.to_host(found // size)] = backend.to_host(prize)
                payouts[lo : lo + size, start : start + n_slates] = block_pay
            if dupes is not None:
                # Duplicates: opponents level with each candidate in the first slate, over the whole field.
                row = xp.sort(field_scores[0])
                level = xp.searchsorted(row, mine[0], side="right") - xp.searchsorted(row, mine[0], side="left")
                dupes[lo : lo + size] = backend.to_host(level * scale)
        return sums, dupes

    jobs = list(enumerate(range(0, n_sims, chunk)))
    workers = 1 if xp is not np else min(threads or backend.threads(), len(jobs))
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            graded = list(pool.map(lambda job: grade(*job), jobs))
    else:
        graded = [grade(*job) for job in jobs]
    total, total_sq, wins, top1, top01, cashes = np.zeros((6, n_cand))
    for sums, _ in graded:          # in slate order, so the answer never depends on the threads
        total, total_sq, wins, top1, top01, cashes = (a + b for a, b in zip((total, total_sq, wins, top1, top01, cashes), sums))
    dupes = graded[0][1]
    mean_prize = total / n_sims
    variance = np.maximum(total_sq / n_sims - mean_prize**2, 0)
    results = pd.DataFrame(
        {
            "roi_pct": 100 * (mean_prize / contest.entry_fee - 1),
            "roi_se_pct": 100 * np.sqrt(variance / n_sims) / contest.entry_fee,
            "win_pct": 100 * wins / n_sims,
            "top1_pct": 100 * top1 / n_sims,
            "top01_pct": 100 * top01 / n_sims,
            "cash_pct": 100 * cashes / n_sims,
            "expected_dupes": dupes,
        }
    )
    return (results, payouts) if keep_payouts else results


def adjust_roi(results: pd.DataFrame, extra: pd.DataFrame | None = None) -> np.ndarray:
    """A steadier ROI estimate for ranking.

    Raw tournament ROI swings on a handful of simulated first places, so the lineups at
    the top of a raw ranking are mostly the lucky ones. Finish rates (top 0.1%, top 1%,
    cash) are far less noisy. This predicts each lineup's ROI from those rates, then
    moves it toward its own raw ROI only as far as the raw figure's precision justifies.
    """
    raw, se = results["roi_pct"].to_numpy(), results["roi_se_pct"].to_numpy()
    if len(raw) < 20:
        return raw.copy()
    cols = [results[c].to_numpy() for c in ("top01_pct", "top1_pct", "cash_pct")]
    if extra is not None:
        cols += [extra[c].to_numpy(float) for c in extra.columns]
    x = np.column_stack([np.ones(len(raw))] + [(c - c.mean()) / (c.std() + 1e-12) for c in cols])
    predicted = x @ np.linalg.lstsq(x, raw, rcond=None)[0]
    residual = raw - predicted
    true_spread = max(residual.var() - np.mean(se**2), 0.0)
    if true_spread == 0:
        return predicted        # no spread beyond the noise (and a lineup that never cashes has no noise: 0/0)
    return predicted + residual * true_spread / (true_spread + se**2)


def describe_lineups(lineups: np.ndarray, players: pd.DataFrame, field_own: np.ndarray) -> pd.DataFrame:
    """Lay each lineup out by roster slot with its salary, projection and ownership."""
    pos = players["position"].to_numpy()
    name = (players["name"] + " (" + players["team"] + ")").to_numpy()
    mean = players["mean"].to_numpy(float)
    rows, slots = [], []
    for lineup in lineups:
        by_pos = {p: sorted(lineup[pos[lineup] == p], key=lambda i: -mean[i]) for p in ("QB", "RB", "WR", "TE", "DST")}
        flex = next(by_pos[p].pop() for p, need in (("RB", 2), ("WR", 3), ("TE", 1)) if len(by_pos[p]) > need)
        ordered = by_pos["QB"] + by_pos["RB"] + by_pos["WR"] + by_pos["TE"] + [flex] + by_pos["DST"]
        rows.append([name[i] for i in ordered])
        slots.append(ordered)
    out = pd.DataFrame(rows, columns=SLOTS)
    out.attrs["slots"] = np.array(slots)
    out["salary"] = players["salary"].to_numpy()[lineups].sum(axis=1)
    out["projection"] = mean[lineups].sum(axis=1).round(2)
    out["total_ownership_pct"] = (100 * field_own[lineups].sum(axis=1)).round(1)
    return out


def exposure_limits(n: int, max_exposure: float, n_players: int, overrides: dict | None = None) -> np.ndarray:
    """Most lineups each player may appear in: max_exposure of the set, except for
    players given their own share in `overrides` (player row number -> share)."""
    limits = np.full(n_players, max(1, int(np.floor(max_exposure * n + 1e-9))))
    for player, share in (overrides or {}).items():
        limits[player] = int(np.floor(share * n + 1e-9))
    return limits


def pick_portfolio(lineups: np.ndarray, roi: np.ndarray, n: int, max_exposure: float, max_overlap: int,
                   overrides: dict | None = None, groups: list | None = None) -> np.ndarray:
    """Greedily take the best lineups while capping any player's share of the set and
    the number of players two chosen lineups may share. `groups` caps kinds of lineup:
    (which lineups, the most of them the set may hold, ...) each (shape.shape_groups)."""
    limit = exposure_limits(n, max_exposure, int(lineups.max()) + 1, overrides)
    groups = list(groups or [])
    held = [0] * len(groups)
    counts: dict[int, int] = {}
    chosen: list[int] = []
    for i in np.argsort(-roi):
        if len(chosen) >= n:
            break
        if any(counts.get(p, 0) >= limit[p] for p in lineups[i]):
            continue
        if any(g[0][i] and held[k] >= g[1] for k, g in enumerate(groups)):
            continue
        if any(len(np.intersect1d(lineups[i], lineups[j])) > max_overlap for j in chosen):
            continue
        chosen.append(int(i))
        for p in lineups[i]:
            counts[p] = counts.get(p, 0) + 1
        for k, g in enumerate(groups):
            held[k] += bool(g[0][i])
    return np.array(chosen, dtype=int)


def pick_portfolio_for_growth(
    lineups: np.ndarray,
    payouts: np.ndarray,
    roi_pct: np.ndarray,
    entry_fee: float,
    n: int,
    bankroll: float,
    max_exposure: float,
    max_overlap: int,
    overrides: dict | None = None,
    groups: list | None = None,
) -> np.ndarray:
    """Choose lineups as a set, to maximise the expected growth of a bankroll.

    Expected winnings simply add up across lineups, so judging lineups one at a time
    cannot tell a diversified set from one that wins or loses all together. Growth of a
    bankroll (log utility) can: each lineup is valued by what it adds in the slates
    where the lineups already chosen are not winning. A larger bankroll moves the choice
    toward plain expected value.

    payouts: each lineup's prize in each simulated slate. They are rescaled so each
    lineup's average matches roi_pct, the steadier estimate. `groups` caps kinds of lineup,
    as in pick_portfolio.
    """
    raw = payouts.mean(axis=1)
    target = entry_fee * (1 + roi_pct / 100)
    factor = np.clip(np.divide(target, raw, out=np.ones_like(target), where=raw > 0), 0.2, 3.0)
    prizes = payouts * factor[:, None].astype(np.float32)
    base = max(bankroll - n * entry_fee, n * entry_fee)
    winnings = np.zeros(payouts.shape[1], dtype=np.float32)

    limit = exposure_limits(n, max_exposure, int(lineups.max()) + 1, overrides)
    membership = np.zeros((len(lineups), lineups.max() + 1), dtype=np.int16)
    membership[np.arange(len(lineups))[:, None], lineups] = 1
    counts = np.zeros(membership.shape[1], dtype=int)
    eligible = np.ones(len(lineups), dtype=bool)
    groups = list(groups or [])
    held = [0] * len(groups)
    for mask, most, *_ in groups:
        if most <= 0:
            eligible &= ~mask

    def gain(i) -> float:
        return float(np.log1p(prizes[i] / (base + winnings)).mean())

    # Gains only shrink as winnings build up, so a stale gain is an upper bound and
    # only the current leader needs recomputing.
    bound = np.log1p(prizes / base).mean(axis=1)
    chosen: list[int] = []
    while len(chosen) < n and eligible.any():
        i = int(np.argmax(np.where(eligible, bound, -np.inf)))
        bound[i] = gain(i)
        if bound[i] < np.where(eligible, bound, -np.inf).max():
            continue
        chosen.append(i)
        winnings += prizes[i]
        counts += membership[i]
        eligible[i] = False
        eligible &= (membership @ membership[i]) <= max_overlap
        eligible &= ~(membership[:, counts >= limit].any(axis=1))
        for k, (mask, most, *_) in enumerate(groups):
            held[k] += bool(mask[i])
            if mask[i] and held[k] >= most:
                eligible &= ~mask
    return np.array(chosen, dtype=int)


def calibration_lineups(players: pd.DataFrame, settings: dict, fields: list, seed: int | None) -> np.ndarray | None:
    """Typical opponent lineups, drawn fresh from the projected-ownership field, used to
    measure how far grading against shaken-ownership fields lifts every ROI. None when
    there is only one field (no shaking, nothing to correct)."""
    if not isinstance(fields, list) or len(fields) <= 1:
        return None
    from .field import CALIBRATION_LINEUPS, CALIBRATION_SEED, sample_field

    return sample_field(players, settings, CALIBRATION_LINEUPS, None if seed is None else seed + CALIBRATION_SEED)[0]


def calibration_factor(calibration: pd.DataFrame | None, contest: Contest) -> float:
    """How much the shaken-ownership fields inflate prizes.

    All entries together win the prize pool, so a typical lineup must average the rake
    (-15.9% in the Flea Flicker). Graded against fields built from shaken ownership, typical
    lineups average about -2% instead: the shaking spreads the field's chalk around, so
    every lineup meets fewer duplicates than it would in a real contest (checked on the
    8, 15 and 22 November contests, where real entries graded at +0.1%, -3.3% and +2.3%).
    Dividing every prize by this factor puts a typical lineup back at the rake. The
    ranking of lineups is unchanged."""
    if calibration is None or len(calibration) == 0:
        return 1.0
    typical = 1.0 + float(calibration["roi_pct"].mean()) / 100.0
    return max(typical / (1.0 - contest.rake), 1e-6)


def calibrate(results: pd.DataFrame, factor: float) -> pd.DataFrame:
    """Results with every prize divided by `factor` (see calibration_factor). Finish
    rates are left as they are."""
    if factor == 1.0:
        return results
    out = results.copy()
    out["roi_pct"] = (100.0 + out["roi_pct"]) / factor - 100.0
    if "roi_se_pct" in out:
        out["roi_se_pct"] = out["roi_se_pct"] / factor
    return out


def calibrated_roi(roi_pct: np.ndarray, factor: float) -> np.ndarray:
    return (100.0 + np.asarray(roi_pct, dtype=float)) / factor - 100.0


def portfolio_summary(payouts: np.ndarray, roi_pct: np.ndarray, entry_fee: float) -> dict:
    """How a set of lineups performs together across the simulated slates."""
    cost = entry_fee * len(payouts)
    total = payouts.sum(axis=0)
    return {
        "lineups": len(payouts),
        "expected_roi_pct": round(float(roi_pct.mean()), 1),
        "profit_chance_pct": round(100 * float((total > cost).mean()), 1),
        "median_return_pct": round(100 * float(np.median(total) / cost - 1), 1),
        "chance_of_5x_pct": round(100 * float((total >= 5 * cost).mean()), 2),
        "chance_of_losing_half_pct": round(100 * float((total < 0.5 * cost).mean()), 1),
    }
