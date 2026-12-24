"""Simulate a DraftKings slate and rank tournament lineups by expected ROI."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from .candidates import search_candidates
from .contest import load_contest
from .draftkings import check_lineup, read_dk_entries, read_lineups, write_upload
from . import live
from .field import FieldScenarios, field_report, sample_field, target_ownership
from .grading import grade_lineups
from .projections import diff_projections, load_projections
from .sample import sample_slate
from .roi import (adjust_roi, calibrate, calibrated_roi, calibration_factor, calibration_lineups, describe_lineups,
                  evaluate, exposure_limits, pick_portfolio, pick_portfolio_for_growth, portfolio_summary)
from .settings import load_settings
from .shape import (exposure_table, format_report, free_of, game_kind, game_table, lineup_shapes, pairing_by_chance,
                    shape_groups, shape_report, spread_order)
from .standings import read_standings, showdown_report, standings_report
from .simulate import fit_report, load_simulation, save_simulation, simulate_slate


HYBRID_PROFILE = "data/fitted/hybrid_profile.json"
FIELD_CACHE = "out/.field_cache"     # opponent fields kept between commands on the same slate
# The weekly run's simulators by --engine. Scrimmage joined the usual run by phase 7's rule (the
# Scrimmage plan, phase 7 step 4: `ffsim verdict`), and the default simulator left it when the rule
# was taken again (phase 9 step 7); `both` is the usual run before Scrimmage joined it.
WEEK_ENGINES = {"usual": ["hybrid", "scrimmage"], "both": ["classic", "hybrid"],
                "all": ["classic", "hybrid", "pbp", "scrimmage"]}


def with_team_spread(scores, players, settings):
    """Each team's simulated total given the spread real teams show (teamspread.py)."""
    if not settings.get("team_spread", True):
        return scores
    from . import teamspread

    scores, factors = teamspread.apply(scores, players, teamspread.from_nflverse(log=print))
    print(teamspread.describe(factors, players))
    return scores


def cmd_simulate(args) -> None:
    settings = load_settings(args.config)
    dk_players = read_dk_entries(args.dk)[1] if args.dk else None
    players = load_projections(args.projections, dk_players, log=print, ownership_column=args.ownership)
    os.makedirs(args.out, exist_ok=True)
    if args.engine == "scrimmage":
        from .scrimmage_engine import PLAYS, parse_week, simulate_scrimmage

        scores, report, games = simulate_scrimmage(
            players, settings, args.sims, args.seed, args.pbp_data, args.nflverse_data,
            week=parse_week(args.week) if args.week else None, workers=args.workers, plays=args.plays,
            fit_seed=args.fit_seed, log=print)
        save_simulation(os.path.join(args.out, "simulation.npz"), players, scores)
        report.to_csv(os.path.join(args.out, "simulation_report.csv"), index=False)
        games.to_csv(os.path.join(args.out, "simulation_games.csv"), index=False)
        plays = PLAYS if args.plays is None else args.plays
        dealt = f" (each game played {plays:,} times, dealt into them)" if 0 < plays < args.sims else ""
        print(f"Played {args.sims:,} slates snap by snap with Scrimmage{dealt}: {len(players)} players, "
              f"{len(games)} games.")
        print(games[["home", "away", "spread_line", "total_line", "sim_home_pts", "sim_away_pts", "sim_home_win",
                     "ml_home_win"]].round(3).to_string(index=False))
        played = report["drawn_by"] == "scrimmage"
        print(f"Largest gap between simulated and projected mean: "
              f"{(report.loc[played, 'sim_mean'] - report.loc[played, 'mean']).abs().max():.2f} points")
        print(f"Saved to {args.out}/simulation.npz, {args.out}/simulation_report.csv and "
              f"{args.out}/simulation_games.csv")
        return
    if args.engine != "pbp" and settings.get("qb_links", True):
        from .qblinks import for_slate

        players = for_slate(players, log=print)
    if args.engine != "pbp" and settings.get("rb_links", True):
        from .rblinks import for_slate as backs_for_slate

        players = backs_for_slate(players, log=print)
    if args.engine == "pbp":
        from .pbp.data import load_pbp
        from .pbp.slate import simulate_slate_pbp

        scores, report = simulate_slate_pbp(players, load_pbp(args.pbp_data), settings, args.sims, args.seed, log=print)
        save_simulation(os.path.join(args.out, "simulation.npz"), players, scores)
        report.to_csv(os.path.join(args.out, "simulation_report.csv"), index=False)
        used = report[report["from_games"] & (report["mean"] >= 5)]
        gap = (used["simulator_own_mean"] - used["mean"]).abs()
        print(f"Played {args.sims:,} slates snap by snap: {len(players)} players, {players['game'].nunique()} games.")
        print(f"Before anchoring, the simulator's own averages for players projected 5+ were within "
              f"{gap.mean():.1f} points of the projections on average (largest gap {gap.max():.1f}).")
        print(f"Saved to {args.out}/simulation.npz and {args.out}/simulation_report.csv")
        return
    if args.engine == "hybrid":
        from .hybrid import Profile, simulate_hybrid

        if not os.path.exists(args.profile):
            raise SystemExit(f"No hybrid profile at {args.profile}: run `ffsim fit-hybrid` first.")
        profile = Profile.load(args.profile)
        scores = with_team_spread(simulate_hybrid(players, profile, settings, args.sims, args.seed), players, settings)
        save_simulation(os.path.join(args.out, "simulation.npz"), players, scores)
        lo, hi = 100 * settings["floor_percentile"], 100 * settings["ceiling_percentile"]
        report = players[["name", "position", "team", "salary", "mean", "floor", "ceiling"]].assign(
            sim_mean=scores.mean(axis=1), sim_floor=np.percentile(scores, lo, axis=1),
            sim_ceiling=np.percentile(scores, hi, axis=1), sim_p99=np.percentile(scores, 99, axis=1)).round(2)
        report.to_csv(os.path.join(args.out, "simulation_report.csv"), index=False)
        print(f"Simulated {args.sims:,} slates with the hybrid simulator ({profile.source}): {len(players)} players, "
              f"{players['game'].nunique()} games.")
        print(f"Largest gap between simulated and projected mean: {(report['sim_mean'] - report['mean']).abs().max():.2f} points")
        print(f"Saved to {args.out}/simulation.npz and {args.out}/simulation_report.csv")
        return
    scores, fit = simulate_slate(players, settings, args.sims, args.seed)
    scores = with_team_spread(scores, players, settings)
    save_simulation(os.path.join(args.out, "simulation.npz"), players, scores)
    report = fit_report(players, fit, scores, settings)
    report.to_csv(os.path.join(args.out, "simulation_report.csv"), index=False)

    if players["rush_share"].notna().any():
        print(f"Rushing share supplied for {int(players['rush_share'].notna().sum())} players.")
    else:
        print("No rush_share column: every quarterback is treated as a typical passer.")
    print(f"Simulated {args.sims:,} slates: {len(players)} players, {players['game'].nunique()} games.")
    print(f"Largest gap between simulated and projected mean: "
          f"{(report['sim_mean'] - report['mean']).abs().max():.2f} points")
    for flag, text in (("used_fallback", "had a missing or inconsistent floor/ceiling (typical spread used)"),
                       ("shape_adjusted", "had a mean too far off-centre to match floor and ceiling exactly")):
        if report[flag].any():
            print(f"{int(report[flag].sum())} players {text}.")
    print(f"Saved to {args.out}/simulation.npz and {args.out}/simulation_report.csv")


def cmd_lineups(args) -> None:
    settings = load_settings(args.config)
    players, scores = load_simulation(args.simulation)
    contest = load_contest(args.contest)
    n_sims = scores.shape[1]
    held_out = max(settings["candidates"]["screen_sims"], n_sims // 5)
    if held_out >= n_sims:
        raise SystemExit("Too few simulations; rerun 'ffsim simulate' with more --sims.")
    grade, build = scores[:, : n_sims - held_out], scores[:, n_sims - held_out :]

    print(f"{contest.name}: ${contest.entry_fee:g} entry, {contest.entries:,} entries, "
          f"${contest.prize_pool:,.0f} prizes ({100 * contest.rake:.1f}% rake)")
    field_size = min(args.field or contest.entries - 1, contest.entries - 1)
    overrides = {}
    for item in args.exposure or []:
        name, _, share = item.rpartition("=")
        match = players.index[players["name"].str.strip().str.lower() == name.strip().lower()]
        if len(match) != 1 or not share:
            raise SystemExit(f"--exposure '{item}': expected NAME=SHARE with a player's exact name, e.g. \"Josh Allen=0.8\"")
        overrides[int(match[0])] = float(share)
    # A quarterback takes at most max_qb_exposure of the set, unless given his own --exposure.
    player_limits = dict(overrides)
    qb_cap = settings["candidates"].get("max_qb_exposure")
    if qb_cap is not None and qb_cap < args.max_exposure:
        for q in np.flatnonzero(players["position"].to_numpy() == "QB"):
            player_limits.setdefault(int(q), float(qb_cap))
    # The grading fields (one per ownership scenario) and the calibration lineups are built
    # in other processes while this one samples the main field and searches for lineups.
    pending = FieldScenarios(players, settings, field_size, args.seed, cache_dir=FIELD_CACHE, calibration=True)
    try:
        field, realised = sample_field(players, settings, field_size, args.seed)
        target = target_ownership(players, settings)
        implied = float((target * players["salary"]).sum())
        if implied < settings["field"]["min_salary"]:
            print(f"Note: your ownership implies an average lineup costing only ${implied:,.0f}, well under the "
                  "cap, so the field cannot match it closely. Check that ownership covers the whole slate.")
        if implied > settings["site"]["salary_cap"]:
            print(f"Note: your ownership implies an average lineup costing ${implied:,.0f}, over the cap, "
                  "so the field cannot match it exactly.")
        print(f"Sampled {field_size:,} opponent lineups; ownership within "
              f"{100 * np.abs(realised - target).max():.1f} points of your projections.")
        for player, share in overrides.items():
            print(f"Exposure limit for {players['name'][player].strip()}: {100 * share:.0f}%")
        # Players held out entirely (limit 0) are left out of the search from the start.
        excluded = np.array([p for p, share in overrides.items() if int(np.floor(share * args.portfolio + 1e-9)) == 0], dtype=int)
        search_scores = build
        if len(excluded):
            search_scores = build.copy()
            search_scores[excluded] = -1000.0
        candidates = search_candidates(
            players, search_scores, field, contest, settings, args.optimizer_lineups, args.sampled, args.candidates,
            args.seed, log=print,
        )
        candidates = candidates[~np.isin(candidates, excluded).any(axis=1)]
        graders = pending.fields(log=print)
    except BaseException:
        pending.cancel()
        raise
    print(f"Grading {len(candidates):,} lineups over {grade.shape[1]:,} simulated slates"
          + (f", shared between {len(graders)} versions of the field's ownership..." if len(graders) > 1 else "..."))
    calib = calibration_lineups(players, settings, graders, args.seed)
    graded = evaluate(candidates if calib is None else np.vstack([candidates, calib]), graders, grade, contest)
    results = graded.iloc[: len(candidates)].reset_index(drop=True)
    factor = calibration_factor(None if calib is None else graded.iloc[len(candidates):], contest)
    report_calibration(factor, contest)
    limits = (args.portfolio, args.max_exposure, args.max_overlap, player_limits)
    bankroll = args.bankroll if args.bankroll is not None else 20 * args.portfolio * contest.entry_fee
    shape_limits = None if getattr(args, "no_shape_limits", False) else settings["candidates"].get("shape_limits")

    at_limit = np.array([], dtype=int)
    shortlisted = np.array([], dtype=int)      # candidate rows; rows only ever get appended, so these stay valid
    for top_up in range(5):
        table = describe_lineups(candidates, players, realised)
        slots = table.attrs["slots"]
        adjusted = adjust_roi(results, table[["projection", "total_ownership_pct"]])
        table["adj_roi_pct"] = adjusted.round(2)
        table = pd.concat([table, results.round(3)], axis=1)

        # Choose the portfolio from the strongest lineups, judged together.
        order = np.argsort(-adjusted)
        finalists = order[: max(args.finalists, args.portfolio)]
        if len(at_limit):     # also the best lineups that avoid the players already at their limit
            free = order[~np.isin(candidates[order], at_limit).any(axis=1)]
            finalists = np.concatenate([finalists, free[: max(args.finalists, args.portfolio)]])
        # With shape limits, also the best lineups no limit covers: the set needs enough of them.
        every_group = shape_groups(lineup_shapes(candidates, players), shape_limits, args.portfolio)
        if every_group:
            free = order[free_of(every_group, len(candidates))[order]]
            finalists = np.concatenate([finalists, free[: max(args.finalists, args.portfolio)]])
        # Keep every lineup shortlisted in earlier rounds, so a round can only add options.
        finalists = np.unique(np.concatenate([shortlisted, finalists]))
        if args.max_dupes is not None:      # heavily shared lineups split any big prize many ways
            finalists = finalists[results["expected_dupes"].to_numpy()[finalists] <= args.max_dupes]
        finalists = finalists[np.argsort(-adjusted[finalists])]
        shortlisted = finalists
        _, payouts = evaluate(candidates[finalists], graders, grade, contest, keep_payouts=True)
        groups = [(mask[finalists], most, text) for mask, most, text in every_group]
        simple = pick_portfolio(candidates[finalists], adjusted[finalists], *limits, groups=groups)
        if bankroll > 0:
            chosen = pick_portfolio_for_growth(
                candidates[finalists], payouts, adjusted[finalists], contest.entry_fee, args.portfolio, bankroll,
                args.max_exposure, args.max_overlap, player_limits, groups=groups,
            )
        else:
            chosen = simple
        if len(chosen) >= args.portfolio or top_up == 4:
            break
        # Short of a full set: the strongest lineups lean on players already at their
        # exposure limit. Search again without those players and add what is found.
        used = np.bincount(candidates[finalists[chosen]].ravel(), minlength=len(players))
        cap = exposure_limits(args.portfolio, args.max_exposure, len(players), player_limits)
        full = np.flatnonzero((used >= cap) & (cap > 0))       # held-out players are already excluded
        at_limit = np.union1d(at_limit, full)
        print(f"\nOnly {len(chosen)} lineups fit the exposure and overlap limits: the strongest lineups all use "
              + ", ".join(players["name"].str.strip().to_numpy()[full]) + ", now at their limit. Searching for lineups without them...")
        masked = search_scores.copy()
        masked[full] = -1000.0          # the optimizer and the screening steer clear of them
        extra = search_candidates(players, masked, field, contest, settings, args.optimizer_lineups, args.sampled,
                                  args.candidates, None if args.seed is None else args.seed + 1 + top_up, log=print)
        extra = extra[~np.isin(extra, full).any(axis=1)]
        known = {tuple(row) for row in np.sort(candidates, axis=1)}
        extra = np.array([row for row in extra if tuple(np.sort(row)) not in known], dtype=int).reshape(-1, candidates.shape[1])
        if len(extra) == 0:
            break
        print(f"Grading {len(extra):,} more lineups...")
        candidates = np.vstack([candidates, extra])
        results = pd.concat([results, evaluate(extra, graders, grade, contest)], ignore_index=True)
    if len(chosen) < args.portfolio:
        print(f"Note: only {len(chosen)} lineups fit the exposure, overlap and shape limits. Raise --finalists, "
              "--max-exposure or --max-overlap, or loosen candidates.shape_limits, for a full set.")
    # Reported ROI is calibrated so a typical lineup loses the rake; the picks above are unaffected.
    table["roi_pct"] = calibrated_roi(table["roi_pct"], factor).round(3)
    table["roi_se_pct"] = (table["roi_se_pct"] / factor).round(3)
    table["adj_roi_pct"] = calibrated_roi(table["adj_roi_pct"], factor).round(2)
    adjusted = calibrated_roi(adjusted, factor)
    payouts = payouts / factor
    table["in_portfolio"] = False
    table.loc[finalists[chosen], "in_portfolio"] = True
    table = table.sort_values("adj_roi_pct", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)
    picked = table[table["in_portfolio"]]
    picked.drop(columns=["in_portfolio"]).to_csv(args.portfolio_out, index=False)

    compare = pd.DataFrame(
        {
            "chosen as a set": portfolio_summary(payouts[chosen], adjusted[finalists][chosen], contest.entry_fee),
            "top lineups one by one": portfolio_summary(payouts[simple], adjusted[finalists][simple], contest.entry_fee),
        }
    ).T
    if bankroll > 0:
        print(f"\nPortfolio chosen for a ${bankroll:,.0f} bankroll, compared with simply taking the top lineups:\n")
        print(compare.to_string())
    else:
        print("\nPortfolio (top lineups one by one):\n")
        print(compare.iloc[[1]].to_string())
    report_portfolio(args, candidates[finalists[chosen]], field, players, realised, groups, chosen, qb_cap)
    if args.entries:
        write_dk_upload(args, players, contest, slots[finalists[chosen]], adjusted[finalists][chosen])
    if args.show:
        with pd.option_context("display.width", 250, "display.max_columns", None):
            print("\n" + picked.head(args.show).drop(columns=["in_portfolio"]).to_string(index=False))
    print(f"\nPortfolio saved to {args.portfolio_out}; all {len(table):,} graded lineups to {args.out}")


def report_paths(portfolio_out: str) -> tuple[str, str]:
    """Where a portfolio's build report and exposures are kept, beside the portfolio."""
    stem = os.path.splitext(portfolio_out)[0]
    return stem + "_report.csv", stem + "_exposures.csv"


def report_portfolio(args, lineups, field, players, ownership, groups, chosen, qb_cap) -> None:
    """How the portfolio is built beside the simulated field and real contests, the limits it
    was held to, and the players it uses most with the field's ownership of each."""
    table = shape_report({"this portfolio": lineups, "simulated field": field[:20000]}, players, ownership)
    exposures = exposure_table(lineups, players, ownership, top=len(players))
    report_out, exposures_out = report_paths(args.portfolio_out)
    table.to_csv(report_out, index_label="measure")
    exposures.to_csv(exposures_out, index=False)
    print("\nHow the portfolio is built, beside the simulated field and three real $5 Flea Flickers "
          "(22 November, 6 and 13 December 2026):\n")
    print(format_report(table))
    for mask, most, text in groups:
        print(f"Limit: at most {most} lineups with {text}; the portfolio has {int(mask[chosen].sum())}.")
    if qb_cap is not None and qb_cap < args.max_exposure:
        print(f"Limit: no quarterback in more than {100 * qb_cap:.0f}% of the lineups (his own --exposure overrides it).")
    for pairing, row in pairing_by_chance(lineups, players).iterrows():
        print(f"{pairing}: {row['paired_pct']:.0f}% of the lineups; the same quarterbacks and backs with no leaning "
              f"either way would be paired in {row['by_chance_pct']:.0f}%.")
    with pd.option_context("display.width", 200):
        print("\nMost used (share of our lineups, the field's projected ownership, and the difference):\n")
        print(exposures.head(15).to_string(index=False))
        games = game_table(lineups, players)
        print("\nBy game (share of our quarterbacks; lineups with four or more of the game's players):\n")
        print(games[games["players_per_lineup"] > 0].to_string())
    print(f"\nBuild report saved to {report_out}; every player's exposure to {exposures_out}")


def report_calibration(factor: float, contest) -> None:
    if factor != 1.0:
        print(f"Calibration: against the shaken-ownership fields a typical opponent lineup grades "
              f"{100 * (factor * (1 - contest.rake) - 1):+.1f}% instead of the {-100 * contest.rake:.1f}% every "
              f"lineup averages in a real contest, so all prizes are scaled down by {100 * (1 - 1 / factor):.0f}%.")


def write_dk_upload(args, players, contest, slots, value) -> None:
    """Write the portfolio into a DraftKings upload file: best lineup first, and with fewer
    entries than lineups, the set's mix of game stacks kept (shape.spread_order)."""
    if "dk_id" not in players.columns:
        raise SystemExit("No DraftKings IDs in this simulation; rerun 'ffsim simulate' with --dk.")
    entries, _ = read_dk_entries(args.entries)
    if args.contest_id:
        mine = entries[entries["contest_id"] == str(args.contest_id)]
    else:
        mine = entries[[contest.name.startswith(n) or n in contest.name for n in entries["contest_name"]]]
    if mine.empty:
        raise SystemExit("No entries for this contest in the entries file. Contests in it:\n" + entries.groupby(
            ["contest_id", "contest_name"]).size().rename("entries").reset_index().to_string(index=False))
    order = np.argsort(-value, kind="stable")
    order = order[spread_order(game_kind(lineup_shapes(slots, players))[order])]
    ids = players["dk_id"].astype(str).to_numpy()[slots[order]]
    filled = write_upload(args.upload_out, mine, ids.tolist())
    print(f"\nDraftKings upload file: {filled} of {len(mine)} entries in '{mine['contest_name'].iloc[0]}' "
          f"filled, saved to {args.upload_out}")


def cmd_slate(args) -> None:
    entries, players = read_dk_entries(args.entries)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    players.to_csv(args.out, index=False)
    games = players.groupby(["team", "opponent"]).ngroups // 2
    print(f"{len(players)} players in {games} games saved to {args.out}\n")
    print(entries.groupby(["contest_id", "contest_name", "entry_fee"]).size().rename("entries").reset_index().to_string(index=False))


def cmd_grade(args) -> None:
    settings = load_settings(args.config)
    players, scores = load_simulation(args.simulation)
    contest = load_contest(args.contest)
    found, problems = read_lineups(args.lineups, players)
    legal = []
    for lineup in found:
        reason = check_lineup(lineup, players, settings["site"]["salary_cap"])
        if reason:
            problems.append("not a legal lineup: " + reason + " (" + ", ".join(players["name"].to_numpy()[lineup]) + ")")
        else:
            legal.append(sorted(lineup))
    for problem in problems[:15]:
        print("Skipped " + problem)
    if len(problems) > 15:
        print(f"...and {len(problems) - 15} more skipped.")
    if not legal:
        raise SystemExit("No gradable lineups found.")
    lineups = np.array(legal)

    print(f"{contest.name}: ${contest.entry_fee:g} entry, {contest.entries:,} entries, "
          f"${contest.prize_pool:,.0f} prizes ({100 * contest.rake:.1f}% rake)")
    field_size = min(args.field or contest.entries - 1, contest.entries - 1)
    graded = grade_lineups(lineups, players, scores, contest, settings, field_size, args.seed, cache_dir=FIELD_CACHE)
    report_calibration(graded.factor, contest)
    table, results, payouts = graded.table, graded.results, graded.payouts
    summary = portfolio_summary(payouts, results["roi_pct"].to_numpy(), contest.entry_fee)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)

    print(f"\nAll {summary['lineups']} lineups together:")
    print(f"  Expected ROI             {summary['expected_roi_pct']:+.1f}%")
    print(f"  Chance of profit         {summary['profit_chance_pct']:.1f}%")
    print(f"  Median return            {summary['median_return_pct']:+.1f}%")
    print(f"  Chance of a 5x return    {summary['chance_of_5x_pct']:.2f}%")
    print(f"  Chance of losing half    {summary['chance_of_losing_half_pct']:.1f}%")
    print(f"  Lineups with positive expected ROI: {int((results['roi_pct'] > 0).sum())} of {len(lineups)}")
    counts = pd.Series(players["name"].to_numpy()[lineups].ravel()).value_counts()
    print("\nHighest exposures: " + ", ".join(f"{n} {100 * c / len(lineups):.0f}%" for n, c in counts.head(8).items()))
    show = ["QB", "salary", "projection", "total_ownership_pct", "adj_roi_pct", "roi_pct", "roi_se_pct", "top1_pct",
            "cash_pct", "expected_dupes"]
    ranked = table.sort_values("roi_pct", ascending=False)
    with pd.option_context("display.width", 200):
        print(f"\nBest {args.show} by ROI:\n" + ranked.head(args.show)[show].to_string(index=False))
        print(f"\nWorst {args.show} by ROI:\n" + ranked.tail(args.show)[show].to_string(index=False))
    print(f"\nEvery lineup saved to {args.out}, in the order given.")


def cmd_live(args) -> None:
    settings = load_settings(args.config)
    contest = load_contest(args.contest)
    my_entries, dk_players = read_dk_entries(args.entries)
    projected = load_projections(args.projections, dk_players)
    keep = ["dk_id", "mean", "floor", "ceiling", "ownership"] + (["rush_share"] if "rush_share" in projected.columns else [])
    slate = dk_players.merge(projected[keep], on="dk_id", how="left")
    slate["game"] = [" v ".join(sorted(pair)) for pair in zip(slate["team"], slate["opponent"])]

    entries, scored = read_standings(args.standings)
    if entries.attrs.get("format") != "classic":
        raise SystemExit("The in-game tool handles full-roster contests only.")
    slate = live.add_unlisted_players(entries, slate)
    lineups = live.lineup_indices(entries, slate)
    points = dict(zip(scored["name"].map(live.normalise_name), scored["points"]))
    live_points = slate["name"].map(live.normalise_name).map(points).fillna(0.0).to_numpy(float)
    left = live.game_time_left(entries, lineups, slate)
    if "unlisted" in left.index:        # late additions: treat as a game in progress like the others
        started = left[(left < 1) & (left.index != "unlisted")]
        left["unlisted"] = float(started.mean()) if len(started) else 0.0
    time_left = slate["game"].map(left).to_numpy(float)
    hidden_share = float((lineups < 0).mean())

    kickoff = slate.groupby("game")["kickoff"].first()
    status = pd.DataFrame({"kickoff": kickoff, "time_left_pct": (100 * left).round(0)}).sort_values(["time_left_pct", "kickoff"])
    print(f"{len(entries):,} entries. Games:\n")
    print(status.to_string())
    shown_points = np.where(lineups >= 0, live_points[np.maximum(lineups, 0)], 0.0).sum(axis=1)
    gap = float(np.abs(shown_points - entries["points"]).max())
    if gap > 0.5:
        print(f"\nNote: player scores and entry totals in the file differ by up to {gap:.1f} points.")

    mine = entries["entry_id"].isin(set(my_entries["entry_id"])) if not args.user else entries["user"] == args.user
    if not mine.any():
        raise SystemExit("None of your entries are in this contest's standings. Use --user NAME to pick them by username.")
    unprojected = slate.loc[np.unique(lineups[mine.to_numpy()][lineups[mine.to_numpy()] >= 0]), :]
    unprojected = unprojected[unprojected["mean"].isna() & (unprojected["game"].map(left) > 0)]
    if len(unprojected):
        print("\nNo projection for these players of yours still to play (treated as 0): " + ", ".join(unprojected["name"]))

    my_lineups, field = lineups[mine.to_numpy()], lineups[~mine.to_numpy()]
    rng = np.random.default_rng(args.seed)
    guessed = np.zeros(len(my_lineups), dtype=bool)
    if hidden_share > 0:
        print(f"\n{100 * hidden_share:.0f}% of roster spots are hidden (players whose games have not started).")
        weights = slate["ownership"].fillna(0).to_numpy(float) if "ownership" in slate.columns else np.zeros(len(slate))
        if (my_lineups < 0).any():
            if not args.my_lineups:
                raise SystemExit("Your own late-game players are hidden too. Pass the lineup file you uploaded with --my-lineups.")
            uploaded, problems = read_lineups(args.my_lineups, slate)
            shown = my_lineups.copy()
            my_lineups = live.match_my_lineups(shown, np.array(uploaded))
            guessed = (my_lineups < 0).any(axis=1)
            print(f"Matched {int((~guessed).sum())} of your {len(my_lineups)} entries to the lineups in {args.my_lineups}.")
        if guessed.any():
            ids = entries["entry_id"].to_numpy()[mine.to_numpy()][guessed]
            print(f"{int(guessed.sum())} of your entries match no lineup in that file (edited since?). Their hidden players are "
                  "guessed, so treat their figures as rough and no swaps are suggested for them: " + ", ".join(ids))
            my_lineups[guessed] = live.fill_hidden(my_lineups[guessed], slate, time_left, weights, rng, settings["site"]["salary_cap"])
        field = live.fill_hidden(field, slate, time_left, weights, rng, settings["site"]["salary_cap"])
        still = int((field < 0).any(axis=1).sum())
        if still:
            print(f"Dropped {still} opponent lineups whose hidden players could not be filled.")
            field = field[(field >= 0).all(axis=1)]
        print("Opponents' hidden players are filled in from projected ownership, so the late games are less certain than the early ones.")
    slate["mean"] = slate["mean"].astype(float)
    scores = live.simulate_finish(slate, live_points, left, settings, args.sims, args.seed)
    mine_rows = entries[mine.to_numpy()].reset_index(drop=True)
    results = live.grade_live(my_lineups, field, scores, contest)
    rest = live.remaining_projections(slate, left)
    to_start = time_left[my_lineups] >= 1.0
    salary, names = slate["salary"].to_numpy(), slate["name"].to_numpy()
    table = pd.DataFrame({
        "entry_id": mine_rows["entry_id"], "rank_now": mine_rows["rank"], "points_now": mine_rows["points"],
        "players_to_start": to_start.sum(axis=1),
        "salary_to_start": (salary[my_lineups] * to_start).sum(axis=1),
        "minutes_left": mine_rows["minutes_remaining"].round(0),
        "projected_to_come": rest["mean"].to_numpy()[my_lineups].sum(axis=1).round(1),
    })
    table["projected_final"] = (table["points_now"] + table["projected_to_come"]).round(1)
    table["expected_prize"] = (contest.entry_fee * (1 + results["roi_pct"] / 100)).round(2)
    table["win_pct"] = results["win_pct"].round(3)
    table["top1_pct"] = results["top1_pct"].round(2)
    table["cash_pct"] = results["cash_pct"].round(1)
    table["still_to_start"] = [", ".join(names[l[t]]) for l, t in zip(my_lineups, to_start)]
    table["late_players_guessed"] = guessed
    os.makedirs(args.out_dir, exist_ok=True)
    table.sort_values("expected_prize", ascending=False).to_csv(os.path.join(args.out_dir, "live_lineups.csv"), index=False)

    cost = contest.entry_fee * len(table)
    print(f"\nYour {len(table)} lineups: expected prizes ${table['expected_prize'].sum():,.0f} on ${cost:,.0f} of entries "
          f"({100 * (table['expected_prize'].sum() / cost - 1):+.0f}%).")
    show = ["entry_id", "rank_now", "points_now", "players_to_start", "salary_to_start", "minutes_left",
            "projected_to_come", "projected_final", "expected_prize", "win_pct", "top1_pct", "cash_pct"]
    with pd.option_context("display.width", 220):
        print(f"\nBest {args.show} by expected prize:\n" + table.sort_values("expected_prize", ascending=False).head(args.show)[show].to_string(index=False))

    if args.max_swaps > 0 and to_start.any():
        sure = np.flatnonzero(~guessed)
        if args.swap_mode == "full":
            swapped, swaps = live.late_swap(my_lineups[sure], field, scores, slate, time_left, contest,
                                            settings["site"]["salary_cap"], args.min_projection, seed=args.seed,
                                            max_per_team=settings["candidates"].get("max_per_team"))
        else:
            swapped, swaps = live.suggest_swaps(my_lineups[sure], field, scores, slate, time_left, contest,
                                                settings["site"]["salary_cap"], args.min_projection, args.max_swaps,
                                                max_per_team=settings["candidates"].get("max_per_team"))
            swaps["changes"] = 1
        swaps["lineup"] = sure[swaps["lineup"].to_numpy(int)] if len(swaps) else swaps["lineup"]
        full = my_lineups.copy()
        full[sure] = swapped
        swapped = full
        if swaps.empty:
            print("\nNo late swap improves any lineup.")
        else:
            swaps["entry_id"] = mine_rows["entry_id"].to_numpy()[swaps["lineup"]]
            swaps["out_name"], swaps["in_name"] = names[swaps["out"]], names[swaps["in"]]
            swaps["salary_change"] = salary[swaps["in"]] - salary[swaps["out"]]
            swaps = swaps.sort_values(["made", "gain"], ascending=False)
            cols = ["entry_id", "slot", "out_name", "in_name", "salary_change", "changes", "gain", "gain_se", "made"]
            swaps[cols].round(2).to_csv(os.path.join(args.out_dir, "live_swaps.csv"), index=False)
            sure, maybe = swaps[swaps["made"]], swaps[~swaps["made"]]
            per_lineup = args.swap_mode == "full"         # full mode: one gain per lineup, repeated on its rows
            worth = sure.drop_duplicates("entry_id")["gain"].sum() if per_lineup else sure["gain"].sum()
            left_alone = maybe["entry_id"].nunique() if per_lineup else len(maybe)
            print(f"\n{len(sure)} player changes recommended across {sure['entry_id'].nunique()} lineups, worth ${worth:,.2f} "
                  f"in expected prizes. {left_alone} more {'lineups' if per_lineup else 'swaps'} looked better but were within "
                  "the noise and are left alone.")
            if per_lineup and len(sure):
                sizes = sure.drop_duplicates("entry_id")["changes"].value_counts().sort_index()
                print("Lineups by number of players changed: " + ", ".join(f"{n} changed: {c}" for n, c in sizes.items()))
            if len(sure):
                with pd.option_context("display.width", 220):
                    print("\nLargest recommended:\n" + sure[cols[:-1]].head(args.show).round(2).to_string(index=False))
                pairs = sure.groupby(["out_name", "in_name"]).agg(lineups=("gain", "size"), total_gain=("gain", "sum"))
                if per_lineup:       # a lineup's gain belongs to all its changes together
                    pairs = pairs[["lineups"]].sort_values("lineups", ascending=False)
                else:
                    pairs = pairs.sort_values("total_gain", ascending=False)
                print("\nMost common recommended changes:\n" + pairs.head(10).round(2).to_string())
                changed = sorted(set(sure["lineup"]))
                rows = my_entries.set_index("entry_id").reindex(mine_rows["entry_id"].to_numpy()[changed]).reset_index()
                rows = rows.fillna({"contest_name": contest.name, "contest_id": "", "entry_fee": f"${contest.entry_fee:g}"})
                ids = slate["dk_id"].astype(str).to_numpy()[swapped[changed]]
                path = os.path.join(args.out_dir, "dk_swap_upload.csv")
                write_upload(path, rows, ids.tolist())
                print(f"\nDraftKings upload file for the {len(changed)} changed lineups: {path}")
    print(f"\nPer-lineup detail: {os.path.join(args.out_dir, 'live_lineups.csv')}")


def cmd_pbp_check(args) -> None:
    from .pbp import data, models, validate

    plays = data.load_pbp(args.data, args.seasons)
    model = models.fit_game_model(plays)
    real = validate.real_box_scores(plays)
    sim = validate.simulated_box_scores(model, args.sims, args.seed)
    table, checks = validate.compare(real, sim)
    print(f"Fitted to {model.summary['plays']:,} plays from {model.summary['games']} games; "
          f"{len(real):,} real team-games against {args.sims:,} simulated league-average games.\n")
    print("Per team per game:\n")
    print(table.to_string())
    print("\nGame flow:\n")
    print(checks.to_string())
    try:
        pbp = load_settings(None).get("pbp", {})
        sd, run_quality = float(pbp.get("game_plan_sd", 0.0)), float(pbp.get("run_quality", 1.0))
        form = float(pbp.get("form_sd", 0.0))
        swings = validate.around_the_line(plays, model, sd, seed=args.seed, run_quality=run_quality, form_sd=form)
        by_points = validate.by_expected_points(plays, model, run_quality, seed=args.seed, form_sd=form)
    except ValueError as error:
        print(f"\nSkipping the checks against betting lines: {error}.")
        return
    print(f"\nHow much games vary around the betting line, with each real game replayed 30 times "
          f"(game-plan variation {sd:g}, form {form:g}):\n")
    print(swings.to_string())
    print(f"\nRushing and passing by the points the betting line expected of each team, each real game "
          f"replayed 10 times (run quality {run_quality:g}):\n")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(by_points.to_string())


def cmd_field(args) -> None:
    settings = load_settings(args.config)
    players, _ = load_simulation(args.simulation)
    field, realised = sample_field(players, settings, args.field, args.seed)
    print(f"How {args.field:,} simulated opponent lineups are built:\n")
    print(field_report(field, players, settings).to_string(index=False))
    own = players[["name", "position", "salary"]].copy()
    own["projected_own_pct"] = (100 * target_ownership(players, settings)).round(1)
    own["field_own_pct"] = (100 * realised).round(1)
    own["gap"] = (own["field_own_pct"] - own["projected_own_pct"]).round(1)
    print("\nLargest ownership gaps (field minus your projection):\n")
    print(own.reindex(own["gap"].abs().sort_values(ascending=False).index).head(args.show).to_string(index=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        names = (players["name"] + " (" + players["team"] + ")").to_numpy()
        pd.DataFrame(names[field]).to_csv(args.out, index=False, header=False)
        print(f"\nField lineups saved to {args.out}")


def cmd_contest_report(args) -> None:
    entries, players = read_standings(args.standings)
    slate = pd.read_csv(args.slate) if args.slate else None
    showdown = entries.attrs.get("format") == "showdown"
    overall, groups, notes = (showdown_report if showdown else standings_report)(entries, players, slate)
    users = entries["user"].nunique()
    print(f"{len(entries):,} {'captain-mode ' if showdown else ''}entries from {users:,} entrants.\n")
    table = pd.concat([overall, groups], axis=1)
    with pd.option_context("display.width", 200):
        print(table.to_string())
    for note in notes:
        print("\n" + note)
    if not showdown:
        by_pos = players.groupby("position")["ownership"].sum().round(1)
        print("\nActual ownership by position (percent): " + ", ".join(f"{p} {v:g}" for p, v in by_pos.items()))
    print("\nMost-owned players:\n")
    print(players.sort_values("ownership", ascending=False).head(args.show).to_string(index=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        table.to_csv(args.out)


def _print_ownership(misses: dict) -> None:
    print("\nETR's projected ownership against the real one: each player's miss, log(real / projected), by level "
          "of projected ownership (as the field builder aims at it), beside the shaken versions the weekly run "
          "grades against (a percentile near 50 says the real misses look like one more version):\n")
    print(misses["levels"].round(3).to_string())
    print("\nBy position, salary and projected points per $1,000 (players at 0.5% or more):\n")
    print(misses["groups"].round(3).to_string())
    print("\nHow misses go together:\n")
    print(misses["crowding"].round(3).to_string())
    tail = misses["tail"]
    print(f"\nPlayers projected under 0.5%: {int(tail['players'])}. Their ownership adds up to "
          f"{tail['projected (%)']:.1f} of them in every 100 lineups as projected, {tail['real (%)']:.1f} real.")
    print("\nThe biggest misses (players projected or owned at 2% or more):\n")
    print(misses["biggest"].round(2).to_string(index=False))


def _print_pairs(pairs: dict) -> None:
    print("\nWhich players lineups put together: how much more often each kind of pair shares a lineup than "
          "its two players' ownership alone would give (1 = as often). The pairs away from the quarterback's game "
          "measure building around a second game:\n")
    print(pairs["types"].round(3).to_string())
    print("\nBy kind of entrant:\n")
    print(pairs["by_kind"].round(3).to_string())
    print("\nPair by pair, over pairs whose ownership alone puts them together in 0.2% of lineups or more, the "
          "correlation of each pair's log lift with the real field's: "
          + ", ".join(f"{name} {value:.3f}" for name, value in pairs["pairs"].items()) + ".")
    print("\nThe pairs the field from the real ownership puts together most too often (percent of lineups):\n")
    print(pairs["over"].round(2).to_string(index=False))
    print("\nAnd most too rarely:\n")
    print(pairs["under"].round(2).to_string(index=False))
    print("\nStack shapes by quarterback, real against the field from the real ownership (quarterbacks in 1% or more "
          "of real lineups; percent of his lineups by how many of his pass catchers are with him, and the bring-back "
          "as a percent of his stacks):\n")
    print(pairs["qb"].round(1).to_string())
    print("\nThe most players from one game, and from a game other than the quarterback's (the defense left out; "
          "percent of lineups):\n")
    print(pairs["games"].round(2).to_string())


def _print_builds(builds: dict) -> None:
    print(f"\nHow well each kind of entrant builds. The slate's best lineup projects {builds['best']:.1f} points; "
          "each lineup's projection, and how many sit within a few points of the best:\n")
    print(builds["quality"].round(2).to_string())
    print("\nLineups by their distance from the best lineup (points), and how many of each band another entrant "
          "holds too (in a simulated field, any copy):\n")
    print(builds["bands"].round(2).to_string())
    print("\nHow each kind's ownership leans from its field's: log(the kind's ownership / the field's), over players "
          "in 0.5% or more of lineups, on the field's log ownership and on points per $1,000 (salary and position "
          "held), and the sd left over, the kind's own taste:\n")
    print(builds["leans"].round(3).to_string())
    print("\nLineups held more than once (percent of lineups):\n")
    print(builds["copies"].round(2).to_string())
    print("\nThe weakest real lineups: those holding a player the projections leave out (ruled out, mostly):\n")
    print(builds["weakest"].round(2).to_string())


def cmd_field_check(args) -> None:
    import json

    from . import fieldcheck as F

    if args.projections and len(args.standings) > 1:
        raise SystemExit("--projections goes with one standings file; name them DATE_CONTESTID.csv to find each "
                         "week's own")
    settings, contest = load_settings(args.config), load_contest(args.contest)

    def wide():
        return pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", 200)

    ownership_tables = []
    for path in args.standings:
        if args.projections:
            projections, export = args.projections, F.entries_export(args.entries_dir, F.contest_id(path))
        else:
            projections, export = F.week_files(path, args.projections_dir, args.entries_dir)
        week = F.load_week(path, projections, export, partial=args.ownership_only)
        print(f"\n=== {week.name}: projections {projections}, entries export {export or 'none'}")
        folder = os.path.join(args.out, week.name) if args.out else None
        if folder:
            os.makedirs(folder, exist_ok=True)
        if args.ownership_only:
            misses = F.ownership_misses(week, settings, seed=args.seed)
            known = week.players.loc[week.players["on_slate"], "real_own"].notna()
            if not known.all():
                print(f"Standings downloaded before the last game: the ownership of {int(known.sum())} of the slate's "
                      f"{len(known)} players is known (the games that had started).")
            with wide():
                _print_ownership(misses)
        else:
            out = F.check_week(week, settings, contest, args.sims, args.sample, args.seed, args.cache, log=print)
            misses = out["ownership"]
            with wide():
                _print_ownership(misses)
                print("\nHow lineups are built: the real field, the simulated fields from the projected ownership "
                      "(as the weekly run's main field, and the average of the four shaken versions it grades "
                      "against) and from the real ownership:\n")
                print(out["overall"].round(2).to_string())
                print("\nBy kind of entrant (by how many entries each has):\n")
                print(out["by_kind"].round(1).to_string())
                _print_pairs(out["pairs"])
                _print_builds(out["builds"])
                print("\nEach entrant's lineups as a set, by kind of entrant that enters more than once: the real "
                      "field's, the same lineups dealt at random among each kind's entrants (as lineups drawn one by "
                      "one fall: the builder draws each lineup alone), and each simulated field's dealt into entrants "
                      "of the real sizes:\n")
                print(out["entrants"].round(2).to_string())
                print("\nPlayers' share of lineups (percent) furthest from the real field's, with their projected "
                      "and real ownership:\n")
                print(out["gaps"].to_string(index=False))
                rows = {(name, kind): {k: v for k, v in res[kind].items()} for name, res in out["classify"].items()
                        for kind in ("shape", "named")}
                print(f"\nA classifier telling real lineups from simulated ones (AUC, 0.5 = can't tell; "
                      f"{next(iter(out['classify'].values()))['rows each']:,} of each; by kind of entrant), on each "
                      "lineup's shape and with its players named:\n")
                print(pd.DataFrame(rows).T.round(3).to_string())
                features = pd.DataFrame({name: res["features"] for name, res in out["classify"].items()})
                print("\nEach shape feature alone (AUC; above 0.5 when real lineups have more of it):\n")
                print(features.round(3).to_string())
                print("\nPayout lines on the week's real points:\n")
                print(out["on_points"].round(2).to_string())
                print(f"\nPayout lines over {args.sims:,} simulated slates, each simulated field against the real "
                      "one on the same slates:\n")
                print(out["lines"].round(2).to_string())
                print("\nThe same lineups graded against the real field and the simulated ones, on the same slates "
                      "(ROI and top-1% rate in percent; duplicates are opponents level with each in one slate; rank "
                      "corr is each grading's ROI ranking against the real field's):\n")
                print(out["grades"].T.round(3).to_string())
            if folder:
                for name in ("overall", "by_kind", "entrants", "gaps", "lines", "on_points", "grades", "graded"):
                    out[name].to_csv(os.path.join(folder, f"{name}.csv"))
                for name, table in out["pairs"].items():
                    table.to_csv(os.path.join(folder, f"pairs_{name}.csv"))
                for name in ("quality", "bands", "leans", "copies", "weakest"):
                    out["builds"][name].to_csv(os.path.join(folder, f"builds_{name}.csv"))
                features.to_csv(os.path.join(folder, "classify_features.csv"))
                pd.DataFrame(rows).T.to_csv(os.path.join(folder, "classify.csv"))
        ownership_tables.append(misses["table"])
        if folder:
            for name in ("levels", "groups", "crowding", "biggest"):
                misses[name].to_csv(os.path.join(folder, f"ownership_{name}.csv"))
            misses["table"].to_csv(os.path.join(folder, "ownership_players.csv"), index=False)
            print(f"\nTables saved in {folder}")
    fits = {"all weeks": F.fit_ownership_error(ownership_tables)}
    if len(ownership_tables) > 1:
        fits.update({t["week"].iloc[0]: F.fit_ownership_error([t]) for t in ownership_tables})
    print("\nETR's ownership misses fitted (field.ownership_error: each player's own miss, sd by projected ownership; "
          "the split of each game between its two sides; the lean is the miss's slope on log projected ownership, "
          "which the shaking leaves out):\n")
    current = settings["field"]["ownership_error"]
    table = pd.DataFrame({name: {**{f"sd at {a:g}%": v for a, v in zip(fit["at_pct"], fit["log_sd"])},
                                 "game split sd": fit["game_split_sd"], "lean": fit["lean"],
                                 "players": fit["players"], "games": fit["games"],
                                 "log-likelihood gain from the split": fit["log-likelihood"] - fit["without the split"]}
                          for name, fit in fits.items()})
    table["settings now"] = pd.Series({**{f"sd at {a:g}%": v for a, v in zip(current["at_pct"], current["log_sd"])},
                                       "game split sd": current.get("game_split_sd", 0.0)})
    print(table.round(3).to_string())
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "ownership_fit.json"), "w") as fh:
            json.dump({name: {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in fit.items()}
                       for name, fit in fits.items()}, fh, indent=1)


def archive_projections(path: str, folder: str, slate_date: str) -> tuple[str, str | None]:
    """Keep a dated copy of a projections file. Returns (saved copy, the version before it
    or None). A file identical to the latest saved version is not saved again."""
    import glob
    import hashlib
    import re
    import shutil

    os.makedirs(folder, exist_ok=True)
    version = lambda f: int(re.search(r"_v(\d+)\.csv$", f).group(1))
    earlier = sorted(glob.glob(os.path.join(folder, f"{slate_date}_v*.csv")), key=version)
    digest = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    if earlier and digest(earlier[-1]) == digest(path):
        return earlier[-1], (earlier[-2] if len(earlier) > 1 else None)
    saved = os.path.join(folder, f"{slate_date}_v{version(earlier[-1]) + 1 if earlier else 1}.csv")
    shutil.copyfile(path, saved)
    return saved, (earlier[-1] if earlier else None)


def qb_stack_summary(picked: pd.DataFrame, players: pd.DataFrame) -> str:
    """How many lineups stack each quarterback with three of his pass catchers (WR, TE), out of
    his lineups. `picked` is a portfolio file (players as "Name (TEAM)"); `players` the slate."""
    position = dict(zip(players["name"] + " (" + players["team"] + ")", players["position"]))
    team_of = lambda label: str(label).rsplit("(", 1)[-1].rstrip(")")
    others = [c for c in ("RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX") if c in picked.columns]
    triples = pd.Series([
        sum(team_of(row[c]) == team_of(row["QB"]) and position.get(row[c]) in ("WR", "TE") for c in others) >= 3
        for _, row in picked.iterrows()], index=picked.index, dtype=bool)
    qb = picked["QB"].map(lambda label: str(label).rsplit(" (", 1)[0].strip())
    per_qb = pd.DataFrame({"qb": qb, "triple": triples}).groupby("qb")["triple"].agg(["sum", "size"])
    per_qb = per_qb[per_qb["sum"] > 0].sort_values(["sum", "size"], ascending=False)
    if per_qb.empty:
        return "  QB + 3 pass catchers: none."
    return (f"  QB + 3 pass catchers: {int(triples.sum())} lineups: "
            + ", ".join(f"{name} {int(r['sum'])} of {int(r['size'])}" for name, r in per_qb.iterrows()) + ".")


def build_summary(report_path: str) -> str:
    """Two lines on how a portfolio is built, from its build report (report_portfolio)."""
    t = pd.read_csv(report_path, index_col="measure")
    ours, field = t["this portfolio"], t["simulated field"]
    game = [f"{ours[f'Most from one game: {k} (%)']:.0f}%" for k in ("1 or 2", "3", "4", "5 or more")]
    real = [f"{t['real top 1%'][f'Most from one game: {k} (%)']:.0f}%" for k in ("1 or 2", "3", "4", "5 or more")]
    return (f"  Most players from one game, 1-2 / 3 / 4 / 5 or more: {' / '.join(game)} of lineups "
            f"(real top-1% lineups: {' / '.join(real)}).\n"
            f"  Average projection {ours['Average projection']:.1f} (simulated field {field['Average projection']:.1f}); "
            f"total ownership {ours['Average total ownership (%)']:.0f}% (field {field['Average total ownership (%)']:.0f}%); "
            f"{ours['Different quarterbacks']:.0f} quarterbacks, the most used in "
            f"{ours['Most-used quarterback (% of lineups)']:.0f}% of lineups. Detail: {report_path}")


def cmd_shape(args) -> None:
    """Lineup files side by side: how each set is built."""
    settings = load_settings(args.config)
    players, _ = load_simulation(args.simulation)
    sets = {}
    for item in args.lineups:
        name, _, path = item.rpartition("=")
        name = name or os.path.splitext(os.path.basename(path))[0]
        found, problems = read_lineups(path, players)
        if problems:
            print(f"{path}: {len(problems)} rows skipped (first: {problems[0]})")
        if not found:
            raise SystemExit(f"{path}: no lineups found.")
        sets[name] = np.array(found)
    ownership = target_ownership(players, settings)
    if args.field:
        field, ownership = sample_field(players, settings, args.field, args.seed)
        sets["simulated field"] = field
    table = shape_report(sets, players, ownership)
    print("How each set of lineups is built, beside three real $5 Flea Flickers (22 November, 6 and 13 December 2026):\n")
    print(format_report(table))
    with pd.option_context("display.width", 200):
        for name, lineups in sets.items():
            if name == "simulated field":
                continue
            print(f"\n{name}: most used (share of its lineups, the field's projected ownership, and the difference):\n")
            print(exposure_table(lineups, players, ownership, top=12).to_string(index=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        table.to_csv(args.out, index_label="measure")
        print(f"\nSaved to {args.out}")


GRADING_SEED = 2000     # a weekly run grades against the opponent field from this seed (plus --seed, if given)


def week_grading_seed(seed: int | None) -> int:
    """The seed of the one opponent field every grading in a weekly run faces (each set on
    its fresh slates, your own lineups, and the sets against each other): never the --seed
    the sets were picked with, so no set is graded against the field it was picked against."""
    return GRADING_SEED if seed is None else seed + GRADING_SEED


def compare_week_sets(args, engines: list[str], names: dict, note, step) -> None:
    """Grade every portfolio the weekly run built on every simulator's fresh slates, all of
    them together against one opponent field, so the sets are compared on equal terms; rank
    the lineups of the set with the better average across the simulators; and with an
    entries export, fill every open entry in it from that ranking."""
    from .draftkings import fill_open_entries
    from .grading import compare_sets, rank_set

    settings, contest = load_settings(args.config), load_contest(args.contest)
    field_size = min(args.field or contest.entries - 1, contest.entries - 1)
    seed = week_grading_seed(args.seed)
    step("Grading every set against one field on each simulator's fresh slates")
    sets = {engine: os.path.join(args.out_dir, engine, "portfolio.csv") for engine in engines}
    sims = {engine: os.path.join(args.out_dir, engine, "fresh", "simulation.npz") for engine in engines}
    result = compare_sets(sets, sims, contest, settings, field_size, seed, cache_dir=FIELD_CACHE)
    folder = os.path.join(args.out_dir, "same_field")
    os.makedirs(folder, exist_ok=True)
    for (name, sim), table in result.graded.items():
        table.to_csv(os.path.join(folder, f"{name}_set_on_{sim}_fresh.csv"), index=False)
    set_name = {engine: names[engine].replace("simulator", "set") for engine in engines}
    shown = result.table.rename(index=set_name, columns={engine: names[engine] for engine in engines})
    shown.round(2).to_csv(os.path.join(folder, "comparison.csv"), index_label="set")
    text = shown.apply(lambda column: column.map(lambda value: f"{value:+.0f}%")).to_string()
    note(f"\nEvery set graded on every simulator's fresh slates against one opponent field (seed {seed}), "
         f"expected ROI (adjusted):")
    note("\n".join("  " + line for line in text.splitlines()))
    average = result.table["average"].sort_values(ascending=False)
    best, runner_up = average.index[0], average.index[1]
    note(f"  Better on average: the {set_name[best]} ({average[best]:+.0f}% against {average[runner_up]:+.0f}% for the "
         f"{set_name[runner_up]}). Detail: {folder}/")
    players = result.players[engines[0]]
    ranked = rank_set(result, best)
    # The order the lineups go into entries: best first, but a contest with room for only the
    # first few still gets the set's mix of game stacks (the best-ranked are mostly the biggest).
    labels = (players["dk_id"].astype(str) if "dk_id" in players.columns
              else players["name"] + " (" + players["team"] + ")")
    rows = dict(zip(labels, range(len(players))))
    kinds = game_kind(lineup_shapes(ranked.iloc[:, :9].astype(str).apply(lambda column: column.map(rows)).to_numpy(), players))
    entry_order = spread_order(kinds)
    ranked["upload_order"] = np.argsort(entry_order) + 1
    ranked_path = os.path.join(args.out_dir, "ranked_set.csv")
    ranked.to_csv(ranked_path, index=False)
    note(f"  The {set_name[best]}'s {len(ranked)} lineups ranked by their average over the simulators "
         f"({ranked['avg_adj_roi'].iloc[0]:+.0f}% to {ranked['avg_adj_roi'].iloc[-1]:+.0f}%): {ranked_path}")
    if not args.entries or "dk_id" not in players.columns:
        return
    upload = os.path.join(args.out_dir, "dk_upload_all_entries.csv")
    report = fill_open_entries(args.entries, ranked.iloc[entry_order, :9].astype(str).values.tolist(), upload)
    for row in report:
        held, unused = row["entries"] - row["open"], len(ranked) - row["filled"]
        note(f"  {row['contest']}: {row['filled']} of {row['open']} open entries filled"
             + (f"; {row['open'] - row['filled']} left open, with only {len(ranked)} lineups in the set"
                if row["filled"] < row["open"] else "")
             + (f"; {unused} of the set's lineups not used" if 0 < unused < len(ranked) else "")
             + (f"; {held} already holding a lineup left as {'they are' if held > 1 else 'it is'}" if held else ""))
    note(f"  Upload file for every open entry, best lineups first with the set's mix of game stacks kept in every "
         f"contest (upload_order in {ranked_path}): {upload}")


def week_engines(args, note) -> list:
    """The simulators of a weekly run (`--engine`, by WEEK_ENGINES), less any whose data are
    missing, each skipped with a note."""
    engines = list(WEEK_ENGINES.get(args.engine, [args.engine]))
    if "pbp" in engines and not os.path.isdir(args.pbp_data):
        engines.remove("pbp")
        note(f"Skipping the play-by-play simulator: no data in {args.pbp_data} (run scripts/fetch_pbp.py).")
    if "hybrid" in engines and not os.path.exists(args.profile):
        engines.remove("hybrid")
        note(f"Skipping the hybrid simulator: no profile at {args.profile} (run ffsim fit-hybrid).")
    if "scrimmage" in engines and not (os.path.isdir(args.pbp_data) and os.path.isdir(args.nflverse_data)):
        engines.remove("scrimmage")
        note(f"Skipping Scrimmage: it needs play-by-play data in {args.pbp_data} and nflverse data in "
             f"{args.nflverse_data} (run scripts/fetch_pbp.py and scripts/fetch_nflverse.py).")
    return engines


def cmd_week(args) -> None:
    """The whole weekly run for one projections file."""
    import contextlib
    import io

    class Tee(io.TextIOBase):
        def __init__(self, *streams):
            self.streams = streams

        def write(self, text):
            for stream in self.streams:
                stream.write(text)
                stream.flush()
            return len(text)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "run_log.txt")
    summary: list[str] = []
    note = lambda text="": (print(text), summary.append(text))
    with open(log_path, "w") as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
        step = lambda title: print(f"\n{'=' * 8} {title} {'=' * 8}\n")
        projections = args.projections
        if args.entries:
            kickoffs = read_dk_entries(args.entries)[1]["kickoff"].astype(str).str.split().str[0]
            slate_date = pd.to_datetime(kickoffs.mode().iloc[0]).strftime("%Y-%m-%d")
        else:
            slate_date = pd.Timestamp.today().strftime("%Y-%m-%d")
        previous = args.previous
        if args.archive:
            saved, before = archive_projections(projections, args.archive, slate_date)
            previous = previous or before
            note(f"Projections kept as {saved}" + (f"; previous version {previous}" if previous else "; first version for this slate"))
        header = pd.read_csv(projections, nrows=0).columns
        ownership = args.ownership if any(c.strip().lower() == args.ownership.strip().lower() for c in header) else None
        if previous:
            step("What changed since the previous file")
            moved = diff_projections(load_projections(previous), load_projections(projections), args.min_change)
            print(moved.round(2).to_string(index=False) if len(moved) else f"No projection moved by {args.min_change} points or more.")
            note(f"{len(moved)} players' projections moved by {args.min_change:g}+ points since the previous file.")

        engines = week_engines(args, note)
        common = (["--config", args.config] if args.config else []) + (["--seed", str(args.seed)] if args.seed is not None else [])
        # Every grading below meets one opponent field (built once, then reused): each set on its
        # fresh slates, your own lineups and, at the end, the sets against each other.
        grading = (["--config", args.config] if args.config else []) + ["--seed", str(week_grading_seed(args.seed))]
        names = {"classic": "default simulator", "pbp": "play-by-play simulator", "hybrid": "hybrid simulator",
                 "scrimmage": "Scrimmage simulator"}
        for engine in engines:
            folder = os.path.join(args.out_dir, engine)
            sim = os.path.join(folder, "simulation.npz")
            data = (["--engine", engine, "--pbp-data", args.pbp_data, "--nflverse-data", args.nflverse_data,
                     "--profile", args.profile, "--sims", str(args.sims)]
                    + (["--dk", args.entries] if args.entries else []) + (["--ownership", ownership] if ownership else []))
            if engine == "scrimmage":
                # Both runs share one share fit (and the season readied for the first): sharing
                # them didn't flatter the pick's set on the fresh slates (Scrimmage plan, phase 7
                # step 2).
                fit_seed = args.seed if args.seed is not None else int(np.random.default_rng().integers(1 << 31))
                data += ["--fit-seed", str(fit_seed)]
            step(f"Simulating the slate ({names[engine]})")
            main(["simulate", projections, "--out", folder] + data + common)
            step(f"Building the portfolio ({names[engine]})")
            build = ["lineups", sim, "--contest", args.contest, "--show", "0", "--out", os.path.join(folder, "lineups.csv"),
                     "--portfolio-out", os.path.join(folder, "portfolio.csv"), "--upload-out", os.path.join(folder, "dk_upload.csv"),
                     "--max-exposure", str(args.max_exposure), "--max-overlap", str(args.max_overlap), "--portfolio", str(args.portfolio)]
            for flag in ("sampled", "candidates", "optimizer_lineups", "finalists", "field", "bankroll", "contest_id", "max_dupes"):
                if getattr(args, flag) is not None:
                    build += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
            for item in args.exposure or []:
                build += ["--exposure", item]
            if args.no_shape_limits:
                build += ["--no-shape-limits"]
            main(build + (["--entries", args.entries] if args.entries else []) + common)
            picked = pd.read_csv(os.path.join(folder, "portfolio.csv"))
            slots = picked[["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]].to_numpy().ravel()
            top = pd.Series(slots).value_counts().head(6)
            note(f"\n{names[engine].capitalize()}: {len(picked)} lineups, expected ROI {picked['adj_roi_pct'].mean():+.0f}% on the slates it was picked on "
                 f"(top 1% {picked['top1_pct'].mean():.2f}% of the time, cash {picked['cash_pct'].mean():.0f}%).")
            note("  Most used: " + ", ".join(f"{name.split(' (')[0]} {100 * count / len(picked):.0f}%" for name, count in top.items()))
            note(qb_stack_summary(picked, load_simulation(sim)[0]))
            note(build_summary(report_paths(os.path.join(folder, "portfolio.csv"))[0]))
            note(f"  Files: {folder}/portfolio.csv" + (f", {folder}/dk_upload.csv" if args.entries else ""))
            # The portfolio was picked on these slates, so its ROI above flatters it. Grade it
            # (and your own lineups) again on slates simulated afresh, which nothing was picked on.
            step(f"Simulating fresh slates for an honest grade ({names[engine]})")
            fresh_dir = os.path.join(folder, "fresh")
            fresh_seed = [] if args.seed is None else ["--seed", str(args.seed + 1000)]
            main(["simulate", projections, "--out", fresh_dir] + data
                 + (["--config", args.config] if args.config else []) + fresh_seed)
            if engine == "scrimmage":
                from .scrimmage_engine import forget_season

                forget_season()     # about a gigabyte, and nothing after this plays a game
            fresh = os.path.join(fresh_dir, "simulation.npz")
            graded = os.path.join(folder, "graded_portfolio_fresh.csv")
            step(f"Grading the portfolio on the fresh slates ({names[engine]})")
            main(["grade", os.path.join(folder, "portfolio.csv"), fresh, "--contest", args.contest, "--show", "0", "--out", graded]
                 + (["--field", str(args.field)] if args.field is not None else []) + grading)
            table = pd.read_csv(graded)
            note(f"  On fresh slates: expected ROI {table['adj_roi_pct'].mean():+.0f}% (top 1% {table['top1_pct'].mean():.2f}%, "
                 f"cash {table['cash_pct'].mean():.0f}%). This is the figure to go by.")
            for number, mine in enumerate(args.my_lineups or [], start=1):
                step(f"Grading {mine} ({names[engine]})")
                graded = os.path.join(folder, f"graded_my_lineups_{number}.csv")
                grade = ["grade", mine, fresh, "--contest", args.contest, "--show", "0", "--out", graded]
                main(grade + (["--field", str(args.field)] if args.field is not None else []) + grading)
                table = pd.read_csv(graded)
                note(f"  Your lineups in {os.path.basename(mine)}: {len(table)} graded, expected ROI {table['adj_roi_pct'].mean():+.0f}% on the same fresh slates "
                     f"(top 1% {table['top1_pct'].mean():.2f}%, cash {table['cash_pct'].mean():.0f}%); {int((table['adj_roi_pct'] > 0).sum())} "
                     f"positive. Detail: {graded}")
        if len(engines) > 1:
            compare_week_sets(args, engines, names, note, step)
        step("Summary")
        print("\n".join(summary))
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print(f"\nSummary saved to {os.path.join(args.out_dir, 'summary.txt')}; full output in {log_path}")


def cmd_ask(args) -> None:
    from . import ask

    settings = load_settings(args.config)
    players, scores = load_simulation(args.simulation)
    contest = load_contest(args.contest)
    common = {"with": args.with_ or [], "without": args.without or []}
    if args.qb:
        common["qb"] = args.qb
    try:
        specs = [ask.parse(t) for t in args.try_]
    except ValueError as error:
        raise SystemExit(str(error))
    rng = np.random.default_rng(args.seed)
    field_size = min(args.field or contest.entries - 1, contest.entries - 1)
    # The opponent fields, when not kept from an earlier run, are built in other processes
    # while the lineups are built here.
    pending = FieldScenarios(players, settings, field_size, args.seed, cache_dir=FIELD_CACHE, calibration=True)
    try:
        labels, built = [], []
        print(f"Building up to {args.lineups} lineups per construction, each the best projected of {args.quality:g} "
              "draws around projected ownership...")
        for spec in specs:
            merged = {**common, **spec, "with": common["with"] + spec.get("with", []),
                      "without": common["without"] + spec.get("without", [])}
            try:
                lineups = ask.build(players, settings, spec, args.lineups, args.quality, rng, common)
            except ValueError as error:
                raise SystemExit(str(error))
            label = ask.describe(merged)
            print(f"  {label}: {len(lineups)} lineups")
            if len(lineups):
                labels += [label] * len(lineups)
                built.append(lineups)
        if not built:
            raise SystemExit("No lineups fit any of the constructions.")
        lineups = np.vstack(built)
        sims = scores[:, : args.sims] if args.sims else scores
        print(f"{contest.name}: grading {len(lineups):,} lineups against {field_size:,} opponent lineups over "
              f"{sims.shape[1]:,} simulated slates (building the fields takes several minutes the first time "
              "for a slate; later questions reuse them)...")
        graders = pending.fields(log=print)
    except BaseException:
        pending.cancel()
        raise
    realised = np.bincount(graders[0].ravel(), minlength=len(players)) / len(graders[0])
    calib = calibration_lineups(players, settings, graders, args.seed)
    graded = evaluate(lineups if calib is None else np.vstack([lineups, calib]), graders, sims, contest)
    factor = calibration_factor(None if calib is None else graded.iloc[len(lineups):], contest)
    results = calibrate(graded.iloc[: len(lineups)].reset_index(drop=True), factor)
    table = pd.concat([describe_lineups(lineups, players, realised), results.round(3)], axis=1)
    table["adj_roi_pct"] = adjust_roi(results, table[["projection", "total_ownership_pct"]]).round(2)
    table.insert(0, "construction", labels)
    summary = ask.compare(table)
    pm = lambda m, e, unit="%": [f"{a:+.1f}{unit} ± {b:.1f}" if unit == "%" else f"{a:.2f}% ± {b:.2f}" for a, b in zip(m, e)]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nEach construction's lineups on average (± two standard errors of the average). Adjusted ROI is the "
              "steadier figure the weekly run ranks by; raw ROI swings on a few simulated first places:\n")
        shown = summary.assign(**{"adjusted ROI": pm(summary["adj_roi_pct"], summary["adj_roi_2se"]),
                                  "top 1%": pm(summary["top1_pct"], summary["top1_2se"], "rate"),
                                  "raw ROI": pm(summary["roi_pct"], summary["roi_2se"])})
        print(shown[["lineups", "adjusted ROI", "top 1%", "raw ROI", "top01_pct", "cash_pct", "projection", "ownership",
                     "salary"]].round(1).to_string())
        print()
        for other in summary.index[1:]:
            print(ask.verdict(summary, summary.index[0], other))
        slots = [c for c in ("QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST") if c in table]
        for label in summary.index:
            best = table[table["construction"] == label].nlargest(args.show, "adj_roi_pct")
            print(f"\nBest {len(best)} of '{label}':")
            print(best[slots + ["adj_roi_pct", "top1_pct", "projection", "total_ownership_pct"]].to_string(index=False))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nEvery lineup and its grade saved to {args.out}.")


def cmd_fit_hybrid(args) -> None:
    from .history import History
    from .hybrid import fit_profile
    from .pbp.data import load_pbp
    from .walkforward import FIRST_TRAINING_SEASON, past_slates

    seasons = list(range(FIRST_TRAINING_SEASON, args.last_season + 1))
    plays = load_pbp(args.data, list(range(FIRST_TRAINING_SEASON - 1, args.last_season + 1)))
    history = History(args.nflverse, plays, sorted(plays["season"].unique()))
    rows = past_slates(history, seasons, log=print)
    played = rows.dropna(subset=["actual"])
    last = played[played["season"] == played["season"].max()]["week"].max()
    source = f"fitted on {played['game'].nunique():,} games, {seasons[0]} to {played['season'].max()} week {last}"
    profile = fit_profile(rows, source=source)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    profile.save(args.out)
    print(f"Hybrid profile {source}: {len(profile.corr)} role pairs measured directly, "
          f"{len(profile.pooled)} position pairs for the rest. Saved to {args.out}")
    for key in ("same:QB-WR1", "same:QB-TE1", "same:WR1-WR2", "opp:QB-QB", "opp:DST-QB"):
        print(f"  {key}: {profile.corr.get(key, float('nan')):+.3f} ({profile.games.get(key, 0):,} games)")


def cmd_walkforward(args) -> None:
    from . import walkforward

    if not args.report_only:
        walkforward.run(list(range(args.seasons[0], args.seasons[-1] + 1)), (args.weeks[0], args.weeks[-1]), args.out,
                        load_settings(args.config), args.sims, args.nflverse, args.data, tuple(args.engines), args.seed,
                        qb_links=args.qb_links, team_spread=args.team_spread, projections=args.projections,
                        rb_links=args.rb_links)
    tables = walkforward.report([args.out] + (args.also or []))
    titles = {
        "overall": "Each player's actual score against his simulated range (ideal: 10% below the 10th percentile, "
                   "50% below the median, 10% above the 90th, 1% above the 99th; lower crps and quantile scores "
                   "are better)",
        "by_position": "The same, by position",
        "pairs": "How pairs of players move together: simulated correlation against the real one across games "
                 "(on a normal scale; a leading o = the opponent)",
        "stacks": "Stacks: the combined score against its simulated range",
        "games": "Scrimmage's chance of a home win against the moneyline's, by the moneyline's",
    }
    with pd.option_context("display.width", 250, "display.max_columns", None):
        for name, table in tables.items():
            print(f"\n{titles[name]}:\n")
            print(table.round(3).to_string())


def cmd_replay(args) -> None:
    from .replay import ENGINES, run
    from .scrimmage_engine import parse_week

    settings, contest = load_settings(args.config), load_contest(args.contest)
    weeks = [parse_week(w) for w in args.weeks] if args.weeks else None
    engines = [e for e in ENGINES if e in args.engines]
    result = run(args.projections, args.out, settings, contest, engines, weeks, args.contests or None,
                 args.entries or None, args.sims, args.sample, args.seed, args.nflverse_data, args.pbp_data,
                 args.workers, FIELD_CACHE, log=print)

    def shown(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        out = frame[keys].copy()
        for col in [c for c in frame.columns if c not in keys and not c.endswith(" se")]:
            se = frame.get(col + " se")
            out[col] = [f"{v:.2f}" + ("" if se is None or pd.isna(s) else f" ± {s:.2f}")
                        for v, s in zip(frame[col], se if se is not None else [np.nan] * len(frame))]
        return out

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\nHow each simulator ranked the lineups, averaged over the weeks (± standard error over the weeks). "
          "'top fifth' and 'top 2%' are its best-rated lineups by adjusted ROI; the log-score gains are over "
          "every lineup, against the best constant chance:\n")
    print(shown(result["overall"], ["set", "engine", "weeks", "lineups"]).T.to_string(header=False))
    if len(result["paired"]):
        print("\nEach simulator against the default, week by week:\n")
        print(shown(result["paired"], ["set", "engine", "weeks"]).T.to_string(header=False))
    print("\nWhere two simulators disagree: lineups only one of them rates in its top fifth, over every week:\n")
    print(result["disagree"].round(2).to_string(index=False))
    print(f"\nBy week: {args.out}/by_week.csv; each week's lineups and grades: {args.out}/SEASON-WEEK.csv.gz")


def cmd_verdict(args) -> None:
    """Phase 7's rule (the Scrimmage plan, step 4): does Scrimmage join the weekly run's usual
    simulators, from the replays (ffsim replay) and the walk-forward on ETR's weeks."""
    from .replay import verdict

    by_week, players = os.path.join(args.replay, "by_week.csv"), os.path.join(args.walkforward, "players.csv")
    for path, how in ((by_week, "ffsim replay"), (players, "ffsim walkforward --projections data/raw/projections")):
        if not os.path.exists(path):
            raise SystemExit(f"No {path}: run {how} first.")
    try:
        result = verdict(pd.read_csv(by_week), pd.read_csv(players))
    except ValueError as e:
        raise SystemExit(f"No verdict: {e}.")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("Each simulator's top-1% log score over the replayed weeks (higher is better) and its 99th "
              "percentiles' quantile score in the walk-forward (lower is better):\n")
        print(result["table"].round(3).to_string())
        print("\nScrimmage against each current simulator (± standard error):\n")
        print(result["gaps"].round(3).to_string(index=False))
        print("\nBy week:\n")
        print(result["weekly"].round(3).to_string())
    print("\n" + "\n".join(result["lines"]))
    path = os.path.join(args.replay, "verdict.txt")
    with open(path, "w") as fh:
        fh.write("\n".join(result["lines"]) + "\n")
    print(f"\nSaved to {path}")


def cmd_diff(args) -> None:
    moved = diff_projections(load_projections(args.old), load_projections(args.new), args.min_change)
    if moved.empty:
        print(f"No projection moved by {args.min_change} points or more.")
        return
    print(moved.round(2).to_string(index=False))


def cmd_sample(args) -> None:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    slate = sample_slate(args.games, args.seed)
    slate.to_csv(args.out, index=False)
    print(f"Wrote {len(slate)} made-up players to {args.out}")


def cmd_gpu_check(args) -> None:
    from . import backend

    if not backend.check(args.slates):
        raise SystemExit(1)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="ffsim", description=__doc__)
    parser.add_argument("--gpu", action="store_true",
                        help="grade lineups on an NVIDIA graphics card (needs CuPy; try 'ffsim gpu-check' first)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("gpu-check", help="check the graphics card grades lineups exactly as the processor does, and time both")
    p.add_argument("--slates", type=int, default=2000)
    p.set_defaults(func=cmd_gpu_check)

    p = sub.add_parser("simulate", help="simulate a slate from a projections file")
    p.add_argument("projections")
    p.add_argument("--ownership", help="name of the ownership column to use, if the file has several")
    p.add_argument("--engine", choices=["classic", "pbp", "hybrid", "scrimmage"], default="classic",
                   help="classic: projection-based; pbp: games played snap by snap (needs play-by-play data); "
                        "hybrid: projection-based with ranges and links fitted to past games (needs a profile); "
                        "scrimmage: the slate's games played snap by snap by Scrimmage (needs play-by-play and "
                        "nflverse data)")
    p.add_argument("--pbp-data", default="data/raw/pbp",
                   help="folder of play-by-play files, for --engine pbp and scrimmage")
    p.add_argument("--nflverse-data", default="data/raw/nflverse",
                   help="folder of nflverse files (schedule, rosters, injuries), for --engine scrimmage")
    p.add_argument("--week", help="for --engine scrimmage: the slate's week as SEASON-WEEK (e.g. 2026-15); by "
                                  "default the week whose games hold the slate's")
    p.add_argument("--workers", type=int, help="for --engine scrimmage: processes playing the games "
                                               "(default: one per core)")
    p.add_argument("--plays", type=int, help="for --engine scrimmage: plays of each game, dealt out into the --sims "
                                             "slates (default 25,000; as many as --sims for slates all their own)")
    p.add_argument("--fit-seed", type=int, help="for --engine scrimmage: seed of the share fit (default: --seed); "
                                                "a later run of the slate in the same process reuses its fit")
    p.add_argument("--profile", default=HYBRID_PROFILE, help="fitted profile, for --engine hybrid (see fit-hybrid)")
    p.add_argument("--dk", help="DraftKings entries export; supplies salaries, games and player IDs")
    p.add_argument("--sims", type=int, default=50000)
    p.add_argument("--out", default="out")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("lineups", help="rank lineups by expected ROI in a contest")
    p.add_argument("simulation", help="simulation.npz written by 'ffsim simulate'")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--candidates", type=int, default=5000, help="sampled lineups to keep for full grading")
    p.add_argument("--sampled", type=int, default=200000, help="lineups to sample and screen")
    p.add_argument("--optimizer-lineups", type=int, default=600, help="lineups to build with the optimizer")
    p.add_argument("--finalists", type=int, default=2000, help="top lineups the portfolio is chosen from")
    p.add_argument("--max-dupes", type=float,
                   help="leave out lineups expected to be entered more than this many times by opponents")
    p.add_argument("--field", type=int, help="opponent lineups to sample (default: the whole contest)")
    p.add_argument("--portfolio", type=int, default=150, help="lineups to select")
    p.add_argument("--bankroll", type=float,
                   help="bankroll in dollars the portfolio is sized for (default 20x the entry cost; 0 ignores risk)")
    p.add_argument("--max-exposure", type=float, default=0.65, help="largest share of the portfolio one player may take")
    p.add_argument("--exposure", action="append", metavar="NAME=SHARE",
                   help="a different exposure limit for one player, e.g. \"Josh Allen=1.0\"; repeatable")
    p.add_argument("--max-overlap", type=int, default=7, help="most players two portfolio lineups may share")
    p.add_argument("--no-shape-limits", action="store_true",
                   help="let the portfolio take any share of big game stacks (ignore candidates.shape_limits)")
    p.add_argument("--show", type=int, default=10)
    p.add_argument("--out", default="out/lineups.csv")
    p.add_argument("--portfolio-out", default="out/portfolio.csv")
    p.add_argument("--entries", help="DraftKings entries export; writes an upload file for this contest")
    p.add_argument("--contest-id", help="DraftKings contest ID to fill (default: match by contest name)")
    p.add_argument("--upload-out", default="out/dk_upload.csv")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_lineups)

    p = sub.add_parser("grade", help="expected ROI for lineups you supply")
    p.add_argument("lineups", help="CSV of lineups: a DraftKings upload/entries file, or nine players per row")
    p.add_argument("simulation", help="simulation.npz written by 'ffsim simulate'")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--field", type=int, help="opponent lineups to sample (default: the whole contest)")
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--out", default="out/graded_lineups.csv")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_grade)

    p = sub.add_parser("live", help="in-game: rank your lineups against the real field and suggest late swaps")
    p.add_argument("standings", help="contest standings export downloaded during the games")
    p.add_argument("--entries", required=True, help="your DraftKings entries export for this slate")
    p.add_argument("--projections", required=True, help="latest projections file")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--user", help="pick your lineups by DraftKings username instead of by entry ID")
    p.add_argument("--my-lineups", help="the lineup file you uploaded; needed while your late-game players are hidden")
    p.add_argument("--sims", type=int, default=10000)
    p.add_argument("--swap-mode", choices=["full", "single"], default="full",
                   help="full: rebuild each lineup's not-yet-started players together; single: one-for-one swaps only")
    p.add_argument("--max-swaps", type=int, default=2, help="single mode: most swaps per lineup (0 for no swap suggestions at all)")
    p.add_argument("--min-projection", type=float, default=4.0, help="lowest projection a swap-in may have")
    p.add_argument("--show", type=int, default=10)
    p.add_argument("--out-dir", default="out/live")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("pbp-check", help="compare play-by-play simulated games with real ones")
    p.add_argument("--data", default="data/raw/pbp", help="folder of play-by-play files (scripts/fetch_pbp.py)")
    p.add_argument("--seasons", type=int, nargs="*", help="seasons to use (default: all downloaded)")
    p.add_argument("--sims", type=int, default=20000)
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_pbp_check)

    p = sub.add_parser("dk-slate", help="list the slate and your entries from a DraftKings entries export")
    p.add_argument("entries")
    p.add_argument("--out", default="data/slates/dk_slate.csv")
    p.set_defaults(func=cmd_slate)

    p = sub.add_parser("field", help="describe the simulated opponent lineups")
    p.add_argument("simulation")
    p.add_argument("--field", type=int, default=20000)
    p.add_argument("--show", type=int, default=10)
    p.add_argument("--out", help="also save the lineups to this CSV")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_field)

    p = sub.add_parser("contest-report", help="measure how the real field built, from a contest standings export")
    p.add_argument("standings", help="DraftKings contest standings CSV (or the zip it came in)")
    p.add_argument("--slate", help="CSV with name, team, opponent and salary for that slate; enables stacking and salary")
    p.add_argument("--show", type=int, default=15)
    p.add_argument("--out", help="save the report table to this CSV")
    p.set_defaults(func=cmd_contest_report)

    p = sub.add_parser("field-check", help="the simulated opponent field against real contests: how lineups are "
                                           "built, whether real ones can be told from simulated ones, and what "
                                           "lineups win against each")
    p.add_argument("standings", nargs="+", help="contest standings CSVs (or zips), each named DATE_CONTESTID.csv "
                                                "and downloaded after the last game (see --ownership-only)")
    p.add_argument("--projections", help="the projections at lock, for one standings file (default: the latest "
                                         "version of its date in --projections-dir)")
    p.add_argument("--projections-dir", default="data/raw/projections")
    p.add_argument("--entries-dir", default="data/raw/dkentries",
                   help="DraftKings entries exports: the slate's player pool, and your entries in the contest")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--sims", type=int, default=10000)
    p.add_argument("--sample", type=int, default=500, help="real lineups of each kind graded against both fields")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cache", default=FIELD_CACHE, help="where simulated fields are kept for the next run")
    p.add_argument("--config")
    p.add_argument("--out", default="out/field_check", help="where to save the tables (a folder per week)")
    p.add_argument("--ownership-only", action="store_true",
                   help="measure and fit ETR's ownership misses only (seconds a week, not minutes); standings "
                        "downloaded before the last game are read for the games that had started")
    p.set_defaults(func=cmd_field_check)

    p = sub.add_parser("ask", help="ask the simulator a construction question: build lineups for each way of "
                                   "building (e.g. one or two pass catchers with a QB) and compare their ROI")
    p.add_argument("simulation", help="simulation.npz from ffsim simulate or the weekly run")
    p.add_argument("--try", dest="try_", action="append", required=True, metavar="CONSTRUCTION",
                   help="a construction as key=value pairs: qb=NAME stack=N bringback=yes|no with=NAME,NAME "
                        "without=NAME label=TEXT; repeat for each one to compare (the first is the baseline)")
    p.add_argument("--qb", help="quarterback for every construction")
    p.add_argument("--with", dest="with_", action="append", help="a player every lineup must have; repeatable")
    p.add_argument("--without", action="append", help="a player no lineup may have; repeatable")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--lineups", type=int, default=300, help="lineups per construction")
    p.add_argument("--quality", type=float, default=40,
                   help="each lineup is the best projected of this many draws (higher: closer to optimal)")
    p.add_argument("--sims", type=int, default=10000, help="simulated slates to grade on (0: all)")
    p.add_argument("--field", type=int, help="opponent lineups (default: the whole contest)")
    p.add_argument("--show", type=int, default=3, help="best lineups to show per construction")
    p.add_argument("--out", default="out/ask.csv")
    p.add_argument("--config")
    p.add_argument("--seed", type=int, default=1, help="same seed as the weekly run reuses its opponent fields")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("fit-hybrid", help="fit the hybrid simulator's profile (ranges and links) to past seasons")
    p.add_argument("--last-season", type=int, default=2026)
    p.add_argument("--out", default=HYBRID_PROFILE)
    p.add_argument("--nflverse", default="data/raw/nflverse")
    p.add_argument("--data", default="data/raw/pbp", help="play-by-play folder")
    p.set_defaults(func=cmd_fit_hybrid)

    p = sub.add_parser("walkforward", help="test the simulators on past NFL weeks rebuilt from earlier games, "
                                          "against what actually happened")
    p.add_argument("--seasons", type=int, nargs="+", default=[2023, 2025], help="first and last season to test")
    p.add_argument("--weeks", type=int, nargs="+", default=[1, 18], help="first and last week of each season")
    p.add_argument("--sims", type=int, default=3000)
    p.add_argument("--engines", nargs="+", default=["default", "hybrid"],
                   choices=["default", "pbp", "hybrid", "scrimmage"])
    p.add_argument("--out", default="out/walkforward")
    p.add_argument("--also", nargs="*", help="other output folders to include in the report")
    p.add_argument("--report-only", action="store_true", help="summarise what is already in --out")
    p.add_argument("--qb-links", action="store_true", help="give each quarterback his own link to his pass catchers")
    p.add_argument("--rb-links", action="store_true",
                   help="give each lead back his own link to his quarterback, by how much of his scoring is catches")
    p.add_argument("--team-spread", action="store_true",
                   help="give each team's total the spread real teams show for what they were expected to score")
    p.add_argument("--projections", help="folder of real projections files kept by `ffsim week` (DATE_vN.csv): "
                                         "play each week that has one as its slate, and skip the rest")
    p.add_argument("--nflverse", default="data/raw/nflverse")
    p.add_argument("--data", default="data/raw/pbp", help="play-by-play folder")
    p.add_argument("--config")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_walkforward)

    p = sub.add_parser("replay", help="replay past contests: which simulator ranks real lineups (and lineups "
                                      "drawn from the field) best, by how they really finished")
    p.add_argument("--projections", default="data/raw/projections",
                   help="folder of projections files as `ffsim week` keeps them (DATE_vN.csv)")
    p.add_argument("--contests", default="data/raw/contests",
                   help="folder of final contest standings (DATE_CONTESTID.csv); '' for drawn lineups only")
    p.add_argument("--entries", default="data/raw/dkentries",
                   help="folder of DraftKings entries exports, which mark your own entries (left out)")
    p.add_argument("--weeks", nargs="+", metavar="SEASON-WEEK",
                   help="weeks to replay (default: every played week with a projections file)")
    p.add_argument("--engines", nargs="+", default=["default", "hybrid", "scrimmage"],
                   choices=["default", "hybrid", "scrimmage"])
    p.add_argument("--sims", type=int, default=20000, help="simulated slates for each simulator and week")
    p.add_argument("--sample", type=int, default=20000, help="lineups of each set graded each week")
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--nflverse-data", default="data/raw/nflverse")
    p.add_argument("--pbp-data", default="data/raw/pbp")
    p.add_argument("--workers", type=int, help="processes playing Scrimmage's games (default: one per core)")
    p.add_argument("--out", default="out/replay")
    p.add_argument("--config")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("verdict", help="phase 7's rule: whether Scrimmage joins the weekly run's usual simulators, "
                                       "from the contest replays and the walk-forward on ETR's weeks")
    p.add_argument("--replay", default="out/replay", help="folder of `ffsim replay` (its by_week.csv)")
    p.add_argument("--walkforward", default="out/wf_etr",
                   help="folder of `ffsim walkforward --projections` (its players.csv)")
    p.set_defaults(func=cmd_verdict)

    p = sub.add_parser("diff", help="show whose projection changed between two files")
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--min-change", type=float, default=0.5)
    p.set_defaults(func=cmd_diff)

    p = sub.add_parser("week", help="the whole weekly run for one projections file: keep it, show what changed, "
                                    "simulate, build the portfolio and upload file, grade your own lineups")
    p.add_argument("projections")
    p.add_argument("--entries", help="DraftKings entries export for the slate (salaries, player IDs, upload file)")
    p.add_argument("--my-lineups", action="append", help="a lineup file of yours to grade; repeatable")
    p.add_argument("--engine", choices=[*WEEK_ENGINES, "classic", "hybrid", "scrimmage", "pbp"], default="usual",
                   help="usual (if none is given): the hybrid simulator and Scrimmage; both: the default and hybrid "
                        "simulators; all: the default, hybrid and play-by-play simulators and Scrimmage")
    p.add_argument("--profile", default=HYBRID_PROFILE, help="fitted profile for the hybrid simulator")
    p.add_argument("--ownership", default="Large Field", help="ownership column to use when the file has it")
    p.add_argument("--exposure", action="append", metavar="NAME=SHARE", help="exposure limit for one player; repeatable")
    p.add_argument("--max-exposure", type=float, default=0.65, help="largest share of the portfolio one player may take")
    p.add_argument("--max-overlap", type=int, default=7)
    p.add_argument("--portfolio", type=int, default=150)
    p.add_argument("--bankroll", type=float)
    p.add_argument("--contest", default="contests/flea_flicker.json")
    p.add_argument("--contest-id")
    p.add_argument("--sims", type=int, default=50000)
    p.add_argument("--archive", default="data/raw/projections",
                   help="folder where a dated copy of each projections file is kept ('' to skip)")
    p.add_argument("--previous", help="projections file to compare with (default: the last one kept for this slate)")
    p.add_argument("--min-change", type=float, default=0.5)
    p.add_argument("--pbp-data", default="data/raw/pbp", help="play-by-play files, for pbp and Scrimmage")
    p.add_argument("--nflverse-data", default="data/raw/nflverse", help="nflverse files, for Scrimmage")
    p.add_argument("--out-dir", default="out/week")
    for flag in ("sampled", "candidates", "optimizer-lineups", "finalists", "field"):
        p.add_argument("--" + flag, type=int, help="as for 'ffsim lineups'")
    p.add_argument("--max-dupes", type=float, help="as for 'ffsim lineups'")
    p.add_argument("--no-shape-limits", action="store_true", help="as for 'ffsim lineups'")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_week)

    p = sub.add_parser("shape", help="how lineups are built: stacks, players from one game, projection and ownership, "
                                     "for any lineup files side by side with the simulated field and real contests")
    p.add_argument("simulation", help="simulation.npz written by 'ffsim simulate' (the slate's players)")
    p.add_argument("lineups", nargs="+", help="lineup files: a portfolio, a DraftKings upload or entries file, or "
                                              "nine players per row; NAME=FILE gives a column its name")
    p.add_argument("--field", type=int, default=20000, help="simulated opponent lineups to compare with (0 for none)")
    p.add_argument("--out", help="save the table to this CSV")
    p.add_argument("--config")
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_shape)

    p = sub.add_parser("sample-slate", help="write a made-up slate for trying the tools")
    p.add_argument("out")
    p.add_argument("--games", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_sample)

    args = parser.parse_args(argv)
    if args.gpu:
        from . import backend

        backend.use("gpu")      # kept for the commands the weekly run starts from here
    args.func(args)


if __name__ == "__main__":
    main()
