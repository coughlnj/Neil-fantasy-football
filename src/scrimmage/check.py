"""Fit the simulator, replay real games with their betting lines, and report how real
the simulated games look.

    python -m scrimmage check --test-seasons 2025 2026
    python -m scrimmage teams                    # team habits and how the two teams in a game move together
    python -m scrimmage players                  # players by role: DraftKings points and how they move together
    python -m scrimmage players --seed 0 1 2 3   # the same over four seeds, with phase 8's tables (together.py)
    python -m scrimmage describe                 # the official play-by-play's text, real against simulated
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import benchmark as B
from . import describe as D
from . import gaps as G
from . import models as M
from . import names as Nm
from . import playbyplay as PB
from . import roles as Ro
from . import teams as T
from . import tendencies as H
from . import together as TG
from .realdata import load_events, read_pbp


def run(pbp_dir: str = "data/raw/pbp", fit_seasons=None, test_seasons=None, recent_seasons=None, reps: int = 2,
        seed: int = 0, log=print, in_sample: bool = False) -> dict:
    """Returns a dict of report tables; prints progress with `log`.

    Out of sample (the default, from phase 9): each half of each test season (its even or odd
    weeks) is played by a model fitted on every other game of `fit_seasons`, with the teams'
    habits measured on the season's other half and each head coach's fourth-down and two-point
    habits on all of the coach's other games with the team, as `teams` replays. With
    `in_sample`, as before phase 9: one model fitted on every season, the test seasons
    included, and each team's habits measured on the season it replays."""
    test_seasons = list(test_seasons or [2025, 2026])
    fit_seasons = list(fit_seasons or range(min(test_seasons) - 4, max(test_seasons) + 1))
    recent_seasons = list(recent_seasons or test_seasons)
    t = time.time()
    events, games = load_events(pbp_dir, sorted(set(fit_seasons) | set(test_seasons)))
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    games = games[games["season_type"] == "REG"]
    real = events[events["season"].isin(test_seasons)]
    logs = []
    if in_sample:
        fit_events = events[events["season"].isin(fit_seasons)].reset_index(drop=True)
        model = M.fit(T.with_line_offsets(fit_events, games), recent_seasons=recent_seasons)
        log(f"fitted on {len(fit_seasons)} seasons in {time.time() - t:.0f}s")
        named = T.with_teams(real, games)
        # Each head coach's fourth-down and two-point habits with a team, from all their games together.
        history = T.with_teams(events[events["season"].isin(fit_seasons)], games)
        qmap = T.QualityMap(model, seed=seed)
        for season in test_seasons:
            part = named[named["season"] == season]
            style = T.team_style(part, model, history=history, games=games, qmap=qmap)
            _, sim = T.replay(model, games[games["season"] == season], style, reps=reps, seed=seed + season,
                              qmap=qmap)
            logs.append(sim)
    else:
        named = H.name_teams(events, games)
        for season in test_seasons:
            for half in (0, 1):
                this = ((events["season"] == season) & (events["week"] % 2 == half)).to_numpy()
                fit_events = events[events["season"].isin(fit_seasons).to_numpy() & ~this].reset_index(drop=True)
                model = M.fit(T.with_line_offsets(fit_events, games), recent_seasons=recent_seasons)
                qmap = T.QualityMap(model, seed=seed)
                part = games[(games["season"] == season) & (games["week"] % 2 == half)]
                coaches = T.head_coaches(part) if "home_coach" in part else None
                other = named[(named["season"] == season).to_numpy() & ~this]
                style = T.team_style(other, model, history=named[~this], coaches=coaches, games=games, qmap=qmap)
                _, sim = T.replay(model, part, style, reps=reps, seed=seed * 10000 + season * 2 + half, qmap=qmap)
                logs.append(sim)
                log(f"{season}, {'even' if half == 0 else 'odd'} weeks: fitted without them and replayed "
                    f"({time.time() - t:.0f}s)")
    sim = pd.concat(logs, ignore_index=True)
    log(f"replayed {sim['game'].nunique()} games ({reps} per real game) in {time.time() - t:.0f}s")

    out = {"model": model, "real_log": real, "sim_log": sim}
    for level, features in (("game", B.game_features), ("drive", B.drive_features), ("play", B.play_features)):
        r, s = features(real), features(sim)
        out[f"{level}_table"] = B.compare(r, s)
        out[f"{level}_test"] = B.classifier_test(r, s, seed=seed)
    out["pace_real"], out["pace_sim"] = B.pace_table(real), B.pace_table(sim)
    out["gaps"] = G.report(real, sim)
    return out


def run_teams(pbp_dir: str = "data/raw/pbp", seasons=None, reps: int = 2, seed: int = 0, log=print) -> dict:
    """Replay every game of `seasons`, each half-season with the teams' habits measured on the
    other half, and compare team habits and how the two teams in a game move together."""
    seasons = list(seasons or range(2021, 2027))
    t = time.time()
    events, games = load_events(pbp_dir, seasons)
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    games = games[games["season_type"] == "REG"]
    model = M.fit(T.with_line_offsets(events, games), recent_seasons=seasons[-2:])
    log(f"fitted on {len(seasons)} seasons in {time.time() - t:.0f}s")
    real = H.name_teams(events, games)
    sim = H.replay_halves(model, real, games, seasons, reps=reps, seed=seed,
                          log=lambda msg: log(f"{msg} ({time.time() - t:.0f}s)"))
    real_rows, sim_rows = H.habit_rows(real, model), H.habit_rows(sim, model)
    return {"model": model, "real_log": real, "sim_log": sim, "real_rows": real_rows, "sim_rows": sim_rows,
            "habits": H.compare(real_rows, sim_rows, seed=seed),
            "pairs": H.pair_table(H.pair_stats(real), H.pair_stats(sim), seed=seed)}


def run_players(pbp_dir: str = "data/raw/pbp", nflverse_dir: str = "data/raw/nflverse", seasons=None, reps: int = 2,
                seed=0, log=print, boot: int = 200) -> dict:
    """Replay every game of `seasons` with its players (roles.py), each half-season with the
    teams' habits measured on the other half, and compare players by role, with phase 8's
    tables (together.py). With several seeds (a list), the games are replayed with each: the
    roles, lines, pairs and situations pool them, and phase 8's tables average them."""
    seasons = list(seasons or range(2021, 2027))
    seeds = [int(seed)] if np.isscalar(seed) else [int(s) for s in seed]
    t = time.time()
    events, games = load_events(pbp_dir, seasons)
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    games = games[(games["season_type"] == "REG")].dropna(subset=["spread_line", "total_line"])
    model = M.fit(T.with_line_offsets(events, games), recent_seasons=seasons[-2:])
    log(f"fitted on {len(seasons)} seasons in {time.time() - t:.0f}s")
    pp = Ro.read_player_plays(pbp_dir, seasons, nflverse_dir)
    exp = Ro.assign_roles(Ro.expected_usage(Ro.who_played(nflverse_dir, seasons), Ro.usage_counts(pp)))
    exp = Ro.situational_lifts(pp, exp)
    log(f"players' shares and lifts ({time.time() - t:.0f}s)")
    exp = exp[exp["game"].isin(games["game"])]
    real_log = events[events["game"].isin(games["game"])]
    real = Ro.real_roles(exp, Ro.real_lines(pp), Ro.real_defences(real_log), Ro.situation_counts(pp, exp))
    named, passers = H.name_teams(events, games), Ro.dropback_records(pp)
    sims, team_sims = [], []
    for s in seeds:
        logs: list = []
        sims.append(Ro.replay_players(model, named, games, exp, seasons, reps=reps, seed=s,
                                      log=lambda msg: log(f"seed {s}: {msg} ({time.time() - t:.0f}s)"),
                                      passers=passers, logs=logs))
        team_sims.append(TG.team_games(pd.concat(logs, ignore_index=True), games))
        del logs
    sim = TG.pool_seeds(sims)
    out = {"model": model, "real": real, "sim": sim, "sims": sims, "real_team_games": TG.team_games(real_log, games),
           "sim_team_games": team_sims, "roles": Ro.role_table(real, sim), "lines": Ro.line_table(real, sim),
           "pairs": Ro.pair_table(real, sim, seed=seeds[0]), "situations": Ro.situation_table(real, sim)}
    out["together"] = TG.tables(out["real_team_games"], real, team_sims, sims, boot=boot, seed=seeds[0])
    log(f"phase 8's tables ({time.time() - t:.0f}s)")
    return out


def run_describe(pbp_dir: str = "data/raw/pbp", nflverse_dir: str = "data/raw/nflverse", seasons=None,
                 test_seasons=(2025, 2026), reps: int = 2, seed: int = 0, log=print, files: str | None = None) -> dict:
    """Write every event of the regular-season games of `test_seasons` in the official
    play-by-play's style, real and replayed `reps` times with their players (as run_players
    replays them, fitted on `seasons`, but with each game's real starting quarterback as its
    passer: roles.real_starters), and tell them apart with a text classifier
    (describe.measure), names and team codes left in and taken out. Each simulated event is
    written with the details of the real play behind it and the simulated game's players
    (describe.sim_details, names.Names); the defenders' lines by role compare what the texts
    credit each defensive role with (describe.defender_lines). Each game's own rows and notes,
    a game (describe.own_rows), its injuries (describe.injuries), and how often each play starts
    where the texts before it left the ball (describe.continuity) compare the official text of
    the real games with the simulated ones'. The simulated games are then written as nflverse
    play-by-play files (playbyplay.py; in `files`, or a folder of their own deleted after) and
    read back as real games are: how much of their event log comes back (playbyplay.round_trip),
    and how the game, drive and play classifiers of `check` tell the real games from the
    simulated ones, on the engine's log and on the files read back."""
    seasons, test_seasons = list(seasons or range(2021, 2027)), list(test_seasons)
    t = time.time()
    events, games = load_events(pbp_dir, seasons)
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    games = games[(games["season_type"] == "REG")].dropna(subset=["spread_line", "total_line"])
    model = M.fit(T.with_line_offsets(events, games), recent_seasons=seasons[-2:])
    log(f"fitted on {len(seasons)} seasons in {time.time() - t:.0f}s")
    pp = Ro.read_player_plays(pbp_dir, seasons, nflverse_dir)
    exp = Ro.expected_usage(Ro.who_played(nflverse_dir, seasons), Ro.usage_counts(pp))
    # The game's own starter throws, so that the texts name the passer the real game had.
    exp = Ro.situational_lifts(pp, Ro.assign_roles(exp, starts=Ro.real_starters(pp, exp)))
    exp = exp[exp["game"].isin(games["game"])]
    logs: list = []
    Ro.replay_players(model, H.name_teams(events, games), games, exp, test_seasons, reps=reps, seed=seed,
                      log=lambda msg: log(f"{msg} ({time.time() - t:.0f}s)"), passers=Ro.dropback_records(pp),
                      logs=logs)
    pbp = read_pbp(pbp_dir, seasons)[["game_id", "play_id", "desc"]].rename(columns={"game_id": "game"})
    # The real events the engine drew from, by their number in the simulated log's `source`.
    sources = model.sources.merge(events.merge(pbp, on=["game", "play_id"], how="left"), on=["game", "play_id"],
                                  how="left")
    names = Nm.build(pbp_dir, nflverse_dir, seasons, log=lambda msg: log(f"{msg} ({time.time() - t:.0f}s)"))
    counts: dict = {}
    sim_log = pd.concat(logs, ignore_index=True)
    sim = D.sim_texts(sim_log, sources, seed=seed, counts=counts, names=names)
    real_log = events[events["season"].isin(test_seasons) & events["game"].isin(games["game"])]
    real = D.real_texts(real_log.merge(pbp, on=["game", "play_id"], how="left"))
    log(f"wrote {len(real)} real events and {len(sim)} simulated ({time.time() - t:.0f}s)")
    ways = pd.Series(counts).unstack(fill_value=0)
    log("simulated events by how they were written:\n" + ways.to_string())
    table, words = D.measure(real, sim, seed=seed, log=lambda msg: log(f"{msg} ({time.time() - t:.0f}s)"))
    masked, masked_words = D.measure(real, sim, seed=seed, masked=True,
                                     log=lambda msg: log(f"masked: {msg} ({time.time() - t:.0f}s)"))
    lines = D.defender_lines(real, sim, names)
    log(f"defenders' lines ({time.time() - t:.0f}s)")
    rows = pd.concat({"real": D.own_rows(real, "official"), "sim": D.own_rows(sim, "full")}, axis=1)
    hurt = pd.concat({"real": D.injuries(real, "official"), "sim": D.injuries(sim, "full")}, axis=1)
    path = pd.concat({"real": D.continuity(real, "official"), "writer": D.continuity(real, "full"),
                      "sim": D.continuity(sim, "full")}, axis=1)
    log(f"rows, injuries and the ball's path ({time.time() - t:.0f}s)")
    out = {"table": table, "words": words, "masked": masked, "masked_words": masked_words, "lines": lines,
           "real": real, "sim": sim, "ways": ways, "rows": rows, "injuries": hurt, "path": path}
    return {**out, **_files_read_back(sim_log, sim, games, real_log, files, seed,
                                      lambda msg: log(f"{msg} ({time.time() - t:.0f}s)"))}


def _files_read_back(sim_log, texts, games, real_log, files, seed, log) -> dict:
    """Write simulated games as play-by-play files, read them back, and compare (run_describe)."""
    import tempfile
    rows = PB.pbp_rows(sim_log, texts, games)
    with tempfile.TemporaryDirectory() as scratch:
        paths = PB.write_files(rows, files or scratch)
        read = PB.read_back(files or scratch)
    log(f"wrote {rows['game_id'].nunique()} games in {len(rows)} play-by-play rows to {len(paths)} files, read back "
        f"{len(read)} events")
    trip = PB.round_trip(sim_log, read)
    # The log in the files' order, so that both sample the same games, drives and plays and
    # score apart only where the files read differently.
    ordered = sim_log.sort_values(["game", "seq"], kind="stable")
    table = {}
    for level, features in (("game", B.game_features), ("drive", B.drive_features), ("play", B.play_features)):
        r, row = features(real_log), {}
        for name, sim in (("log", ordered), ("files", read)):
            test = B.classifier_test(r, features(sim), seed=seed, importance=False)
            row.update({name: test["auc"], f"{name} sd": test["auc_sd"], "rows each": test["rows_each"]})
        table[level] = row
    log("classifiers on the log and on the files")
    return {"files": paths if files else [], "round_trip": trip, "classifiers": pd.DataFrame(table).T}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scrimmage")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="how real do simulated games look")
    check.add_argument("--pbp-dir", default="data/raw/pbp")
    check.add_argument("--fit-seasons", type=int, nargs="*")
    check.add_argument("--test-seasons", type=int, nargs="*", default=[2025, 2026])
    check.add_argument("--reps", type=int, default=2)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--in-sample", action="store_true",
                       help="fit on every season, the test seasons included, and take each team's habits from the "
                            "season replayed (as before phase 9)")
    teams = sub.add_parser("teams", help="team habits, real against simulated")
    teams.add_argument("--pbp-dir", default="data/raw/pbp")
    teams.add_argument("--seasons", type=int, nargs="*", default=list(range(2021, 2027)))
    teams.add_argument("--reps", type=int, default=2)
    teams.add_argument("--seed", type=int, default=0)
    players = sub.add_parser("players", help="players by role, real against simulated")
    players.add_argument("--pbp-dir", default="data/raw/pbp")
    players.add_argument("--nflverse-dir", default="data/raw/nflverse")
    players.add_argument("--seasons", type=int, nargs="*", default=list(range(2021, 2027)))
    players.add_argument("--reps", type=int, default=2)
    players.add_argument("--seed", type=int, nargs="+", default=[0],
                         help="one seed, or several: the games replayed with each, phase 8's tables averaged over them")
    describe = sub.add_parser("describe", help="the official play-by-play's text, real against simulated")
    describe.add_argument("--pbp-dir", default="data/raw/pbp")
    describe.add_argument("--nflverse-dir", default="data/raw/nflverse")
    describe.add_argument("--seasons", type=int, nargs="*", default=list(range(2021, 2027)))
    describe.add_argument("--test-seasons", type=int, nargs="*", default=[2025, 2026])
    describe.add_argument("--reps", type=int, default=2)
    describe.add_argument("--seed", type=int, default=0)
    describe.add_argument("--out", default="out/describe", help="where to write the texts (real.csv.gz, sim.csv.gz) "
                          "and the simulated games' play-by-play files (pbp/play_by_play_<season>.csv.gz)")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 200)
    if args.command == "describe":
        import os
        out = run_describe(args.pbp_dir, args.nflverse_dir, args.seasons, args.test_seasons, reps=args.reps,
                           seed=args.seed, files=os.path.join(args.out, "pbp") if args.out else None)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            out["real"].to_csv(os.path.join(args.out, "real.csv.gz"), index=False)
            out["sim"].to_csv(os.path.join(args.out, "sim.csv.gz"), index=False)
        print("\n== can a text classifier tell them apart? AUC (0.5 = cannot tell; sd over folds)")
        print("A: official text against the writer's text of the same real events (what the writer misses)")
        print("B: the writer's text of real events against simulated ones, each with the real play's details "
              "(what the engine misses)")
        print("C: official text against the writer's text of simulated events (both together)")
        print(out["table"].round(3).to_string())
        print("\n== the same, names and team codes taken out")
        print(out["masked"].round(3).to_string())
        print("\n== what gives each side away: word sequences that point to the first side | to the second")
        for (group, name), (first, second) in out["words"].items():
            print(f"{group}, {name}: {first} | {second}")
        print("\n== names and team codes taken out")
        for (group, name), (first, second) in out["masked_words"].items():
            print(f"{group}, {name}: {first} | {second}")
        print("\n== defenders' lines by role, a team-game: real (official text) against simulated")
        print(out["lines"].round(3).to_string())
        print("\n== the game's own rows and notes, a game: real (official text) against simulated")
        print(out["rows"].round(3).to_string())
        print("\n== injuries: real (official text) against simulated")
        print(out["injuries"].round(3).to_string())
        print("\n== plays that start where the texts before them left the ball: real (official text), the "
              "writer's text of real plays, simulated")
        print(out["path"].round(4).to_string())
        where = f" ({', '.join(out['files'])})" if out["files"] else ""
        print(f"\n== the simulated games as play-by-play files{where}, read back as real games are: each column of "
              "their event log, the cells that come back the same")
        print(out["round_trip"].assign(share=out["round_trip"]["share"].astype(float).round(4)).to_string())
        print("\n== the game, drive and play classifiers, real against simulated: on the engine's log and on the files "
              "read back (AUC; sd over folds)")
        print(out["classifiers"].astype(float).round(3).to_string())
        return
    if args.command == "players":
        out = run_players(args.pbp_dir, args.nflverse_dir, args.seasons, reps=args.reps, seed=args.seed)
        print("\n== DraftKings points by role")
        print(out["roles"].round(2).to_string())
        print("\n== the lines behind them, a game")
        print(out["lines"].round(3).to_string())
        print("\n== how roles' points move together (correlation; sd: the real figure's, games resampled)")
        print(out["pairs"].round(3).to_string())
        print("\n== each role's share of the team's targets and designed carries in each situation")
        print(out["situations"].round(3).to_string())
        print(f"\n== phase 8: real against simulated, over {len(args.seed)} seed(s); real se from games resampled "
              "(team-seasons for passing), sim se from the seeds")
        for key, title in (("passing", "a team's passing, game by game, within its season and beyond chance"),
                           ("quarterback", "the quarterback's DraftKings points"),
                           ("plays", "plays in a game"),
                           ("links", "each role's points with its team's game and the other side's (correlation)"),
                           ("by_line", "points by the line, and the defences facing each band")):
            print(f"\n-- {title}")
            print(out["together"][key].round(3).to_string())
        return
    if args.command == "teams":
        out = run_teams(args.pbp_dir, args.seasons, reps=args.reps, seed=args.seed)
        print("\n== team habits: each half-season replayed with the habits of the other half")
        print(out["habits"].round(3).to_string())
        print("\n== how the two teams in a game move together (correlation)")
        print(out["pairs"].round(3).to_string())
        return
    out = run(args.pbp_dir, args.fit_seasons, args.test_seasons, reps=args.reps, seed=args.seed,
              in_sample=args.in_sample)
    for level in ("game", "drive", "play"):
        test = out[f"{level}_test"]
        print(f"\n== {level}s: a classifier tells real from simulated with AUC {test['auc']:.3f} "
              f"(+/- {test['auc_sd']:.3f}; 0.5 = cannot tell)")
        print("what gives it away:")
        print(test["importance"].head(8).to_string())
        print(out[f"{level}_table"].to_string())
    print("\n== seconds between snaps, real")
    print(out["pace_real"].to_string())
    print("\n== seconds between snaps, simulated")
    print(out["pace_sim"].to_string())
    print("\n== the known gaps (docs/simulator_plan.md), per game unless a rate")
    for title, table in out["gaps"].items():
        print(f"-- {title}")
        print(table.round(3).to_string())


if __name__ == "__main__":
    main()
