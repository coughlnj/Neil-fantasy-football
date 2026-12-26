"""Scrimmage as an `ffsim simulate` engine (ffsim.scrimmage_engine) and the contest replays that
measure every simulator against real finishes (ffsim.replay)."""
import re

import numpy as np
import pandas as pd
import pytest

from ffsim import replay as R
from ffsim import scrimmage_engine as E
from ffsim.contest import Contest, generated_payouts
from ffsim.projections import load_projections
from ffsim.sample import sample_slate
from ffsim.settings import load_settings
from ffsim.simulate import simulate_slate

SCHEDULE = """season,week,game_type,gameday,home_team,away_team,home_score
2025,3,REG,2025-09-21,DET,TEN,24
2026,14,REG,2026-12-13,DET,TEN,20
2026,14,REG,2026-12-13,LA,CIN,31
2026,15,REG,2026-12-20,DET,CIN,
2026,19,POST,2027-01-09,DET,LA,
"""


def test_a_week_given_as_season_and_week():
    assert E.parse_week("2026-15") == (2026, 15)
    for bad in ("2026", "15-x", "week 15"):
        with pytest.raises(ValueError):
            E.parse_week(bad)


def test_a_slates_week_from_the_schedule(tmp_path):
    path = str(tmp_path / "games.csv")
    (tmp_path / "games.csv").write_text(SCHEDULE)
    two = pd.DataFrame({"team": ["DET", "TEN", "LAR", "CIN"], "opponent": ["TEN", "DET", "CIN", "LAR"]})
    assert E.slate_week(two, path, pd.Timestamp("2025-09-20")) == (2026, 14)        # the week with most of its games
    one = two.iloc[:2]
    assert E.slate_week(one, path, pd.Timestamp("2025-09-20")) == (2025, 3)         # as many: the nearest
    assert E.slate_week(one, path, pd.Timestamp("2026-12-12")) == (2026, 14)
    with pytest.raises(ValueError):
        E.slate_week(pd.DataFrame({"team": ["DET"], "opponent": ["LAR"]}), path)    # a playoff game only
    kickoffs = pd.DataFrame({"kickoff": ["12/13/2026 01:00PM ET", "12/13/2026 04:25PM ET",
                                         "12/14/2026 08:15PM ET", None]})
    assert E.kickoff_day(kickoffs) == pd.Timestamp("2026-12-13")
    assert E.kickoff_day(pd.DataFrame({"name": ["x"]})) is None


class StubSeason:
    """Stands in for scrimmage.slates.Season: every player it places scores 7; one team's players
    and the row `also` aren't in its games."""
    report = None

    def __init__(self, also: int):
        self.also = also

    def play(self, week, slate, n, seed=0, log=None, workers=1, batch=None, out=(), plays=None, fit_seed=None,
             listed=False):
        self.seen = {"week": week, "ids": list(slate["gsis_id"]), "out": set(out), "n": n, "seed": seed,
                     "plays": plays, "fit_seed": fit_seed, "listed": listed}
        self.unplaced = (slate["team"] == "H02").to_numpy() | (np.arange(len(slate)) == self.also)
        scores = np.full((len(slate), n), 7.0, dtype=np.float32)
        scores[self.unplaced] = 0.0
        return scores, pd.DataFrame({"game": ["x"]})


def test_scrimmage_engine_keeps_the_books(tmp_path, monkeypatch):
    """Around Scrimmage's own draws: a player no roster has yet gets an ID of their own, one
    projected at 0 is out and scores 0, and one the week's games don't have takes the default
    simulator's draws."""
    path = tmp_path / "projections.csv"
    sample_slate(games=2, seed=1).to_csv(path, index=False)
    players = load_projections(str(path))
    new, out = players.index[(players["team"] == "A01") & (players["position"] == "WR")][:2]
    players.loc[out, "mean"] = 0.0          # out, and not in Scrimmage's games either: out wins
    settings = load_settings() | {"scrimmage_level": "games"}       # points as the stub played them
    monkeypatch.setattr(E, "slate_ids", lambda p, season, week, folder: p.assign(
        gsis_id=[None if i == new else f"id{i}" for i in range(len(p))]))
    stub, logs = StubSeason(also=out), []
    scores, report, _ = E.simulate_scrimmage(players, settings, 40, seed=3, week=(2026, 14), season_sim=stub,
                                             plays=20, fit_seed=5, log=logs.append)
    assert stub.seen["week"] == 14 and stub.seen["n"] == 40 and stub.seen["seed"] == 3
    assert stub.seen["plays"] == 20 and stub.seen["fit_seed"] == 5
    assert stub.seen["listed"] is True                  # a projections file lists who plays
    assert stub.seen["ids"][new] == f"slate:{new}"
    assert stub.seen["out"] == {f"id{out}"}
    assert (scores[out] == 0).all() and report.loc[out, "drawn_by"] == "out (projected 0)"
    away = (players["team"] == "H02").to_numpy()
    default, _ = simulate_slate(players, settings, 40, seed=3)
    np.testing.assert_array_equal(scores[away], default[away])
    assert (report.loc[away, "drawn_by"] == "default simulator (not in the week's games)").all()
    rest = ~away & (np.arange(len(players)) != out)
    assert (scores[rest] == 7.0).all() and (report.loc[rest, "drawn_by"] == "scrimmage").all()
    assert report.loc[rest, "sim_mean"].eq(7.0).all()
    assert any("week 14 of 2026" in m for m in logs)
    E.simulate_scrimmage(players, settings, 40, seed=3, week=(2026, 14), season_sim=stub, log=logs.append)
    assert stub.seen["plays"] == E.PLAYS and stub.seen["fit_seed"] is None


class UnevenSeason(StubSeason):
    """A season whose games put one team's players a fifth above their projections and the rest
    a tenth below, every player of a team rising and falling with a draw the team shares."""

    def play(self, week, slate, n, seed=0, log=None, workers=1, batch=None, out=(), plays=None, fit_seed=None,
             listed=False):
        rng = np.random.default_rng(seed)
        self.unplaced = (slate["team"] == "H02").to_numpy() | (np.arange(len(slate)) == self.also)
        level = np.where(slate["team"] == "A01", 1.2, 0.9) * slate["mean"].fillna(0.0).to_numpy()
        teams = slate["team"].astype("category").cat.codes.to_numpy()
        shared = rng.gamma(4.0, 0.25, size=(teams.max() + 1, n))[teams]
        scores = (level[:, None] * shared * rng.gamma(2.0, 0.5, size=(len(slate), n))).astype(np.float32)
        scores[self.unplaced] = 0.0
        self.played = scores.copy()
        return scores, pd.DataFrame({"game": ["x"]})


def test_scrimmage_points_sit_on_the_projections(tmp_path, monkeypatch):
    """Scrimmage's points are scaled so each player's average is their projection: a team the
    games put a fifth above its projections comes back onto them, who scores with whom stays
    as played, and the report keeps the games' own averages. "games" leaves them as played."""
    path = tmp_path / "projections.csv"
    sample_slate(games=2, seed=1).to_csv(path, index=False)
    players = load_projections(str(path))
    out = players.index[(players["team"] == "A01") & (players["position"] == "WR")][0]
    players.loc[out, "mean"] = 0.0
    monkeypatch.setattr(E, "slate_ids", lambda p, season, week, folder: p.assign(
        gsis_id=[f"id{i}" for i in range(len(p))]))
    stub, logs = UnevenSeason(also=out), []
    scores, report, _ = E.simulate_scrimmage(players, load_settings(), 4000, seed=3, week=(2026, 14),
                                             season_sim=stub, log=logs.append)
    placed = (report["drawn_by"] == "scrimmage").to_numpy()
    mean = players["mean"].to_numpy()
    assert placed.sum() > 20 and not placed[out]
    np.testing.assert_allclose(scores[placed].mean(axis=1), mean[placed], rtol=1e-4)
    np.testing.assert_allclose(report.loc[placed, "sim_mean"], mean[placed], atol=0.01)
    np.testing.assert_allclose(report.loc[placed, "scrimmage_own"], stub.played[placed].mean(axis=1), atol=0.01)
    assert report.loc[~placed, "scrimmage_own"].isna().all() and (scores[out] == 0).all()
    high = placed & (players["team"] == "A01").to_numpy()
    assert (stub.played[high].mean(axis=1) > 1.1 * mean[high]).all()         # the games had them well above
    a, b = np.flatnonzero(high)[:2]
    np.testing.assert_allclose(np.corrcoef(scores[a], scores[b])[0, 1],
                               np.corrcoef(stub.played[a], stub.played[b])[0, 1], atol=1e-4)
    np.testing.assert_allclose(scores[a].std() / scores[a].mean(), stub.played[a].std() / stub.played[a].mean(),
                               rtol=1e-4)                                      # his range in proportion
    line = next(m for m in logs if "own averages against the projections" in m)
    shown = dict(re.findall(r"(\w+) [+-][\d.]+ \(([+-]\d+)%\)", line))
    assert "highest A01 +" in line and 15 <= int(shown["A01"]) <= 25                 # played a fifth above
    assert len(shown) >= 2 and all(-15 <= int(v) <= -5 for t, v in shown.items() if t != "A01")
    as_played, report, _ = E.simulate_scrimmage(players, load_settings() | {"scrimmage_level": "games"}, 4000,
                                                seed=3, week=(2026, 14), season_sim=stub, log=logs.append)
    np.testing.assert_array_equal(as_played[placed], stub.played[placed])
    np.testing.assert_allclose(report.loc[placed, "scrimmage_own"], report.loc[placed, "sim_mean"], atol=0.01)


def test_level_on_projections_leaves_alone_what_it_cannot_scale():
    """A player the games never gave a point, one with no projection and one not in the games
    keep their points; the rest land on their projections."""
    rng = np.random.default_rng(0)
    scores = rng.gamma(2.0, 4.0, size=(5, 2000)).astype(np.float32)
    scores[1] = 0.0                                             # never scored in the games
    mean = np.array([10.0, 3.0, 0.0, 6.0, 12.0])               # the third has no projection
    placed = np.array([True, True, True, False, True])          # the fourth is not in the games
    levelled, factor = E.level_on_projections(scores, mean, placed)
    np.testing.assert_allclose(levelled[[0, 4]].mean(axis=1), [10.0, 12.0], rtol=1e-4)
    np.testing.assert_array_equal(levelled[[1, 2, 3]], scores[[1, 2, 3]])
    np.testing.assert_array_equal(factor[[1, 2, 3]], 1.0)
    assert levelled.dtype == scores.dtype


def test_a_season_readied_once_a_process(monkeypatch):
    """The season Scrimmage readies is kept for the process's later runs, one season at a time."""
    import scrimmage.slates

    made = []

    class Readied:
        def __init__(self, season, pbp_dir, nflverse_dir, seed=0, log=None):
            made.append((season, seed))

    monkeypatch.setattr(scrimmage.slates, "Season", Readied)
    monkeypatch.setattr(E, "_SEASON", {})
    first = E.season_for(2026, "pbp", "nflverse", 1, log=print)
    assert E.season_for(2026, "pbp", "nflverse", 2, log=print) is first
    E.season_for(2025, "pbp", "nflverse", 3, log=print)
    assert made == [(2026, 1), (2025, 3)] and len(E._SEASON) == 1


def test_simulate_takes_scrimmages_options(tmp_path, monkeypatch):
    """`ffsim simulate --engine scrimmage` hands its plays and fit seed to Scrimmage."""
    from ffsim.cli import main

    path = tmp_path / "projections.csv"
    sample_slate(games=2, seed=1).to_csv(path, index=False)
    seen = {}

    def played(players, settings, n, seed, pbp_dir, nflverse_dir, week=None, workers=None, plays=None,
               fit_seed=None, log=print):
        seen.update(n=n, seed=seed, week=week, plays=plays, fit_seed=fit_seed)
        report = players[["name", "mean"]].assign(drawn_by="scrimmage", sim_mean=players["mean"])
        games = pd.DataFrame({"home": ["A01"], "away": ["H01"], "spread_line": [0.0], "total_line": [44.0],
                              "sim_home_pts": [22.0], "sim_away_pts": [22.0], "sim_home_win": [0.5],
                              "ml_home_win": [0.5]})
        return np.zeros((len(players), n), dtype=np.float32), report, games

    monkeypatch.setattr(E, "simulate_scrimmage", played)
    main(["simulate", str(path), "--engine", "scrimmage", "--sims", "30", "--plays", "10", "--fit-seed", "9",
          "--seed", "4", "--week", "2026-14", "--out", str(tmp_path / "out")])
    assert seen == {"n": 30, "seed": 4, "week": (2026, 14), "plays": 10, "fit_seed": 9}
    assert (tmp_path / "out" / "simulation.npz").exists()


def test_finish_in_the_contest_and_among_a_drawn_field():
    contest = Contest("t", 10.0, 1000, np.asarray(generated_payouts(10, 1000), float))
    rng = np.random.default_rng(0)
    # The contest's own entries, three tied for first: each finishes in its own place.
    points = 50 + 0.1 * rng.permutation(1000)
    points[:3] = 200.0
    own = R.finish(points, points, contest, in_field=True)
    assert own["prize"].sum() == pytest.approx(contest.prize_pool)
    assert own["prize"][:3].tolist() == pytest.approx([contest.payouts[:3].mean()] * 3)
    assert own["top1"].sum() == 10 and own["cash"].sum() == len(contest.payouts)
    # Among a drawn field, as the grader places a lineup among its sampled one.
    field = np.round(rng.normal(120, 25, 999), 2)
    x = np.concatenate([[field.max() + 1, field.min() - 1], field[:5]])
    drawn = R.finish(x, field, contest)
    s = np.sort(field)
    above = len(s) - np.searchsorted(s, x, side="right")
    tied = np.searchsorted(s, x, side="right") - np.searchsorted(s, x, side="left")
    assert drawn["prize"].to_numpy() == pytest.approx(contest.expected_payout(above, tied, len(field)))
    assert drawn["prize"][0] == pytest.approx(contest.payouts[0]) and drawn["prize"][1] == 0
    assert drawn["top1"][0] and not drawn["cash"][1]


def test_log_score():
    assert R.log_score([0.5, 0.5], [1, 0], 0.01) == pytest.approx(np.log(0.5))
    assert R.log_score([0.0, 1.0], [1, 0], 0.01) == pytest.approx(np.log(0.01))     # kept off 0 and 1


def week_table(rng, season, week, a="oracle", b="flat", n=200):
    """A replayed week of n lineups, 8 of them in the top 1%: simulator a ranks them by their real
    prize and gives the top-1% finishers a high chance; b ranks them at random and gives every
    lineup the week's own rate."""
    top1 = np.zeros(n, dtype=bool)
    top1[rng.choice(n, 8, replace=False)] = True
    prize = np.where(top1, 500.0, 0.0) + rng.random(n)
    cash = prize > 0.5
    noise = rng.normal(size=n)
    return pd.DataFrame({"season": season, "week": week, "set": "drawn", "real_points": prize, "real_prize": prize,
                         "real_top1": top1, "real_cash": cash, "projection": 100 + noise, "ownership": 50 + noise,
                         f"{a}_adj_roi_pct": prize, f"{a}_top1_pct": np.where(top1, 60.0, 0.5),
                         f"{a}_cash_pct": np.where(cash, 80.0, 5.0), f"{b}_adj_roi_pct": rng.normal(size=n),
                         f"{b}_top1_pct": 100 * top1.mean(), f"{b}_cash_pct": 100 * cash.mean()})


def test_summary_ranks_the_simulators():
    rng = np.random.default_rng(2)
    tables = pd.concat([week_table(rng, 2026, w) for w in (10, 11)], ignore_index=True)
    out = R.summary(tables, ["oracle", "flat"], Contest("t", 10.0, 1000, np.full(100, 50.0)), n_sims=1000)
    by = out["by_week"].set_index(["week", "engine"])
    for w in (10, 11):
        part = tables[tables["week"] == w]
        assert by.loc[(w, "oracle"), "all: top 1% (%)"] == pytest.approx(100 * part["real_top1"].mean())
        # The oracle's top fifth (40 lineups) holds all 8 top-1% finishes, and its top 2% (4) only them.
        assert by.loc[(w, "oracle"), "top fifth: top 1% (%)"] == pytest.approx(100 * 8 / 40)
        assert by.loc[(w, "oracle"), "top 2%: top 1% (%)"] == 100.0
        assert by.loc[(w, "oracle"), "log score gain, top 1% (x1000)"] > 0
        assert by.loc[(w, "flat"), "log score gain, top 1% (x1000)"] == pytest.approx(0.0, abs=1e-9)
        assert by.loc[(w, "flat"), "log score gain, cash (x1000)"] == pytest.approx(0.0, abs=1e-9)
    paired = out["paired"].set_index("engine").loc["flat - oracle"]
    d = (by.xs("flat", level="engine")["top fifth: ROI (%)"] - by.xs("oracle", level="engine")["top fifth: ROI (%)"])
    assert paired["weeks"] == 2 and paired["top fifth: ROI (%)"] == pytest.approx(d.mean())
    assert paired["top fifth: ROI (%) se"] == pytest.approx(d.std(ddof=1) / np.sqrt(2))
    overall = out["overall"].set_index("engine")
    assert overall.loc["oracle", "weeks"] == 2 and overall.loc["oracle", "lineups"] == 400
    dis = out["disagree"].set_index("only")
    assert dis.loc["oracle", "lineups"] + dis.loc["both", "lineups"] == 80
    assert dis.loc["flat", "lineups"] + dis.loc["both", "lineups"] == 80


def test_standings_by_week(tmp_path):
    schedule = tmp_path / "games.csv"
    schedule.write_text(SCHEDULE)
    folder = tmp_path / "contests"
    folder.mkdir()
    for name in ("2026-12-13_198601989.csv", "2026-12-16_1.csv", "notes.csv"):
        (folder / name).write_text("x\n")
    assert R.standings_files(str(folder), str(schedule)) == {(2026, 14): str(folder / "2026-12-13_198601989.csv")}
    assert R.week_of("2025-09-21", str(schedule)) == (2025, 3)
    assert R.week_of("2026-12-16", str(schedule)) is None


def test_replay_summary_from_saved_weeks(tmp_path, capsys):
    from ffsim.cli import main

    nflverse = tmp_path / "nflverse"
    nflverse.mkdir()
    (nflverse / "games.csv").write_text(SCHEDULE)
    (tmp_path / "projections").mkdir()
    out = tmp_path / "replay"
    out.mkdir()
    rng = np.random.default_rng(3)
    for week in (10, 11):
        week_table(rng, 2026, week, a="scrimmage", b="default").to_csv(out / f"2026-{week}.csv.gz", index=False)
    main(["replay", "--projections", str(tmp_path / "projections"), "--contests", "", "--out", str(out),
          "--nflverse-data", str(nflverse), "--engines", "default", "scrimmage"])
    printed = capsys.readouterr().out
    assert "scrimmage - default" in printed and "±" in printed
    by_week = pd.read_csv(out / "by_week.csv")
    assert len(by_week) == 4 and set(by_week["engine"]) == {"default", "scrimmage"}
    paired = pd.read_csv(out / "paired.csv")
    assert list(paired["engine"]) == ["scrimmage - default"]
    assert paired["log score gain, top 1% (x1000)"].iloc[0] > 0
    assert (out / "overall.csv").exists() and (out / "disagree.csv").exists()


def verdict_inputs(scrimmage_over_hybrid, default_under_scrimmage, tops):
    """A replay by_week table for weeks 10 to 14 (week 13 replayed with real lineups too) and a
    walk-forward's players, with each simulator's 99th percentile set to `tops`."""
    hybrid = np.array([1.0, 0.5, -0.2, 0.8, 0.3])
    scrimmage = hybrid + np.asarray(scrimmage_over_hybrid)
    default = scrimmage - np.asarray(default_under_scrimmage)
    rows = []
    for i, week in enumerate(range(10, 15)):
        for engine, score in (("default", default), ("hybrid", hybrid), ("scrimmage", scrimmage)):
            rows.append({"season": 2026, "week": week, "set": "drawn", "engine": engine, R.TOP1: score[i]})
            if week == 13:      # the real lineups score 1 more: the week counts once, at 0.5 over its drawn ones
                rows.append({"season": 2026, "week": week, "set": "real", "engine": engine, R.TOP1: score[i] + 1})
    rng = np.random.default_rng(5)
    games = [(week, f"G{g}") for week in range(10, 15) for g in range(12)]
    actual = 10 + 3 * rng.standard_normal(len(games) * 8)
    players = pd.DataFrame([{"engine": engine, "season": 2026, "week": week, "game": game, "gsis_id": f"{game}-{p}",
                             "actual": actual[8 * k + p], "q99": tops[engine]}
                            for engine in tops for k, (week, game) in enumerate(games) for p in range(8)])
    return pd.DataFrame(rows), players


def test_the_verdict_by_the_rule():
    calibrated = {"default": 14.0, "hybrid": 15.5, "scrimmage": 17.0}   # the true 99th of N(10, 3) is 16.98
    # Scrimmage level with the hybrid and the best tops: it joins; the default, beaten by far more
    # than two standard errors, leaves.
    by_week, players = verdict_inputs([0.1, -0.05, 0.05, -0.1, 0.02], [1.0, 1.1, 0.9, 1.05, 0.95], calibrated)
    out = R.verdict(by_week, players)
    assert out["weekly"].loc[(2026, 13), "hybrid"] == pytest.approx(0.8 + 0.5)
    assert out["weekly"].loc[(2026, 12), "hybrid"] == pytest.approx(-0.2)
    assert out["table"].loc["hybrid", "top-1% log score (x1000)"] == pytest.approx((1.0 + 0.5 - 0.2 + 1.3 + 0.3) / 5)
    assert out["table"].loc["scrimmage", "replayed weeks"] == 5 and out["table"]["player-games"].eq(480).all()
    tops = out["table"]["99th percentile's quantile score"]
    assert tops["scrimmage"] < tops["hybrid"] < tops["default"]
    gaps = out["gaps"].set_index("against")
    assert gaps.loc["hybrid", "log score, new over it"] == pytest.approx(0.004)
    d = np.array([0.1, -0.05, 0.05, -0.1, 0.02])
    assert gaps.loc["hybrid", "se"] == pytest.approx(d.std(ddof=1) / np.sqrt(5))
    assert gaps.loc["hybrid", "weeks"] == 5 and gaps.loc["hybrid", "games"] == 60
    assert out["joins"] and out["leaves"] == ["default"]
    assert "So Scrimmage joins the usual run." in out["lines"]
    assert any(line.startswith("The default simulator leaves the usual run") for line in out["lines"])
    assert any(line.startswith("The hybrid simulator stays") for line in out["lines"])

    # The same replays with Scrimmage's tops the worst: it doesn't join. The rule's two parts are
    # apart, so the default leaves all the same.
    worst = {"default": 17.0, "hybrid": 15.5, "scrimmage": 14.0}
    out = R.verdict(*verdict_inputs([0.1, -0.05, 0.05, -0.1, 0.02], [1.0, 1.1, 0.9, 1.05, 0.95], worst))
    assert not out["joins"] and out["leaves"] == ["default"]
    assert "So Scrimmage stays an option (ffsim week --engine all)." in out["lines"]

    # Scrimmage more than one standard error below the hybrid, and level with the default: it
    # stays an option and nothing leaves.
    out = R.verdict(*verdict_inputs([-0.5, -0.6, -0.4, -0.55, -0.45], [-0.2, 0.3, -0.1, 0.1, -0.15], calibrated))
    assert not out["joins"] and out["leaves"] == []
    assert any("more than one standard error below it" in line for line in out["lines"])

    with pytest.raises(ValueError, match="no replays of scrimmage"):
        R.verdict(by_week[by_week["engine"] != "scrimmage"], players)
    with pytest.raises(ValueError, match="run it again"):
        R.verdict(by_week, players.drop(columns="q99"))


def test_the_verdict_command(tmp_path, capsys):
    from ffsim.cli import main

    by_week, players = verdict_inputs([0.1, -0.05, 0.05, -0.1, 0.02], [0.1, 0.3, -0.2, 0.2, 0.0],
                                      {"default": 14.0, "hybrid": 15.5, "scrimmage": 17.0})
    replay, wf = tmp_path / "replay", tmp_path / "wf"
    replay.mkdir()
    wf.mkdir()
    by_week.to_csv(replay / "by_week.csv", index=False)
    with pytest.raises(SystemExit, match="ffsim walkforward"):
        main(["verdict", "--replay", str(replay), "--walkforward", str(wf)])
    players.to_csv(wf / "players.csv", index=False)
    main(["verdict", "--replay", str(replay), "--walkforward", str(wf)])
    printed = capsys.readouterr().out
    assert "So Scrimmage joins the usual run." in printed and "The default simulator stays" in printed
    assert "99th percentile's quantile score" in printed and "±" in printed
    assert (replay / "verdict.txt").read_text().splitlines()[-3] == "So Scrimmage joins the usual run."
