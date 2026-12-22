"""Slates in Scrimmage (scrimmage.slates): a week's games played with a slate's players, from
earlier games only."""
import os

import numpy as np
import pandas as pd
import pytest

from scrimmage import slates as S

REAL_DATA = "data/raw/pbp"
needs_data = pytest.mark.skipif(
    not all(os.path.exists(os.path.join(REAL_DATA, f"play_by_play_{s}.csv.gz")) for s in (2023, 2024, 2025)),
    reason="needs downloaded play-by-play")
WEEK = 10


def test_moneylines_without_the_margin():
    assert S.no_vig(-110, -110) == pytest.approx(0.5)
    p = S.no_vig(-150, 130)
    assert p == pytest.approx(0.6 / (0.6 + 100 / 230))
    assert S.no_vig(130, -150) == pytest.approx(1 - p)


def test_recent_games_count_more():
    h = pd.DataFrame({"player": "a", "t": [202301, 202302, 202303, 202305],
                      "targets": [1.0, 2.0, 3.0, 50.0], "carries": 0.0, "db": 0.0})
    u = S.recent_usage(h, 202305, half_life=4.0).loc["a"]
    w = 0.5 ** (np.arange(3) / 4.0)                  # the latest game first
    assert u["weight"] == pytest.approx(w.sum())
    assert u["targets"] == pytest.approx((w * [3.0, 2.0, 1.0]).sum())    # the week's own game left out
    assert u["n"] == 3 and u["older"] == pytest.approx(0.5 ** 0.75)


def test_chance_to_play_from_healthy_active_weeks():
    weeks = pd.DataFrame({"player": ["a"] * 4 + ["b"], "t": [202301, 202302, 202303, 202304, 202302],
                          "played": [1.0, 1.0, 0.0, 1.0, 1.0]})
    p = S.chance_to_play(weeks, 202304, half_life=4.0)
    w = 0.5 ** (np.arange(3) / 4.0)
    assert p["a"] == pytest.approx((w * [0.0, 1.0, 1.0]).sum() / w.sum())
    assert p["b"] == 1.0


def test_a_week_to_come_from_the_schedule():
    from scrimmage.realdata import schedule_games
    sched = pd.DataFrame({"game_id": ["2024_10_NO_ATL", "2024_09_NO_CAR", "2024_10_DEN_KC", "2024_19_PIT_BAL"],
                          "season": 2024, "week": [10, 9, 10, 19], "game_type": ["REG", "REG", "REG", "WC"],
                          "home_team": ["ATL", "CAR", "KC", "BAL"], "away_team": ["NO", "NO", "DEN", "PIT"],
                          "spread_line": [3.0, -1.0, 8.0, 9.5], "total_line": 45.0,
                          "home_coach": ["Raheem Morris", "Dave Canales", "Andy Reid", "John Harbaugh"],
                          "away_coach": ["Dennis Allen", "Dennis Allen", "Sean Payton", "Mike Tomlin"]})
    g = schedule_games(sched, 2024, 10)
    assert list(g["game"]) == ["2024_10_NO_ATL", "2024_10_DEN_KC"] and (g["season_type"] == "REG").all()
    assert list(g["away_coach"]) == ["Darren Rizzi", "Sean Payton"]       # the interim coach, as games_table has him
    assert list(schedule_games(sched, 2024, 9)["away_coach"]) == ["Dennis Allen"]


def test_each_teams_latest_roster():
    from scrimmage.realdata import latest_rosters
    roster = pd.DataFrame({"week": [8, 8, 8, 9, 9, 9], "team": ["CLE", "CLE", "BUF", "BUF", "BUF", "BUF"],
                           "gsis_id": ["c1", "x", "b1", "b1", "x", None]})
    kept = latest_rosters(roster)
    # CLE was off in week 9 (no rows): its week 8 roster; x moved to BUF and is only on his latest
    rows = list(zip(kept["week"], kept["team"], kept["gsis_id"].fillna("")))
    assert rows == [(8, "CLE", "c1"), (9, "BUF", "b1"), (9, "BUF", "x"), (9, "BUF", "")]


@pytest.fixture(scope="module")
def season():
    from scrimmage import models as M
    from scrimmage import teams as T
    from scrimmage.realdata import load_events
    events, games = load_events(REAL_DATA, [2024])
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    model = M.fit(T.with_line_offsets(events, games[games["season_type"] == "REG"]), recent_seasons=[2024])
    return S.Season(2025, REAL_DATA, model=model, qmap=T.QualityMap(model, n=4000, seed=0), fit_seasons=1)


@needs_data
def test_a_weeks_players(season):
    frame = season.players(WEEK)
    passers = frame[frame["passer"]]
    assert (passers["position"] == "QB").all()
    assert len(passers) == frame.groupby(["game", "team"]).ngroups == 2 * len(season.week_games(WEEK))
    assert frame["plays"].between(0.0, 1.0).all()
    unseen_qb = (frame["position"] == "QB") & (frame["games"] == 0)
    assert (frame.loc[unseen_qb, ["targets", "carries"]] == 0).all().all()
    # The lead back of each team gets more designed carries than anyone else on it.
    lead = frame[frame["role"] == "RB1"].set_index(["game", "team"])["carries"]
    most = frame.groupby(["game", "team"])["carries"].max()
    assert (lead.reindex(most.index) == most).mean() > 0.9


@needs_data
def test_nothing_from_the_week_or_after(season):
    before = season.players(WEEK)
    t = 2025 * 100 + WEEK
    history, weeks, out = season.history, season.weeks, season.out
    later = history["t"] >= t
    season.history = history.assign(targets=np.where(later, 40.0, history["targets"]),
                                    carries=np.where(later, 0.0, history["carries"]))
    season.weeks = weeks.assign(played=np.where(weeks["t"] >= t, 0.0, weeks["played"]))
    try:
        after = season.players(WEEK)
    finally:
        season.history, season.weeks, season.out = history, weeks, out
    cols = ["player", "targets", "carries", "db", "plays", "role", "passer"]
    pd.testing.assert_frame_equal(before[cols].reset_index(drop=True), after[cols].reset_index(drop=True))


@needs_data
def test_the_slates_starter_throws(season):
    frame = season.players(WEEK)
    qbs = frame[frame["position"] == "QB"]
    team = qbs.groupby(["game", "team"]).size().idxmax()           # a side with more than one quarterback
    backup = qbs[(qbs["game"] == team[0]) & (qbs["team"] == team[1]) & ~qbs["passer"]].iloc[0]
    slate = pd.DataFrame({"gsis_id": [backup["player"]], "position": ["QB"], "team": [backup["team"]]})
    again = season.players(WEEK, slate)
    thrower = again[(again["game"] == team[0]) & (again["team"] == team[1]) & again["passer"]]
    assert list(thrower["player"]) == [backup["player"]]


@needs_data
def test_a_real_slates_starter_is_its_highest_projected(season):
    frame = season.players(WEEK)
    qbs = frame[frame["position"] == "QB"]
    side = qbs.groupby(["game", "team"]).size().idxmax()                  # a side with more than one quarterback
    two = qbs[(qbs["game"] == side[0]) & (qbs["team"] == side[1])].sort_values("passer", ascending=False).iloc[:2]
    for projections in ([18.0, 0.4], [0.4, 18.0]):
        slate = pd.DataFrame({"gsis_id": two["player"].to_numpy(), "position": "QB", "team": side[1],
                              "mean": projections})
        again = season.players(WEEK, slate)
        thrower = again[(again["game"] == side[0]) & (again["team"] == side[1]) & again["passer"]]
        assert list(thrower["player"]) == [slate.loc[slate["mean"].idxmax(), "gsis_id"]]


@needs_data
def test_a_week_to_come(season):
    played, frame = season.week_games(WEEK), season.players(WEEK)
    games, roster = season.games, season.roster
    season.games = games[~((games["season"] == 2025) & (games["week"] == WEEK))]
    season.roster = roster[~((roster["season"] == 2025) & (roster["week"] == WEEK))]
    try:
        coming = season.week_games(WEEK)
        players = season.players(WEEK, games=coming)
        team = coming["home_team"].iloc[0]
        slate = pd.DataFrame({"gsis_id": [""], "position": ["DST"], "team": [team]})
        theirs = season.week_games(WEEK, slate)
    finally:
        season.games, season.roster = games, roster
    cols = ["game", "home_team", "away_team", "spread_line", "total_line", "home_coach", "away_coach"]
    pd.testing.assert_frame_equal(coming[cols].sort_values("game").reset_index(drop=True),
                                  played[cols].sort_values("game").reset_index(drop=True), check_dtype=False)
    assert list(theirs["game"]) == list(coming.loc[coming["home_team"] == team, "game"])
    # the roster isn't out: the week before's players, each game with its two passers
    assert players["passer"].sum() == 2 * len(coming)
    assert len(set(players["player"]) & set(frame["player"])) > 0.9 * len(frame)


@needs_data
def test_a_regular_out_leaves_his_ball_to_his_position(season):
    frame = season.players(WEEK)
    wr1 = frame[frame["role"] == "WR1"].sort_values("targets").iloc[-1]       # the busiest
    out = season.out
    season.out = pd.concat([out, pd.DataFrame({"season": [2025], "week": [WEEK], "gsis_id": [wr1["player"]],
                                               "report_status": ["Out"]})], ignore_index=True)
    try:
        without = season.players(WEEK)
    finally:
        season.out = out

    def side(f):
        return f[(f["game"] == wr1["game"]) & (f["team"] == wr1["team"])].set_index("player")

    a, b = side(frame), side(without)
    assert wr1["player"] not in b.index
    wrs = b.index[b["position"] == "WR"]
    assert (b.loc[wrs, "targets"] > a.loc[wrs, "targets"]).all()
    others = b.index[b["position"].isin(["RB", "TE"])]
    assert len(others) and np.allclose(b.loc[others, "targets"], a.loc[others, "targets"])


@needs_data
def test_a_week_played_with_its_slate(season):
    frame = season.players(WEEK)
    keep = frame[frame["role"].isin(["QB", "RB1", "WR1", "TE1"])]
    slate = pd.concat([keep[["player", "position", "team"]].rename(columns={"player": "gsis_id"}),
                       pd.DataFrame({"gsis_id": "", "position": "DST", "team": frame["team"].unique()})],
                      ignore_index=True)
    n = 200
    scores, games = season.play(WEEK, slate, n, seed=3)
    assert scores.shape == (len(slate), n) and np.isfinite(scores).all()
    assert len(games) == len(season.week_games(WEEK))
    assert games["sim_home_win"].between(0, 1).all() and games["ml_home_win"].between(0.02, 0.98).all()
    # The draws of one game go together: a quarterback against the other side's defence.
    qb = slate.index[slate["position"] == "QB"]
    opp = {}
    for _, g in season.week_games(WEEK).iterrows():
        opp[S.canon([g["home_team"]])[0]] = S.canon([g["away_team"]])[0]
        opp[S.canon([g["away_team"]])[0]] = S.canon([g["home_team"]])[0]
    dst = {S.canon([t])[0]: i for i, t in zip(slate.index, slate["team"]) if slate.loc[i, "position"] == "DST"}
    corr = [np.corrcoef(scores[i], scores[dst[opp[S.canon([slate.loc[i, "team"]])[0]]]])[0, 1] for i in qb]
    assert np.mean(corr) < -0.2
    # Each side's points sit near what its line implies.
    implied = games["total_line"] / 2 + games["spread_line"] / 2
    assert abs((games["sim_home_pts"] - implied).mean()) < 1.5


@needs_data
def test_shares_fitted_to_projections(season):
    frame = season.players(WEEK)
    keep = frame[frame["role"].isin(["QB", "RB1", "WR1", "WR2", "TE1"])]
    slate = pd.concat([keep[["player", "position", "team", "role"]].rename(columns={"player": "gsis_id"}),
                       pd.DataFrame({"gsis_id": "", "position": "DST", "team": frame["team"].unique()})],
                      ignore_index=True)
    games = season.week_games(WEEK)
    style = season.style(WEEK, games)
    frame = season.lifts(WEEK, season.players(WEEK, slate, games))
    shifts = season.shifts(WEEK, games, frame)
    n = 200
    own, _ = season._play(WEEK, slate, games, style, frame, shifts, n, seed=5)
    own = own.mean(axis=1)
    # Each team's first two wide receivers swap projections: the second is projected for the first's
    # points. One team is projected for half as much again as its games give it.
    proj = pd.Series(own, index=slate.index)
    for team, part in slate.groupby("team"):
        wr = part.index[part["role"].isin(["WR1", "WR2"])]
        if len(wr) == 2:
            proj[wr] = proj[wr[::-1]].to_numpy()
    ball = slate["position"].isin(["RB", "WR", "TE"]).to_numpy()
    rich = slate.loc[ball & slate["role"].isin(["WR1", "WR2"]).to_numpy(), "team"].value_counts().index[0]
    richer = ball & (slate["team"] == rich).to_numpy()
    proj[richer] *= 1.5
    slate = slate.assign(mean=proj.to_numpy())
    fitted, report = season.fit(WEEK, slate, games, style, frame, shifts, rounds=3, n=n, seed=5)
    after, rows = season._play(WEEK, slate, games, style, fitted, shifts, n, seed=6)
    after = after.mean(axis=1)
    wr = slate.index[slate["role"].isin(["WR1", "WR2"]) & ~richer]
    miss = np.abs(np.log(slate.loc[wr, "mean"] / np.maximum(own[wr], 0.05)))
    left = np.abs(np.log(slate.loc[wr, "mean"] / np.maximum(after[wr], 0.05)))
    assert left.mean() < 0.5 * miss.mean()
    assert np.allclose(report["start"], own, rtol=0.25, atol=1.5)
    # The ball moves between a team's players; its points stay on the line, and the team projected
    # for half as much again keeps what its games give it.
    implied = rows["total_line"] / 2 + rows["spread_line"] / 2
    assert abs((rows["sim_home_pts"] - implied).mean()) < 1.5
    assert abs(np.log(after[richer].sum() / own[richer].sum())) < 0.15
    # Played with its projections, a slate's points are its games' plays with the fitted shares:
    # nothing after the plays moves them. The report holds each player's average before the fit
    # and as played.
    rounds, sims = season.fit_rounds, season.fit_sims
    season.fit_rounds, season.fit_sims = 1, 100
    try:
        scores, _ = season.play(WEEK, slate, 100, seed=7)
    finally:
        season.fit_rounds, season.fit_sims = rounds, sims
    fitted, _ = season.fit(WEEK, slate, games, style, frame, shifts, rounds=1, n=100, seed=7)
    plays, _ = season._play(WEEK, slate, games, style, fitted, shifts, 100, seed=7)
    np.testing.assert_array_equal(scores, plays)
    np.testing.assert_allclose(season.report["own"], plays.mean(axis=1, dtype=np.float64))
    assert {"start", "own"} <= set(season.report.columns) and "scale" not in season.report


@needs_data
def test_batches_played_on_workers_as_here(season):
    """A week played in batches in worker processes comes out as the same batches played here:
    the first batch as a run of its size, the second a slate of its own."""
    frame = season.players(WEEK)
    keep = frame[frame["role"].isin(["QB", "RB1", "WR1", "TE1"])]
    slate = pd.concat([keep[["player", "position", "team"]].rename(columns={"player": "gsis_id"}),
                       pd.DataFrame({"gsis_id": "", "position": "DST", "team": frame["team"].unique()})],
                      ignore_index=True)
    here, games_here = season.play(WEEK, slate, 120, seed=4, batch=60)
    there, games_there = season.play(WEEK, slate, 120, seed=4, batch=60, workers=2)
    assert here.shape == (len(slate), 120) and np.isfinite(here).all()
    np.testing.assert_array_equal(here, there)
    pd.testing.assert_frame_equal(games_here, games_there)
    first, _ = season.play(WEEK, slate, 60, seed=4)
    np.testing.assert_array_equal(here[:, :60], first)
    assert not np.array_equal(here[:, :60], here[:, 60:])


def test_plays_dealt_into_slates():
    """Fewer plays of each game dealt out into more slates (deal): a game's players keep sharing
    each play, every play goes to as many slates (give or take one), each tenth of the slates
    has plays of its own, and two games' plays are dealt independently."""
    games = pd.DataFrame({"home_team": ["LA", "C"], "away_team": ["B", "D"]})
    slate = pd.DataFrame({"team": ["LAR", "B", "C", "D", "E"]})
    game = S.game_rows(slate, games)
    assert game.tolist() == [0, 0, 1, 1, -1]
    k = 1000
    scores = (np.arange(k)[None, :] + 10000 * np.arange(5)[:, None]).astype(np.float32)
    for n in (5000, 4999):
        dealt = S.deal(scores, game, n, np.random.default_rng(0))
        play = (dealt - 10000 * np.arange(5)[:, None]).astype(int)
        assert dealt.shape == (5, n)
        assert (play[1] == play[0]).all() and (play[3] == play[2]).all()
        assert (dealt[4] == 0).all()
        for row in (0, 2):
            assert np.isin(np.bincount(play[row], minlength=k), [n // k, n // k + 1]).all()
            edges = n * np.arange(11) // 10
            for part in range(10):
                assert (play[row, edges[part]:edges[part + 1]] // (k // 10) == part).all()
        assert (play[0] == play[2]).mean() < 0.05


def small_slate(season, roles=("QB", "RB1", "WR1", "TE1")):
    frame = season.players(WEEK)
    keep = frame[frame["role"].isin(list(roles))]
    return pd.concat([keep[["player", "position", "team"]].rename(columns={"player": "gsis_id"}),
                      pd.DataFrame({"gsis_id": "", "position": "DST", "team": frame["team"].unique()})],
                     ignore_index=True)


@needs_data
def test_fewer_plays_dealt_into_the_slates(season):
    """A week played 60 times and dealt into 150 slates: every slate of a game is one of the 60
    plays a run of 60 has, for all the game's players at once; the games' rows are that run's."""
    slate = small_slate(season)
    dealt, rows = season.play(WEEK, slate, 150, seed=4, plays=60)
    plays, rows_60 = season.play(WEEK, slate, 60, seed=4)
    assert dealt.shape == (len(slate), 150)
    pd.testing.assert_frame_equal(rows, rows_60)
    game = S.game_rows(slate, season.week_games(WEEK, slate))
    for g in np.unique(game[game >= 0]):
        at = np.flatnonzero(game == g)
        had = {tuple(col) for col in plays[at].T}
        assert all(tuple(col) in had for col in dealt[at].T)
    assert len({tuple(col) for col in dealt.T}) > 60


@needs_data
def test_share_fit_kept_for_a_later_run(season, monkeypatch):
    """A slate's share fit is kept: a later run with the same fit seed plays afresh on it, as a
    run fitting with that seed itself would; another fit seed fits again."""
    slate = small_slate(season, ("QB", "RB1", "WR1", "WR2", "TE1"))
    rng = np.random.default_rng(1)
    slate["mean"] = np.where(slate["position"] == "DST", 6.0, rng.uniform(4, 20, len(slate)))
    seeds, fit = [], season.fit
    monkeypatch.setattr(season, "fit", lambda *a, **k: seeds.append(k["seed"]) or fit(*a, **k))
    monkeypatch.setattr(season, "fit_rounds", 1)
    monkeypatch.setattr(season, "fit_sims", 40)
    first, _ = season.play(WEEK, slate, 40, seed=7)
    again, _ = season.play(WEEK, slate, 40, seed=8, fit_seed=7)
    season.play(WEEK, slate, 40, seed=8, fit_seed=9)
    assert seeds == [7, 9]
    assert not np.array_equal(first, again)
    season.fits.clear()
    fresh, _ = season.play(WEEK, slate, 40, seed=8, fit_seed=7)
    assert seeds == [7, 9, 7]
    np.testing.assert_array_equal(fresh, again)
    assert {"start", "own"} <= set(season.report.columns)


@needs_data
def test_out_players_sit_but_the_slates_injured_play(season):
    frame = season.players(WEEK)
    wr1 = frame[frame["role"] == "WR1"].sort_values("targets").iloc[-1]       # the busiest
    slate = pd.DataFrame({"gsis_id": [wr1["player"]], "position": ["WR"], "team": [wr1["team"]]})
    listed = season.out
    season.out = pd.concat([listed, pd.DataFrame({"season": [2025], "week": [WEEK], "gsis_id": [wr1["player"]],
                                                  "report_status": ["Out"]})], ignore_index=True)
    try:
        injured = season.players(WEEK, slate)              # listed Out, but on the slate: the later word
        benched = season.players(WEEK, slate, out={wr1["player"]})
    finally:
        season.out = listed
    assert wr1["player"] in set(injured["player"])
    assert wr1["player"] not in set(benched["player"])
    assert wr1["player"] not in set(season.players(WEEK, out={wr1["player"]})["player"])


@needs_data
def test_a_real_slate_lists_who_plays(season):
    """A real slate (listed) is the later word on who plays: on a team it has, a back, receiver or
    tight end it leaves off, or projects at 0, doesn't play, and their ball goes to the players it
    lists; a quarterback it leaves off still plays, and a team it doesn't have is as it was."""
    frame = season.players(WEEK)
    wr1 = frame[frame["role"] == "WR1"].sort_values("targets").iloc[-1]       # the busiest
    side = frame[(frame["game"] == wr1["game"]) & (frame["team"] == wr1["team"])]
    rb1 = side[side["role"] == "RB1"].iloc[0]
    ball = side[side["position"].isin(["RB", "WR", "TE"]) & (side["player"] != wr1["player"])]
    slate = pd.DataFrame({"gsis_id": ball["player"].to_numpy(), "position": ball["position"].to_numpy(),
                          "team": wr1["team"], "mean": np.where(ball["player"] == rb1["player"], 0.0, 6.0)})
    loose, strict = season.players(WEEK, slate), season.players(WEEK, slate, listed=True)

    def on(f, same=True):
        here = (f["game"] == wr1["game"]) & (f["team"] == wr1["team"])
        return f[here if same else ~here].set_index(["game", "team", "player"])

    a, b = on(loose), on(strict)
    players = set(b.index.get_level_values("player"))
    assert {wr1["player"], rb1["player"]} <= set(a.index.get_level_values("player"))
    assert wr1["player"] not in players and rb1["player"] not in players
    assert list(b.index[b["passer"]]) == list(a.index[a["passer"]])
    wrs = b.index[b["position"] == "WR"]
    assert len(wrs) and (b.loc[wrs, "targets"] > a.loc[wrs, "targets"]).all()
    cols = ["position", "targets", "carries", "plays"]
    pd.testing.assert_frame_equal(on(loose, False)[cols], on(strict, False)[cols])
