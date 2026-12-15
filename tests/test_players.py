"""Players on the ball in simulated games (scrimmage.players) and the real side of the
players measure (scrimmage.roles)."""
import os

import numpy as np
import pandas as pd
import pytest

from scrimmage import players as P
from scrimmage import roles as Ro
from scrimmage.engine import CODE, simulate

REAL_DATA = "data/raw/pbp"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REAL_DATA, "play_by_play_2025.csv.gz")),
                                reason="needs downloaded play-by-play")


def roster_rows(game=0, side=0, wr=(6.0, 4.0, 2.0, 0.5), rb=(14.0, 4.0), te=(3.0, 1.0)):
    """A side's players: a quarterback who throws, receivers with targets at every depth and
    backs with carries, the weights given per player in order."""
    rows = [{"player": f"qb{side}", "position": "QB", "t0": 0, "t1": 0, "t2": 0, "r0": 2.0, "r1": 0.3, "passer": True}]
    for i, w in enumerate(wr):
        rows.append({"player": f"wr{side}{i + 1}", "position": "WR", "t0": 0.2 * w, "t1": 0.5 * w, "t2": 0.3 * w,
                     "r0": 0, "r1": 0, "passer": False})
    for i, w in enumerate(rb):
        rows.append({"player": f"rb{side}{i + 1}", "position": "RB", "t0": 0.15 * w, "t1": 0.02 * w, "t2": 0,
                     "r0": w, "r1": 0.1 * w, "passer": False})
    for i, w in enumerate(te):
        rows.append({"player": f"te{side}{i + 1}", "position": "TE", "t0": 0.3 * w, "t1": 0.5 * w, "t2": 0.2 * w,
                     "r0": 0, "r1": 0, "passer": False})
    return pd.DataFrame(rows).assign(game=game, side=side)


def one_game(**kw):
    return P.Rosters.from_frame(pd.concat([roster_rows(0, 0, **kw), roster_rows(0, 1, **kw)]), 1)


def plays(m, **cols):
    base = {"event": np.full(m, CODE["pass"]), "complete": np.zeros(m), "interception": np.zeros(m),
            "fumble_lost": np.zeros(m), "target": np.ones(m), "scored": np.zeros(m, dtype=bool),
            "air_yards": np.full(m, 8.0), "yards": np.zeros(m), "gain": np.zeros(m), "yl": np.full(m, 50.0)}
    base.update({k: np.asarray(v) for k, v in cols.items()})
    return base


def test_rosters_put_the_passer_first_and_players_by_weight():
    r = one_game()
    assert r.player.shape[:2] == (1, 2) and r.passer[0, 0] == 0 and r.player[0, 0, 0] == "qb0"
    weights = r.targets[0, 0].sum(axis=1) + r.carries[0, 0].sum(axis=1)
    assert (np.diff(weights[1:9]) <= 0).all()
    assert set(r.position[0, 1]) == {"QB", "WR", "RB", "TE"}
    twice = r.repeat(3)
    assert twice.player.shape[0] == 3 and (twice.player[2] == r.player[0]).all()


def test_players_are_picked_by_their_weights_at_each_depth():
    r = one_game()
    table = P._cumulative(r.targets)
    assert table.shape == (1, 2, P.N_AIR + 1, r.player.shape[2])
    u = np.random.default_rng(0).random(200000)
    for depth in range(P.N_AIR + 1):
        picks = P._pick(np.repeat(table[0, 0, depth][None], len(u), axis=0), u)
        w = r.targets[0, 0, :, depth] if depth < P.N_AIR else r.targets[0, 0].sum(axis=1)
        share = np.bincount(picks, minlength=len(w)) / len(u)
        assert np.abs(share - w / w.sum()).max() < 0.005
    # A depth nobody is thrown to at falls back on everyone's targets; nobody to pick gives -1.
    w = np.zeros((1, 1, 3, 2))
    w[0, 0, :, 0] = [1.0, 3.0, 0.0]
    t = P._cumulative(w)
    assert np.allclose(t[0, 0, 1], t[0, 0, 2]) and np.allclose(t[0, 0, 1], [0.25, 1.0, 1.0])
    assert (P._pick(np.zeros((4, 3)), np.full(4, 0.5)) == -1).all()


def test_box_credits_each_play_to_its_players():
    r = one_game()
    box = P.Box(r, np.random.default_rng(1), exit_rate={})
    g, s = np.zeros(1, dtype=int), np.zeros(1, dtype=int)
    slots = list(r.player[0, 0])

    def line(name, who):
        return box.stats[name][0, 0, slots.index(who)]
    # A 25-yard touchdown pass.
    box.on_play(g, s, plays(1, complete=[1], scored=[True], yards=[25.0], air_yards=[20.0]))
    assert line("pass_att", "qb0") == 1 and line("pass_yards", "qb0") == 25 and line("pass_td", "qb0") == 1
    assert box.stats["receptions"][0, 0].sum() == 1 and box.stats["rec_yards"][0, 0].sum() == 25
    assert box.stats["rec_td"][0, 0].sum() == 1 and box.stats["targets"][0, 0].sum() == 1
    caught = int(np.argmax(box.stats["receptions"][0, 0]))
    assert r.targets[0, 0, caught, 2] > 0                 # a deep throw goes to someone thrown deep to
    # A throw away (no target) and an interception: the quarterback's line only.
    g2, s2 = np.zeros(2, dtype=int), np.zeros(2, dtype=int)
    box.on_play(g2, s2, plays(2, target=[0, 1], interception=[0, 1]))
    assert line("pass_att", "qb0") == 3 and line("interceptions", "qb0") == 1
    assert box.stats["targets"][0, 0].sum() == 2
    # A run inside the 5 for a touchdown, a scramble, and a sack with a fumble lost.
    box.on_play(g, s, plays(1, event=[CODE["run"]], yl=[3.0], yards=[3.0], scored=[True]))
    assert box.stats["carries"][0, 0].sum() == 1 and box.stats["rush_td"][0, 0].sum() == 1
    assert box.stats["rush_yards"][0, 0].sum() == 3
    box.on_play(g2, s2, plays(2, event=[CODE["scramble"], CODE["sack"]], yards=[7.0, -6.0], fumble_lost=[0, 1]))
    assert line("carries", "qb0") == 1 and line("rush_yards", "qb0") == 7 and line("fumbles_lost", "qb0") == 1
    assert box.stats["carries"][0, 0].sum() == 2
    # Nothing reaches the other side.
    assert all(box.stats[k][0, 1].sum() == 0 for k in P.STATS)


def test_a_catch_and_fumble_is_charged_to_the_receiver():
    r = one_game()
    box = P.Box(r, np.random.default_rng(2), exit_rate={})
    box.on_play(np.zeros(1, dtype=int), np.ones(1, dtype=int), plays(1, complete=[1], yards=[9.0], fumble_lost=[1]))
    who = int(np.argmax(box.stats["receptions"][0, 1]))
    assert box.stats["fumbles_lost"][0, 1, who] == 1 and box.stats["fumbles_lost"][0, 1].sum() == 1


def test_a_player_who_leaves_hands_on_to_the_one_below_the_starters():
    """A wide receiver who leaves (here every one of them, after the first team play) hands their
    later targets to the fourth receiver; a lead back hands carries mostly to the second."""
    r = one_game()
    box = P.Box(r, np.random.default_rng(3), exit_rate={})
    slots = list(r.player[0, 0])
    box.exit_at[0, 0, [slots.index(p) for p in ("wr01", "wr02", "wr03", "rb01")]] = 0.5   # gone after the first play
    m = 6000
    g, s = np.zeros(m, dtype=int), np.zeros(m, dtype=int)
    box.on_play(g, s, plays(m, air_yards=np.full(m, 8.0)))
    targets = box.stats["targets"][0, 0]
    assert targets[[slots.index(f"wr0{i}") for i in (1, 2, 3)]].sum() == 0
    assert targets[slots.index("wr04")] > 0.4 * m
    box.on_play(g, s, plays(m, event=np.full(m, CODE["run"])))
    carries = box.stats["carries"][0, 0]
    assert carries[slots.index("rb01")] < 0.01 * m and carries[slots.index("rb02")] > 0.7 * m


def test_two_point_tries_go_to_passer_and_receiver_or_to_a_runner():
    r = one_game()
    box = P.Box(r, np.random.default_rng(4), exit_rate={})
    m = 20000
    box.on_try(np.zeros(m, dtype=int), np.zeros(m, dtype=int))
    passes = box.stats["two_pt"][0, 0].sum() - m          # a pass credits two players, a run one
    assert abs(passes / m - P.TRY_PASS) < 0.015
    assert box.stats["two_pt"][0, 0, 0] > passes          # the quarterback throws them and runs some in
    assert box.stats["two_pt"][0, 1].sum() == 0


def test_draftkings_points():
    s = {k: np.zeros(3) for k in P.STATS}
    s["pass_yards"] = np.array([300.0, 299.0, 0.0])
    s["pass_td"] = np.array([2.0, 0.0, 0.0])
    s["interceptions"] = np.array([1.0, 0.0, 0.0])
    s["receptions"] = np.array([0.0, 0.0, 8.0])
    s["rec_yards"] = np.array([0.0, 0.0, 100.0])
    s["rec_td"] = np.array([0.0, 0.0, 1.0])
    s["two_pt"] = np.array([0.0, 1.0, 0.0])
    s["fumbles_lost"] = np.array([0.0, 0.0, 1.0])
    assert np.allclose(P.draftkings(s), [12 + 8 - 1 + 3, 11.96 + 2, 8 + 10 + 6 + 3 - 1])
    box = {k: np.zeros((2, 2)) for k in ("points", "sacks", "interceptions", "fumbles_lost", "defence_td", "return_td",
                                         "safeties")}
    box["points"][1] = [0.0, 20.0]
    box["sacks"][1] = [3.0, 0.0]
    box["defence_td"][1] = [0.0, 1.0]           # a pick-six thrown by team 0: not counted as allowed by team 0
    assert np.allclose(P.defence_points(box, 0), [10 + 3, 4])


@pytest.fixture(scope="module")
def fitted():
    from scrimmage import models as M
    from scrimmage.realdata import load_events
    events, _ = load_events(REAL_DATA, [2025])
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    return events, M.fit(events, recent_seasons=[2025])


@needs_data
def test_simulated_lines_add_up(fitted):
    """Over simulated games the players' lines add up to the team's: every completion is a
    reception, the quarterback's yards are the receivers', touchdowns and carries match."""
    events, model = fitted
    assert events.loc[events["event"] == "pass", "target"].mean() > 0.9
    n = 300
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s) for g in range(n) for s in (0, 1)]), n)
    box = P.Box(r, np.random.default_rng(5))
    stats, _ = simulate(model, n, np.random.default_rng(6), on_play=box.on_play, on_try=box.on_try)
    b = box.stats
    assert np.array_equal(b["completions"].sum(axis=2).T, stats["completions"])
    assert np.array_equal(b["pass_att"].sum(axis=2).T, stats["pass_att"])
    assert np.array_equal(b["receptions"].sum(axis=2).T, stats["completions"])
    assert np.allclose(b["rec_yards"].sum(axis=2), b["pass_yards"].sum(axis=2))
    assert np.array_equal(b["rec_td"].sum(axis=2).T, stats["pass_td"])
    assert np.array_equal(b["carries"].sum(axis=2).T, stats["rush_att"])
    assert np.array_equal(b["rush_td"].sum(axis=2).T, stats["rush_td"])
    assert np.array_equal(b["interceptions"].sum(axis=2).T, stats["interceptions"])
    assert np.array_equal(b["fumbles_lost"].sum(axis=2).T, stats["fumbles_lost"])
    # Credited yards leave out penalties after the play: close to the team's, a little under.
    assert 0.93 < b["pass_yards"].sum() / stats["pass_yards"].sum() < 1.01
    # Two-point conversions: the quarterback's share of them is the passes'.
    assert b["two_pt"].sum() > 0
    points = P.draftkings(b)
    assert points.shape == (n, 2, r.player.shape[2]) and points[:, :, 0].mean() > 10


def test_real_lines_and_usage_from_plays():
    pp = pd.DataFrame([
        # game, team, event, passer, receiver, rusher, fumbler, complete, int, fumble_lost, yards, td, air, yl, good
        ("g1", "A", "pass", "q", "w", None, None, 1, 0, 0, 30.0, 1, 25.0, 30.0, 0),
        ("g1", "A", "pass", "q", "t", None, None, 0, 1, 0, 0.0, 0, 5.0, 60.0, 0),
        ("g1", "A", "pass", "q", None, None, None, 0, 0, 0, 0.0, 0, None, 60.0, 0),
        ("g1", "A", "run", None, None, "r", "r", 0, 0, 1, 4.0, 0, None, 40.0, 0),
        ("g1", "A", "run", None, None, "r", None, 0, 0, 0, 2.0, 1, None, 2.0, 0),
        ("g1", "A", "scramble", "q", None, "q", None, 0, 0, 0, 9.0, 0, None, 50.0, 0),
        ("g1", "A", "sack", "q", None, None, None, 0, 0, 0, -7.0, 0, None, 50.0, 0),
        ("g1", "A", "two_pass", "q", "w", None, None, 1, 0, 0, 2.0, 0, 2.0, 2.0, 1),
    ], columns=["game", "team", "event", "passer", "receiver", "rusher", "fumbler", "complete", "interception",
                "fumble_lost", "yards", "td", "air_yards", "yl", "two_good"])
    lines = Ro.real_lines(pp).set_index("player")
    assert lines.loc["q", "pass_att"] == 3 and lines.loc["q", "pass_yards"] == 30 and lines.loc["q", "pass_td"] == 1
    assert lines.loc["q", "interceptions"] == 1 and lines.loc["q", "carries"] == 1 and lines.loc["q", "rush_yards"] == 9
    assert lines.loc["w", "targets"] == 1 and lines.loc["w", "rec_td"] == 1 and lines.loc["w", "two_pt"] == 1
    assert lines.loc["q", "two_pt"] == 1 and lines.loc["t", "targets"] == 1 and lines.loc["t", "receptions"] == 0
    assert lines.loc["r", "carries"] == 2 and lines.loc["r", "rush_td"] == 1 and lines.loc["r", "fumbles_lost"] == 1
    counts = Ro.usage_counts(pp).set_index("player")
    assert counts.loc["w", "t2"] == 1 and counts.loc["t", "t1"] == 1
    assert counts.loc["r", "r0"] == 1 and counts.loc["r", "r1"] == 1 and counts.loc["q", "db"] == 5


def test_each_game_gets_the_players_share_from_their_other_games():
    roster = pd.DataFrame({"game": ["g1", "g2", "g3", "g1", "g2"], "season": 2025, "week": [1, 2, 3, 1, 2],
                           "team": "A", "player": ["w", "w", "w", "x", "x"], "position": "WR", "snaps": 30})
    counts = pd.DataFrame({"game": ["g1", "g2", "g3", "g1"], "team": "A", "player": ["w", "w", "w", "x"],
                           "t0": [0, 0, 0, 0], "t1": [6, 3, 0, 2], "t2": [0, 0, 0, 0], "r0": 0, "r1": 0, "db": 0})
    exp = Ro.expected_usage(roster, counts, prior_games=1.0).set_index(["game", "player"])
    prior = 0.25 * 1.5                       # a wide receiver's intermediate targets before any record
    assert np.isclose(exp.loc[("g1", "w"), "t1"], (3 + 0 + prior) / 3)
    assert np.isclose(exp.loc[("g3", "w"), "t1"], (6 + 3 + prior) / 3)
    assert np.isclose(exp.loc[("g1", "x"), "t1"], (0 + prior) / 2)
    assert exp.loc[("g1", "w"), "games"] == 2


def test_roles_follow_the_shares():
    exp = pd.DataFrame({"game": "g", "team": "A", "player": ["q1", "q2", "a", "b", "c", "d", "e", "f"],
                        "position": ["QB", "QB", "WR", "WR", "WR", "RB", "RB", "TE"],
                        "t0": [0, 0, 1, 2, 0.5, 1, 0.2, 1], "t1": [0, 0, 3, 5, 0.5, 0, 0, 2], "t2": 0.0,
                        "r0": [2, 5, 0, 0, 0, 12, 3, 0], "r1": 0.0, "db": [35, 2, 0, 0, 0, 0, 0, 0],
                        "games": 8})
    got = Ro.assign_roles(exp).set_index("player")
    assert got.loc["q1", "passer"] and not got.loc["q2", "passer"]
    assert [got.loc[p, "role"] for p in ("q1", "b", "a", "c", "d", "e", "f", "q2")] == \
        ["QB", "WR1", "WR2", "WR3", "RB1", "RB2", "TE1", ""]


@needs_data
def test_players_leave_the_games_as_they_were(fitted):
    """The player layer draws from its own random numbers: the same games are played with or
    without it."""
    _, model = fitted
    n = 200
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s) for g in range(n) for s in (0, 1)]), n)
    box = P.Box(r, np.random.default_rng(8))
    with_players, _ = simulate(model, n, np.random.default_rng(9), on_play=box.on_play, on_try=box.on_try)
    without, _ = simulate(model, n, np.random.default_rng(9))
    assert all(np.array_equal(with_players[k], without[k]) for k in without)
