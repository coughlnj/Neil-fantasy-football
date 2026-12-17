"""Players on the ball in simulated games (scrimmage.players) and the real side of the
players measure (scrimmage.roles)."""
import os

import numpy as np
import pandas as pd
import pytest

from scrimmage import models as M
from scrimmage import players as P
from scrimmage import roles as Ro
from scrimmage.engine import CODE, simulate

REAL_DATA = "data/raw/pbp"
USAGE_COLS = ["targets", "carries"]
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REAL_DATA, "play_by_play_2025.csv.gz")),
                                reason="needs downloaded play-by-play")


def roster_rows(game=0, side=0, wr=(6.0, 4.0, 2.0, 0.5), rb=(14.0, 4.0), te=(3.0, 1.0), lifts=None):
    """A side's players: a quarterback who throws and runs some, wide receivers and tight ends
    with targets a game, and backs with carries and a fifth as many targets (the weights given
    per player, in order). lifts: {position: {lift column: value}}; the rest are 1."""
    rows = [{"player": f"qb{side}", "position": "QB", "targets": 0.0, "carries": 2.3, "passer": True}]
    for name, position, weights in (("wr", "WR", wr), ("rb", "RB", rb), ("te", "TE", te)):
        for i, w in enumerate(weights):
            rows.append({"player": f"{name}{side}{i + 1}", "position": position, "passer": False,
                         "targets": 0.2 * w if position == "RB" else w, "carries": w if position == "RB" else 0.0})
    frame = pd.DataFrame(rows).assign(game=game, side=side)
    for position, values in (lifts or {}).items():
        for column, v in values.items():
            frame.loc[frame["position"] == position, column] = v
    return frame


def one_game(**kw):
    return P.Rosters.from_frame(pd.concat([roster_rows(0, 0, **kw), roster_rows(0, 1, **kw)]), 1)


def plays(m, **cols):
    base = {"event": np.full(m, CODE["pass"]), "complete": np.zeros(m), "interception": np.zeros(m),
            "fumble_lost": np.zeros(m), "target": np.ones(m), "scored": np.zeros(m, dtype=bool),
            "air_yards": np.full(m, 8.0), "yards": np.zeros(m), "gain": np.zeros(m), "yl": np.full(m, 50.0)}
    base.update({k: np.asarray(v) for k, v in cols.items()})
    return base


def unknown_levels(m):
    return {d: np.full(m, -1) for d in P.SITUATIONS}


def test_rosters_put_the_passer_first_and_players_by_weight():
    r = one_game(lifts={"TE": {"t_zone0": 2.5}})
    assert r.player.shape[:2] == (1, 2) and r.passer[0, 0] == 0 and r.player[0, 0, 0] == "qb0"
    weights = r.targets[0, 0] + r.carries[0, 0]
    assert (np.diff(weights[1:]) <= 0).all()
    assert set(r.position[0, 1]) == {"QB", "WR", "RB", "TE"}
    slots = list(r.player[0, 0])
    at = P.TARGET_AT["zone"]
    assert r.target_lift[0, 0, slots.index("te01"), at] == 2.5 and r.target_lift[0, 0, slots.index("wr01"), at] == 1
    assert r.target_lift.shape == (1, 2, 9, P.N_TARGET_LEVELS) and r.carry_lift.shape == (1, 2, 9, P.N_CARRY_LEVELS)
    assert (r.carry_lift == 1).all()
    thrice = r.repeat(3)
    assert thrice.player.shape[0] == 3 and (thrice.player[2] == r.player[0]).all()
    assert (thrice.target_lift[2] == r.target_lift[0]).all()


def test_lift_columns_follow_the_dimensions():
    cols = P.lift_columns("targets")
    assert len(cols) == P.N_TARGET_LEVELS == sum(len(P.SITUATIONS[d]) for d in P.TARGET_DIMS)
    assert cols[0] == "t_depth0" and cols[P.TARGET_AT["zone"]] == "t_zone0"
    assert P.lift_columns("carries")[P.CARRY_AT["down"] + 2] == "c_down2" and "depth" not in P.CARRY_DIMS


def test_situation_levels():
    air = [-5, -3, -2, 0, 1, 2, 3, 5, 6, 9, 10, 14, 15, 24, 25, np.nan]
    assert list(P.situation({"air_yards": air}, len(air))["depth"]) == \
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, -1]
    yl = [1, 5, 6, 10, 11, 20, 21, 99]
    assert list(P.situation({"yl": yl}, len(yl))["zone"]) == [0, 0, 1, 1, 2, 2, 3, 3]
    down = [1, 2, 3, 4, 3, 3, 3, 4, np.nan, 0]
    togo = [10, 3, 1, 3, 4, 6, 7, 15, 10, 0]
    assert list(P.situation({"down": down, "togo": togo}, len(down))["down"]) == [0, 1, 2, 2, 3, 3, 4, 4, -1, -1]
    # Quarter, seconds left in the half, the offence's lead.
    state = [(1, 900, 0, 0), (2, 120, 3, 1), (2, 121, 3, 0), (4, 100, -20, 4), (4, 100, 10, 2), (4, 100, 8, 1),
             (4, 600, -16, 2), (4, 600, 8, 0), (3, 500, 17, 3), (3, 500, -16, 0), (5, 60, 0, 0), (np.nan, 60, 0, -1)]
    qtr, hs, diff, want = (list(x) for x in zip(*state))
    assert list(P.situation({"qtr": qtr, "half_sec": hs, "diff": diff}, len(qtr))["state"]) == want
    got = P.situation({"personnel": [0, 3, 4, np.nan, 7, -1], "shotgun": [0, 1, np.nan, 1, 0, 1]}, 6)
    assert list(got["personnel"]) == [0, 3, 4, -1, -1, -1] and list(got["shotgun"]) == [0, 1, -1, 1, 0, 1]
    assert all((v == -1).all() for v in P.situation({}, 3).values())


def test_result_levels():
    """How a target ended: not caught; caught, by the yards after the catch; a touchdown from 5
    yards or less, or from farther out; unknown without the air yards of a catch (a touchdown or
    a miss needs none). What a designed carry gained, or a touchdown by how far out it began."""
    complete = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, np.nan]
    scored = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0]
    yards = [0, 8, 9, 10, 13, 17, 18, 40, 4, 30, 5, 6, 0]
    air = [8, 8, 8, 8, 8, 8, 8, 8, 4, 10, np.nan, np.nan, 3]
    yl = [50, 50, 50, 50, 50, 50, 50, 50, 4, 30, 50, 6, 50]
    got = P.situation({"complete": complete, "scored": scored, "yards": yards, "air_yards": air, "yl": yl}, 13)
    assert list(got["catch"]) == [0, 1, 2, 2, 3, 4, 5, 6, P.CATCH_TD, P.CATCH_TD + 1, -1, P.CATCH_TD + 1, -1]
    assert P.SITUATIONS["catch"][P.CATCH_TD].startswith("touchdown") and len(P.SITUATIONS["catch"]) == P.CATCH_TD + 2
    gained = [-3, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 14, 15, 19, 20, 50, 1, 2, 3, 5, 6, 30, np.nan]
    scored = [0] * 17 + [1] * 6 + [0]
    yl = [50] * 17 + [1, 2, 3, 5, 6, 30, 50]
    got = P.situation({"complete": np.zeros(24), "scored": scored, "yards": gained, "yl": yl}, 24)
    assert list(got["gain"]) == [0, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8] + [P.GAIN_TD] * 2 \
        + [P.GAIN_TD + 1] * 2 + [P.GAIN_TD + 2] * 2 + [-1]
    assert len(P.SITUATIONS["gain"]) == P.GAIN_TD + 3 and (got["catch"] == -1).all()     # no air yards given
    # The results are the last dimension of each kind; a two-point try's result is unknown.
    assert P.TARGET_DIMS[-1] == "catch" and P.CARRY_DIMS[-1] == "gain" and "catch" not in P.TRY_LEVELS


def test_pick_follows_the_weights():
    w = np.array([[1.0, 3.0, 0.0, 6.0]])
    u = np.random.default_rng(0).random(200000)
    share = np.bincount(P._pick(np.repeat(w, len(u), axis=0), u), minlength=4) / len(u)
    assert np.abs(share - w[0] / w[0].sum()).max() < 0.005 and share[2] == 0
    assert (P._pick(np.zeros((4, 3)), np.full(4, 0.5)) == -1).all()


def test_weights_multiply_the_lifts_in_the_plays_levels():
    r = one_game(lifts={"WR": {"t_depth7": 2.0, "t_zone0": 0.5}, "TE": {"t_personnel3": 3.0},
                        "RB": {"c_down2": 0.25}})
    box = P.Box(r, np.random.default_rng(0), exit_rate={}, swing={}, qb_exit=0)
    g, s = np.zeros(3, dtype=int), np.zeros(3, dtype=int)
    levels = unknown_levels(3)
    levels["depth"] = np.array([7, 7, -1])
    levels["zone"] = np.array([0, 3, 0])
    levels["personnel"] = np.array([3, 0, 3])
    pos = r.position[0, 0]
    wr, te = pos == "WR", pos == "TE"
    expect = np.tile(r.targets[0, 0], (3, 1))
    expect[0, wr] *= 2.0 * 0.5                  # 25+ yards, at the goal line, in 13 personnel
    expect[0, te] *= 3.0
    expect[1, wr] *= 2.0                        # 25+ yards, far from the goal line, in 11
    expect[2, wr] *= 0.5                        # depth unknown, at the goal line, in 13
    expect[2, te] *= 3.0
    assert np.allclose(box._weights("targets", g, s, levels), expect)
    short = unknown_levels(1)
    short["down"] = np.array([2])
    expect = r.carries[0, 0] * np.where(pos == "RB", 0.25, 1.0)
    assert np.allclose(box._weights("carries", g[:1], s[:1], short)[0], expect)


def test_targets_and_carries_follow_the_situation():
    """A tight end nobody throws to deep gets none of the deep throws, backs lifted at the goal
    line get more of the carries there, and the counts by situation say so."""
    r = one_game(lifts={"TE": {"t_depth7": 0.0}, "RB": {"c_zone0": 3.0}})
    box = P.Box(r, np.random.default_rng(7), exit_rate={}, track=True, swing={})
    m = 40000
    g, s = np.zeros(m, dtype=int), np.zeros(m, dtype=int)
    pos = r.position[0, 0]
    box.on_play(g, s, plays(m, air_yards=np.full(m, 30.0)))
    t = box.stats["targets"][0, 0]
    w = r.targets[0, 0] * (pos != "TE")
    assert t[pos == "TE"].sum() == 0 and np.abs(t / m - w / w.sum()).max() < 0.01
    counts = box.situations["targets"][0, 0]
    assert np.array_equal(counts[:, P.TARGET_AT["depth"] + 7], t)
    assert np.array_equal(counts[:, P.TARGET_AT["zone"] + 3], t)       # 50 yards out
    assert counts[:, P.TARGET_AT["down"]:P.TARGET_AT["catch"]].sum() == 0     # no other situation known
    assert np.array_equal(counts[:, P.TARGET_AT["catch"]], t)          # and none caught
    box.on_play(g, s, plays(m, event=np.full(m, CODE["run"]), yl=np.full(m, 3.0)))
    c = box.stats["carries"][0, 0]
    w = r.carries[0, 0] * np.where(pos == "RB", 3.0, 1.0)
    assert np.abs(c / m - w / w.sum()).max() < 0.01
    assert np.array_equal(box.situations["carries"][0, 0, :, P.CARRY_AT["zone"]], c)


def test_targets_and_carries_follow_the_result():
    """A tight end who never fails to catch gets none of the passes that fall incomplete; wide
    receivers three times as likely to score from far out get three times their share of those
    touchdowns; a back who never breaks a long run gets none of them. Each is counted at its
    result."""
    lifts = {"TE": {"t_catch0": 0.0}, "WR": {f"t_catch{P.CATCH_TD + 1}": 3.0}, "RB": {"c_gain8": 0.0}}
    r = one_game(lifts=lifts)
    box = P.Box(r, np.random.default_rng(13), exit_rate={}, track=True, swing={})
    m = 40000
    g, s = np.zeros(m, dtype=int), np.zeros(m, dtype=int)
    pos = r.position[0, 0]
    box.on_play(g, s, plays(m))                                        # incomplete
    t = box.stats["targets"][0, 0].copy()
    w = r.targets[0, 0] * (pos != "TE")
    assert t[pos == "TE"].sum() == 0 and np.abs(t / m - w / w.sum()).max() < 0.01
    assert np.array_equal(box.situations["targets"][0, 0, :, P.TARGET_AT["catch"]], t)
    box.on_play(g, s, plays(m, complete=np.ones(m), scored=np.ones(m, dtype=bool), yards=np.full(m, 30.0),
                            yl=np.full(m, 30.0)))
    tds = box.stats["rec_td"][0, 0]
    w = r.targets[0, 0] * np.where(pos == "WR", 3.0, 1.0)
    assert tds.sum() == m and np.abs(tds / m - w / w.sum()).max() < 0.01
    assert np.array_equal(box.situations["targets"][0, 0, :, P.TARGET_AT["catch"] + P.CATCH_TD + 1], tds)
    box.on_play(g, s, plays(m, event=np.full(m, CODE["run"]), yards=np.full(m, 25.0)))
    c = box.stats["carries"][0, 0]
    w = r.carries[0, 0] * (pos != "RB")
    assert c[pos == "RB"].sum() == 0 and np.abs(c / m - w / w.sum()).max() < 0.01
    assert np.array_equal(box.situations["carries"][0, 0, :, P.CARRY_AT["gain"] + 8], c)


def test_box_credits_each_play_to_its_players():
    r = one_game(lifts={"RB": {"t_depth6": 0.0}})
    box = P.Box(r, np.random.default_rng(1), exit_rate={})
    g, s = np.zeros(1, dtype=int), np.zeros(1, dtype=int)
    slots = list(r.player[0, 0])

    def line(name, who):
        return box.stats[name][0, 0, slots.index(who)]
    # A 25-yard touchdown pass, thrown 20 yards in the air.
    box.on_play(g, s, plays(1, complete=[1], scored=[True], yards=[25.0], air_yards=[20.0]))
    assert line("pass_att", "qb0") == 1 and line("pass_yards", "qb0") == 25 and line("pass_td", "qb0") == 1
    assert box.stats["receptions"][0, 0].sum() == 1 and box.stats["rec_yards"][0, 0].sum() == 25
    assert box.stats["rec_td"][0, 0].sum() == 1 and box.stats["targets"][0, 0].sum() == 1
    caught = int(np.argmax(box.stats["receptions"][0, 0]))
    assert r.position[0, 0, caught] in ("WR", "TE")       # nobody throws a back a 15-24 yard pass here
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
    assert np.isinf(P.Box(r, np.random.default_rng(3), exit_rate={}).exit_at).all()     # nobody leaves
    box = P.Box(r, np.random.default_rng(3), exit_rate={}, swing={}, takeover=1.0)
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


def test_regulars_leave_at_their_rates_and_their_shares_make_up_for_it():
    """By default the regular backs, receivers and tight end leave at their role's rate (EXIT_RATE),
    after a team play drawn as real exits came; nobody else does. Shares are raised by what
    leaving takes on average, the passer's by EXIT_LOSS."""
    n = 6000
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s) for g in range(n) for s in (0, 1)]), n)
    box = P.Box(r, np.random.default_rng(21), swing={})
    names = np.asarray(P.SWING_CLASSES)[P.swing_classes(r)]
    left = np.isfinite(box.exit_at)
    for c, rate in P.EXIT_RATE.items():
        m = names == c
        assert abs(left[m].mean() - rate) < 4 * np.sqrt(rate / m.sum()), c
        for kind in ("targets", "carries"):
            base = getattr(r, kind)
            p = base / base.sum(axis=2, keepdims=True)
            raised = box.base[kind][m] / np.where(base[m] > 0, base[m], 1.0)
            assert np.allclose(raised[base[m] > 0], ((1 - p[m]) / (1 - p[m] - rate * P.EXIT_LOST))[base[m] > 0])
            # raised alone, the player's pick share is 1 / (1 - loss) times their own
            alone = np.where(m, box.base[kind], base)
            alone = alone / alone.sum(axis=2, keepdims=True)
            sel = m & (base > 0)
            assert np.allclose(alone[sel] / p[sel], 1 / (1 - rate * P.EXIT_LOST)), (c, kind)
    assert not left[~np.isin(names, list(P.EXIT_RATE))].any()
    at = box.exit_at[left]
    assert abs(np.median(at) - P.EXIT_PLAYS * 0.5 ** (1 / P.EXIT_SHAPE)) < 2.0 and at.max() < P.EXIT_PLAYS
    qb = names == "QB"
    p = r.carries / r.carries.sum(axis=2, keepdims=True)
    assert np.allclose(box.base["carries"][qb], r.carries[qb] * (1 - p[qb]) / (1 - p[qb] - P.EXIT_LOSS["QB"]))
    off = P.Box(r, np.random.default_rng(21), swing={}, exit_rate={}, qb_exit=0)
    assert np.isinf(off.exit_at).all() and np.allclose(off.base["carries"], r.carries)


def test_who_takes_over_from_a_player_who_left():
    """A pick that falls to a player who has left goes to their backup with the chance TAKEOVER,
    and otherwise to the players still in, in proportion."""
    r = one_game()
    box = P.Box(r, np.random.default_rng(22), exit_rate={}, swing={}, qb_exit=0)
    slots = list(r.player[0, 0])
    w1, w4 = slots.index("wr01"), slots.index("wr04")
    box.exit_at[0, 0, w1] = 0.5
    m = 60000
    g, s = np.zeros(m, dtype=int), np.zeros(m, dtype=int)
    box.on_play(g, s, plays(m))
    got = box.stats["targets"][0, 0] / m
    w = r.targets[0, 0]
    total, gone = w.sum(), w[w1] / w.sum()
    rest = w / (total - w[w1])
    expect = w / total + gone * (1 - P.TAKEOVER) * rest
    expect[w4] += gone * P.TAKEOVER
    expect[w1] = 0.0
    assert np.abs(got - expect).max() < 0.008


def test_the_passer_leaves_by_the_state_and_the_relief_throws():
    """The passer leaves with QB_EXIT's chance in the play's quarter and margin, by whether their
    side trails, never before the side's first play; from then on the relief (the other
    quarterback with the most dropbacks a game) throws, scrambles and takes the passer's carries."""
    cell = P.qb_exit_cell({"qtr": [1, 2, 3, 4, 4, 4, 5, 3], "half_sec": [900, 100, 700, 600, 400, 100, 300, np.nan],
                           "diff": [0, -9, 17, -25, 16, 24, 3, 0]}, 8)
    assert list(cell) == [16, 1, 22, 11, 29, 30, 28, -1]   # trailing 0-15, level or leading 16-31
    assert (P.qb_exit_cell({"qtr": [1]}, 1) == -1).all()
    rows = roster_rows()
    extra = pd.DataFrame({"player": ["qb2", "qb3"], "position": "QB", "targets": 0.0, "carries": [0.9, 0.0],
                          "passer": False, "db": [2.0, 6.0]})
    n = 4000
    frame = pd.concat([rows.assign(db=30.0)] + [extra.assign(game=0, side=0)])
    r = P.Rosters.from_frame(frame, 1).repeat(n)
    slots = list(r.player[0, 0])
    assert r.relief[0, 0] == slots.index("qb3") and r.relief[0, 1] == -1
    hazard = np.zeros((2, 4, 4))
    hazard[1, 3, 3] = 0.2                                # only in the last minutes, 25 or more ahead
    box = P.Box(r, np.random.default_rng(23), exit_rate={}, swing={}, qb_exit=hazard, takeover=1.0)
    g, s = np.arange(n), np.zeros(n, dtype=int)
    late = {"qtr": np.full(n, 4.0), "half_sec": np.full(n, 200.0), "diff": np.full(n, 28.0)}
    box.on_play(g, s, plays(n, **late))                  # the side's first play: nobody leaves
    assert np.isinf(box.exit_at).all()
    close = {"qtr": np.full(n, 4.0), "half_sec": np.full(n, 200.0), "diff": np.full(n, 3.0)}
    behind = {"qtr": np.full(n, 4.0), "half_sec": np.full(n, 200.0), "diff": np.full(n, -28.0)}
    box.on_play(g, s, plays(n, **close))
    box.on_play(g, s, plays(n, **behind))                # as far apart, but trailing
    assert np.isinf(box.exit_at).all()
    for _ in range(3):
        box.on_play(g, s, plays(n, **late))
    qb, relief = r.passer[0, 0], r.relief[0, 0]
    gone = np.isfinite(box.exit_at[:, 0, qb])
    assert abs(gone.mean() - (1 - 0.8 ** 3)) < 0.03
    att = box.stats["pass_att"][:, 0]
    assert np.array_equal(att[:, qb] + att[:, relief], np.full(n, 6.0))
    left_at = np.where(gone, box.exit_at[:, 0, qb], 6.0)
    assert np.array_equal(att[:, qb], left_at)            # each pass until they left is theirs
    box.on_play(g, s, plays(n, event=np.full(n, CODE["scramble"]), **close))
    for _ in range(4):
        box.on_play(g, s, plays(n, event=np.full(n, CODE["run"]), **close))
    assert np.array_equal(np.isfinite(box.exit_at[:, 0, qb]), gone)        # nobody leaves in a close game here
    car = box.stats["carries"][:, 0]
    assert (car[gone, qb] == 0).all() and (car[gone, relief] >= 1).all() and (car[~gone, relief] == 0).all()
    runs = car[:, relief] - gone                          # the passer's designed carries after they left
    base = box.base["carries"][0, 0]
    p = r.carries[0, 0, qb] / r.carries[0, 0].sum()
    assert np.isclose(base[qb], r.carries[0, 0, qb] * (1 - p) / (1 - p - P.EXIT_LOSS["QB"]))
    assert abs(runs[gone].mean() / 4 - base[qb] / base.sum()) < 0.02
    q2 = slots.index("qb2")
    assert box.stats["pass_att"][:, 0, q2].sum() == 0
    still = P.Box(r, np.random.default_rng(23), exit_rate={}, swing={}, qb_exit=0)
    for _ in range(5):
        still.on_play(g, s, plays(n, **late))
    assert np.isinf(still.exit_at).all() and (still.stats["pass_att"][:, 0, qb] == 5).all()


def test_swing_classes_rank_players_as_the_roles_do():
    """The quarterback who throws; backs ranked by targets and carries, wide receivers and tight
    ends by targets; below them their position's class, and OTH for anyone else and empty slots."""
    rows = roster_rows(wr=(6.0, 4.0, 2.0, 0.5), rb=(10.0, 8.0, 1.0), te=(3.0, 1.0))
    rows.loc[rows["player"] == "rb01", "targets"] = 0.5          # 10.5 touches
    rows.loc[rows["player"] == "rb02", "targets"] = 4.0          # 12 touches: the lead back
    rows.loc[rows["player"] == "wr02", "carries"] = 5.0          # more touches than wr01, fewer targets
    extra = pd.DataFrame([{"player": "qb9", "position": "QB", "targets": 0.0, "carries": 0.5, "passer": False},
                          {"player": "ol", "position": "OL", "targets": 0.1, "carries": 0.0, "passer": False},
                          {"player": "fb", "position": "FB", "targets": 0.2, "carries": 0.3, "passer": False}])
    frame = pd.concat([rows, extra.assign(game=0, side=0), roster_rows(0, 1, wr=(5.0,), rb=(9.0,), te=())])
    r = P.Rosters.from_frame(frame, 1)
    cls = P.swing_classes(r)
    got = {r.player[0, s, i]: P.SWING_CLASSES[cls[0, s, i]] for s in (0, 1) for i in range(r.player.shape[2])
           if r.player[0, s, i] != ""}
    assert got == {"qb0": "QB", "qb9": "QBx", "rb02": "RB1", "rb01": "RB2", "rb03": "RBx", "fb": "RBx",
                   "wr01": "WR1", "wr02": "WR2", "wr03": "WR3", "wr04": "WRx", "te01": "TE1", "te02": "TEx",
                   "ol": "OTH", "qb1": "QB", "wr11": "WR1", "rb11": "RB1"}
    assert (cls[0, 1][r.player[0, 1] == ""] == P.SWING_CLASSES.index("OTH")).all()


def test_each_games_swings_are_sized_and_linked_by_class():
    """Over many games each class's factors spread as SWING says, a back's carry swing goes with
    their target swing and the second wide receiver's target swing with the first's; the swings
    keep each player's share of the ball on average; and swing={} draws none."""
    n = 20000
    r = one_game().repeat(n)
    box = P.Box(r, np.random.default_rng(11))
    cls = P.swing_classes(r)[:, 0]
    logs = {kind: np.log(f[:, 0]) for kind, f in box.swings.items()}
    slots = list(r.player[0, 0])
    for kind in ("targets", "carries"):
        for c, sd in P.SWING[kind].items():
            mine = cls == P.SWING_CLASSES.index(c)
            if mine.any():
                assert abs(logs[kind][mine].std() / sd - 1) < 0.03, (kind, c)
    for name, c in (("rb01", "RB1"), ("rb02", "RB2")):
        i = slots.index(name)
        assert abs(np.corrcoef(logs["targets"][:, i], logs["carries"][:, i])[0, 1] - P.SWING_BACK[c]) < 0.03, c
    first, second = slots.index("wr01"), slots.index("wr02")
    assert abs(np.corrcoef(logs["targets"][:, first], logs["targets"][:, second])[0, 1] - P.SWING_WR) < 0.03
    for kind in ("targets", "carries"):
        base = getattr(r, kind)[:, 0]
        w = base * box.swings[kind][:, 0]
        share = (w / w.sum(axis=1, keepdims=True)).mean(axis=0)
        want = base[0] / base[0].sum()
        big = want > 0.05
        assert np.abs(share[big] / want[big] - 1).max() < 0.03, kind
        assert (w / w.sum(axis=1, keepdims=True))[:, big].std(axis=0).min() > 0.02, kind
    still = P.Box(r, np.random.default_rng(11), swing={})
    assert all((f == 1).all() for f in still.swings.values())


def test_a_games_swing_holds_through_the_game():
    """Each game's swing stays with every play of the game: over many plays, a game's targets
    follow its players' weights times their factors, and the two games' factors differ."""
    r = one_game().repeat(2)
    box = P.Box(r, np.random.default_rng(12), exit_rate={})
    m = 40000
    for game in (0, 1):
        box.on_play(np.full(m, game), np.zeros(m, dtype=int), plays(m))
        w = r.targets[game, 0] * box.swings["targets"][game, 0]
        assert np.abs(box.stats["targets"][game, 0] / m - w / w.sum()).max() < 0.01
    assert not np.allclose(box.swings["targets"][0, 0], box.swings["targets"][1, 0])


def test_two_point_tries_go_to_passer_and_receiver_or_to_a_runner():
    r = one_game()
    box = P.Box(r, np.random.default_rng(4), exit_rate={})
    m = 20000
    box.on_try(np.zeros(m, dtype=int), np.zeros(m, dtype=int))
    passes = box.stats["two_pt"][0, 0].sum() - m          # a pass credits two players, a run one
    assert abs(passes / m - P.TRY_PASS) < 0.015
    assert box.stats["two_pt"][0, 0, 0] > passes          # the quarterback throws them and runs some in
    assert box.stats["two_pt"][0, 1].sum() == 0


def test_two_point_tries_pick_as_at_the_goal_line_on_a_short_third_down():
    """Receivers nobody throws to at the goal line, a tight end nobody throws to on a short third
    down and backs who never carry at the goal line: the backs catch every try thrown, and the
    quarterback runs in the rest."""
    r = one_game(lifts={"WR": {"t_zone0": 0.0}, "TE": {"t_down2": 0.0}, "RB": {"c_zone0": 0.0}})
    box = P.Box(r, np.random.default_rng(5), exit_rate={})
    m = 8000
    box.on_try(np.zeros(m, dtype=int), np.zeros(m, dtype=int))
    pos, tries = r.position[0, 0], box.stats["two_pt"][0, 0]
    assert tries[(pos == "WR") | (pos == "TE")].sum() == 0 and tries[r.passer[0, 0]] == m
    assert abs(tries[pos == "RB"].sum() / m - P.TRY_PASS) < 0.025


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
    from scrimmage.realdata import load_events
    events, _ = load_events(REAL_DATA, [2025])
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    return events, M.fit(events, recent_seasons=[2025])


@needs_data
def test_simulated_lines_add_up(fitted):
    """Over simulated games the players' lines add up to the team's: every completion is a
    reception, the quarterbacks' yards are the receivers', touchdowns and carries match; and
    every target is counted in its situation. Passers leave some games, and their relief
    throws the rest of those."""
    events, model = fitted
    assert events.loc[events["event"] == "pass", "target"].mean() > 0.9
    n = 300
    lifts = {"RB": {"t_depth6": 0.0, "t_depth7": 0.0, "c_down2": 0.5}, "WR": {"t_zone0": 1.5},
             "TE": {"t_personnel3": 2.0}}
    relief = [{"player": f"qbr{s}", "position": "QB", "targets": 0.0, "carries": 0.3, "passer": False, "db": 1.0,
               "game": g, "side": s} for g in range(n) for s in (0, 1)]
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s, lifts=lifts) for g in range(n) for s in (0, 1)]
                                       + [pd.DataFrame(relief)]), n)
    assert (r.relief >= 0).all() and (r.position[0, 0][r.relief[0, 0]] == "QB")
    box = P.Box(r, np.random.default_rng(5), track=True)
    stats, _ = simulate(model, n, np.random.default_rng(6), on_play=box.on_play, on_try=box.on_try)
    b = box.stats
    g, s = np.nonzero(np.ones((n, 2), dtype=bool))
    by_relief = b["pass_att"][g, s, r.relief[g, s]]
    assert 0 < by_relief.sum() < 0.1 * b["pass_att"].sum() and (by_relief > 0).mean() > 0.01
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
    # Every target has a field zone and a down; most have a depth, a personnel group and a formation.
    counts = box.situations["targets"]
    for dim in P.TARGET_DIMS:
        known = counts[..., P.TARGET_AT[dim]:P.TARGET_AT[dim] + len(P.SITUATIONS[dim])].sum(axis=-1)
        if dim in ("zone", "down"):
            assert np.array_equal(known, b["targets"]), dim
        assert known.sum() > 0.8 * b["targets"].sum(), dim
    deep = counts[..., P.TARGET_AT["depth"] + 6] + counts[..., P.TARGET_AT["depth"] + 7]
    assert deep[r.position == "RB"].sum() == 0 and deep.sum() > 0
    # Every receiving touchdown is counted at a touchdown level, and catches at the others.
    catch = counts[..., P.TARGET_AT["catch"]:P.TARGET_AT["catch"] + len(P.SITUATIONS["catch"])]
    assert np.array_equal(catch[..., P.CATCH_TD:].sum(axis=-1), b["rec_td"])
    caught = catch[..., 1:P.CATCH_TD].sum(axis=-1)
    assert (caught <= b["receptions"] - b["rec_td"]).all() and caught.sum() > 0.8 * b["receptions"].sum()
    gain = box.situations["carries"][..., P.CARRY_AT["gain"]:]
    assert (gain[..., P.GAIN_TD:].sum(axis=-1) <= b["rush_td"]).all() and gain[..., P.GAIN_TD:].sum() > 0
    assert np.array_equal(gain.sum(axis=-1), box.situations["carries"][..., P.CARRY_AT["zone"]:P.CARRY_AT["down"]]
                          .sum(axis=-1))                         # every designed carry has a result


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
    assert counts.loc["w", "targets"] == 1 and counts.loc["t", "targets"] == 1 and counts.loc["r", "carries"] == 2
    assert counts.loc["q", "db"] == 5 and counts.loc["q", "carries"] == 0     # a scramble is no designed carry


def test_each_game_gets_the_players_share_from_their_other_games():
    roster = pd.DataFrame({"game": ["g1", "g2", "g3", "g1", "g2"], "season": 2025, "week": [1, 2, 3, 1, 2],
                           "team": "A", "player": ["w", "w", "w", "x", "x"], "position": "WR", "snaps": 30})
    counts = pd.DataFrame({"game": ["g1", "g2", "g3", "g1"], "team": "A", "player": ["w", "w", "w", "x"],
                           "targets": [6, 3, 0, 2], "carries": 0, "db": 0})
    exp = Ro.expected_usage(roster, counts, prior_games=1.0, fill_in=0.0).set_index(["game", "player"])
    prior = 0.25 * 2.8                       # a wide receiver's targets a game before any record
    assert np.isclose(exp.loc[("g1", "w"), "targets"], (3 + 0 + prior) / 3)
    assert np.isclose(exp.loc[("g3", "w"), "targets"], (6 + 3 + prior) / 3)
    assert np.isclose(exp.loc[("g1", "x"), "targets"], (0 + prior) / 2)
    assert np.isclose(exp.loc[("g1", "x"), "carries"], 0.25 * 0.05 / 2)
    assert exp.loc[("g1", "w"), "games"] == 2


def test_a_position_short_of_its_usual_fills_in():
    """When a regular misses a game, FILL_IN of what their position's players fall short of the
    team's count a game there in its other games goes to those players, by the square root of
    their shares; other positions, and quarterbacks, keep their own shares."""
    rows, counts = [], []
    for i, g in enumerate(["g1", "g2", "g3", "g4", "g5"]):
        for player, position, t, c in (("w1", "WR", 8, 0), ("w2", "WR", 5, 0), ("w3", "WR", 1, 0), ("t", "TE", 4, 0),
                                       ("q", "QB", 0, 3), ("q2", "QB", 0, 1)):
            if (player == "w1" and g == "g5") or (player == "q2" and g not in ("g4", "g5")):
                continue                                   # w1 misses the last game; q2 plays the last two
            rows.append((g, 2025, i + 1, "A", player, position, 50))
            counts.append((g, "A", player, t, c, 0.0))
    roster = pd.DataFrame(rows, columns=["game", "season", "week", "team", "player", "position", "snaps"])
    counts = pd.DataFrame(counts, columns=["game", "team", "player", "targets", "carries", "db"])
    own = Ro.expected_usage(roster, counts, prior_games=0.0, fill_in=0.0).set_index(["game", "player"])
    got = Ro.expected_usage(roster, counts, prior_games=0.0).set_index(["game", "player"])
    assert np.allclose(got.loc["g1", USAGE_COLS], own.loc["g1", USAGE_COLS])    # nobody missing
    short = (8 + 5 + 1) - (5 + 1)
    roots = np.sqrt([5.0, 1.0])
    gained = got.loc[[("g5", "w2"), ("g5", "w3")], "targets"].to_numpy() - np.array([5.0, 1.0])
    assert np.allclose(gained, Ro.FILL_IN * short * roots / roots.sum())
    assert np.isclose(got.loc[("g5", "t"), "targets"], 4.0) and np.isclose(got.loc[("g5", "q"), "carries"], 3.0)
    assert np.isclose(got.loc[("g5", "q2"), "carries"], 1.0)


def test_roles_follow_the_shares():
    exp = pd.DataFrame({"game": "g", "team": "A", "player": ["q1", "q2", "a", "b", "c", "d", "e", "f"],
                        "position": ["QB", "QB", "WR", "WR", "WR", "RB", "RB", "TE"],
                        "targets": [0, 0, 4, 7, 1, 1, 0.2, 3], "carries": [2, 5, 0, 0, 0, 12, 3, 0],
                        "db": [35, 2, 0, 0, 0, 0, 0, 0], "games": 8})
    got = Ro.assign_roles(exp).set_index("player")
    assert got.loc["q1", "passer"] and not got.loc["q2", "passer"]
    assert [got.loc[p, "role"] for p in ("q1", "b", "a", "c", "d", "e", "f", "q2")] == \
        ["QB", "WR1", "WR2", "WR3", "RB1", "RB2", "TE1", ""]
    classes = Ro.role_class(pd.DataFrame({"role": ["QB", "", "", "WR1", "", ""],
                                          "position": ["QB", "QB", "FB", "WR", "TE", "OL"]}))
    assert list(classes) == ["QB", "QBx", "RBx", "WR1", "TEx", "OTH"]


PLAYERS = [("q", "QB", "QB", 0.0, 3.0), ("w1", "WR", "WR1", 8.0, 0.0), ("w2", "WR", "WR2", 5.0, 0.0),
           ("t1", "TE", "TE1", 4.0, 0.0), ("r1", "RB", "RB1", 3.0, 12.0)]


def lift_data(games=8, seed=0):
    """Real-like plays of two teams meeting `games` times, and the players' weights (exp). Team
    A throws deep to w1 and short to t1; team B the other way round. Both teams' running backs
    get every carry at the goal line and the quarterbacks every carry on a short third down."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(games):
        for team in ("A", "B"):
            deep_to, short_to = ("w1", "t1") if team == "A" else ("t1", "w1")
            for _ in range(60):
                air = rng.choice([-4.0, 3.0, 12.0, 30.0])
                if air == 30.0:
                    who = deep_to if rng.random() < 0.7 else rng.choice(["w1", "w2", "t1"])
                elif air == 3.0:
                    who = short_to if rng.random() < 0.6 else rng.choice(["w1", "w2", "t1", "r1"])
                else:
                    who = rng.choice(["w1", "w2", "t1", "r1"])
                rows.append((f"g{g}", team, "pass", who, None, air, rng.choice([3.0, 15.0, 50.0]), 1 + rng.integers(3),
                             rng.choice([2.0, 8.0])))
            for _ in range(30):
                yl, down, togo = rng.choice([3.0, 50.0]), 1 + rng.integers(3), rng.choice([2.0, 8.0])
                short = down == 3 and togo == 2.0
                who = "q" if short and yl > 5 else "r1" if yl <= 5 or rng.random() < 0.85 else "q"
                rows.append((f"g{g}", team, "run", None, who, np.nan, yl, down, togo))
    pp = pd.DataFrame(rows, columns=["game", "team", "event", "receiver", "rusher", "air_yards", "yl", "down", "togo"])
    pp = pp.assign(qtr=1.0, half_sec=900.0, diff=0.0, shotgun=1.0, personnel=0.0)
    exp = pd.DataFrame([(f"g{g}", 2025, team, f"{team}{p}", pos, role, t, c)
                        for g in range(games) for team in ("A", "B") for p, pos, role, t, c in PLAYERS],
                       columns=["game", "season", "team", "player", "position", "role", "targets", "carries"])
    for who in ("receiver", "rusher"):
        pp[who] = np.where(pp[who].notna(), pp["team"] + pp[who].fillna(""), None)
    return pp, exp


def test_situational_lifts_find_who_gets_the_ball_where():
    pp, exp = lift_data()
    out = Ro.situational_lifts(pp, exp).set_index(["game", "player"])
    deep, short = "t_depth7", "t_depth3"
    # A player's own lifts by depth: A's first receiver is A's deep threat, B's is not.
    assert out.loc[("g0", "Aw1"), deep] > 1.3 > 1.0 > out.loc[("g0", "Bw1"), deep]
    assert out.loc[("g0", "Bt1"), deep] > 1.3 and out.loc[("g0", "At1"), short] > out.loc[("g0", "At1"), deep]
    # A role's lifts: the backs carry at the goal line, the quarterbacks on a short third down.
    assert out.loc[("g0", "Ar1"), "c_zone0"] > 1.0 > out.loc[("g0", "Aq"), "c_zone0"]
    assert out.loc[("g0", "Aq"), "c_down2"] > 2.0 and out.loc[("g0", "Ar1"), "c_down2"] < 1.0
    # Outside depth a lift is the role's, the same for both teams' players in the role.
    role_only = [c for c in P.lift_columns("targets") + P.lift_columns("carries") if not c.startswith("t_depth")]
    for p in ("w1", "w2", "t1", "r1", "q"):
        assert np.allclose(out.loc[("g3", f"A{p}"), role_only].to_numpy(float),
                           out.loc[("g3", f"B{p}"), role_only].to_numpy(float)), p
    # Shrinking own lifts all the way gives the role's.
    flat = Ro.situational_lifts(pp, exp, kappa={"targets": {"depth": 1e9}}).set_index(["game", "player"])
    assert np.isclose(flat.loc[("g0", "Aw1"), deep], flat.loc[("g0", "Bw1"), deep])
    # Nobody throws a back a pass 25 yards downfield: their role's lift there is small, but
    # steadied by the role's prior it is not nil, so a back can still catch one.
    assert 0.0 < out.loc[("g0", "Ar1"), deep] < 0.5
    bare = Ro.situational_lifts(pp, exp, prior=0.0).set_index(["game", "player"])
    assert bare.loc[("g0", "Ar1"), deep] == 0.0


def test_result_lifts_find_who_does_more_with_the_ball():
    """On real-like plays where both teams' tight ends catch everything and second receivers
    half of what comes to them, and first backs gain 7 yards a carry where quarterbacks gain 1
    (the backs score on every carry at the goal line): each role's lifts by result say so, the
    same for both teams' players in the role (a player's own result lifts are not kept)."""
    pp, exp = lift_data(games=12, seed=3)
    rng = np.random.default_rng(4)
    passes, runs = (pp["event"] == "pass").to_numpy(), (pp["event"] == "run").to_numpy()
    rec = pp["receiver"].fillna("").str[1:].to_numpy()
    rush = pp["rusher"].fillna("").str[1:].to_numpy()
    u = rng.random(len(pp))
    caught = passes & ((rec == "t1") | (u < np.where(rec == "w2", 0.5, 0.7)))
    goal = runs & (pp["yl"] <= 5).to_numpy()
    yards = np.where(passes, np.where(caught, pp["air_yards"].fillna(0) + 4, 0.0),
                     np.where(goal, pp["yl"], np.where(rush == "r1", 7.0, 1.0)))
    pp = pp.assign(complete=caught.astype(int), td=goal.astype(int), yards=yards, interception=0, fumble_lost=0)
    out = Ro.situational_lifts(pp, exp).set_index(["game", "player"])
    miss, long_run, short_run = "t_catch0", "c_gain5", "c_gain2"     # not caught; a carry of 7-9 yards, of 1-2
    for team in ("A", "B"):
        assert out.loc[("g0", f"{team}t1"), miss] < 0.1 < 1.0 < out.loc[("g0", f"{team}w2"), miss]
        assert out.loc[("g0", f"{team}r1"), long_run] > 1.0 > out.loc[("g0", f"{team}q"), long_run]
        assert out.loc[("g0", f"{team}q"), short_run] > 1.0 > out.loc[("g0", f"{team}r1"), short_run]
    cols = [c for c in P.lift_columns("targets") + P.lift_columns("carries") if c.startswith(("t_catch", "c_gain"))]
    for p in ("w1", "w2", "t1", "r1", "q"):
        a, b = (out.loc[("g5", f"{team}{p}"), cols].to_numpy(float) for team in ("A", "B"))
        assert np.allclose(a, b), p


def test_a_passer_moves_the_teams_sack_and_scramble_habits():
    """A game's passer who scrambles far more than the team did in the other half of the season
    moves its scramble habit up, one who never does moves it down, and one who did as the team
    did leaves it; by PASSER_WEIGHT times the gap in log-odds between their shrunk rates."""
    rows = []
    for half, passer, n, sacks, scrambles in ((1, "usual", 300, 18, 15),        # the team's other half
                                              (0, "usual", 300, 18, 15),
                                              (0, "runner", 400, 24, 60), (0, "statue", 400, 24, 0)):
        rows.append((2025, half, "A", passer, n, sacks, scrambles))
    rows.append((2024, 0, "B", "runner", 600, 36, 90))                          # the runner's record elsewhere
    rows.append((2024, 0, "C", "statue", 600, 60, 0))
    records = pd.DataFrame(rows, columns=["season", "half", "team", "passer", "dropbacks", "sack", "scramble"])
    part = pd.DataFrame({"game": ["g1", "g2", "g3"], "home_team": "A", "away_team": ["X", "Y", "Z"]})
    exp = pd.DataFrame({"game": ["g1", "g2", "g3"], "team": "A", "player": ["usual", "runner", "statue"],
                        "passer": True})
    shifts = Ro.passer_shifts(records, exp, part, 2025, 0)
    assert shifts["scramble"].shape == (2, 3) and (shifts["scramble"][1] == 0).all()   # away: nobody known
    usual, runner, statue = shifts["scramble"][0]
    assert statue < -0.5 < usual < 0.5 < runner
    league = records["scramble"].sum() / records["dropbacks"].sum()
    prior = 1.0 / (M.ENDING_SD[M.ENDING_HABITS["scramble"]] ** 2 * league * (1 - league))
    team = (15 + prior * league) / (300 + prior)
    mine = (90 + Ro.PASSER_PRIOR["scramble"] * league) / (600 + Ro.PASSER_PRIOR["scramble"])
    assert np.isclose(runner, Ro.PASSER_WEIGHT * (np.log(mine / (1 - mine)) - np.log(team / (1 - team))))
    assert shifts["sack"][0, 2] > shifts["sack"][0, 1]                # the statue is sacked more


def test_replay_adds_each_games_shifts_to_its_habits(monkeypatch):
    """teams.replay hands the engine each game's habits plus its shifts, for every replay of
    the game, home and away apart."""
    from scrimmage import teams as T
    seen = {}

    def fake_simulate(model, n, rng, **kw):
        seen.update(kw)
        return {}, pd.DataFrame()

    def no_quality(ih, ia, habits):
        return np.zeros((2, len(ih)))

    monkeypatch.setattr(T, "simulate", fake_simulate)
    games = pd.DataFrame({"game": ["g1", "g2"], "home_team": ["A", "B"], "away_team": ["B", "A"],
                          "spread_line": [3.0, -2.5], "total_line": [44.0, 47.5]})
    style = pd.DataFrame({"scramble": [0.4, -0.2]}, index=["A", "B"])
    T.replay(None, games, style, reps=3, qmap=no_quality, log_games=False)
    plain = np.asarray(seen["endings"]["scramble"], dtype=float).copy()
    shift = np.array([[0.5, -1.0], [0.25, 0.0]])
    T.replay(None, games, style, reps=3, qmap=no_quality, log_games=False, shifts={"scramble": shift})
    moved = np.asarray(seen["endings"]["scramble"], dtype=float)
    assert moved.shape == (2, 6) and np.allclose(moved - plain, np.repeat(shift, 3, axis=1))


def test_each_games_lifts_come_from_the_other_games():
    """Change who got the ball in one game: that game's lifts stay as they were (with no rounds
    of fitting the dimensions against each other, where nothing else moves them), and the other
    games' lifts move."""
    pp, exp = lift_data()
    before = Ro.situational_lifts(pp, exp, rounds=0).set_index(["game", "player"])
    changed = pp.copy()
    in_g0 = (changed["game"] == "g0") & (changed["event"] == "pass")
    changed.loc[in_g0, "receiver"] = changed.loc[in_g0, "team"] + "w2"
    after = Ro.situational_lifts(changed, exp, rounds=0).set_index(["game", "player"])
    cols = P.lift_columns("targets") + P.lift_columns("carries")
    assert np.allclose(before.loc["g0", cols].to_numpy(float), after.loc["g0", cols].to_numpy(float))
    assert not np.allclose(before.loc["g1", cols].to_numpy(float), after.loc["g1", cols].to_numpy(float))
    assert after.loc[("g1", "Aw2"), "t_depth7"] > before.loc[("g1", "Aw2"), "t_depth7"]


def test_situation_counts_by_role_and_team():
    pp, exp = lift_data(games=2)
    counts = Ro.situation_counts(pp, exp).set_index(["game", "team", "role"])
    g0 = pp[(pp["game"] == "g0") & (pp["team"] == "A")]
    passes = g0[g0["event"] == "pass"]
    zone = [f"nt_zone{i}" for i in range(len(P.SITUATIONS["zone"]))]
    assert counts.loc[("g0", "A", "TEAM"), zone].sum() == len(passes)
    deep_to_w1 = (passes["receiver"] == "Aw1") & (passes["air_yards"] == 30)
    assert counts.loc[("g0", "A", "WR1"), "nt_depth7"] == deep_to_w1.sum()
    runs = g0[g0["event"] == "run"]
    sneaks = (runs["rusher"] == "Aq") & (runs["down"] == 3) & (runs["togo"] == 2)
    assert counts.loc[("g0", "A", "QB"), "nc_down2"] == sneaks.sum()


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


@needs_data
def test_the_log_names_each_plays_players(fitted):
    """The engine logs whom the player layer picked on each play (the passer, the receiver of
    a thrown pass, the ball carrier) as the box score credits them; logging changes no draw."""
    _, model = fitted
    n = 60
    relief = [{"player": f"qbr{s}", "position": "QB", "targets": 0.0, "carries": 0.3, "passer": False, "db": 1.0,
               "game": g, "side": s} for g in range(n) for s in (0, 1)]
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s) for g in range(n) for s in (0, 1)]
                                       + [pd.DataFrame(relief)]), n)

    def play(log_games):
        box = P.Box(r, np.random.default_rng(3), exit_rate={})
        stats, log = simulate(model, n, np.random.default_rng(4), log_games=log_games, on_play=box.on_play,
                              on_try=box.on_try)
        return box, stats, log
    box, stats, log = play(n)
    box0, stats0, _ = play(0)
    assert all(np.array_equal(stats[k], stats0[k]) for k in stats)
    assert all(np.array_equal(box.stats[k], box0.stats[k]) for k in P.STATS)
    side = np.where(log["home_off"] == 1, 0, 1)
    snaps = log["event"].isin(["pass", "run", "sack", "scramble"]).to_numpy()
    # The quarterback in throws (the relief once the starter has left) and is named on every snap.
    assert log["passer"][snaps].isin(["qb0", "qb1", "qbr0", "qbr1"]).all() and log["passer"][snaps].eq(
        np.char.add("qb", side[snaps].astype(str))).mean() > 0.9
    assert log["passer"][~snaps & (log["event"] != "two_point")].isna().all()

    def counted(rows, column):
        got = np.zeros(box.stats["targets"].shape)
        for g, s, p in zip(log["game"][rows], side[rows], log[column][rows]):
            got[int(g), s, list(r.player[int(g), s]).index(p)] += 1
        return got
    assert np.array_equal(counted(log["event"] == "pass", "passer"), box.stats["pass_att"])
    thrown = (log["event"] == "pass") & log["receiver"].notna()
    assert thrown.sum() > 0.9 * (log["event"] == "pass").sum()
    assert np.array_equal(counted(thrown, "receiver"), box.stats["targets"])
    assert np.array_equal(counted(thrown & (log["complete"] == 1), "receiver"), box.stats["receptions"])
    assert np.array_equal(counted(log["event"].isin(["run", "scramble"]), "carrier"), box.stats["carries"])
    assert (log["carrier"][(log["event"] == "pass") & (log["complete"] == 1)]
            == log["receiver"][(log["event"] == "pass") & (log["complete"] == 1)]).all()
    # A two-point try that succeeded: the passer and receiver of a pass, or the runner.
    good = (log["event"] == "two_point") & (log["two_pt_good"] == 1)
    assert good.sum() > 0 and (log["receiver"][good].notna() ^ log["carrier"][good].notna()).all()
    assert log["passer"][good & log["receiver"].notna()].notna().all()


@needs_data
def test_the_log_names_who_left_after_each_play(fitted):
    """The engine logs the regulars whose last play it was ("left"): each one who leaves the
    game is named once, on their side's last play before they are gone, and is never on the
    ball after it; logging it changes no draw."""
    _, model = fitted
    n = 80
    r = P.Rosters.from_frame(pd.concat([roster_rows(g, s) for g in range(n) for s in (0, 1)]), n)

    def play(log_games):
        box = P.Box(r, np.random.default_rng(5), exit_rate={k: 4 * v for k, v in P.EXIT_RATE.items()})
        stats, log = simulate(model, n, np.random.default_rng(6), log_games=log_games, on_play=box.on_play,
                              on_try=box.on_try)
        return box, stats, log
    box, stats, log = play(n)
    box0, stats0, _ = play(0)
    assert all(np.array_equal(stats[k], stats0[k]) for k in stats)
    assert all(np.array_equal(box.stats[k], box0.stats[k]) for k in P.STATS)
    side = np.where(log["home_off"] == 1, 0, 1)
    game = log["game"].astype(int).to_numpy()
    named = [(g, s, p, i) for i, (g, s, v) in enumerate(zip(game, side, log["left"]))
             if isinstance(v, str) for p in v.split(";")]
    assert len({(g, s, p) for g, s, p, _ in named}) == len(named) > 20
    # Those who left are those whose exit came after a play of their side, its last included (hurt
    # on the game's last snap); a quarterback's shows in who throws next.
    ex, plays = box.exit_at, box.team_plays[..., None]
    gone = {(g, s, r.player[g, s, k]) for g, s, k in zip(*np.nonzero((ex >= 1) & (ex < plays + 1)))
            if r.position[g, s, k] != "QB"}
    assert {(g, s, p) for g, s, p, _ in named} == gone
    for g, s, p, i in named:
        assert log["event"][i] in ("pass", "run", "sack", "scramble")
        later = (game == g) & (side == s) & (np.arange(len(log)) > i)
        assert not (log["receiver"][later] == p).any() and not (log["carrier"][later] == p).any()
        assert not str(p).startswith("qb")
