import os

import numpy as np
import pandas as pd
import pytest

from nflsim import benchmark as B
from nflsim import models as M
from nflsim.engine import simulate
from nflsim.log import RESTART, RUNNING, STOPPED, clock_after, drives
from nflsim.realdata import load_events

REAL_DATA = "data/raw/pbp"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REAL_DATA, "play_by_play_2025.csv.gz")),
                                reason="needs downloaded play-by-play")


def test_clock_rules():
    event = np.array(["pass", "pass", "run", "run", "penalty", "penalty", "punt", "run"])
    incomplete = np.array([1, 0, 0, 0, 0, 0, 0, 0], bool)
    oob = np.array([0, 1, 1, 0, 0, 0, 0, 0], bool)
    late = np.array([0, 0, 1, 0, 0, 0, 0, 0], bool)
    before = np.array([RUNNING] * 4 + [RUNNING, STOPPED, RUNNING, RUNNING])
    scored = np.array([0, 0, 0, 0, 0, 0, 0, 1], bool)
    out = clock_after(event, incomplete, oob, scored, np.zeros(8, bool), np.zeros(8, bool), late, before)
    assert out.tolist() == [STOPPED, RESTART, STOPPED, RUNNING, RESTART, STOPPED, STOPPED, STOPPED]


def test_timeouts_are_put_where_they_were_called():
    from nflsim.realdata import place_timeouts
    rows = [
        ("g1", 1, 4, 70, "RUSH"),
        ("g1", 2, 4, 66, "RUSH"),
        ("g1", 3, 4, 66, "TIMEOUT"),     # called at 1:06, listed after the snap at 1:06
        ("g1", 4, 4, 30, "RUSH"),
        ("g1", 5, 4, 26, "TIMEOUT"),     # in place: the next snap is at its clock
        ("g1", 6, 4, 26, "PASS"),
        ("g1", 7, 4, 20, "PASS"),
        ("g1", 8, 4, 20, "TIMEOUT"),     # two listed late after the same snap keep their order
        ("g1", 9, 4, 20, "TIMEOUT"),
        ("g1", 10, 4, 3, "PASS"),
        ("g1", 11, 4, 0, "TIMEOUT"),     # nothing after it in the quarter
        ("g2", 1, 1, 900, "TIMEOUT"),    # nothing before it in the game
        ("g2", 2, 1, 900, "KICK_OFF"),
    ]
    p = pd.DataFrame(rows, columns=["game_id", "play_id", "qtr", "quarter_seconds_remaining", "play_type_nfl"])
    out = place_timeouts(p)
    assert list(zip(out["game_id"], out["play_id"])) == [
        ("g1", 1), ("g1", 3), ("g1", 2), ("g1", 4), ("g1", 5), ("g1", 6), ("g1", 8), ("g1", 9), ("g1", 7),
        ("g1", 10), ("g1", 11), ("g2", 1), ("g2", 2)]


@needs_data
def test_real_timeouts_come_right_before_a_snap_at_their_clock():
    from nflsim.realdata import NOT_EVENTS, place_timeouts, read_pbp
    p = read_pbp(REAL_DATA, [2025])
    p = p[p["play_type_nfl"].notna() & ~p["play_type_nfl"].isin(NOT_EVENTS) & p["qtr"].notna()].reset_index(drop=True)

    def clock_runs_on(q):
        nxt = q.groupby(["game_id", "qtr"])["quarter_seconds_remaining"].shift(-1)
        timeout = q["play_type_nfl"] == "TIMEOUT"
        return ((nxt < q["quarter_seconds_remaining"]) & timeout).sum() / timeout.sum()

    assert clock_runs_on(p) > 0.5                  # as listed, the clock runs on after most timeouts
    assert clock_runs_on(place_timeouts(p)) < 0.02


@pytest.fixture(scope="module")
def fitted():
    events, games = load_events(REAL_DATA, [2025])
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    return events, M.fit(events, recent_seasons=[2025])


@needs_data
def test_real_events_look_right(fitted):
    events, _ = fitted
    per_game = events.groupby("game")
    # Timeouts: never more than three a half for a side.
    assert events["off_to"].between(0, 3).all() and events["def_to"].between(0, 3).all()
    assert per_game["clock"].min().min() >= 0
    d = drives(events)
    assert 18 < len(d) / events["game"].nunique() < 24


@needs_data
def test_simulated_games_follow_the_rules(fitted):
    events, model = fitted
    stats, log = simulate(model, 300, np.random.default_rng(3), quality=(0.1, -0.1), log_games=300)
    assert len(log) and log["game"].nunique() == 300
    assert log["clock"].between(0, 900).all()
    assert (log["qtr"].groupby(log["game"]).diff().fillna(0) >= 0).all()          # quarters never go back
    # Points in the log add up to the box score.
    pts = B.team_points(log)
    assert np.allclose(pts["home"].to_numpy(), stats["points"][0][pts.index.to_numpy(int)])
    assert np.allclose(pts["away"].to_numpy(), stats["points"][1][pts.index.to_numpy(int)])
    # No more than three timeouts a half per side, two in overtime.
    to = log[log["event"] == "timeout"].assign(half=lambda d: np.where(d["qtr"] <= 2, 1, np.where(d["qtr"] <= 4, 2, 3)))
    side = np.where(to["by_off"] == 1, to["home_off"], 1 - to["home_off"])
    used = to.assign(side=side).groupby(["game", "half", "side"]).size()
    assert used.max() <= 3
    # Regulation games are decided unless overtime ran out.
    ended_tied = (stats["points"][0] == stats["points"][1]) & ~stats["overtime"]
    assert not ended_tied.any()
    # The two-minute warning: a running clock never carries a snap across 2:00 in the 2nd or 4th quarter.
    snaps = log[log["event"].isin(["pass", "run", "sack", "scramble", "kneel", "spike", "punt", "field_goal"])]
    prev = snaps.groupby(["game", "qtr"])["clock"].shift()
    crossing = snaps["qtr"].isin([2, 4]) & (prev > 120) & (snaps["clock"] < 120) & (snaps["clock_before"] == RUNNING)
    assert crossing.mean() < 0.002
    # Plays and scoring are in a sensible range.
    assert 105 < B.game_features(log)["plays"].mean() < 140
    assert 35 < (stats["points"][0] + stats["points"][1]).mean() < 60


def test_run_out():
    """The victory-formation arithmetic: kneels left before fourth down, each burning about
    1.5 seconds and then 39 of play clock unless the defence has a timeout to stop it."""
    can = lambda sec, down, def_to, moving: M.run_out([sec], [down], [def_to], [moving])[0] == 1
    assert can(121, 1, 0, False) and not can(123, 1, 0, False)        # three kneels, no timeouts
    assert can(4, 1, 3, False) and not can(6, 1, 3, False)            # every kneel's clock stopped
    assert can(82, 1, 2, True) and not can(84, 1, 2, True)            # running clock: one more to stop
    assert can(39, 4, 0, True) and not can(1, 4, 1, True)             # fourth down: only the clock now


@needs_data
def test_offence_choices(fitted):
    """After each play the offence huddles, hurries, spikes or calls a timeout, as real
    offences do in that situation."""
    _, model = fitted
    assert set(model.choice.classes_.astype(int)) <= set(range(len(M.CHOICES)))

    def chances(states, diffs, own_to):
        """Average chances over (quarter, clock) states, score differences, downs and field
        positions, on a running clock (one season's fit is noisy state by state)."""
        def frame(q, clock, diff, down, yl):
            half_sec = clock + 900 * (q in (1, 3))
            game_sec = half_sec + 1800 * (q in (1, 2))
            return M.decision_frame(q, half_sec, game_sec, diff, own_to, 3, RUNNING, down, 10, yl)[0]
        rows = [frame(q, clock, diff, down, yl)
                for q, clock in states for diff in diffs for down in (1, 2) for yl in (30, 45, 60)]
        p = M.choice_prob(model.choice, np.array(rows))
        assert np.allclose(p.sum(axis=1), 1.0)
        return p.mean(axis=0)

    # At normal tempo a team two scores down hurries more than one two scores up.
    normal = [(1, 400), (3, 600), (3, 300)]
    assert chances(normal, [-14], 3)[M.HURRY] > chances(normal, [14], 3)[M.HURRY]
    # Late in a half with no timeouts left: hurry or spike, rarely a normal huddle.
    late = [(q, clock) for q in (2, 4) for clock in (20, 30, 45, 60)]
    none_left = chances(late, [-3, -7], 0)
    assert none_left[M.TIMEOUT] < 0.01 and none_left[M.SPIKE] > 0.15
    assert none_left[M.HURRY] + none_left[M.SPIKE] > 2 * none_left[M.HUDDLE]
    # With timeouts in hand, mostly a timeout and no spike.
    two_left = chances(late, [-3, -7], 2)
    assert two_left[M.TIMEOUT] > 0.4 and two_left[M.SPIKE] < 0.01
    # Waits before the snap: hurrying is quicker than huddling.
    seconds = lambda b: model.tempo.columns["seconds"][model.tempo.start[b]:model.tempo.start[b] + model.tempo.size[b]]
    normal_tied = M.tempo_bucket(3, 1500, 1500, 0) * 2
    assert seconds(normal_tied + 1).mean() + 5 < seconds(normal_tied).mean()


@needs_data
def test_simulated_late_halves(fitted):
    """Spikes only on a moving clock late in a half; no-huddle by score; kneel-downs that
    leave the defence nothing to stop."""
    _, model = fitted
    _, log = simulate(model, 400, np.random.default_rng(7), quality=(0.0, 0.0), log_games=400)
    log = log.sort_values(["game", "seq"])
    spikes = log[log["event"] == "spike"]
    assert len(spikes) > 10
    assert (spikes["clock_before"] != STOPPED).all() and (spikes["half_sec"] <= 150).all() and (spikes["down"] <= 3).all()
    plays = log[log["event"].isin(["pass", "run", "sack", "scramble"]) & (log["late"] == 0) & (log["qtr"] <= 4)]
    diff = plays["off_score"] - plays["def_score"]
    assert plays.loc[diff <= -9, "no_huddle"].mean() > 1.5 * plays.loc[diff > 0, "no_huddle"].mean()
    nxt = log.groupby("game")[["event", "by_off"]].shift(-1)
    kneels = log["event"] == "kneel"
    assert kneels.sum() > 50
    assert ((nxt["event"] == "timeout") & (nxt["by_off"] == 0))[kneels].mean() < 0.1


def test_increasing_fit():
    assert np.allclose(M.increasing([0.1, 0.3, 0.2, 0.5], [1, 1, 1, 1]), [0.1, 0.25, 0.25, 0.5])
    assert np.allclose(M.increasing([0.4, 0.2, 0.9], [3, 1, 1]), [0.35, 0.35, 0.9])


@needs_data
def test_quarter_ends(fitted):
    """Near the end of the first and third quarters the offence snaps again only with
    the fitted chance; with none, a moving clock is always let run out."""
    import dataclasses
    _, model = fitted
    assert model.quarter_end.shape == (M.QUARTER_END,) and np.all(np.diff(model.quarter_end) >= 0)
    assert model.quarter_end[10] < 0.1 and model.quarter_end[-1] > 0.9
    snaps = ["pass", "run", "sack", "scramble", "kneel", "spike", "punt", "field_goal"]
    for chance, expect_some in ((0.0, False), (1.0, True)):
        m = dataclasses.replace(model, quarter_end=np.full(M.QUARTER_END, chance))
        _, log = simulate(m, 300, np.random.default_rng(5), quality=(0.0, 0.0), log_games=300)
        log = log.sort_values(["game", "seq"])
        # Where the previous play ended (the engine adds a little noise to play length).
        ended = log["clock"] - M.play_duration(log["event"], log["yards"], log["complete"])
        ended = ended.groupby([log["game"], log["qtr"]]).shift()
        again = (log["qtr"].isin([1, 3]) & log["event"].isin(snaps) & (log["clock_before"] != STOPPED)
                 & (ended < M.QUARTER_END - 5))
        assert (again.sum() > 20) if expect_some else (again.sum() == 0)


@needs_data
def test_classifier_cannot_tell_real_from_real(fitted):
    events, _ = fitted
    games = B.game_features(events)
    half = np.random.default_rng(0).random(len(games)) < 0.5
    result = B.classifier_test(games[half], games[~half], importance=False)
    assert result["auc"] < 0.62
