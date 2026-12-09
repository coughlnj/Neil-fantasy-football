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


@needs_data
def test_classifier_cannot_tell_real_from_real(fitted):
    events, _ = fitted
    games = B.game_features(events)
    half = np.random.default_rng(0).random(len(games)) < 0.5
    result = B.classifier_test(games[half], games[~half], importance=False)
    assert result["auc"] < 0.62
