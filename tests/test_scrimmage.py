import copy
import os

import numpy as np
import pandas as pd
import pytest

from scrimmage import benchmark as B
from scrimmage import models as M
from scrimmage.engine import simulate
from scrimmage.log import RESTART, RUNNING, STOPPED, clock_after, drives
from scrimmage.realdata import load_events

REAL_DATA = "data/raw/pbp"
needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(REAL_DATA, "play_by_play_2025.csv.gz")),
                                reason="needs downloaded play-by-play")
needs_two_seasons = pytest.mark.skipif(not all(os.path.exists(os.path.join(REAL_DATA, f"play_by_play_{y}.csv.gz"))
                                               for y in (2024, 2025)), reason="needs downloaded play-by-play")
needs_looks = pytest.mark.skipif(not all(os.path.exists(f"data/raw/nflverse/{name}_2025.csv")
                                         for name in ("ftn_charting", "pbp_participation")),
                                 reason="needs FTN charting and participation (scripts/fetch_nflverse.py)")


def test_clock_rules():
    event = np.array(["pass", "pass", "run", "run", "penalty", "penalty", "punt", "run"])
    incomplete = np.array([1, 0, 0, 0, 0, 0, 0, 0], bool)
    oob = np.array([0, 1, 1, 0, 0, 0, 0, 0], bool)
    late = np.array([0, 0, 1, 0, 0, 0, 0, 0], bool)
    before = np.array([RUNNING] * 4 + [RUNNING, STOPPED, RUNNING, RUNNING])
    scored = np.array([0, 0, 0, 0, 0, 0, 0, 1], bool)
    out = clock_after(event, incomplete, oob, scored, np.zeros(8, bool), np.zeros(8, bool), late, before)
    assert out.tolist() == [STOPPED, RESTART, STOPPED, RUNNING, RESTART, STOPPED, STOPPED, STOPPED]
    # Flags in kick formation (phase 9 step 3): one before the snap is any flag, one after the
    # kick leaves the clock stopped, as the kick does.
    three = np.zeros(3, bool)
    out = clock_after(np.array(["other"] * 3), three, three, three, three, three, three,
                      np.array([RUNNING, RUNNING, STOPPED]), flag=np.array([1, 0, 1], bool),
                      kick=np.array([0, 1, 0], bool))
    assert out.tolist() == [RESTART, STOPPED, STOPPED]


def test_timeouts_are_put_where_they_were_called():
    from scrimmage.realdata import place_timeouts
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
        ("g3", 1, 2, 30, "PASS"),
        ("g3", 2, 2, 4, "FIELD_GOAL"),
        ("g3", 3, 2, 4, "TIMEOUT"),      # called before the last-second kick, listed after it
    ]
    p = pd.DataFrame(rows, columns=["game_id", "play_id", "qtr", "quarter_seconds_remaining", "play_type_nfl"])
    out = place_timeouts(p)
    assert list(zip(out["game_id"], out["play_id"])) == [
        ("g1", 1), ("g1", 3), ("g1", 2), ("g1", 4), ("g1", 5), ("g1", 6), ("g1", 8), ("g1", 9), ("g1", 7),
        ("g1", 10), ("g1", 11), ("g2", 1), ("g2", 2), ("g3", 1), ("g3", 3), ("g3", 2)]


@needs_data
def test_real_timeouts_come_right_before_a_snap_at_their_clock():
    from scrimmage.realdata import NOT_EVENTS, place_timeouts, read_pbp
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


@pytest.fixture(scope="module")
def fitted_two():
    """A model fitted on two seasons, for choices late in a half that one season sees too
    seldom to fit steadily: with no timeouts left, one season's spike chance there ran from
    0.04 to 0.24 over fit seeds, two seasons' from 0.32 to 0.44 (phase 2 step 14)."""
    events, games = load_events(REAL_DATA, [2024, 2025])
    events = events[events["season_type"] == "REG"].reset_index(drop=True)
    return events, M.fit(events, recent_seasons=[2024, 2025])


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
def test_the_log_keeps_each_plays_own_yards(fitted):
    events, model = fitted
    stats, log = simulate(model, 80, np.random.default_rng(5), quality=(0.1, -0.1), log_games=80)
    again, _ = simulate(model, 80, np.random.default_rng(5), quality=(0.1, -0.1), log_games=0)
    # Keeping the log changes no draw.
    assert all(np.array_equal(stats[k], again[k]) for k in stats)
    snap = log["event"].isin(["pass", "run", "sack", "scramble", "kneel"])
    assert log.loc[snap, "own_yards"].notna().all() and log.loc[~snap, "own_yards"].isna().all()
    snaps = log[snap]
    # A touchdown's own yards run to the goal line; a play with no flag or turnover goes as
    # far as the next snap (`yards`), as the official play-by-play counts it.
    td = snaps[snaps["touchdown"] == 1]
    assert len(td) and (td["own_yards"] == td["yl"]).all()
    plain = snaps[(snaps[["penalty", "interception", "fumble_lost", "touchdown", "safety"]] == 0).all(axis=1)]
    assert (plain["own_yards"] == plain["yards"]).mean() > 0.99
    flagged = snaps[(snaps["penalty"] == 1) & (snaps["pen_yards"] != 0)]
    assert (flagged["own_yards"] != flagged["yards"]).mean() > 0.5


def test_the_log_names_the_real_play_behind_each_event(fitted):
    """Each drawn event names its real one: snaps, flags (those wiping out a kick, 'other',
    and those before a try too, since phase 9 step 3), punts and kickoffs."""
    events, model = fitted
    stats, log = simulate(model, 60, np.random.default_rng(7), quality=(0.1, -0.1), log_games=60)
    drawn = log["event"].isin(["pass", "run", "sack", "scramble", "penalty", "other", "punt", "kickoff"])
    assert (log["event"] == "other").any()
    assert log.loc[drawn, "source"].notna().all() and log.loc[~drawn, "source"].isna().all()
    # Each is a real event of its kind: its row in the log the model was fitted on.
    assert (model.sources["play_id"].to_numpy() == events["play_id"].to_numpy()).all()
    real = events.loc[log.loc[drawn, "source"].astype(int)]
    assert (real["event"].to_numpy() == log.loc[drawn, "event"].to_numpy()).all()
    # A snap ends as the real play did.
    snaps = log[log["event"].isin(["pass", "run", "sack", "scramble"])]
    real = events.loc[snaps["source"].astype(int)]
    for c in ("complete", "interception", "fumble_lost"):
        assert (real[c].to_numpy() == snaps[c].to_numpy()).all()
    # Pools without their sources play the same games.
    bare = copy.deepcopy(model)
    for pool in (bare.plays, bare.hail, bare.penalties, bare.punts, bare.kick_flags, bare.try_flags):
        del pool.columns["source"]
    del bare.kickoffs["source"]
    again, plain = simulate(bare, 60, np.random.default_rng(7), quality=(0.1, -0.1), log_games=60)
    assert all(np.array_equal(stats[k], again[k]) for k in stats)
    assert plain["source"].isna().all()
    pd.testing.assert_frame_equal(log.drop(columns="source"), plain.drop(columns="source"))


@needs_data
def test_onside_kicks_are_marked_in_both_logs(fitted):
    """Phase 9 step 1: a kickoff's `onside` is the official text's ("kicks onside") in real
    games, and the drawn real kick's in simulated ones. In 2025 every onside kick came in the
    fourth quarter from a side behind."""
    from scrimmage import gaps as G
    events, model = fitted
    marked = events[events["onside"] == 1]
    assert (marked["event"] == "kickoff").all() and 30 < len(marked) < 80
    assert (marked["qtr"] == 4).all() and (marked["def_score"] < marked["off_score"]).all()
    _, log = simulate(model, 200, np.random.default_rng(3), log_games=200)
    kicks = log[log["event"] == "kickoff"]
    assert (log.loc[log["event"] != "kickoff", "onside"] == 0).all()
    real = events.loc[kicks["source"].astype(int)]
    assert (real["onside"].to_numpy() == kicks["onside"].to_numpy()).all()
    # A model fitted before the column played its kickoffs as none.
    bare = copy.deepcopy(model)
    del bare.kickoffs["onside"]
    _, plain = simulate(bare, 20, np.random.default_rng(3), log_games=20)
    assert (plain["onside"] == 0).all()
    table = G.kickoffs(G._prep(events))
    assert table["  share in Q1-Q3"] == 0 and table["  share from a side ahead or tied"] == 0
    assert table["onside kicks"] == pytest.approx(len(marked) / events["game"].nunique())
    assert 0 < table["kickoffs in the last 5:00 of Q4 from a side behind: onside share"] < 1


@needs_data
def test_onside_kicks_come_where_real_sides_try_them(fitted):
    """Phase 9 step 2: the kicking side tries an onside kick only when behind in the fourth
    quarter, by the scores needed, the time left and its timeouts, and the kick is a real
    onside kick; every other kickoff is one of the others."""
    import dataclasses
    from scrimmage import gaps as G
    events, model = fitted
    assert model.onside_kick is not None

    def chance(seconds_left, lead, timeouts):
        x = M.onside_frame(4, seconds_left, seconds_left, lead, timeouts, 3)
        return float(M.boosted_prob(model.onside_kick, x)[0])

    assert chance(60, -7, 0) > 0.8 and chance(90, -10, 3) > 0.5      # one score late, or two
    assert chance(60, -7, 0) > chance(60, -7, 3) + 0.3                 # with timeouts, kick deep
    assert chance(600, -7, 3) < 0.05 and chance(840, -3, 3) < 0.05     # not yet
    _, log = simulate(model, 400, np.random.default_rng(8), log_games=400)
    kicks = log[log["event"] == "kickoff"]
    behind_q4 = (kicks["qtr"] == 4) & (kicks["def_score"] < kicks["off_score"])   # the offence receives
    assert (kicks.loc[~behind_q4, "onside"] == 0).all() and kicks["onside"].sum() > 40
    table = G.kickoffs(G._prep(log))
    assert 0.1 < table["onside kicks"] < 0.35                                     # real 2025: 0.19
    assert 0.3 < table["kickoffs in the last 5:00 of Q4 from a side behind: onside share"] < 0.75   # 0.46
    # Without the choice, every kickoff is drawn from all of them, as before phase 9 step 2.
    _, plain = simulate(dataclasses.replace(model, onside_kick=None), 400, np.random.default_rng(8), log_games=400)
    kicks = plain[plain["event"] == "kickoff"]
    early = (kicks["onside"] == 1) & (kicks["qtr"] <= 3)
    assert early.sum() > 10 and early.sum() > 0.5 * kicks["onside"].sum()


@needs_data
def test_flags_are_counted_by_side_and_season(fitted):
    from scrimmage import gaps as G
    events, model = fitted
    # Every real no-play row is a flag, offsetting and declined ones too, as each simulated one is.
    assert (events.loc[events["event"] == "penalty", "penalty"] == 1).all()
    flags = G.flags(G._prep(events))
    assert 10 < flags["flags"] < 16
    kinds = ["  wiping out a scrimmage snap", "  on a scrimmage play that counts",
             "  on kicks and tries, or wiping one out"]
    assert sum(flags[k] for k in kinds) == pytest.approx(flags["flags"])
    assert flags["    of those, before the snap"] < flags["  wiping out a scrimmage snap"]
    assert flags["  against the offence"] + flags["  against the defence"] <= flags["flags"]
    assert flags["  in 2025"] == pytest.approx(flags["flags"])
    assert -0.5 < flags["the two teams' flags in a game: correlation"] < 0.5

    # A simulated kick's flag is against the side its real play's flag was.
    _, sim = simulate(model, 200, np.random.default_rng(4), log_games=200)
    for kind in ("kickoff", "punt"):
        kicks = sim[(sim["event"] == kind) & (sim["penalty"] == 1)]
        assert len(kicks) > 20
        assert (kicks["pen_yards"].to_numpy() == events.loc[kicks["source"].astype(int), "pen_yards"].to_numpy()).all()
        assert (kicks["pen_yards"] != 0).mean() > 0.5
    # Simulated games are numbered, not named by season: no season rows.
    assert not any(label.startswith("  in ") for label in G.flags(G._prep(sim)).index)


def test_the_clock_after_a_flag_is_logged_by_the_real_logs_rule(fitted):
    """After a flag the engine plays the clock as real logs are read (phase 9 step 3; logged so
    since step 1): restarted on the officials' signal if it was running before the flag and it
    isn't late in the half (nor did the flag's seconds pass the two-minute warning), stopped
    otherwise; a flag in kick formation after the kick leaves it stopped."""
    from scrimmage.log import late_window
    _, model = fitted
    _, log = simulate(model, 300, np.random.default_rng(6), log_games=300)
    log = log.sort_values(["game", "seq"]).reset_index(drop=True)
    nxt = log.groupby("game").shift(-1)
    kick = (log["event"] == "other").to_numpy() & (log["pre_snap"] != 1).to_numpy()
    flag = (log["event"].isin(["penalty", "other"]) & (nxt["qtr"] == log["qtr"])).to_numpy()
    late = late_window(log["qtr"], log["half_sec"], log["game_sec"])
    crossed = (log["qtr"].isin([2, 4]) & (log["clock"] > 120) & (nxt["clock"] <= 120)).to_numpy()
    expected = np.where((log["clock_before"].to_numpy() != STOPPED) & ~late & ~crossed & ~kick, RESTART, STOPPED)
    got = nxt["clock_before"].to_numpy()
    assert flag.sum() > 1000 and (flag & kick).sum() > 20 and (flag & ~kick & (log["event"] == "other")).sum() > 20
    assert (got[flag] == expected[flag]).all()
    assert 0.3 < (got[flag] == RESTART).mean() < 0.8
    # A flag that runs a quarter out: the next quarter starts on a stopped clock.
    ran_out = ((log["event"] == "penalty") & nxt["qtr"].notna() & (nxt["qtr"] != log["qtr"])).to_numpy()
    assert (got[ran_out] == STOPPED).all()


def test_flags_follow_the_season(fitted):
    """Phase 9 step 3: the engine draws flags at the model's rate (the recent seasons') times the
    season's own level (teams.season_flags, every team's `flags` style), on every kind of flag
    it draws: flags that wipe out a snap, in kick formation, before tries, and on kicks."""
    import dataclasses
    from scrimmage import teams as T
    events, model = fitted
    # Fitted on the season itself, the season's level is the model's own.
    assert T.season_flags(events, model) == pytest.approx(0.0, abs=1e-9)
    # With a fifth of its flags taken out: log(0.81), shrunk by the count's noise.
    snap_flags = events.index[(events["event"] == "penalty") & events["down"].between(1, 4)]
    assert -0.21 < T.season_flags(events.drop(snap_flags[::5]), model) < -0.17
    style = T.team_style(events.drop(snap_flags[::5]).assign(offence="KC", defence="DEN"), model)
    assert (style["flags"] == T.season_flags(events.drop(snap_flags[::5]), model)).all()

    plain = dataclasses.replace(model, flag_game_sd=0.0)
    counts = {}
    # 1,600 games: at 400, with about 160 flags in kick formation, their ratio below spread
    # with an sd of 0.19 over seeds (1.20 to 1.76 over 8 seeds after phase 9 step 4, mean 1.49).
    for level in (0.0, np.log(1.5)):
        _, log = simulate(plain, 1600, np.random.default_rng(2), flags=level, log_games=1600)
        snap = log["down"].between(1, 4) & log["yl"].between(1, 99)
        flagged = snap & (log["event"] == "penalty")
        played = snap & log["event"].isin(["pass", "sack", "scramble", "run"])
        at = log[flagged | played]
        counts[level] = {"rate": flagged.sum() / (flagged | played).sum(),
                         "expected": M.flag_rate(model, at["down"].to_numpy(), at["togo"].to_numpy()).mean(),
                         "other": (log["event"] == "other").sum(),
                         "tries": ((log["event"] == "penalty") & (log["down"] == 0)).sum(),
                         "kicks": (log["event"].isin(["kickoff", "punt"]) & (log["penalty"] == 1)).sum()}
    base, more = counts[0.0], counts[np.log(1.5)]
    # Each down and distance at its own rate (phase 9 step 4): 12,000 flags, 1% noise.
    assert base["rate"] == pytest.approx(base["expected"], rel=0.06)
    assert base["expected"] == pytest.approx(model.penalty_rate, rel=0.06)
    assert 1.4 < more["rate"] / base["rate"] < 1.6
    assert base["other"] > 100 and 1.2 < more["other"] / base["other"] < 1.9
    assert base["kicks"] > 400 and 1.3 < more["kicks"] / base["kicks"] < 1.7


def test_flags_in_kick_formation(fitted):
    """Phase 9 step 3: a flag in punt or field goal formation on fourth down is a row of its own
    in real logs ("other": nflverse's unspecified play), its formation from its text, and takes
    the place of the kick in the engine as often as real ones do, by formation. One after the
    kick leaves the clock stopped, as the kick would have; one before the snap is any flag."""
    events, model = fitted
    real = events[(events["event"] == "other") & (events["penalty"] == 1) & (events["down"] == 4)]
    assert len(real) > 80 and (real["kick_formation"] > 0).mean() > 0.95
    assert (events.loc[events["event"] != "other", "kick_formation"] == 0).all()
    nxt = events.groupby("game")[["qtr", "clock_before"]].shift(-1)
    after_kick = (events["event"] == "other") & (events["penalty"] == 1) & (events["pre_snap"] == 0) \
        & (nxt["qtr"] == events["qtr"])
    assert after_kick.sum() > 20 and (nxt.loc[after_kick, "clock_before"] == STOPPED).all()
    assert 0.025 < model.kick_flag_rate[0] < 0.06 and 0.015 < model.kick_flag_rate[1] < 0.05

    _, log = simulate(model, 600, np.random.default_rng(12), log_games=600)
    other = log[log["event"] == "other"]
    assert (other["penalty"] == 1).all() and (other["down"] == 4).all()
    assert set(other["kick_formation"]) == {1, 2} and (log.loc[log["event"] != "other", "kick_formation"] == 0).all()
    src = events.loc[other["source"].astype(int)]
    assert (src["kick_formation"].to_numpy() == other["kick_formation"].to_numpy()).all()
    kicks = log["event"].isin(["punt", "field_goal"]) & (log["down"] == 4)
    expected = sum(rate * ((log["event"] == ev) & (log["down"] == 4)).sum() / (1 - rate)
                   for rate, ev in zip(model.kick_flag_rate, ("punt", "field_goal")))
    assert kicks.sum() > 2500 and abs(len(other) - expected) < 3.5 * np.sqrt(expected)
    for kind, ev in ((1, "punt"), (2, "field_goal")):
        n_flags, n_kicks = (other["kick_formation"] == kind).sum(), ((log["event"] == ev) & (log["down"] == 4)).sum()
        assert 0.5 < n_flags / (n_flags + n_kicks) / model.kick_flag_rate[kind - 1] < 2


def test_flags_before_tries(fitted):
    """Phase 9 step 3: a flag before a try is a no-play row with no down (0 in the engine's log,
    as a try's) at the try's spot, with the clock stopped (real ones came before about 1% of
    extra points and 8% of two-point tries), and the try is then tried from where it left the
    ball. A flag on a try or a field goal that stands is marked on it, as real ones are."""
    import dataclasses
    events, model = fitted
    assert 0.002 < model.try_flag_rate[0] < 0.02 and 0.03 < model.try_flag_rate[1] < 0.15
    assert 0.005 < model.mark_rate[0] < 0.03 and model.mark_rate[2] < 0.01
    often = dataclasses.replace(model, try_flag_rate=(0.2, 0.4), mark_rate=(0.1, 0.1, 0.1), flag_game_sd=0.0)
    _, log = simulate(often, 300, np.random.default_rng(13), log_games=300)
    log = log.sort_values(["game", "seq"]).reset_index(drop=True)
    nxt = log.groupby("game").shift(-1)
    before = (log["event"] == "penalty") & (log["down"] == 0)
    assert nxt.loc[before, "event"].isin(["extra_point", "two_point"]).all()
    assert (log.loc[before, ["clock_before", "togo"]] == 0).all().all() and (log.loc[before, "penalty"] == 1).all()
    two = (nxt.loc[before, "event"] == "two_point").to_numpy()
    spot = np.where(two, 2, 15)
    assert (log.loc[before, "yl"].to_numpy() == spot).all()
    assert (nxt.loc[before, "yl"].to_numpy() == np.clip(spot - log.loc[before, "pen_yards"].to_numpy(), 1, 40)).all()
    assert (log.loc[before, "pen_yards"] != 0).mean() > 0.5
    tries = log[log["event"].isin(["extra_point", "two_point"])]
    n_xp, n_two = (tries["event"] == "extra_point").sum(), (tries["event"] == "two_point").sum()
    assert abs((~two).sum() - 0.2 * n_xp) < 3.5 * np.sqrt(0.2 * 0.8 * n_xp)
    assert abs(two.sum() - 0.4 * n_two) < 3.5 * np.sqrt(0.4 * 0.6 * n_two)
    marked = log[log["event"].isin(["extra_point", "two_point", "field_goal"])]
    assert abs(marked["penalty"].mean() - 0.1) < 3.5 * np.sqrt(0.09 / len(marked))
    assert (marked.loc[marked["penalty"] == 1, "pen_yards"] != 0).mean() > 0.5
    # Without them (models fitted before phase 9 step 3), none.
    bare = dataclasses.replace(model, try_flags=None, marks=None, kick_flags=None)
    _, plain = simulate(bare, 50, np.random.default_rng(13), log_games=50)
    assert not (plain["down"] == 0).any() or not ((plain["event"] == "penalty") & (plain["down"] == 0)).any()
    assert (plain.loc[plain["event"].isin(["extra_point", "two_point", "field_goal"]), "penalty"] == 0).all()
    assert not (plain["event"] == "other").any()


def test_each_game_has_its_own_flags(fitted):
    """Phase 9 step 3: each game's flags come at its own level (model.flag_game_sd), as its crew
    and the game would set it: a game's flags spread more than chance gives, and the two
    teams' go together, as real ones do (2025-26: an sd of 4.4 flags a game and a correlation
    of 0.18), where without it they don't."""
    import dataclasses
    from scrimmage import gaps as G
    _, model = fitted
    assert model.flag_game_sd == M.FLAG_GAME_SD > 0 and M.GameModel.flag_game_sd == 0
    seen = {}
    for sd in (0.0, model.flag_game_sd):
        _, log = simulate(dataclasses.replace(model, flag_game_sd=sd), 1000, np.random.default_rng(14), log_games=1000)
        per_game = log.groupby("game")["penalty"].sum()
        seen[sd] = (per_game.var() / per_game.mean(),
                    G.flags(G._prep(log))["the two teams' flags in a game: correlation"])
    (spread0, corr0), (spread, corr) = seen[0.0], seen[model.flag_game_sd]
    assert spread0 < 1.25 < spread and abs(corr0) < 0.1 < corr


def test_offences_seldom_hurry_after_a_flag(fitted):
    """Phase 9 step 3: right after a flag the officials walk it off, and offences seldom go to
    the line without a huddle; the choice model, which has no flags, has its chance there
    shifted in log-odds to the real share, as before a possession's first snap."""
    events, model = fitted

    def after_flags(log):
        log = log.sort_values(["game", "seq"], kind="stable").reset_index(drop=True)
        snaps = M.before_snaps(log.assign(diff=log["off_score"] - log["def_score"]))
        m = snaps["after_flag"].to_numpy() & ~snaps["by_def"].to_numpy() & ~snaps["fresh"].to_numpy()
        return snaps, m

    snaps, m = after_flags(events)
    x, y = M.offence_choice(snaps)
    hurried = y[m] == M.HURRY
    assert m.sum() > 1500 and hurried.mean() < 0.04 and model.flag_hurry < -0.5
    assert M.fit_flag_hurry(model.choice, model.hurry_shift, x[m][:50], hurried[:50].astype(int)) == 0   # too few
    assert M.GameModel.flag_hurry == 0                                 # models fitted before: no shift
    _, log = simulate(model, 400, np.random.default_rng(15), log_games=400)
    sim, sm = after_flags(log)
    fast = sim["no_huddle"].fillna(0).to_numpy()[sm] == 1
    assert sm.sum() > 1500 and fast.mean() < hurried.mean() + 3.5 * np.sqrt(hurried.mean() / sm.sum()) + 0.005


@needs_data
def test_a_flag_gives_a_first_down_by_its_kind_or_its_yards(fitted):
    """Phase 9 step 4: a flag that wipes out a snap gives a first down when its kind gives one
    whatever its yards (every foul on the defence but offside and its like:
    realdata.NO_FIRST_DOWN), or when its yards reach the line. Otherwise the down is played
    again from where it left the ball, as a false start on 1st and 10 leaves 1st and 15. The
    fit took a first down wherever the next snap was a first down (2021-26: after 5,069 of the
    5,083 flags that wiped out a first-down snap, where nflverse counts 1,134), so the engine
    gave twice the real flags' first downs."""
    events, model = fitted
    flags = events[(events["event"] == "penalty") & events["down"].between(1, 4)]
    assert flags["auto_first"].notna().all() and (flags.loc[flags["auto_first"] == 1, "first_down"] == 1).all()
    nxt = events.groupby("game")[["home_off", "yl"]].shift(-1).loc[flags.index]
    same = nxt["home_off"] == flags["home_off"]
    rule = (flags["auto_first"] == 1) | (flags["yl"] - nxt["yl"] >= flags["togo"])
    assert same.sum() > 2000 and (rule[same] == (flags.loc[same, "first_down"] == 1)).mean() > 0.99

    _, log = simulate(model, 600, np.random.default_rng(21), log_games=600)
    log = log.sort_values(["game", "seq"]).reset_index(drop=True)
    nxt = log.groupby("game")[["home_off", "qtr", "down", "togo"]].shift(-1)
    flag = ((log["event"] == "penalty") & log["down"].between(1, 4) & (nxt["home_off"] == log["home_off"])
            & (nxt["qtr"] == log["qtr"])).to_numpy()
    f, after = log[flag], nxt[flag]
    auto = events.loc[f["source"].astype(int), "auto_first"].to_numpy() == 1
    first = f["first_down"].to_numpy() == 1
    assert flag.sum() > 4000 and (first == (auto | (f["pen_yards"] >= f["togo"]).to_numpy())).all()
    assert (after["down"].to_numpy()[first] == 1).all()
    again = ~first
    assert (after["down"].to_numpy()[again] == f["down"].to_numpy()[again]).all()
    assert np.allclose(after["togo"].to_numpy()[again], np.clip(f["togo"] - f["pen_yards"], 1, 40).to_numpy()[again])
    # As many a game as real ones give (2025: 2.6 a game; 5.2 before the step).
    real = (flags["first_down"] == 1).sum() / events["game"].nunique()
    sim = (log["first_down"].to_numpy()[(log["event"] == "penalty").to_numpy() & log["down"].between(1, 4).to_numpy()]
           == 1).sum() / 600
    assert abs(sim / real - 1) < 0.12, (sim, real)


@needs_data
def test_flags_come_by_down_and_distance(fitted):
    """Phase 9 step 4: real flags wipe out more snaps on later downs, and of other kinds (2021-26:
    5.7% of the snaps on first down, 6.0% on second, 8.6% on third and 14.3% of those the
    offence lined up to go for it from on fourth; a third of third down's give a first down
    whatever their yards, against a quarter of first down's). The engine draws each down and
    distance's flags at its own rate (models.flag_rate, at the recent seasons' level) from that
    down's own real flags (models.flag_bucket), so its flags fall on each down, and give first
    downs there, as real ones do. With one rate it drew 1.8 flags a game on third downs, where
    real games have 2.4."""
    import dataclasses
    events, model = fitted
    rates = model.penalty_rates
    assert rates.shape == (16,) and (rates > 0).all()
    assert rates[9] > 1.4 * rates[2] and rates[13] > rates[9]      # 3rd and 4-6 against 1st and 10; 4th
    assert M.flag_cell([1, 1, 2, 3, 3, 4, 4], [10, 3, 4, 6, 7, 11, 1]).tolist() == [2, 0, 5, 9, 10, 15, 12]
    assert M.flag_bucket([True, False], [False, True], [3, 1], [2, 10]).tolist() == [21, 8]
    # Models fitted before the step: one rate, and the pool by the clock alone.
    old = dataclasses.replace(model, penalty_rates=None)
    assert M.flag_rate(old, [1, 3], [10, 5]).tolist() == [model.penalty_rate] * 2
    assert M.penalty_bucket(old, [True, False], [True, False], [3, 1], [2, 10]).tolist() == [3, 0]
    # A bucket short of rows borrows its neighbour's of the same clock and distance.
    assert len(model.penalties.start) == 32 and (model.penalties.size >= 30).all()

    _, log = simulate(dataclasses.replace(model, flag_game_sd=0.0), 1500, np.random.default_rng(22), log_games=1500)

    def by_down(e):
        snap = e["down"].between(1, 4) & e["yl"].between(1, 99)
        flag = snap & (e["event"] == "penalty")
        play = snap & e["event"].isin(["pass", "sack", "scramble", "run"])
        return {d: ((flag & (e["down"] == d)).sum() / ((flag | play) & (e["down"] == d)).sum(),
                    e.loc[flag & (e["down"] == d), "first_down"].mean()) for d in (1, 2, 3, 4)}

    real, sim = by_down(events), by_down(log)
    for d in (1, 2, 3, 4):
        assert abs(sim[d][0] / real[d][0] - 1) < 0.15, (d, sim[d], real[d])
    for d in (1, 2, 3):
        assert abs(sim[d][1] - real[d][1]) < 0.05, (d, sim[d], real[d])
    # Each season's level is taken against the rates at its own snaps' downs and distances.
    from scrimmage import teams as T
    assert T.season_flags(events, model) == pytest.approx(0.0, abs=1e-9)


@needs_data
def test_defences_call_late_timeouts_at_the_recent_rate(fitted):
    """Phase 9 step 4: the defence's timeout trees are fitted on every season, and late in a half
    real defences have called more of them lately (on 2025-26's chances with the clock
    running, the trees fitted on 2021-26 gave 0.228 in the first half's last two minutes and
    0.288 in the fourth quarter's, where real ones called 0.260 and 0.330). A shift in log-odds
    for each late window (models.TIMEOUT_WINDOWS), fitted on the recent seasons' chances and
    shrunk toward 0 (TIMEOUT_SHIFT_SD), gives their rate there; elsewhere the trees' own."""
    import dataclasses
    _, model = fitted
    shift = model.timeout_def_shift
    assert shift.shape == (len(M.TIMEOUT_WINDOWS) + 1,) and shift[0] == 0.0 and np.abs(shift).max() < 1.0
    assert M.timeout_window([2, 2, 4, 4, 4, 1, 3], [100, 130, 250, 120, 30, 50, 50]).tolist() == [1, 0, 2, 3, 3, 0, 0]
    qtr, hs = np.array([1, 2, 4, 4]), np.array([600.0, 90.0, 250.0, 60.0])
    x = M.decision_frame(qtr, hs, hs + 1800 * (qtr <= 2), np.full(4, -7), np.full(4, 2), np.full(4, 2),
                         np.full(4, RUNNING), np.full(4, 2), np.full(4, 6), np.full(4, 45))
    trees = np.clip(M.boosted_prob(model.timeout_def, x), 1e-6, 1 - 1e-6)
    bold = dataclasses.replace(model, timeout_def_shift=np.array([0.0, 0.5, -0.5, 1.0]))
    got = M.timeout_def_prob(bold, x, qtr, hs)
    assert np.allclose(np.log(got / (1 - got)) - np.log(trees / (1 - trees)), [0.0, 0.5, -0.5, 1.0])
    assert np.allclose(M.timeout_def_prob(dataclasses.replace(model, timeout_def_shift=None), x, qtr, hs),
                       M.boosted_prob(model.timeout_def, x))

    # The shifts: on 20,000 rows each group's true shift comes back within its noise, a group
    # with no rows keeps 0, and a tight prior pulls a shift toward 0.
    rng = np.random.default_rng(3)
    base, group = rng.normal(-1.0, 1.0, 20000), rng.integers(0, 4, 20000)
    truth = np.array([0.0, 0.4, -0.3, 0.0])
    y = (rng.random(20000) < 1 / (1 + np.exp(-(base + truth[group])))).astype(int)
    got = M.group_shifts(base, group, y, 3, 0.5)
    assert got[0] == 0.0 and np.abs(got - truth).max() < 0.12
    keep = group != 2
    assert M.group_shifts(base[keep], group[keep], y[keep], 3, 0.5)[2] == 0.0
    assert 0 < M.group_shifts(base, group, y, 3, 0.05)[1] < got[1]


@needs_data
def test_a_defence_three_scores_down_lets_the_clock_run(fitted):
    """Phase 9 step 4: in the last two minutes a defence down 9 to 16 points keeps stopping the
    clock, as real ones do (2021-26: a timeout after 48% of the plays that left it running in
    2021-24 and 66% in 2025-26, where the engine had conceded from 9 points down and called
    9%); one down 17 or more seldom does (6% and 1%), and never on a kneel-down, which the
    leader then starts as if the defence had no timeouts (engine.CONCEDE)."""
    from scrimmage import gaps as G
    from scrimmage.engine import CONCEDE
    _, model = fitted
    assert CONCEDE == 16
    _, log = simulate(model, 1500, np.random.default_rng(24), log_games=1500)
    e = G._prep(log)
    c = e[e["event"].isin(["pass", "run", "sack", "scramble", "kneel"]) & (e["after"] == RUNNING) & (e["def_to"] > 0)
          & e["next_event"].notna() & (e["qtr"] == 4) & (e["ends_at"] <= 120)]
    ahead = c["off_score"] - c["def_score"]
    called = (c["next_event"] == "timeout") & (c["next_by_off"] == 0)
    two, three = ahead.between(9, 16), ahead >= 17
    assert two.sum() > 100 and called[two].mean() > 0.45, (two.sum(), called[two].mean())
    assert three.sum() > 200 and called[three].mean() < 0.15, (three.sum(), called[three].mean())
    assert (two & (c["event"] == "kneel")).sum() + (three & (c["event"] == "kneel")).sum() > 50
    assert not (called & three & (c["event"] == "kneel")).any()


@needs_data
def test_each_season_plays_at_its_own_pace(fitted):
    """Phase 9 step 4: each season's offences let the clock run their own seconds before a snap,
    and go for it on fourth down their own share (2021-26 fitted, 2025 against the recent
    pool: 0.15 seconds longer huddled and 0.88 without a huddle, and +0.23 in log-odds of going
    for it; 2026: 0.23 and 1.65 seconds shorter, and -0.03). teams.season_pace and season_go
    read them from a season's games against the engine's model, shrunk toward 0 by how much
    real seasons differ, and team_style adds them to every team's paces and fourth-down habits.
    On the fitted season itself they are about 0; on games the engine plays slower and bolder,
    they give back what it was given."""
    from scrimmage import teams as T
    events, model = fitted
    pace, hurry_pace = T.season_pace(events, model)
    style = pd.DataFrame({"go": 0.0}, index=sorted(set(events["offence"])))
    assert abs(pace) < 0.1 and abs(hurry_pace) < 0.3 and abs(T.season_go(events, model, style)) < 0.05

    # 6,400 games a run: at 800, the plain games' go read beyond 0.1 on 2 of 24 seeds before
    # phase 9 step 5 and on 1 of 24 after (sd 0.05 to 0.06), and the two runs' difference below
    # ran 0.35 to 0.50. At 6,400 the plain games' go is within 0.03 on seeds 25 to 32, and the
    # difference runs 0.45 to 0.52.
    def season(**habits):
        _, log = simulate(model, 6400, np.random.default_rng(25), quality=(0.0, 0.0), log_games=6400, **habits)
        log["offence"] = np.where(log["home_off"] == 1, "H", "A")
        return log.assign(season=2025)

    plain, slow = season(), season(pace=1.5, go=0.5)
    two = pd.DataFrame({"go": 0.0}, index=["A", "H"])
    base_pace, base_go = T.season_pace(plain, model)[0], T.season_go(plain, model, two)
    assert abs(base_pace) < 0.2 and abs(base_go) < 0.1
    assert 1.2 < T.season_pace(slow, model)[0] - base_pace < 1.6
    assert 0.3 < T.season_go(slow, model, two) - base_go < 0.55
    # A team's own habit is taken out first: the season's then is what's left of it, and on the
    # same games the habit moves the season's by itself shrunk (0.49 at 6,400 games: the same
    # over seeds).
    own = T.season_go(slow, model, two.assign(go=0.5))
    assert abs(own) < 0.1 and 0.4 < T.season_go(slow, model, two) - own < 0.5


@needs_data
def test_kickoffs_are_touchbacks_as_their_real_plays_were(fitted):
    """Phase 9 step 4: a simulated kickoff is a touchback when the real kick it was drawn from
    was one. A kick that ran no time is not always one (2021-26: 453 of 15,953 real kickoffs,
    onside kicks the kicking side touched first, kicks out of bounds and flags among them),
    and before the step the engine called every such kick one."""
    events, model = fitted
    assert (model.kickoffs["touchback"] == 1).any()
    no_time = model.kickoffs["seconds"] == 0
    assert (no_time & (model.kickoffs["touchback"] == 0)).sum() > 10
    _, log = simulate(model, 300, np.random.default_rng(23), log_games=300)
    kicks = log[log["event"] == "kickoff"]
    real = events.loc[kicks["source"].astype(int), "touchback"].fillna(0).to_numpy()
    assert len(kicks) > 2500 and (kicks["touchback"].to_numpy() == real).all()
    assert abs(kicks["touchback"].mean() - events.loc[events["event"] == "kickoff", "touchback"].mean()) < 0.05


def test_play_features_see_the_play_before_in_the_drive():
    """Each play carries the kind, yards and first down of the play before it in the same drive:
    none at a drive's first play, after the other side had the ball, or across the half."""
    n = 6
    log = pd.DataFrame({
        "game": "g", "seq": range(n), "event": ["run", "pass", "punt", "run", "sack", "run"],
        "home_off": [1, 1, 1, 0, 0, 0], "qtr": [1, 1, 1, 1, 2, 3], "yards": [4.0, 12.0, 0.0, 3.0, -7.0, 2.0],
        "complete": [0, 1, 0, 0, 0, 0], "first_down": [0, 1, 0, 0, 0, 0], "touchdown": 0, "interception": 0,
        "fumble_lost": 0, "half_sec": 900.0, "down": 1, "togo": 10, "yl": 70, "off_score": 0, "def_score": 0,
        "off_to": 3, "def_to": 3, "clock_before": STOPPED, "oob": 0, "penalty": 0, "elapsed": 30.0})
    f = B.play_features(log)
    np.testing.assert_array_equal(f["prev_kind"].to_numpy(), [np.nan, 0, 1, np.nan, 0, np.nan])
    np.testing.assert_array_equal(f["prev_yards"].to_numpy(), [np.nan, 4, 12, np.nan, 3, np.nan])
    np.testing.assert_array_equal(f["prev_first_down"].to_numpy(), [np.nan, 0, 1, np.nan, 0, np.nan])


@needs_data
def test_simulated_games_read_back_from_their_play_by_play_files(fitted, tmp_path):
    """Phase 5 step 5: simulated games written as nflverse play-by-play files and read as real
    games are give their own event log back, but for how the reader counts one thing: a lost
    challenge the text keeps costs its team a timeout the engine never took. The snap after a
    flag reads as the log has it: the clock restarting where it ran into the flag (logged so
    since phase 9 step 1, and played so since step 3). The classifiers see the files as the log
    with those labels (and each play's own yards)."""
    from scrimmage import describe as D
    from scrimmage import playbyplay as P
    from scrimmage.realdata import read_pbp
    events, model = fitted
    _, log = simulate(model, 40, np.random.default_rng(9), quality=(0.1, -0.1), log_games=40)
    log["game"] = "2025_01_KC_DEN#" + log["game"].astype(str)
    pbp = read_pbp(REAL_DATA, [2025])[["game_id", "play_id", "desc"]].rename(columns={"game_id": "game"})
    sources = model.sources.merge(events.merge(pbp, on=["game", "play_id"], how="left"), on=["game", "play_id"],
                                  how="left")
    texts = D.sim_texts(log, sources, seed=0)
    P.write_files(P.pbp_rows(log, texts), str(tmp_path))
    read = P.read_back(str(tmp_path))
    trip = P.round_trip(log, read)
    assert trip.loc["events", "share"] == 1 and trip.loc["events", "cells"] == len(log)
    assert set(trip.index[trip["share"] < 1]) <= {"off_to", "def_to", "clock_before"}

    t = texts[~texts["event"].isin(D.GAME_ROWS)].assign(seq=lambda d: d.groupby("game").cumcount())
    a = (log.assign(seq=log.groupby("game").cumcount()).merge(t[["game", "seq", "full"]], on=["game", "seq"])
         .merge(read, on=["game", "seq"], suffixes=("", "_read")).sort_values(["game", "seq"]).reset_index(drop=True))
    assert len(a) == len(log)
    # Timeouts left: the log's, less the lost challenges of the team's earlier in the half.
    lost = a["full"].str.extract(P.CHALLENGE_LOST)["team"].map(D.TEAM_CODES)
    assert lost.notna().any() and lost.dropna().isin(["KC", "DEN"]).all()
    half = pd.Series(np.where(a["qtr"] <= 2, 1, np.where(a["qtr"] <= 4, 2, 3)))
    key = a["game"] + "|" + half.astype(str)
    off, de = D.sim_teams(a)
    for side, c in ((off, "off_to"), (de, "def_to")):
        before = sum(np.where(side == team, (lost == team).astype(int).groupby(key).cumsum() - (lost == team), 0)
                     for team in ("KC", "DEN"))
        assert (a[f"{c}_read"] == a[c] - before).all()
        assert (a[f"{c}_read"] != a[c]).any()
    # The clock: as log.clock_after has it, the snap after a flag too (restarted where the clock
    # ran into it), but at the edge of a late window (2:00, and 5:00 in the 4th, between the
    # event before and this one), where the engine counts a play as late by where it ended and
    # the reader by where it started.
    cb = a["clock_before"] != a["clock_before_read"]
    prev = a.groupby("game")[["event", "clock"]].shift()
    flag = prev["event"].isin(["penalty", "other"])
    assert (flag & (a["clock_before_read"] == RESTART)).sum() > 50
    assert (cb & flag).sum() == 0
    edge = ((a["qtr"].isin([2, 4, 5]) & (prev["clock"] >= 120) & (a["clock"] <= 120))
            | ((a["qtr"] == 4) & (prev["clock"] >= 300) & (a["clock"] <= 300)))
    assert (cb & ~edge).sum() == 0 and cb.mean() < 0.005
    # What the classifiers see.
    fixed = a[log.columns].copy()
    fixed["yards"] = fixed["own_yards"].fillna(fixed["yards"])
    for c in ("off_to", "def_to", "clock_before"):
        fixed[c] = a[f"{c}_read"]
    read = read.sort_values(["game", "seq"]).reset_index(drop=True)
    for features in (B.game_features, B.drive_features, B.play_features):
        pd.testing.assert_frame_equal(features(fixed), features(read), check_dtype=False)


def test_kicks_and_turnovers_hand_over_where_the_other_side_snapped_next(fitted):
    """A kickoff, a punt or a turnover gives the engine where the other side snapped next in
    the real game: past a timeout, and never the next half's kickoff after one that ended a
    half (which would start the receiving side at the kicking side's 35)."""
    events, model = fitted
    log = pd.DataFrame({"game": ["g"] * 5 + ["h"],
                        "event": ["kickoff", "timeout", "run", "kickoff", "kickoff", "pass"]})
    assert list(M._next_play(log, "event").fillna("-")) == ["run", "-", "kickoff", "kickoff", "-", "-"]
    nxt = M._next_play(events, "event")
    snapped = nxt.isin(M.SNAPPED).to_numpy()
    ko, pu = model.kickoffs["source"], model.punts.columns["source"]
    assert (snapped[ko] | (events["touchdown"].to_numpy()[ko] == 1)).all()
    assert (snapped[pu] | (events["def_td"].to_numpy()[pu] == 1)).all()
    ended = np.flatnonzero(((events["event"] == "kickoff") & (nxt == "kickoff")).to_numpy())
    assert len(ended) and not np.isin(ended, ko).any()
    plays = model.plays.columns
    lost = (plays["interception"] == 1) | (plays["fumble_lost"] == 1)
    then = M._next(events, "event").to_numpy()[plays["source"]] == "timeout"
    past = lost & then & snapped[plays["source"]]
    assert past.any() and np.isfinite(plays["after_turnover"][past]).all()


def test_run_out():
    """The victory-formation arithmetic: kneels left before fourth down, each burning about
    1.5 seconds and then 39 of play clock unless the defence has a timeout to stop it."""
    can = lambda sec, down, def_to, moving: M.run_out([sec], [down], [def_to], [moving])[0] == 1
    assert can(121, 1, 0, False) and not can(123, 1, 0, False)        # three kneels, no timeouts
    assert can(4, 1, 3, False) and not can(6, 1, 3, False)            # every kneel's clock stopped
    assert can(82, 1, 2, True) and not can(84, 1, 2, True)            # running clock: one more to stop
    assert can(39, 4, 0, True) and not can(1, 4, 1, True)             # fourth down: only the clock now


@needs_two_seasons
def test_offence_choices(fitted_two):
    """After each play the offence huddles, hurries, spikes or calls a timeout, as real
    offences do in that situation."""
    _, model = fitted_two
    assert set(model.choice.classes_.astype(int)) <= set(range(len(M.CHOICES)))

    def chances(states, diffs, own_to):
        """Average chances over (quarter, clock) states, score differences, downs and field
        positions, on a running clock (two seasons' fit is noisy state by state)."""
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
def test_late_waits_follow_the_seconds_left(fitted_two):
    """In the last two minutes of each half the wait before a snap comes from the real waits
    nearest the same seconds left (phase 2 step 15): real offences huddle longer with more
    time left (2021-26, fourth quarter, down 1-8: 29 seconds with about 100 left, 11 with
    about 40; 2024-25, 31 and 18), and so do the engine's waits drawn there. (One season
    has too few such waits for a bucket of its own.)"""
    _, model = fitted_two
    u = np.linspace(0.0, 1.0, 400, endpoint=False)

    def wait(bucket, at):
        rows = model.tempo.draw_near(np.full(len(u), bucket), u, np.full(len(u), at))
        return model.tempo.columns["seconds"][rows].mean()

    for qtr, half_sec, game_sec, diff in ((4, 100, 100, -4), (2, 100, 1900, -4), (2, 100, 1900, 4)):
        assert M.tempo_window(qtr, half_sec, game_sec) in M.LATE_TEMPO_WINDOWS
        huddle = M.tempo_bucket(qtr, half_sec, game_sec, diff) * 2
        assert wait(huddle, 100) > wait(huddle, 40) + 5, (qtr, diff)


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
    # Ahead in the last two minutes, real offences never went to the line without a huddle,
    # nor do the engine's (phase 2 step 14).
    ahead = log["event"].isin(["pass", "run", "sack", "scramble"]) & (log["qtr"] == 4) & (log["game_sec"] <= 120) \
        & (log["off_score"] > log["def_score"])
    assert ahead.sum() > 100 and log.loc[ahead, "no_huddle"].mean() < 0.005
    nxt = log.groupby("game")[["event", "by_off"]].shift(-1)
    kneels = log["event"] == "kneel"
    assert kneels.sum() > 50
    assert ((nxt["event"] == "timeout") & (nxt["by_off"] == 0))[kneels].mean() < 0.1


def test_late_play_buckets():
    late = lambda qtr, half_sec, game_sec, diff: int(M.late_situation([qtr], [half_sec], [game_sec], [diff])[0])
    assert late(2, 100, 1900, 0) == 1 and late(2, 100, 1900, 3) == 2 and late(2, 130, 1930, -3) == 0
    assert late(4, 250, 250, 7) == 3 and late(4, 250, 250, 0) == 4 and late(4, 250, 250, -16) == 4
    assert late(4, 250, 250, -17) == 5 and late(4, 400, 400, 0) == 0 and late(3, 100, 1000, -20) == 0
    # Down one score from 5:00 to 2:01: a pool of its own (phase 2 step 13).
    assert late(4, 250, 250, -1) == 6 and late(4, 250, 250, -8) == 6 and late(4, 250, 250, -9) == 4
    assert late(4, 100, 100, -5) == 4 and M.N_PLAY_BUCKETS == M.N_BUCKETS * 7
    # Seconds count whole, as the log records them: 300.4 left in the fourth is 5:00.
    assert late(4, 300.4, 300.4, 3) == late(4, 300, 300, 3) == 3 and late(4, 301.0, 301.0, 3) == 0
    assert late(2, 120.7, 1020.7, 0) == 1 and late(4, 120.5, 120.5, -3) == late(4, 120, 120, -3) == 4
    # The quality taken off late plays: one offset per situation, none at other times.
    assert M.LATE_QUALITY.shape == (2, 1 + len(M.LATE)) and (M.LATE_QUALITY[:, 0] == 0).all()
    assert (M.LATE_QUALITY[:, 3] > 0).all() and (M.LATE_QUALITY[:, 5] < M.LATE_QUALITY[:, 4]).all()
    # A thin late bucket draws from the same bucket at other times before a neighbouring late
    # bucket, and never from another late situation.
    bucket = int(M.bucket_index([1], [1], [10], [45])[0])
    near = int(M.bucket_index([1], [1], [10], [55])[0])
    late_q4 = 3 * M.N_BUCKETS
    same_at_other_times = M.play_bucket_distance(late_q4 + bucket, bucket)
    assert same_at_other_times < M.play_bucket_distance(late_q4 + bucket, late_q4 + near)
    assert same_at_other_times < M.play_bucket_distance(late_q4 + bucket, near)
    assert M.play_bucket_distance(late_q4 + bucket, 4 * M.N_BUCKETS + bucket) > 1e6


def test_backed_up_buckets():
    # Near its own goal line an offence draws from real plays run that close to it: the
    # field zones mirror each other, 1-5, 6-10, 11-20 and 21-50 yards from either goal line.
    zone = lambda yl: int(M.bucket_index([0], [1], [10], [yl])[0]) % M.N_ZONES
    assert [zone(yl) for yl in (1, 6, 11, 21, 51, 80, 90, 95)] == list(range(8)) and M.N_ZONES == 8
    assert zone(5) == zone(1) and zone(50) == zone(21) and zone(79) == zone(51) and zone(89) == zone(80)
    assert zone(94) == zone(90) and zone(99) == zone(95)
    # A thin bucket there draws from the same zone at another distance before it draws from
    # further up the field, and never from the other kind of play.
    third = lambda togo, yl, kind=1: int(M.bucket_index([kind], [3], [togo], [yl])[0])
    assert M.play_bucket_distance(third(12, 97), third(8, 97)) < M.play_bucket_distance(third(12, 97), third(12, 92))
    assert M.play_bucket_distance(third(12, 97), third(12, 92)) < M.play_bucket_distance(third(12, 97), third(12, 97, 0))


def test_draws_near_the_same_spot():
    # A play is drawn from the real plays of its bucket run nearest the same yard line, and
    # with the same yards to go when the bucket has enough of them.
    yl = np.arange(1, 101)
    togo = yl % 2
    pool = M.build_pool(np.zeros(100, int), 2, {"yl": yl}, min_size=50, near=yl, near_min=10, near_share=0.1,
                        exact=togo, exact_min=20)
    u = np.linspace(0, 0.999, 50)
    got = lambda bucket, at, ex=None: pool.columns["yl"][pool.draw_near(
        np.full(50, bucket), u, np.full(50, at), None if ex is None else np.full(50, ex))]
    assert set(got(0, 50)) <= set(range(45, 56)) and set(got(0, 1)) == set(range(1, 11))
    assert (got(1, 50) == got(0, 50)).all()                  # an empty bucket uses its neighbour's plays
    odd = got(0, 50, 1)
    assert (odd % 2 == 1).all() and set(odd) <= set(range(41, 60))
    pool.exact_min = 60                                      # too few with that many yards to go
    assert set(got(0, 50, 1)) <= set(range(45, 56))


def test_looks_are_drawn_in_their_mix_tilted():
    # A play's look comes from the mix of looks among the plays drawn from, tilted by exp(the
    # shift); a second draw for quality comes from the same look, near the same spot.
    yl = np.repeat(np.arange(1, 101), 4)
    look = np.tile([0, 0, 0, 5], 100)                 # one play in four with play-action
    pool = M.build_pool(np.zeros(400, int), 1, {"yl": yl}, min_size=10, near=yl, near_min=40, near_share=0.1,
                        look=look)
    u = (np.arange(20000) + 0.5) / 20000
    bucket, at = np.zeros(len(u), int), np.full(len(u), 50)
    tilt = np.zeros((len(u), M.N_LOOKS))
    assert (pool.look_counts(bucket[:1], at[:1])[0, [0, 5]] == [30, 10]).all()
    rows, = pool.draw_looks(bucket, u, at, tilt=tilt)
    assert abs((pool.columns["look"][rows] == 5).mean() - 0.25) < 0.005
    assert set(pool.columns["yl"][rows]) <= set(range(45, 56))
    tilt[:, 5] = np.log(3.0)                          # three times the weight: half the draws
    rows, again = pool.draw_looks(bucket, u, at, tilt=tilt, more=(np.random.default_rng(0).random(len(u)),))
    assert abs((pool.columns["look"][rows] == 5).mean() - 0.5) < 0.005
    assert (pool.columns["look"][again] == pool.columns["look"][rows]).all()
    assert len(set(again[pool.columns["look"][rows] == 5])) == 10
    assert set(pool.columns["yl"][again]) <= set(range(45, 56))


def test_endings_are_drawn_within_the_look_tilted():
    # Once the look is drawn, how the play ends comes from the mix among that look's plays in
    # the window, tilted by exp(the shift); the mix of looks stays as it was, and a second
    # draw for quality comes from the same look and ending.
    yl = np.repeat(np.arange(1, 101), 4)
    look = np.tile([0, 0, 0, 5], 100)
    ending = np.tile([0, 3, 0, 2], 100)               # a third of look 0's plays are sacks, all of look 5's deep
    pool = M.build_pool(np.zeros(400, int), 1, {"yl": yl}, min_size=10, near=yl, near_min=40, near_share=0.1,
                        look=look, ending=ending)
    u = (np.arange(20000) + 0.5) / 20000
    bucket, at = np.zeros(len(u), int), np.full(len(u), 50)
    assert (pool.ending_counts(bucket[:1], at[:1], look=[0])[0] == [20, 0, 0, 10, 0]).all()
    assert pool.ending_counts(bucket[:1], at[:1])[0, 5, 2] == 10
    end, kind = pool.columns["ending"], pool.columns["look"]
    rows, = pool.draw_looks(bucket, u, at)
    assert abs((end[rows] == 3).mean() - 0.25) < 0.005 and (end[rows][kind[rows] == 5] == 2).all()
    tilt = np.zeros((len(u), M.N_ENDINGS))
    tilt[:, 3] = np.log(2.0)                          # twice the weight on sacks: half of look 0's draws
    rows, again = pool.draw_looks(bucket, u, at, ending_tilt=tilt, more=(np.random.default_rng(0).random(len(u)),))
    assert abs((kind[rows] == 5).mean() - 0.25) < 0.005
    assert abs((end[rows] == 3).mean() - 0.375) < 0.005
    assert (end[again] == end[rows]).all() and (kind[again] == kind[rows]).all()
    assert set(pool.columns["yl"][again]) <= set(range(45, 56))


def test_dropback_endings():
    event = np.array(["pass", "pass", "pass", "pass", "sack", "scramble", "run"])
    air = np.array([-3.0, 0.0, 12.0, 20.0, np.nan, np.nan, np.nan])
    assert M.dropback_ending(event, air).tolist() == [1, 1, 0, 2, 3, 4, 0]


def test_offences_that_need_the_clock_stopped():
    # Any offence in the first half's last minute; in the fourth quarter and overtime, one
    # tied or behind by 1 to 8 without a field goal in hand. Without a timeout, by the whole
    # seconds left (15.4 is 15); with one or more, in the last 15 only (phase 2 step 16).
    qtr = [2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 5, 3]
    left = [10, 15.4, 16, 45, 61, 10, 20, 10, 10, 10, 10, 10, 10, 10]
    diff = [7, 0, -3, 0, 0, 0, 0, -5, 3, -9, -2, -2, 0, -5]
    own_to = [0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0]
    yl = [50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 20, 50, 50, 50]
    assert M.urgent_state(qtr, left, left, diff, own_to, yl).tolist() == [1, 1, 2, 3, 0, 4, 0, 1, 0, 0, 0, 1, 1, 0]
    # Without a timeout in the last minute, the pass-or-run model has a state of its own;
    # for a model fitted before it (shifts for fewer states), the snap keeps its old state.
    x = M.pass_frame([4, 2, 4, 4, 4], [10, 10, 10, 10, 61], [10, 1810, 10, 10, 61], [-5, 7, -5, -2, -5],
                     [0, 0, 1, 0, 0], 2, 1, 10, [50, 50, 50, 20, 50], 0)
    rushed = M.URGENT_PASS_STATE
    assert M.pass_state(x).tolist() == [rushed, rushed, 7, 2, 7]
    assert M.pass_state(x, rushed).tolist() == [7, 0, 7, 2, 7]


def test_how_plays_leave_the_clock():
    # Late in a half a play stops the clock when incomplete, out of bounds, turned over or a
    # touchdown, or short on fourth down; else it runs, after a first down or short of one.
    zeros = np.zeros(10, int)
    cols = {"event": np.array(["pass"] * 5 + ["sack", "scramble", "run", "pass", "pass"]),
            "complete": np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1]), "interception": np.where(np.arange(10) == 3, 1, 0),
            "fumble_lost": np.where(np.arange(10) == 4, 1, 0), "oob": np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
            "td": np.where(np.arange(10) == 8, 1, zeros)}
    stops = M.clock_stops(cols)
    assert stops.tolist() == [True, False, True, True, True, False, True, False, True, False]
    gain, down = np.array([0, 12, 4, 0, 6, -7, 9, 3, 30, 5]), np.where(np.arange(10) == 9, 4, 2)
    togo = np.where(np.arange(10) == 9, 6, 10)
    assert M.clock_class(stops, gain, down, togo).tolist() == [0, 1, 0, 0, 0, 2, 0, 2, 0, 0]
    assert M.clock_class([False], [6], [4], [6]).tolist() == [1]          # fourth and 6, made


def test_plays_are_drawn_again_within_their_look_and_ending():
    # How the plays of a draw's look and ending in its window would leave the clock, and
    # draws again from just those plays (for the engine's redraws when the clock must stop).
    yl = np.repeat(np.arange(1, 101), 4)
    zeros = np.zeros(400, int)
    cols = {"yl": yl, "gain": np.tile([0, 3, 12, 25], 100), "event": np.full(400, "pass"),
            "complete": np.tile([0, 1, 1, 1], 100), "interception": zeros, "fumble_lost": zeros, "oob": zeros,
            "td": zeros}
    # At each spot an incomplete pass, two short completions in bounds and a deep one.
    pool = M.build_pool(np.zeros(400, int), 1, cols, min_size=10, near=yl, near_min=40, near_share=0.1,
                        look=zeros, ending=np.tile([0, 0, 0, 2], 100))
    stops = M.clock_stops(pool.columns)
    counts = M.clock_counts(pool, [0, 0, 0], [50, 50, 50], None, [0, 0, 0], [0, 2, 0], stops, [2, 2, 4], [10, 10, 10])
    assert counts.tolist() == [[10, 10, 10], [0, 10, 0], [20, 10, 0]]
    n = 6000
    u = (np.arange(n) + 0.5) / n
    (rows,), cells = pool.draw_looks(np.zeros(n, int), u, np.full(n, 50), cells=True)
    again = pool.cell_rows(cells, np.arange(n), np.random.default_rng(0).random(n))
    end = pool.columns["ending"]
    assert (end[again] == end[rows]).all() and set(pool.columns["yl"][again]) <= set(range(45, 56))
    short = np.flatnonzero(end[rows] == 0)
    gains = pool.columns["gain"][pool.cell_rows(cells, short, np.random.default_rng(1).random(len(short)))]
    assert set(gains) == {0, 3, 12} and all(abs((gains == g).mean() - 1 / 3) < 0.03 for g in (0, 3, 12))


def test_personnel_groups():
    from scrimmage.realdata import personnel_group
    assert personnel_group("1 RB, 1 TE, 3 WR") == "11" and personnel_group("6 OL, 2 RB, 1 TE, 1 WR") == "21"
    assert personnel_group("1 C, 1 FB, 2 G, 1 QB, 1 RB, 2 T, 1 TE, 2 WR") == "21"
    assert personnel_group("1 C, 2 G, 1 QB, 1 RB, 2 T, 3 TE, 1 WR") == "13"
    assert personnel_group("2 RB, 2 TE, 1 WR") == "other" and personnel_group("1 RB, 0 TE, 4 WR") == "other"
    assert personnel_group(None) is None and personnel_group("") is None


def test_how_far_plays_go():
    # A touchdown shows only that the play would have gone at least that far: survival of
    # gains with touchdowns cut short (Kaplan-Meier). Four plays: 1, 2, a touchdown from the
    # 2, and 4 yards.
    S = M.gain_survival([1, 2, 2, 4], [0, 0, 1, 0], top=6)
    assert np.allclose(S[:6], [1, 1, 0.75, 0.375, 0.375, 0])


@needs_data
def test_long_gains(fitted):
    _, model = fitted
    S = model.tail
    # Passes that reach 10 yards reach 20 about a third of the time; the chance only falls.
    assert 0.25 < S[0, 20] / S[0, 10] < 0.45 and (np.diff(S, axis=1) <= 1e-12).all()
    # Run from the 40, a touchdown pass from the 20 scores about a fifth of the time.
    assert 0.12 < S[0, 40] / S[0, 20] < 0.3


def test_how_plays_end():
    cols = {"event": np.array(["pass", "pass", "pass", "run", "sack", "run", "scramble", "pass"]),
            "complete": np.array([1, 0, 0, 0, 0, 0, 0, 1]), "interception": np.array([0, 0, 1, 0, 0, 0, 0, 0]),
            "fumble_lost": np.array([0, 0, 0, 0, 1, 1, 0, 1])}
    assert M.play_end(cols).tolist() == [M.KEPT, M.INCOMPLETE, M.TURNOVER, M.KEPT, M.TURNOVER, M.TURNOVER, M.KEPT,
                                         M.TURNOVER]


@needs_data
def test_quality_changes_how_a_play_ends_only_part_of_the_time(fitted):
    """A strong offence keeps the better of two plays. One that ended differently (a completion
    for an incomplete pass, the ball kept for a turnover) replaces the first only the model's
    share of the time: with shares of 0, strength shows only in how far plays go."""
    import dataclasses
    _, model = fitted
    assert (model.swap_complete, model.swap_turnover) == (M.SWAP_COMPLETE, M.SWAP_TURNOVER)
    # No draws on quality: neither the team's and the game's nor the passing and running days.
    calm = dataclasses.replace(model, team_sd=0.0, game_sd=0.0, pass_day_sd=0.0, run_day_sd=0.0)

    def offence(share, q, seed):
        # 9,600 games, in four lots of 2,400. With shares of 0 catches go about 0.9 yards farther:
        # 0.90 over twelve seeds of 2,400 games, with an sd of 0.10, which four lots halve (phase 9
        # step 2; one lot's 0.8 margin failed one seed in six, before and after that step).
        m = dataclasses.replace(calm, swap_complete=share, swap_turnover=share)
        lots = []
        for lot in range(4):
            _, log = simulate(m, 2400, np.random.default_rng(seed + 100 * lot), quality=(q, 0.0), log_games=2400)
            lots.append(log.loc[(log["home_off"] == 1) & log["event"].isin(["pass", "sack", "scramble", "run"]),
                                ["event", "complete", "yards", "interception", "fumble_lost"]])
        e = pd.concat(lots, ignore_index=True)
        passes = e[e["event"] == "pass"]
        lost = ((e["interception"] == 1) | (e["fumble_lost"] == 1)).mean()
        return passes["complete"].mean(), lost, passes.loc[passes["complete"] == 1, "yards"].mean()

    plain, always, never = offence(1.0, 0.0, 12), offence(1.0, 0.8, 13), offence(0.0, 0.8, 14)
    # Always: the strong offence completes more of its passes and loses the ball less often.
    assert always[0] > plain[0] + 0.04 and always[1] < 0.7 * plain[1]
    # Never: it completes and loses the ball about as often as anyone, but its catches go farther.
    assert abs(never[0] - plain[0]) < 0.015 and abs(never[1] - plain[1]) < 0.006
    assert never[2] > plain[2] + 0.8


@needs_data
def test_an_edge_beyond_one_weighs_a_third_play(fitted):
    """Up to 1 an edge is the chance of keeping the better (or worse) of two plays; beyond, of
    keeping the better of that one and a third (engine.QUALITY_MAX). Each step of edge moves
    points and yards a pass the same way, and beyond 1 a unit of edge is worth less than up to
    it (phase 9 step 5: at -1.95, -1, 0, 1 and 1.95, about 12, 16, 23, 30 and 34 points against
    a neutral offence, the steps beyond 1 4.1 to 4.7 points and those up to it 5.9 to 7.5, over
    four seeds of 1,000 games)."""
    import dataclasses
    from scrimmage.engine import QUALITY_MAX
    _, model = fitted
    calm = dataclasses.replace(model, team_sd=0.0, game_sd=0.0, pass_day_sd=0.0, run_day_sd=0.0)
    edges, n = [-QUALITY_MAX, -1.0, 0.0, 1.0, QUALITY_MAX], 1500
    q = np.vstack([np.repeat(edges, n), np.zeros(len(edges) * n)])
    stats, _ = simulate(calm, q.shape[1], np.random.default_rng(21), quality=q)
    by_edge = {k: stats[k][0].reshape(len(edges), n).sum(axis=1) for k in ("points", "pass_yards", "pass_att")}
    points, ypa = by_edge["points"] / n, by_edge["pass_yards"] / by_edge["pass_att"]
    assert np.all(np.diff(points) > 2.0) and np.all(np.diff(ypa) > 0.3)
    assert points[1] - points[0] < points[2] - points[1]
    assert points[4] - points[3] < points[3] - points[2]


@needs_data
def test_the_weakest_and_strongest_lines_are_within_reach(fitted):
    """Lines far from the league's are played at their points (phase 9 step 5): 14 points
    against 24, and 32 against 20. With the edge stopped at the better of two plays (0.95), a
    team could not be held under about 17.6 points against an average one, nor taken past
    about 28.5. On four seeds of the map (8,000 games each) the four sides came within 1.5
    points of their lines."""
    from scrimmage import teams as T
    _, model = fitted
    qmap = T.QualityMap(model, n=8000, seed=0)
    n = 1200
    ih, ia = np.repeat([14.0, 32.0], n), np.repeat([24.0, 20.0], n)
    stats, _ = simulate(model, 2 * n, np.random.default_rng(31), quality=qmap(ih, ia))
    points = stats["points"].reshape(2, 2, n).mean(axis=2)
    assert np.allclose(points, [[14.0, 32.0], [24.0, 20.0]], atol=2.0)


def test_a_play_succeeds_by_down():
    """A play keeps its series on schedule with 40% of the yards to go on first down, 60% on
    second and all of them on third and fourth, or with a first down or a touchdown, and the
    ball kept."""
    gain = [4, 3, 6, 5, 3, 2, 8, 30, 1, 0, 2]
    td = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    lost = [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    first = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    down = [1, 1, 2, 2, 3, 3, 3, 1, 4, 3, 2]
    togo = [10, 10, 10, 10, 3, 3, 9, 10, 1, 8, 2]
    yl = [50, 50, 50, 50, 50, 50, 9, 50, 40, 60, 2]
    assert M.play_success(gain, td, lost, first, down, togo, yl).tolist() == [
        True, False, True, False, True, False, True, False, True, True, True]


@needs_data
def test_strength_keeps_series_on_schedule_more_than_it_lengthens_gains(fitted):
    """A second play that succeeded where the first had too replaces it only the model's share
    of the time (swap_success): with a share of 0, strength still turns failed plays into
    successes as often, but its successful plays go no farther than anyone's."""
    import dataclasses
    _, model = fitted
    assert model.swap_success == M.SWAP_SUCCESS
    calm = dataclasses.replace(model, team_sd=0.0, game_sd=0.0)

    def offence(share, q, seed):
        m = dataclasses.replace(calm, swap_success=share)
        _, log = simulate(m, 800, np.random.default_rng(seed), quality=(q, 0.0), log_games=800)
        e = log[(log["home_off"] == 1) & log["event"].isin(["pass", "sack", "scramble", "run"]) & (log["penalty"] == 0)]
        ok = M.play_success(e["yards"], e["touchdown"], (e["interception"] == 1) | (e["fumble_lost"] == 1),
                            e["first_down"] == 1, e["down"], e["togo"], e["yl"])
        return ok.mean(), e.loc[ok, "yards"].mean()

    plain, always, never = offence(1.0, 0.0, 15), offence(1.0, 0.8, 16), offence(0.0, 0.8, 17)
    # The strong offence succeeds more often (0.54 against 0.48), share or not.
    assert always[0] > plain[0] + 0.04 and abs(never[0] - always[0]) < 0.012
    # Its successful plays gain more (11.1 yards against 10.7) only when one can replace
    # another (without, 10.4: more of them come on short yardage).
    assert always[1] > never[1] + 0.35 and never[1] < plain[1] + 0.15


def test_quality_map_plays_each_line_at_the_level():
    """The map plays every side's line plus the model's line_level (the recent seasons' real
    scoring over their lines), and reaches past the better of two plays where a line needs it
    (phase 9 step 5): on a curve like the engine's, about 13 points against 27 and 31 against
    17 take edges beyond 1."""
    from scrimmage import teams as T
    from scrimmage.engine import QUALITY_MAX
    qmap = object.__new__(T.QualityMap)
    qmap.names = ()
    qmap.coef = np.array([23.09, 6.95, -1.067, 0.311, 0.006, 0.182, -0.345, -0.028, 0.042, 0.204])
    qmap.base, qmap.a, qmap.b = 23.09, 6.95, -1.067
    implied = np.array([[13.0, 31.0, 22.0], [27.0, 17.0, 22.0]])
    at_lines = qmap(implied[0], implied[1])
    qmap.level = 0.6
    q = qmap(implied[0], implied[1])
    for side in (0, 1):
        x = T._terms(q, {}, (), side)
        assert np.allclose(x @ qmap.coef, implied[side] + 0.6, atol=1e-6)
    assert q[0, 0] < -1.0 and q[0, 1] > 1.0 and np.abs(q).max() < QUALITY_MAX
    assert (q > at_lines).all()


def test_line_level_is_real_scoring_over_the_lines():
    """line_level: the points each side scored (its offence's, and its defence's touchdowns and
    safeties) less what its line implied, on average over the games with a line."""
    rows = [  # game, home_off, event, touchdown, fg_made, xp_good, two_pt_good, def_td, safety, implied
        ("a", 1, "pass", 1, 0, 0, 0, 0, 0, 24.0),
        ("a", 1, "extra_point", 0, 0, 1, 0, 0, 0, 24.0),     # home 7
        ("a", 0, "field_goal", 0, 1, 0, 0, 0, 0, 20.0),      # away 3
        ("a", 0, "run", 0, 0, 0, 0, 0, 1, 20.0),             # a safety: home 9
        ("a", 1, "pass", 0, 0, 0, 0, 1, 0, 24.0),            # returned for a touchdown: away 9
        ("b", 1, "run", 1, 0, 0, 0, 0, 0, np.nan),           # no line
        ("b", 0, "run", 0, 0, 0, 0, 0, 0, np.nan),
        ("c", 1, "field_goal", 0, 1, 0, 0, 0, 0, 17.0),      # home 3
        ("c", 0, "run", 1, 0, 0, 0, 0, 0, 27.0),
        ("c", 0, "two_point", 0, 0, 0, 1, 0, 0, 27.0),       # away 8
    ]
    log = pd.DataFrame(rows, columns=["game", "home_off", "event", "touchdown", "fg_made", "xp_good", "two_pt_good",
                                      "def_td", "safety", "implied"])
    assert M.line_level(log) == pytest.approx((9 - 24 + 9 - 20 + 3 - 17 + 8 - 27) / 4)
    assert M.line_level(log.drop(columns="implied")) == 0.0


def test_quality_map_league_draws_every_habit():
    """The map's league draws each habit a team's style gives the engine (the defence's
    pass_against goes into the offence's plan, game_plans), each a little wider than real
    teams' as replayed (phase 2 step 15). Not flags: they are the season's rate, the same for
    every team in it (teams.season_flags), and the league plays at the fit's."""
    from scrimmage import teams as T
    assert set(T.QualityMap.STYLE_SD) == set(T.STYLE) - {"pass_against", "flags"}
    assert all(sd > 0 for sd in T.QualityMap.STYLE_SD.values())


def test_quality_map_solves_both_sides_together():
    from scrimmage import teams as T
    qmap = object.__new__(T.QualityMap)
    qmap.names = ("lean", "pace")
    qmap.coef = np.array([23.0, 20.3, -3.9, 1.3, 0.0, 2.2, -0.6, 0.1, 0.2, -0.3, 2.7, 1.6, 0.0, 0.0, -0.2, -0.17,
                          0.05, 0.04])
    qmap.base, qmap.a, qmap.b = 23.0, 20.3, -3.9
    implied = np.array([[28.0, 23.0, 23.0, 30.0], [17.0, 23.0, 23.0, 26.0]])
    style = {"lean": np.array([[0.0, 0.0, 0.3, 0.1], [0.0, 0.0, 0.0, -0.2]]),
             "pace": np.array([[0.0, 0.0, 0.0, -1.5], [0.0, 0.0, 0.0, 2.0]])}
    q = qmap(implied[0], implied[1], style)
    # The curve at the qualities found gives back each side's line.
    for side in (0, 1):
        x = T._terms(q, style, qmap.names, side)
        assert np.allclose(x @ qmap.coef, implied[side], atol=1e-6)
    assert abs(q[0, 1]) < 1e-9 and abs(q[1, 1]) < 1e-9          # a line at the base: both neutral
    # A pass-happy team needs less quality for the same line, and so (a little) does its
    # opponent, whose points its passing also lifts.
    assert q[0, 2] < q[1, 2] < 0
    neutral = {k: 0 * v for k, v in style.items()}
    assert np.allclose(qmap(implied[0], implied[1]), qmap(implied[0], implied[1], neutral))
    assert np.allclose(qmap(implied[0], implied[1], {"lean": style["lean"]}),
                       qmap(implied[0], implied[1], {"lean": style["lean"], "pace": neutral["pace"]}))


@needs_data
def test_what_the_line_does_not_know(fitted):
    import dataclasses
    _, model = fitted
    assert (model.team_sd, model.game_sd) == (M.TEAM_SD, M.GAME_SD)
    points = lambda team_sd, game_sd: simulate(dataclasses.replace(model, team_sd=team_sd, game_sd=game_sd), 4000,
                                               np.random.default_rng(4), quality=(0.0, 0.0))[0]["points"]
    # Draws of 0.9: since phase 2 step 9 a unit of quality is worth about 6.7 points (20.2 when
    # this was written), and 0.9 moves scoring about as much as 0.3 did then. 4,000 games: the
    # gap in points' spread reads about 1.05 and over 1,500 games moved by 0.2 from seed to seed
    # (0.7 to 1.5 over ten), 0.08 over 4,000 (phase 2 step 12).
    none, shared, own = points(0.0, 0.0), points(0.0, 0.9), points(0.9, 0.0)
    corr = lambda p: np.corrcoef(p[0], p[1])[0, 1]
    # Conditions both teams share move their points together; a team's own form spreads its own.
    assert corr(shared) > corr(none) + 0.1
    assert own.std() > none.std() + 0.8


def test_logit_centre_keeps_the_chance():
    z, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    for sd in (0.5, M.HURRY_GAME_SD, 1.5):
        for logit in (-6.0, -2.2, 0.0, 1.5, 5.0):
            c = float(M.logit_centre(logit, sd))
            mean = (w / (1 + np.exp(-(logit - c + sd * z)))).sum()
            assert abs(mean - 1 / (1 + np.exp(-logit))) < 2e-4
    assert (M.logit_centre(-2.0, 0.81) > 0) and (M.logit_centre(2.0, 0.81) < 0)
    assert np.all(M.logit_centre(np.array([-1.0, 2.0]), 0.0) == 0.0)


@needs_data
def test_each_game_has_its_own_tempo(fitted):
    """Each game moves each offence's no-huddle use and pace by draws of its own: games differ
    more while the no-huddle share over games stays where the habits put it, and a draw both
    offences share moves their paces together."""
    import dataclasses
    _, model = fitted
    sizes = (model.hurry_game_sd, model.pace_game_sd, model.pace_shared_sd)
    assert sizes == (M.HURRY_GAME_SD, M.PACE_GAME_SD, M.PACE_SHARED_SD)
    calm = dataclasses.replace(model, hurry_game_sd=0.0, behind_game_sd=0.0, pace_game_sd=0.0, pace_shared_sd=0.0)
    wild = dataclasses.replace(model, hurry_game_sd=1.5, behind_game_sd=0.0, pace_game_sd=0.0, pace_shared_sd=3.0)

    def team_games(m):
        _, log = simulate(m, 600, np.random.default_rng(6), quality=(0.0, 0.0), log_games=600)
        nxt = log.groupby("game", sort=False).shift(-1)
        plays = log["event"].isin(["pass", "run", "sack", "scramble"]) & (log["late"] == 0) & (log["qtr"] <= 4)
        hurry = log[plays & (log["down"] <= 3)].groupby(["game", "home_off"])["no_huddle"].mean()
        huddled = (plays & (nxt["clock_before"] == RUNNING) & (nxt["home_off"] == log["home_off"])
                   & (nxt["no_huddle"] == 0))
        return hurry, log[huddled].groupby(["game", "home_off"])["elapsed"].mean().unstack()

    (hurry0, pace0), (hurry1, pace1) = team_games(calm), team_games(wild)
    assert abs(hurry1.mean() - hurry0.mean()) < 0.015
    assert hurry1.std() > 1.4 * hurry0.std()
    assert pace1.corr().iloc[0, 1] > pace0.corr().iloc[0, 1] + 0.3


@needs_data
def test_each_game_has_its_own_sacks(fitted):
    """Each game moves each offence's sack habit by a draw of its own (the sack entry of its
    ending draws): an offence's sacks spread more from game to game while the share of its
    dropbacks that end in a sack stays put."""
    import dataclasses
    _, model = fitted
    sack = M.ENDING_HABITS["sack"]
    assert model.ending_day_sd[sack] == M.SACK_GAME_SD > 0

    def team_games(sd):
        ending = np.zeros(len(M.ENDING_HABITS))
        ending[sack] = sd
        stats, _ = simulate(dataclasses.replace(model, ending_day_sd=ending), 1500, np.random.default_rng(7),
                            quality=(0.0, 0.0))
        return stats["sacks"].ravel(), stats["dropbacks"].ravel()

    (sacks0, dropbacks0), (sacks1, dropbacks1) = team_games(0.0), team_games(0.6)
    assert abs(sacks1.sum() / dropbacks1.sum() - sacks0.sum() / dropbacks0.sum()) < 0.004
    assert sacks1.var() > 1.3 * sacks0.var()


def _team_game_days(model, n, seed, **settings):
    """Each simulated offence-game's dropback share outside the late windows, completion rate,
    yards a carry on runs, and shares of its passes thrown at or behind the line and 20 or more
    yards, with the engine's settings changed."""
    import dataclasses
    _, log = simulate(dataclasses.replace(model, **settings), n, np.random.default_rng(seed), quality=(0.0, 0.0),
                      log_games=n)
    plays = log[log["event"].isin(["pass", "run", "sack", "scramble"]) & (log["qtr"] <= 4)].copy()
    plays["drop"] = (plays["event"] != "run").astype(float)
    key = ["game", "home_off"]
    out = pd.DataFrame({"share": plays[plays["late"] == 0].groupby(key)["drop"].mean()})
    passes = plays[plays["event"] == "pass"]
    out["completion"] = passes.groupby(key)["complete"].mean()
    out["behind"] = (passes["air_yards"] <= 0).groupby([passes[k] for k in key]).mean()
    out["deep"] = (passes["air_yards"] >= 20).groupby([passes[k] for k in key]).mean()
    runs = plays[plays["event"] == "run"]
    out["carry"] = runs.groupby(key)["yards"].mean()
    return out.dropna()


@needs_data
def test_a_passing_day_goes_with_the_plan(fitted):
    """Each offence's passing day: with pass_day_sd and pass_day_plan, an offence that throws
    more that day also completes more of its passes; with run_day_sd and run_day_plan, its runs
    go worse. The fit plays models.PASS_DAY_SD and RUN_DAY_SD."""
    _, model = fitted
    assert (model.pass_day_sd, model.pass_day_plan) == (M.PASS_DAY_SD, M.PASS_DAY_PLAN)
    assert (model.run_day_sd, model.run_day_plan) == (M.RUN_DAY_SD, M.RUN_DAY_PLAN)
    assert model.pass_day_sd > 0 and model.run_day_sd > 0
    base = _team_game_days(model, 1500, 22, plan_sd=0.6, pass_day_sd=0.0, run_day_sd=0.0)
    day = _team_game_days(model, 1500, 22, plan_sd=0.6, pass_day_sd=0.5, pass_day_plan=1.0, run_day_sd=0.5,
                          run_day_plan=1.0)
    assert day["share"].corr(day["completion"]) > base["share"].corr(base["completion"]) + 0.1
    assert day["share"].corr(day["carry"]) < base["share"].corr(base["carry"]) - 0.05


@needs_data
def test_each_game_has_its_own_endings(fitted):
    """With ending_day_sd, each game moves each offence's ending habits by draws of their own:
    its shares of throws behind the line and deep spread more from game to game, against each
    other as ending_day_corr says, while their shares over games stay put. The fit plays
    models.ENDING_DAY_SD and ENDING_DAY_CORR."""
    _, model = fitted
    assert np.array_equal(model.ending_day_sd, M.ENDING_DAY_SD)
    assert np.array_equal(model.ending_day_corr, M.ENDING_DAY_CORR)
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -0.8
    base = _team_game_days(model, 1500, 23, ending_day_sd=np.zeros(4))
    day = _team_game_days(model, 1500, 23, ending_day_sd=np.array([0.6, 0.6, 0.0, 0.0]), ending_day_corr=corr)
    for col in ("behind", "deep"):
        assert abs(day[col].mean() - base[col].mean()) < 0.01
        assert day[col].std() > 1.1 * base[col].std()
    assert day["behind"].corr(day["deep"]) < base["behind"].corr(base["deep"]) - 0.05


@needs_data
def test_late_game_calls(fitted):
    """Late in a game the margin counts in scores, for pass or run and on fourth down."""
    _, model = fitted

    def pass_chance(diff):
        x = M.pass_frame(4, 180, 180, [diff, diff], 2, 2, [1, 2], [10, 7], 50, 0)
        return M.boosted_prob(model.pass_model, x).mean()

    assert pass_chance(-12) > 0.85 and pass_chance(-12) > pass_chance(-20)
    assert pass_chance(4) > pass_chance(12)

    def fourth(diff, togo, yl, game_sec=(150, 210, 270)):
        rows = [M.decision_frame(4, sec, sec, diff, 2, 2, RUNNING, 4, togo, yl)[0] for sec in game_sec]
        return M.choice_prob(model.fourth, np.array(rows), len(M.FOURTH)).mean(axis=0)

    # Down by two in field-goal range: kick. Down two scores: far less punting than when tied.
    assert fourth(-2, 8, 20)[M.FIELD_GOAL] > 0.6
    assert fourth(-12, 8, 60)[M.PUNT] < fourth(0, 8, 60)[M.PUNT] - 0.3
    # Early in a game, fourth and long in your own end: punt.
    early = M.decision_frame(1, 2400, 3300, 0, 3, 3, RUNNING, 4, 8, 70)
    assert M.choice_prob(model.fourth, early, len(M.FOURTH))[0, M.PUNT] > 0.8


@needs_data
def test_late_pass_shift(fitted):
    """In the states of the fourth quarter the trees miss (ahead or down 9+ before 5:00 and
    from 5:00 to 2:01; in the last two minutes ahead, behind, or with a field goal in hand),
    the pass-or-run trees get a shift in log-odds fitted to the real dropback share of the
    state, over each snap's offset if given (phase 2 steps 13 and 14); other snaps keep the
    trees' chance."""
    import dataclasses
    events, model = fitted
    x = M.pass_frame([4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3],
                     [100, 100, 100, 600, 100, 600, 600, 200, 200, 200, 600],
                     [100, 100, 100, 600, 100, 600, 600, 200, 200, 200, 1500],
                     [7, -2, -2, -2, -5, -10, 4, -12, 3, -5, -10], 2, 2, 1, 10,
                     [50, 20, 50, 20, 20, 50, 50, 50, 50, 50, 50], 0)
    assert list(M.pass_state(x)) == [1, 2, 7, 0, 7, 3, 4, 5, 6, 0, 0]
    assert model.pass_shift.shape == (len(M.PASS_STATES) + 1,) and model.pass_shift[0] == 0
    other = M.pass_state(x) == 0
    assert np.allclose(M.pass_chance(model, x[other]), M.boosted_prob(model.pass_model, x[other]))
    # A model with shifts for the first states only leaves the others at the trees' chance.
    old = dataclasses.replace(model, pass_shift=model.pass_shift[:3])
    later = M.pass_state(x) >= 3
    assert np.allclose(M.pass_chance(old, x[later]), M.boosted_prob(model.pass_model, x[later]))
    assert np.allclose(M.pass_chance(old, x[:2]), M.pass_chance(model, x[:2]))
    # The fit gives back the real share of each state's snaps.
    snaps = events[events["event"].isin(["pass", "sack", "scramble", "run"]) & events["down"].between(1, 4)
                   & events["yl"].between(1, 99)]
    xs = M.pass_frame_of(snaps)
    real = (snaps["event"] != "run").to_numpy()
    for s in range(1, len(M.PASS_STATES) + 1):
        m = M.pass_state(xs) == s
        assert m.sum() >= 100 and abs(M.pass_chance(model, xs[m]).mean() - real[m].mean()) < 0.005, s
    # Shifts drawn into the snaps are found again, net of each snap's offset when given.
    rows = np.repeat(x[[0, 1, 5, 2]], 4000, axis=0)
    base = M.pass_logit(dataclasses.replace(model, pass_shift=None), rows)
    truth = np.array([0.0, -0.7, -0.4, 0.3, 0, 0, 0, 0.25])[M.pass_state(rows)]
    offset = np.random.default_rng(1).normal(0.0, 0.3, len(rows))
    y = (np.random.default_rng(0).random(len(rows)) < 1 / (1 + np.exp(-(base + offset + truth)))).astype(int)
    found = M.fit_pass_shift(model.pass_model, rows, y, offset=offset)
    assert np.all(np.abs(found[[1, 2, 3, 7]] - truth[[0, 4000, 8000, 12000]]) < 0.15), found
    assert found[4] == found[5] == found[6] == found[M.URGENT_PASS_STATE] == 0      # no rows: no shift


@needs_data
def test_offences_that_need_the_clock_stopped_play_for_it(fitted):
    """Near the end of a half an offence that needs the clock stopped (models.URGENT) has
    shifts of its own to how its dropbacks end, and within the look and ending to how they
    leave the clock (phase 2 step 16). The fit gives back each state's real mix of both
    among the plays it fits on, and simulated offences without a timeout in the last 15
    seconds stop the clock far more often than with the shifts left out."""
    import dataclasses
    events, model = fitted
    n_states = len(M.URGENT) + 1
    assert model.urgent_clock.shape == (n_states, len(M.CLOCK_CLASSES) - 1) and not model.urgent_clock[0].any()
    assert model.urgent_ending.shape == (n_states, M.N_ENDINGS - 1) and not model.urgent_ending[0].any()
    assert model.urgent_clock[1].max() < -0.5 and model.pass_shift[M.URGENT_PASS_STATE] > 0
    e = events[events["event"].isin(["pass", "sack", "scramble"]) & events["down"].between(1, 4)
               & events["yl"].between(1, 99)]
    diff = (e["off_score"] - e["def_score"]).to_numpy()
    urgent = M.urgent_state(e["qtr"], e["half_sec"], e["game_sec"], diff, e["off_to"], e["yl"])
    hail = ((e["half_sec"] <= 8) & (e["yl"] >= 40) & e["qtr"].isin([2, 4, 5])).to_numpy()
    pa, pers = M.look_tags(e)
    keep = (urgent > 0) & ~hail & np.isfinite(pa) & np.isfinite(pers)
    e, urgent, diff, pa, pers = e[keep], urgent[keep], diff[keep], pa[keep], pers[keep]
    down, togo, yl = e["down"].to_numpy(int), e["togo"].to_numpy(), e["yl"].to_numpy()
    late = M.late_situation(e["qtr"], e["half_sec"], e["game_sec"], diff)
    bucket = M.bucket_index(np.zeros(len(e), int), down, togo, yl) + M.N_BUCKETS * late
    look = M.look_class(e["shotgun"].fillna(0).to_numpy(int), pa, pers)
    ending = M.dropback_ending(e["event"], e["air_yards"])
    gain = np.where(e["touchdown"] == 1, np.maximum(e["yards"], yl), e["yards"])
    own = M.clock_class(M.clock_stops(e.rename(columns={"touchdown": "td"})), gain, down, togo)
    clock = M.clock_counts(model.plays, bucket, yl, togo, look, ending, M.clock_stops(model.plays.columns), down, togo)
    beta = np.column_stack([np.zeros(n_states), model.urgent_clock])[urgent]
    mix = model.plays.ending_counts(bucket, yl, togo, look=look)
    for counts, shift, got in ((clock, beta, own), (mix, M.ending_shift(model, e), ending)):
        fitted_on = counts[np.arange(len(got)), got] > 0       # the fit leaves out plays of a kind not in the window
        w = counts * np.exp(shift)
        p = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
        for s in range(1, n_states):
            m = fitted_on & (urgent == s)
            real = np.bincount(got[m], minlength=counts.shape[1]) / m.sum()
            assert m.sum() >= 50 and np.abs(p[m].mean(axis=0) - real).max() < 0.01, (s, p[m].mean(axis=0), real)
    # Simulated, against a model without the shifts (as fitted before step 16).
    old = dataclasses.replace(model, urgent_clock=None, urgent_ending=None, pass_shift=model.pass_shift[:-1])
    stopped = []
    for m in (model, old):
        _, log = simulate(m, 3000, np.random.default_rng(3), log_games=3000)
        d = log[log["event"].isin(["pass", "sack", "scramble"])]
        state = M.urgent_state(d["qtr"], d["half_sec"], d["game_sec"], d["off_score"] - d["def_score"], d["off_to"],
                               d["yl"])
        d = d[(state == 1) & ~((d["half_sec"] <= 8) & (d["yl"] >= 40)).to_numpy()]
        cls = M.clock_class(M.clock_stops(d.rename(columns={"touchdown": "td"})), d["yards"], d["down"], d["togo"])
        assert len(d) >= 500
        stopped.append((cls == 0).mean())
    assert stopped[0] > 0.75 and stopped[0] > stopped[1] + 0.12, stopped


@needs_data
def test_hurry_shift(fitted):
    """Through the fourth quarter, by the score (before 5:00 down 17+, down 9-16 or up 9+;
    from 5:00 to 2:01 down 9+, tied or ahead; ahead in the last 2:00), the choice model's
    chance of going to the line without a huddle gets a shift in log-odds fitted to the real
    share of the state, over each decision's offset if given (phase 2 step 14); other
    decisions keep the model's chance."""
    import types
    events, model = fitted

    def frame(qtr, clock, diff, down):
        half_sec = clock + 900 * (qtr in (1, 3))
        game_sec = half_sec + 1800 * (qtr in (1, 2))
        return M.decision_frame(qtr, half_sec, game_sec, diff, 3, 3, RUNNING, down, 10, 50)[0]

    x = np.array([frame(4, 600, -20, 1), frame(4, 600, -10, 2), frame(4, 400, 12, 3), frame(4, 250, -9, 1),
                  frame(4, 250, 0, 1), frame(4, 200, 3, 2), frame(4, 100, 1, 1), frame(4, 600, 3, 1),
                  frame(4, 200, -3, 1), frame(4, 100, -1, 1), frame(4, 600, -20, 4), frame(3, 600, -20, 1)])
    assert list(M.hurry_state(x)) == [1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0]
    assert model.hurry_shift.shape == (len(M.HURRY_STATES) + 1,) and model.hurry_shift[0] == 0
    assert np.all(M.hurry_shift_of(model, x[7:]) == 0)
    assert np.all(M.hurry_shift_of(types.SimpleNamespace(hurry_shift=None), x) == 0)     # older models
    # Real offences ahead in the last two minutes never went to the line without a huddle.
    assert model.hurry_shift[7] < -3
    # The fit gives back the real share of each state's decisions (one season has too few
    # tied from 5:00 to 2:01: no shift).
    e = events.assign(diff=events["off_score"] - events["def_score"])
    snaps = M.before_snaps(e)
    xs, ys = M.offence_choice(snaps)
    chose = ~snaps["by_def"].to_numpy() & ~snaps["fresh"].to_numpy()
    xs, real = xs[chose], ys[chose] == M.HURRY
    p = np.clip(M.offence_choice_prob(model.choice, xs)[:, M.HURRY], 1e-6, 1 - 1e-6)
    chance = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + M.hurry_shift_of(model, xs))))
    state = M.hurry_state(xs)
    for s in range(1, len(M.HURRY_STATES)):
        m = state == s
        if m.sum() >= 100:
            assert abs(chance[m].mean() - real[m].mean()) < 0.005, s
        else:
            assert model.hurry_shift[s] == 0, s
    # Shifts drawn into the decisions are found again, net of each decision's offset when given.
    rows = np.repeat(x[[0, 2, 3, 5]], 20000, axis=0)
    p = np.clip(M.offence_choice_prob(model.choice, rows)[:, M.HURRY], 1e-6, 1 - 1e-6)
    shifts = np.array([0.0, -0.5, 0.0, 0.4, 0.2, 0.0, 0.6, 0.0])
    offset = np.random.default_rng(1).normal(0.0, 0.3, len(rows))
    chance = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + offset + shifts[M.hurry_state(rows)])))
    y = (np.random.default_rng(0).random(len(rows)) < chance).astype(int)
    found = M.fit_hurry_shift(model.choice, rows, y, offset=offset)
    assert np.all(np.abs(found[[1, 3, 4, 6]] - shifts[[1, 3, 4, 6]]) < 0.15), found
    assert found[2] == found[5] == found[7] == 0                   # no rows: no shift


@needs_data
def test_start_timeout(fitted):
    """Before a possession's first snap, or a quarter's, an offence seldom calls a timeout: the
    choice model, fitted on other snaps, has its chance there shifted in log-odds to the real
    share (phase 2 step 14). The first snaps after the two-minute warning are fresh but are
    not starts."""
    events, model = fitted
    snaps = M.before_snaps(events.assign(diff=events["off_score"] - events["def_score"]))
    start, fresh = snaps["start"].to_numpy(), snaps["fresh"].to_numpy()
    assert (fresh | ~start).all() and (fresh & ~start).sum() > 300
    x, y = M.offence_choice(snaps)
    m = start & ~snaps["by_def"].to_numpy()
    called = y[m] == M.TIMEOUT
    p = np.clip(M.offence_choice_prob(model.choice, x[m])[:, M.TIMEOUT], 1e-6, 1 - 1e-6)
    assert m.sum() > 5000 and called.mean() < 0.005 and p.mean() > 2 * called.mean() and model.start_timeout < -0.7
    chance = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + model.start_timeout)))
    assert abs(chance.mean() - called.mean()) < 1e-4
    assert M.fit_start_timeout(model.choice, x[m][:50], called[:50].astype(int)) == 0      # too few rows
    assert M.GameModel.start_timeout == 0                             # models fitted before: no shift


def test_waits_cut_short():
    """The wait after a play that ends in the 45 seconds before the two-minute warning, or
    the end of the first or third quarter, may run into it; the waits the engine draws come
    from the other plays (phase 2 step 14)."""
    def cut(qtr, half_sec, clock):
        return bool(M.wait_cut_short([qtr], [half_sec], [clock])[0])

    assert cut(4, 150, 150) and cut(2, 165, 165) and not cut(4, 166, 166) and not cut(4, 120, 120)
    assert cut(1, 940, 40) and cut(3, 945, 45) and not cut(3, 960, 60) and not cut(4, 40, 40)


@needs_data
def test_huddle_after_breaks(fitted):
    """After a break it did not call (a timeout by the defence, the two-minute warning, the
    end of a quarter, a new possession) an offence huddles, as real ones all but always do,
    and before a possession's or a quarter's first snap it seldom calls a timeout; the model
    of its choice is of the other snaps, where it hurries as often as real ones (phase 2
    step 14)."""
    events, model = fitted

    def hurried(log):
        """No-huddle snaps after breaks, and after other plays; and whether the offence called
        a timeout before each possession's or quarter's first snap. Snaps logged at 2:00 of
        the second or fourth quarter are left out of the first two: the log keeps whole
        seconds, and the engine's may have come a fraction of a second before the warning."""
        log = log.sort_values(["game", "seq"], kind="stable").reset_index(drop=True)
        snaps = M.before_snaps(log.assign(diff=log["off_score"] - log["def_score"]))
        called = snaps["by_off"].to_numpy()[snaps["start"].to_numpy() & ~snaps["by_def"].to_numpy()]
        snaps = snaps[snaps["event"].isin(["pass", "run", "sack", "scramble"])
                      & ~(snaps["qtr"].isin([2, 4]) & (snaps["half_sec"] == 120))]
        fast = snaps["no_huddle"].fillna(0).to_numpy() == 1
        breaks = snaps["fresh"].to_numpy() | snaps["by_def"].to_numpy()
        return fast[breaks], fast[~breaks], called

    real_breaks, real_other, real_called = hurried(events)
    assert len(real_breaks) > 5000 and real_breaks.mean() < 0.005 and real_other.mean() > 0.08
    assert len(real_called) > 5000 and real_called.mean() < 0.005
    _, log = simulate(model, 300, np.random.default_rng(11), quality=(0.0, 0.0), log_games=300)
    breaks, other, called = hurried(log)
    assert len(breaks) > 5000 and not breaks.any()
    # Over 12 seeds the engine's share came to 0.007 below the real one (sd 0.003).
    assert abs(other.mean() - real_other.mean()) < 0.02, (other.mean(), real_other.mean())
    # Over 12 seeds the engine's share of timeouts came to 0.0002 below the real one (sd
    # 0.0007); without the shift, 0.007 above.
    assert len(called) > 5000 and abs(called.mean() - real_called.mean()) < 0.003, (called.mean(), real_called.mean())


@needs_data
def test_timeouts_by_score(fitted):
    """How long a running clock runs before a timeout goes by the caller's score (phase 2 step
    13): late in a game a side behind stops it at once and one ahead lets it run; an offence
    with a field goal in hand is a state of its own, and only an offence has one."""
    _, model = fitted

    def pb(by_off, diff, kick=False, sec=90):
        return int(M.partial_bucket([4], [sec], [sec], [by_off], [diff], [kick])[0])

    behind, tied, ahead, kick = pb(1, -5), pb(1, 0), pb(1, 4), pb(1, -2, True)
    assert len({behind, tied, ahead, kick}) == 4 and max(behind, tied, ahead, kick) < M.N_PARTIAL_SCORED
    assert pb(0, 2, True) == pb(0, 2)
    assert int(M.partial_bucket([4], [90], [90], [1])[0]) == behind % M.N_PARTIAL      # models fitted before
    # A field goal in hand short of rows borrows from itself earlier in the game first.
    earlier = pb(1, -2, True, 250)
    assert M.partial_distance(kick, earlier) < min(M.partial_distance(kick, b) for b in (behind, tied, ahead))
    assert len(model.partial.start) == M.N_PARTIAL_SCORED

    def seconds(b):
        return model.partial.columns["seconds"][model.partial.start[b]:model.partial.start[b] + model.partial.size[b]]

    assert seconds(behind).mean() + 10 < seconds(tied).mean() <= seconds(ahead).mean()


@needs_data
def test_close_games_late(fitted):
    """Late in a close game (phase 2 step 13): an offence with a field goal in hand does not
    let a running clock run in the last 30 seconds (a timeout if it has one; without, in the
    last 20, a spike, unless it kicks or kneels at once); a side tied may kneel in the fourth
    quarter, one down 1-3 only in field goal range, one down more never."""
    _, model = fitted
    _, log = simulate(model, 1500, np.random.default_rng(13), quality=(0.0, 0.0), log_games=1500)
    log = log.sort_values(["game", "seq"]).reset_index(drop=True)
    diff = log["off_score"] - log["def_score"]
    prev = log.groupby("game")[["event", "home_off", "qtr", "clock", "yards", "complete"]].shift()
    ended = prev["clock"] - M.play_duration(prev["event"], prev["yards"].fillna(0), prev["complete"].fillna(0))
    after_play = (prev["event"].isin(["pass", "run", "sack", "scramble"]) & (prev["home_off"] == log["home_off"])
                  & (prev["qtr"] == log["qtr"]))
    in_hand = M.field_goal_in_hand(log["qtr"], log["game_sec"], diff, log["yl"]) & (log["qtr"] == 4)
    snap = log["event"].isin(["pass", "run", "sack", "scramble", "kneel", "spike", "field_goal"])
    running = snap & after_play & in_hand & (ended < M.HALF_END - 4) & (log["clock_before"] != STOPPED)
    assert not (running & (log["off_to"] > 0)).any()
    no_timeout = running & (log["off_to"] == 0) & (ended < M.KICK_SPIKE - 4) & (log["down"] <= 3)
    assert log.loc[no_timeout, "event"].isin(["spike", "field_goal", "kneel"]).all()
    stopped = (log["event"] == "timeout") & after_play & in_hand & (ended < M.HALF_END - 4)
    assert stopped.sum() >= 10
    kneels = (log["event"] == "kneel") & (log["qtr"] == 4)
    assert (kneels & (diff == 0)).sum() >= 5
    assert not (kneels & (diff < -3)).any() and (log.loc[kneels & (diff < 0), "yl"] <= M.KICK_RANGE).all()


def test_increasing_fit():
    assert np.allclose(M.increasing([0.1, 0.3, 0.2, 0.5], [1, 1, 1, 1]), [0.1, 0.25, 0.25, 0.5])
    assert np.allclose(M.increasing([0.4, 0.2, 0.9], [3, 1, 1]), [0.35, 0.35, 0.9])


@needs_data
def test_quarter_ends(fitted):
    """Near the end of the first and third quarters the offence snaps again only with
    the fitted chance; with none, a moving clock is always let run out, after a flag too
    (since phase 9 step 3 the engine plays the clock after one as the real rule reads it)."""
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
def test_half_ends(fitted, monkeypatch):
    """Near the end of each half an offence that neither spikes nor calls a timeout snaps
    again only with the fitted chance; with none, a moving clock always runs out. (A field
    goal unit can still hurry on instead of a spike.) But one a score behind in the fourth
    quarter with 10 seconds or more left always snaps again (phase 2 step 15)."""
    import dataclasses
    _, model = fitted
    # Each play takes its average seconds here, so that where it ended is known from the log:
    # with the engine's long-tailed draw a play can take several seconds more (phase 8 step 3).
    monkeypatch.setattr(M, "DURATION_LOG_SD", 0.0)
    # Before the half with 15 seconds left and the clock running, an offence in field-goal
    # range snaps again far more often than one deep in its own end.
    frame = lambda yl: M.decision_frame(2, 15, 1815, 0, 1, 1, RUNNING, 1, 10, yl, 1, 0)
    assert M.boosted_prob(model.half_end, frame(25))[0] > M.boosted_prob(model.half_end, frame(80))[0] + 0.3

    class Always:
        classes_ = np.array([0, 1])

        def __init__(self, chance):
            self.chance = chance

        def predict_proba(self, x):
            return np.column_stack([np.full(len(x), 1 - self.chance), np.full(len(x), self.chance)])

    snaps = ["pass", "run", "sack", "scramble", "punt"]
    for chance, expect_some in ((0.0, False), (1.0, True)):
        m = dataclasses.replace(model, half_end=Always(chance))
        # A game whose clock runs out on a tied offence's play (below) comes about once in
        # 400 games: with no chance of snapping again, 4,000 of them.
        n = 400 if expect_some else 4000
        _, log = simulate(m, n, np.random.default_rng(5), quality=(0.0, 0.0), log_games=n)
        log = log.sort_values(["game", "seq"])
        ended = log["clock"] - M.play_duration(log["event"], log["yards"], log["complete"])
        prev = log.groupby(["game", "qtr"])[["event", "home_off"]].shift()
        ended = ended.groupby([log["game"], log["qtr"]]).shift()
        again = ((log["qtr"] == 2) & log["event"].isin(snaps) & (log["clock_before"] != STOPPED)
                 & prev["event"].isin(["pass", "run", "sack", "scramble"]) & (prev["home_off"] == log["home_off"])
                 & (ended < M.HALF_END - 5))
        assert (again.sum() > 20) if expect_some else (again.sum() == 0)
        if expect_some:
            continue
        # In the fourth quarter, with no chance to snap again: every play by an offence down
        # 1-8 that ends with 12 to 25 seconds left is followed by more of the quarter, while
        # some tied offences' games end on the play (the clock ran out on them).
        play = log["event"].isin(["pass", "run", "sack", "scramble"]) & (log["qtr"] == 4)
        end = log["clock"] - M.play_duration(log["event"], log["yards"], log["complete"])
        last = log.groupby("game")["qtr"].shift(-1) != 4
        diff = log["off_score"] - log["def_score"]
        late = play & end.between(12, 25) & (log["touchdown"] == 0)
        chasing = late & M.chasing(log["qtr"], diff, end)
        assert chasing.sum() > 10 and not (chasing & last).any()
        assert (late & (diff == 0) & last).sum() > 0


@needs_data
def test_classifier_cannot_tell_real_from_real(fitted):
    events, _ = fitted
    games = B.game_features(events)
    half = np.random.default_rng(0).random(len(games)) < 0.5
    result = B.classifier_test(games[half], games[~half], importance=False)
    assert result["auc"] < 0.62


def test_lasting_habits_are_told_from_chance():
    """The habit table finds how much teams really differ, how much of that half a season
    can show, and whether simulated habits are played at the right strength."""
    from scrimmage import tendencies as H
    rng = np.random.default_rng(0)
    teams = pd.MultiIndex.from_product([range(2021, 2027), [f"T{i}" for i in range(32)]], names=["season", "offence"])
    habit = 0.05 * rng.standard_normal(len(teams))            # each team's lasting habit
    plays, noise = 400, 0.5                                   # half a season: chance 0.025, reliability 0.8

    def half_season(team_value, half, rep):
        return pd.DataFrame({"season": np.repeat(teams.get_level_values(0), plays),
                             "offence": np.repeat(teams.get_level_values(1), plays), "half": half, "rep": rep,
                             "value": np.repeat(team_value, plays) + noise * rng.standard_normal(len(teams) * plays)})

    real = [half_season(habit, half, 0) for half in (0, 1)]
    seen = [r.groupby(["season", "offence"])["value"].mean().reindex(teams).to_numpy() for r in real]
    # Each half replayed with the other half's figure, shrunk as the evidence warrants.
    sim = [half_season(0.8 * seen[1 - half], half, rep) for half in (0, 1) for rep in (0, 1)]
    real = pd.concat(real).assign(habit=H.HABITS[0])
    sim = pd.concat(sim).assign(habit=H.HABITS[0])
    row = H.compare(real, sim, boot=50).loc[H.HABITS[0]]
    assert abs(row["teams differ, real (sd)"] - 0.05) < 0.008
    assert abs(row["reliability"] - 0.8) < 0.1
    assert abs(row["share reproduced"] - 0.8) < 0.15
    assert abs(row["slope"] - 1.0) < 0.25


@needs_data
def test_team_tempo_is_read_back_from_simulated_games(fitted):
    """Games simulated with known tempo habits give them back, and the habits stay out of
    the late windows of each half."""
    from scrimmage import teams as T
    _, model = fitted
    style = {"hurry": (1.5, -1.0), "hurry_behind": (1.5, -1.0), "pace": (1.0, -1.0), "hurry_pace": (2.0, -2.0)}
    _, log = simulate(model, 600, np.random.default_rng(3), quality=(0.0, 0.0), log_games=600, **style)
    log = log.assign(season=2025, offence=np.where(log["home_off"] == 1, "A", "B"))
    got = T.team_tempo(log, model)
    assert abs(got.loc["A", "hurry"] - 1.5) < 0.2 and abs(got.loc["B", "hurry"] + 1.0) < 0.25
    assert abs(got.loc["A", "hurry_behind"] - 1.5) < 0.5 and abs(got.loc["B", "hurry_behind"] + 1.0) < 0.5
    assert abs(got.loc["A", "pace"] - got.loc["B", "pace"] - 2.0) < 0.3
    assert abs(got.loc["A", "hurry_pace"] - got.loc["B", "hurry_pace"] - 4.0) < 0.8
    # In the last two minutes of the first half both teams go without a huddle as often as
    # the league does.
    _, plain = simulate(model, 600, np.random.default_rng(3), quality=(0.0, 0.0), log_games=600)
    late = lambda g: g[g["event"].isin(["pass", "run", "sack", "scramble"]) & (g["qtr"] == 2) & (g["half_sec"] <= 110)]
    for side in (0, 1):
        assert abs(late(log)[late(log)["home_off"] == 1 - side]["no_huddle"].mean()
                   - late(plain)["no_huddle"].mean()) < 0.05


@needs_data
def test_team_pass_habits_are_read_back_from_simulated_games(fitted):
    """Games simulated with known pass habits in each situation give them back."""
    from scrimmage import teams as T
    _, model = fitted
    style = {"pass_lean": (0.4, -0.3), "lean_red_zone": (0.8, -0.2), "lean_third": (-0.5, 0.5),
             "lean_half_end": (0.6, 0.0), "lean_game_end": (0.0, 0.4)}
    _, log = simulate(model, 600, np.random.default_rng(5), quality=(0.0, 0.0), log_games=600, **style)
    log = log.assign(offence=np.where(log["home_off"] == 1, "A", "B"))
    got = T.team_pass(log, model)
    for name, (a, b) in style.items():
        column = "lean" if name == "pass_lean" else name
        assert abs(got.loc["A", column] - a) < 0.15 and abs(got.loc["B", column] - b) < 0.15, (name, got[column])


def test_game_plans_follow_the_line():
    """In each game an offence's pass habits move with the points its line expects of it, in
    every situation by its slope, and outside the late windows with the pass_against of the
    defence it faces; the engine gets no pass_against of its own. Its ending habits move
    with its line too, differently on third and fourth down with 7 or more to go, and its
    tempo with its line and home field."""
    from scrimmage import teams as T
    habits = {"lean": np.array([[0.2, 0.0], [-0.1, 0.0]]), "lean_third": np.array([[0.0, 0.0], [0.3, 0.0]]),
              "pass_against": np.array([[0.1, 0.0], [-0.2, 0.0]]), "pace": np.array([[1.0, 0.0], [0.0, 0.0]]),
              "sack": np.array([[0.0, 0.0], [0.2, 0.0]])}
    home, away = np.array([T.LINE_CENTRE + 6, T.LINE_CENTRE]), np.array([T.LINE_CENTRE - 2, T.LINE_CENTRE])
    plans = T.game_plans(habits, home, away)
    side = np.array([[0.5], [-0.5]])            # home field: half to the home team, row 0
    assert "pass_against" not in plans and np.allclose(plans["pace"], habits["pace"] + T.PACE_HOME * side)
    line = T.PLAN_LINE * np.array([[6.0, 0.0], [-2.0, 0.0]])
    for j, name in enumerate(M.PASS_SITUATIONS):
        against = habits["pass_against"][::-1] if j < 3 else 0.0
        assert np.allclose(plans[name], habits.get(name, 0.0) + T.PASS_SLOPE[j] * line + against), name
    # League teams with a line at the centre play the league's plan, and tempo but for home field.
    tempo = ("hurry", "hurry_behind", "pace", "hurry_pace")
    assert all(np.allclose(v[:, 1], 0.0) for k, v in plans.items() if k not in tempo)
    # Without the line's part only the defences' habits are added; without habits, only it.
    flat = T.game_plans(habits, home, away, plan_line=0.0)
    assert np.allclose(flat["lean"], habits["lean"] + habits["pass_against"][::-1])
    assert np.allclose(flat["lean_game_end"], 0.0)
    assert np.allclose(T.game_plans({}, home, away)["lean_red_zone"], T.PASS_SLOPE[1] * line)
    # Endings: row 0 of ENDING_LINE a point on most dropbacks; on third and fourth down with 7
    # or more to go the engine adds the long habits to them, and the two make row 1.
    points = np.array([[6.0, 0.0], [-2.0, 0.0]])
    for name, j in M.ENDING_HABITS.items():
        assert np.allclose(plans[name], habits.get(name, 0.0) + T.ENDING_LINE[0, j] * points), name
        assert np.allclose(plans[name] + plans[f"{name}_long"], habits.get(name, 0.0) + T.ENDING_LINE[1, j] * points)
    assert np.allclose(flat["sack"], plans["sack"])
    still = T.game_plans(habits, home, away, ending_line=0.0)
    assert np.array_equal(still["sack"], habits["sack"]) and "deep" not in still and "deep_long" not in still
    # Tempo: going without a huddle follows the line, by a slope within 8 points or ahead and
    # another down 9 or more, and home field; the paces home field alone.
    for name, slope in zip(("hurry", "hurry_behind"), T.HURRY_LINE):
        assert np.allclose(plans[name], slope * points + T.HURRY_HOME * side), name
    assert np.allclose(plans["hurry_pace"], T.PACE_HOME * side * np.ones((2, 2)))
    steady = T.game_plans(habits, home, away, tempo_line=0.0)
    assert np.array_equal(steady["pace"], habits["pace"]) and "hurry" not in steady and "hurry_pace" not in steady
    assert np.allclose(steady["sack"], plans["sack"])


def test_pass_offsets_are_the_plans_line_part():
    """What each snap's line adds to an average offence's log-odds of a dropback, over which
    the pass model's shifts by state are fitted (phase 2 step 14): the line's part of the
    game plan in the snap's situation, and nothing where the game has no line."""
    from scrimmage import teams as T
    games = pd.DataFrame({"game": ["a", "b"], "spread_line": [6.0, np.nan], "total_line": [50.0, 44.0]})
    log = pd.DataFrame({"game": ["a", "a", "a", "a", "b"], "home_off": [1, 0, 1, 1, 1], "qtr": [1, 1, 4, 2, 1],
                        "half_sec": [1500, 1500, 200, 100, 1500], "game_sec": [3300, 3300, 200, 1900, 3300],
                        "down": [1, 3, 1, 1, 1], "yl": [50, 50, 50, 50, 50]})
    home, away = T.implied_points(games.iloc[:1])
    plans = T.game_plans({}, home, away)
    # Early downs and third down, each side; the end of the game and of the first half.
    expect = [plans["lean"][0, 0], plans["lean_third"][1, 0], plans["lean_game_end"][0, 0],
              plans["lean_half_end"][0, 0], 0.0]
    assert np.allclose(T.pass_offsets(log, games), expect) and expect[0] > 0 > expect[1]


@needs_data
def test_team_habits_are_read_back_net_of_the_line(fitted):
    """Games simulated at their betting lines, each offence's plan following its line and the
    defence it faces, its endings its line and its tempo its line and home field, give back
    the offences' pass, ending and tempo habits net of them and the defences' pass_against."""
    from scrimmage import teams as T
    _, model = fitted
    rng = np.random.default_rng(12)
    # 2,400 games: at 1,200, with each game's tempo drawn (phase 2 step 12), the habits read
    # back strayed past the bars below on 4 of 13 seeds (8 of 13 after step 13), mostly the
    # no-huddle ones (to 0.20 in log-odds); at 2,400 on none, with either step's engine.
    teams, n = np.array(["A", "B", "C", "D"]), 2400
    home = rng.integers(0, 4, n)
    away = (home + rng.integers(1, 4, n)) % 4
    # A's games are expected to score more, so A's plans lean more on the pass for that alone.
    total = rng.normal(45, 4, n) + 8.0 * ((home == 0) | (away == 0))
    games = pd.DataFrame({"game": [f"g{i}" for i in range(n)], "home_team": teams[home], "away_team": teams[away],
                          "spread_line": rng.normal(0, 6, n), "total_line": total})
    lean, third = np.array([0.3, -0.2, 0.0, 0.0]), np.array([0.0, 0.0, 0.4, -0.3])
    against = np.array([0.0, 0.0, 0.25, -0.2])
    sack, deep_long = np.array([0.3, -0.2, 0.0, 0.0]), np.array([0.0, 0.0, 0.4, -0.3])
    hurry, pace = np.array([0.8, -0.6, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, -1.0])
    habits = {name: np.vstack([v[home], v[away]]) for name, v in
              (("lean", lean), ("lean_third", third), ("pass_against", against), ("sack", sack),
               ("deep_long", deep_long), ("hurry", hurry), ("pace", pace))}
    plans = T.game_plans(habits, *T.implied_points(games))
    _, log = simulate(model, n, rng, quality=(0.0, 0.0), log_games=n, **T.engine_style(plans))
    g = log["game"].to_numpy(int)
    at_home = log["home_off"].to_numpy() == 1
    log = log.assign(game=games["game"].to_numpy()[g], offence=np.where(at_home, teams[home][g], teams[away][g]),
                     defence=np.where(at_home, teams[away][g], teams[home][g]), season=2025)
    got = T.team_pass(log, model, games)
    # Differences between teams: how a shift common to all splits between offences and
    # defences is the priors' call. Over 13 seeds the gaps reached 0.05, pass_against's 0.03.
    assert abs(got.loc["A", "lean"] - got.loc["B", "lean"] - 0.5) < 0.06, got
    assert abs(got.loc["C", "lean"] - got.loc["D", "lean"]) < 0.06, got
    # Third downs are fewer: over 13 seeds the gaps reached 0.11.
    assert abs(got.loc["C", "lean_third"] - got.loc["D", "lean_third"] - 0.7) < 0.15, got
    assert abs(got.loc["A", "lean_third"] - got.loc["B", "lean_third"]) < 0.15, got
    assert abs(got.loc["C", "pass_against"] - got.loc["D", "pass_against"] - 0.45) < 0.06, got
    assert abs(got.loc["A", "pass_against"] - got.loc["B", "pass_against"]) < 0.06, got
    # Measured without the lines, A's habit takes in what they gave it (its offence was
    # expected to score 2.7 points a game more than B's; over 13 seeds the gap was 0.14 to 0.17).
    gross = T.team_pass(log, model)
    assert (gross.loc["A", "lean"] - gross.loc["B", "lean"]) - (got.loc["A", "lean"] - got.loc["B", "lean"]) > 0.05
    ends = T.team_endings(log, model, games)
    assert abs(ends.loc["A", "sack"] - ends.loc["B", "sack"] - 0.5) < 0.12, ends
    assert abs(ends.loc["C", "sack"] - ends.loc["D", "sack"]) < 0.12, ends
    # Third and fourth downs with 7 or more to go are fewer still: over 13 seeds the gaps
    # reached 0.15.
    assert abs(ends.loc["C", "deep_long"] - ends.loc["D", "deep_long"] - 0.7) < 0.3, ends
    assert abs(ends.loc["A", "deep_long"] - ends.loc["B", "deep_long"]) < 0.3, ends
    # Measured without the lines, A's sack habit takes in what they gave it, fewer sacks
    # (over 13 seeds -0.06 to -0.08).
    gross = T.team_endings(log, model)
    assert (gross.loc["A", "sack"] - gross.loc["B", "sack"]) - (ends.loc["A", "sack"] - ends.loc["B", "sack"]) < -0.04
    # Tempo habits, net of the line and home field (over 13 seeds the gaps reached 0.10 in
    # log-odds and 0.16 seconds).
    tempo = T.team_tempo(log, model, games)
    assert abs(tempo.loc["A", "hurry"] - tempo.loc["B", "hurry"] - 1.4) < 0.12, tempo
    assert abs(tempo.loc["C", "hurry"] - tempo.loc["D", "hurry"]) < 0.12, tempo
    assert abs(tempo.loc["C", "pace"] - tempo.loc["D", "pace"] - 2.0) < 0.25, tempo
    assert abs(tempo.loc["A", "pace"] - tempo.loc["B", "pace"]) < 0.25, tempo
    # Measured without the lines, A's no-huddle habit takes in what they gave it (over 13
    # seeds 0.08 to 0.11); and on C's home games alone, its pace takes in home field.
    gross = T.team_tempo(log, model)
    assert (gross.loc["A", "hurry"] - gross.loc["B", "hurry"]) - (tempo.loc["A", "hurry"] - tempo.loc["B", "hurry"]) \
        > 0.04
    at_c = log["game"].map(games.set_index("game")["home_team"]) == "C"
    home_c = T.team_tempo(log[at_c], model, games).loc["C", "pace"] - T.team_tempo(log[at_c], model).loc["C", "pace"]
    assert abs(home_c + T.PACE_HOME / 2) < 0.02, home_c


@needs_data
def test_team_call_habits_are_read_back_from_simulated_games(fitted):
    """Games simulated with known fourth-down and two-point habits give them back, and each
    team plays the habits of its own head coach with it."""
    from scrimmage import teams as T
    _, model = fitted
    style = {"go": (0.6, -0.4), "go_late": (0.5, 0.0), "two_point": (0.5, -0.4)}
    _, log = simulate(model, 2000, np.random.default_rng(5), quality=(0.0, 0.0), log_games=2000, **style)
    home = log["home_off"] == 1
    got = T.team_calls(log.assign(offence=np.where(home, "A", "B"), coach=np.where(home, "a", "b")), model)
    for name, (a, b) in style.items():
        tol = 0.3 if name == "go_late" else 0.2
        assert abs(got.loc["A", name] - a) < tol and abs(got.loc["B", name] - b) < tol, (name, got[name])
    # One team, two coaches: it plays the habits of the one named.
    one = log.assign(offence="A", coach=np.where(home, "a", "b"))
    for coach, (a, b) in (("a", (0.6, 0.5)), ("b", (-0.4, 0.0)), ("c", (0.0, 0.0))):
        got = T.team_calls(one, model, coaches=pd.Series({"A": coach}))
        assert abs(got.loc["A", "go"] - a) < 0.2 and abs(got.loc["A", "go_late"] - b) < 0.3, (coach, got)


@needs_data
@needs_looks
def test_team_looks_are_read_back_from_simulated_games(fitted):
    """Games simulated with known look habits give them back. Without habits the engine
    lines up as the league did. (In 600 games a side's rare 13 personnel read back with an sd of
    0.08 over twelve seeds, and up to 0.18 off; in 1,000 every look was within 0.093 over six.)"""
    from scrimmage import teams as T
    events, model = fitted
    style = {"gun": (0.8, -0.6), "play_action": (0.4, -0.3), "pers_12": (0.6, -0.5), "pers_21": (1.5, -1.0),
             "pers_13": (-1.0, 1.0), "gun_run": (1.0, -0.5), "pers_21_run": (1.5, -1.2), "pers_other_run": (-0.8, 0.6)}
    _, log = simulate(model, 1000, np.random.default_rng(5), quality=(0.0, 0.0), log_games=1000, looks=style)
    log = log.assign(offence=np.where(log["home_off"] == 1, "A", "B"))
    got = T.team_looks(log, model)
    for name, (a, b) in style.items():
        assert abs(got.loc["A", name] - a) < 0.15 and abs(got.loc["B", name] - b) < 0.15, (name, got[name])
    # A log without personnel leaves those habits at the league's.
    blind = T.team_looks(log.assign(personnel=None), model)
    assert (blind[["pers_21", "pers_13_run"]] == 0).all().all() and abs(blind.loc["A", "gun"] - 0.8) < 0.15
    _, plain = simulate(model, 600, np.random.default_rng(6), quality=(0.0, 0.0), log_games=600)

    def share(e):
        dropbacks = e["event"].isin(["pass", "sack", "scramble"])
        return (e.loc[dropbacks, "shotgun"].mean(),
                (e.loc[dropbacks | (e["event"] == "run"), "personnel"] == "21").mean(),
                e.loc[dropbacks, "play_action"].mean())
    for sim, real in zip(share(plain), share(events)):
        assert abs(sim - real) < 0.02


@needs_data
@needs_looks
def test_team_endings_are_read_back_from_simulated_games(fitted):
    """Games simulated with known ending habits give them back, whatever each side's quality
    (the second play drawn for quality ends the same way), and those on third and fourth
    down with 7 or more to go apart. Without habits the engine's dropbacks end as the
    league's did."""
    from scrimmage import teams as T
    events, model = fitted
    style = {"behind": (0.3, -0.25), "deep": (-0.3, 0.25), "sack": (0.35, -0.3), "scramble": (-0.8, 0.7),
             "behind_long": (-0.4, 0.4), "deep_long": (0.4, -0.4)}
    _, log = simulate(model, 600, np.random.default_rng(7), quality=(0.3, -0.3), log_games=600, endings=style)
    log = log.assign(offence=np.where(log["home_off"] == 1, "A", "B"))
    got = T.team_endings(log, model)
    for name, (a, b) in style.items():
        # Third and fourth downs with 7 or more to go are fewer, and their habits shrink more
        # (over ten seeds the gaps reached 0.16).
        tol = 0.2 if name.endswith("_long") else 0.12
        assert abs(got.loc["A", name] - a) < tol and abs(got.loc["B", name] - b) < tol, (name, got[name])
    assert (got[["sack_long", "scramble_long"]].abs() < 0.01).all().all()
    _, plain = simulate(model, 600, np.random.default_rng(8), quality=(0.0, 0.0), log_games=600)

    def shares(e):
        d = e[e["event"].isin(["pass", "sack", "scramble"])]
        return np.bincount(M.dropback_ending(d["event"], d["air_yards"]), minlength=M.N_ENDINGS) / len(d)
    assert np.abs(shares(plain) - shares(events)).max() < 0.01


@needs_data
def test_run_strength_is_read_back_from_simulated_games(fitted):
    """A run's rank among the real runs the engine would draw for it measures the strength it
    was run with: the offence's run edge less the run stop of the defence it faced."""
    _, model = fitted
    _, log = simulate(model, 600, np.random.default_rng(9), quality=(0.0, 0.0), log_games=600,
                      run_edge=(0.3, -0.2), run_stop=(0.1, 0.0))
    strength = M.run_strength(model, log)
    home = log["home_off"].to_numpy() == 1
    assert np.isfinite(strength).sum() == ((log["event"] == "run") & log["yl"].between(1, 99)).sum()
    assert abs(np.nanmean(strength[home]) - 0.3) < 0.06 and abs(np.nanmean(strength[~home]) + 0.3) < 0.06
    _, plain = simulate(model, 600, np.random.default_rng(10), quality=(0.0, 0.0), log_games=600)
    assert abs(np.nanmean(M.run_strength(model, plain))) < 0.04


def test_offence_and_defence_run_effects_are_told_apart():
    """Each run's strength mixes its offence's edge and its defence's stop; both come back."""
    from scrimmage import teams as T
    rng = np.random.default_rng(0)
    names = np.array([f"T{i}" for i in range(32)])
    edge, stop = 0.1 * rng.standard_normal(32), 0.1 * rng.standard_normal(32)
    off, de = rng.integers(0, 32, 400000), rng.integers(0, 32, 400000)
    strength = 0.05 + edge[off] - stop[de] + np.sqrt(3.0) * rng.standard_normal(len(off))
    a, b = T._two_way(strength, names[off], names[de], (0.1, 0.1))
    for got, true in ((a, edge), (b, stop)):
        got = got.reindex(names).to_numpy()
        assert np.corrcoef(got, true)[0, 1] > 0.95
        assert abs(np.polyfit(true - true.mean(), got, 1)[0] - 1.0) < 0.08
    # A hundred runs a team: shrunk toward the league, well inside the spread of the teams' means.
    few = slice(0, 3200)
    a, _ = T._two_way(strength[few], names[off[few]], names[de[few]], (0.1, 0.1))
    assert a.std() < 0.5 * pd.Series(strength[few]).groupby(names[off[few]]).mean().std()


@needs_data
def test_team_runs_are_read_back_from_simulated_games(fitted):
    """Games simulated at their betting lines with known run edges and run stops give them
    back, net of what the engine plays from each game's line."""
    from scrimmage import teams as T
    _, model = fitted
    qmap = object.__new__(T.QualityMap)
    qmap.names, qmap.run_quality = (), M.RUN_QUALITY
    qmap.coef = np.array([23.0, 15.8, -3.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    qmap.base, qmap.a, qmap.b = 23.0, 15.8, -3.2
    rng = np.random.default_rng(11)
    # 2,400 games: the strength of single runs is noisy (sd 1.7 a run), and models.run_strength
    # reads a run's quality back at about 0.96 of what the engine played (a quality of +0.8 reads
    # +0.77, -0.4 reads -0.39; phase 2 step 9), so the edges come back a little short. With 800
    # games the two together missed the tolerance on 3 seeds of 21 (before phase 2 step 7 too);
    # with 2,400, the closest of 16 seeds stayed 0.019 inside it (phase 2 step 7).
    teams, n = np.array(["A", "B", "C", "D"]), 2400
    home = rng.integers(0, 4, n)
    away = (home + rng.integers(1, 4, n)) % 4
    games = pd.DataFrame({"game": [f"g{i}" for i in range(n)], "home_team": teams[home], "away_team": teams[away],
                          "spread_line": rng.normal(0, 6, n), "total_line": rng.normal(45, 4, n)})
    edge, stop = np.array([0.25, -0.15, 0.0, 0.0]), np.array([0.0, 0.0, 0.2, -0.1])
    _, log = simulate(model, n, rng, quality=qmap(*T.implied_points(games)), log_games=n,
                      run_edge=np.vstack([edge[home], edge[away]]), run_stop=np.vstack([stop[home], stop[away]]))
    g = log["game"].to_numpy(int)
    at_home = log["home_off"].to_numpy() == 1
    log = log.assign(game=games["game"].to_numpy()[g], offence=np.where(at_home, teams[home][g], teams[away][g]),
                     defence=np.where(at_home, teams[away][g], teams[home][g]))
    got = T.team_runs(log, model, games, qmap, prior_sd=(1.0, 1.0))
    assert abs(got.loc["A", "run_edge"] - got.loc["B", "run_edge"] - 0.40) < 0.06
    assert abs(got.loc["A", "run_edge"] - got.loc["C", "run_edge"] - 0.25) < 0.06
    assert abs(got.loc["C", "run_stop"] - got.loc["D", "run_stop"] - 0.30) < 0.06
    assert abs(got.loc["A", "run_stop"] - got.loc["B", "run_stop"]) < 0.06


def test_games_table_names_head_coaches():
    """Head coaches come with each game, with the interim coaches the play-by-play misses."""
    from scrimmage import teams as T
    from scrimmage.realdata import games_table
    rows = [("2024_05_NYJ_MIN", 5, "NYJ", "MIN", "Robert Saleh", "Kevin O'Connell"),
            ("2024_06_NYJ_BUF", 6, "BUF", "NYJ", "Sean McDermott", "Robert Saleh"),
            ("2024_07_NYJ_PIT", 7, "PIT", "NYJ", "Mike Tomlin", "Robert Saleh")]
    p = pd.DataFrame([{"game_id": g, "season": 2024, "week": w, "season_type": "REG", "home_team": h, "away_team": a,
                       "spread_line": 0.0, "total_line": 44.0, "home_coach": hc, "away_coach": ac}
                      for g, w, h, a, hc, ac in rows])
    g = games_table(p).set_index("game")
    assert g.loc["2024_05_NYJ_MIN", "home_coach"] == "Robert Saleh"
    assert g.loc["2024_06_NYJ_BUF", "away_coach"] == "Jeff Ulbrich" == g.loc["2024_07_NYJ_PIT", "away_coach"]
    assert g.loc["2024_07_NYJ_PIT", "home_coach"] == "Mike Tomlin"
    assert T.head_coaches(g.reset_index())["NYJ"] == "Jeff Ulbrich"


@needs_data
def test_replayed_teams_keep_their_tempo(fitted):
    """Replaying a season, each half with the habits of the other: teams go without a huddle
    as differently from each other as real teams do, and one team's no-huddle use no
    longer pushes the other's down."""
    from scrimmage import teams as T
    from scrimmage import tendencies as H
    events, model = fitted
    _, games = load_events(REAL_DATA, [2025])
    games = games[games["season_type"] == "REG"]
    real = H.name_teams(events, games)
    sim = H.replay_halves(model, real, games, [2025], reps=2, qmap=T.QualityMap(model, n=8000))
    rows = H.habit_rows(sim, model), H.habit_rows(real, model)
    table = H.compare(rows[1], rows[0], boot=20)
    nohuddle = table.loc["no-huddle share"]
    assert nohuddle["teams differ, sim (sd)"] > 0.6 * nohuddle["teams differ, real (sd)"]
    pairs = H.pair_correlations(H.pair_stats(sim))
    assert pairs["no-huddle share"] > -0.2
