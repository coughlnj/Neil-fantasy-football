"""Our lineups take at most `max_per_team` players (QB, RB, WR, TE) from one team."""
import copy

import numpy as np
import pytest

from ffsim import live
from ffsim.candidates import build_candidates, most_from_one_team, search_candidates, within_team_limit
from ffsim.contest import Contest, generated_payouts
from ffsim.field import sample_field
from ffsim.projections import load_projections
from ffsim.sample import sample_slate
from ffsim.settings import load_settings
from ffsim.simulate import simulate_slate


@pytest.fixture(scope="module")
def players(tmp_path_factory):
    path = tmp_path_factory.mktemp("slate") / "projections.csv"
    sample_slate(games=6, seed=5).to_csv(path, index=False)
    return load_projections(str(path))


def with_limit(limit, min_salary=None):
    settings = copy.deepcopy(load_settings())
    settings["candidates"]["max_per_team"] = limit
    if min_salary is not None:
        settings["candidates"]["min_salary"] = min_salary
    return settings


def one_team_booms(players, scores, team):
    """Scores in which one team's offence is worth far more than anyone else."""
    boosted = scores.copy()
    rows = ((players["team"] == team) & (players["position"] != "DST")).to_numpy()
    boosted[rows] *= 10
    return boosted


def test_counts_offence_not_defence(players):
    pos, team = players["position"].to_numpy(), players["team"].to_numpy()
    t = team[pos == "QB"][0]
    mates = np.flatnonzero((team == t) & (pos != "DST"))
    dst = np.flatnonzero((team == t) & (pos == "DST"))[0]
    lineup = np.concatenate([mates[:5], [dst], np.flatnonzero(team != t)[:3]])
    assert most_from_one_team(lineup[None, :], players)[0] == 5
    assert not within_team_limit(lineup[None, :], players, 4)[0]
    assert within_team_limit(lineup[None, :], players, None)[0]
    four = np.concatenate([mates[:4], [dst], np.flatnonzero(team != t)[:4]])
    assert most_from_one_team(four[None, :], players)[0] == 4 and within_team_limit(four[None, :], players, 4)[0]


def test_optimizer_never_takes_a_fifth_teammate(players):
    scores = simulate_slate(players, load_settings(), 400, seed=1)[0]
    team = players["team"].to_numpy()[players["position"].to_numpy() == "QB"][0]
    boosted = one_team_booms(players, scores, team)
    rows = ((players["team"] == team) & (players["position"] != "DST")).to_numpy()
    favoured = players.assign(mean=np.where(rows, 10 * players["mean"], players["mean"]))
    # No salary floor, so the team's cheaper players are free to come in.
    free = build_candidates(favoured, boosted, with_limit(None, min_salary=0), 30, seed=1)
    capped = build_candidates(favoured, boosted, with_limit(4, min_salary=0), 30, seed=1)
    assert (most_from_one_team(free, players) >= 5).any()          # unlimited, it piles into the team
    assert (most_from_one_team(capped, players) <= 4).all()
    assert (most_from_one_team(capped, players) == 4).any()        # but still takes four when they are worth it


def test_wide_search_keeps_the_limit(players):
    settings = with_limit(4)
    scores = simulate_slate(players, settings, 1500, seed=2)[0]
    team = players["team"].to_numpy()[players["position"].to_numpy() == "QB"][0]
    field, _ = sample_field(players, settings, 2000, seed=2)
    contest = Contest("t", 5, 20000, generated_payouts(5, 20000))
    found = search_candidates(players, one_team_booms(players, scores, team), field, contest, settings, 20, 3000, 100, seed=1)
    assert len(found) > 20 and (most_from_one_team(found, players) <= 4).all()


def test_late_swap_never_adds_a_fifth_teammate(players):
    pos, team = players["position"].to_numpy(), players["team"].to_numpy()
    t = team[pos == "QB"][0]
    four = np.flatnonzero((team == t) & (pos != "DST"))[:4]
    other = np.flatnonzero((team != t) & (pos != "DST"))[:4]
    base = np.concatenate([four, other, [np.flatnonzero(pos == "DST")[0]]])
    add_fifth = base.copy()
    add_fifth[4] = np.flatnonzero((team == t) & (pos != "DST"))[4]
    swap_within = base.copy()
    swap_within[4] = np.flatnonzero((team != t) & (pos != "DST"))[10]
    ok = live.keeps_team_limit(np.array([add_fifth, swap_within]), np.array([base, base]), players, 4)
    assert ok.tolist() == [False, True]
    # A lineup already over the limit may change, as long as it gets no worse.
    five = add_fifth
    still_five = five.copy()
    still_five[5] = np.flatnonzero((team != t) & (pos != "DST"))[11]
    assert live.keeps_team_limit(still_five[None, :], five[None, :], players, 4)[0]
    assert live.keeps_team_limit(add_fifth[None, :], base[None, :], players, None)[0]


def test_week_summary_counts_each_quarterbacks_triple_stacks():
    import pandas as pd

    from ffsim.cli import qb_stack_summary

    players = pd.DataFrame({
        "name": ["Q1", "W1", "W2", "W3", "T1", "R1", "Q2", "X1", "X2", "X3"],
        "team": ["A", "A", "A", "A", "A", "A", "B", "B", "B", "B"],
        "position": ["QB", "WR", "WR", "WR", "TE", "RB", "QB", "WR", "WR", "TE"],
    })
    label = lambda n: f"{n} ({players.set_index('name').loc[n, 'team']})"
    row = lambda qb, *others: dict(zip(["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"],
                                       [label(qb), *[label(o) if o else "Z (C)" for o in others]]))
    picked = pd.DataFrame([
        row("Q1", "R1", "", "W1", "W2", "", "T1", "", ""),       # two WRs and a TE: a triple
        row("Q1", "R1", "", "W1", "W2", "", "", "", ""),         # the running back does not count
        row("Q2", "", "", "X1", "X2", "", "", "X3", ""),         # a TE in the flex counts
        row("Q2", "", "", "X1", "", "", "", "", ""),
    ])
    assert qb_stack_summary(picked, players) == "  QB + 3 pass catchers: 2 lineups: Q1 1 of 2, Q2 1 of 2."
    assert qb_stack_summary(picked.iloc[[1, 3]], players) == "  QB + 3 pass catchers: none."
