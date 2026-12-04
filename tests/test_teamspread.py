"""Team spread: how much a team's total varies is measured from past games, and each simulated
team is given that spread without moving any player's projection."""
import numpy as np
import pandas as pd

from ffsim import teamspread


def past_teams(power: float, n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Team-games whose total varies around 30 + 2.6 x implied points with an sd growing as the
    given power of the expected total (23 at an expected 90)."""
    rng = np.random.default_rng(seed)
    implied = rng.uniform(14, 31, n)
    expected = 30 + 2.6 * implied
    return pd.DataFrame({"implied": implied, "total": expected + 23 * (expected / 90) ** power * rng.standard_normal(n)})


def test_fit_tells_a_flat_spread_from_a_proportional_one():
    flat, prop = teamspread.fit(past_teams(0.0)), teamspread.fit(past_teams(1.0))
    assert abs(flat["power"]) < 0.25 and abs(prop["power"] - 1) < 0.25
    assert abs(flat["level"] - 23) < 1 and abs(prop["level"] - 23) < 1


def slate_scores(seed: int = 1):
    """Two teams whose players' scores move together, with spreads proportional to their projections."""
    rng = np.random.default_rng(seed)
    players = pd.DataFrame({"team": ["A"] * 5 + ["B"] * 5 + ["A", "B"],
                            "position": ["QB", "RB", "WR", "WR", "TE"] * 2 + ["DST", "DST"],
                            "mean": [24, 20, 22, 18, 14, 12, 10, 11, 9, 7, 6, 6]})
    n = 40000
    shared = rng.standard_normal((2, n))
    rows = []
    for i, (team, mean) in enumerate(zip(players["team"], players["mean"])):
        g = shared[0 if team == "A" else 1]
        rows.append(np.maximum(mean * (1 + 0.45 * (0.6 * g + 0.8 * rng.standard_normal(n))), 0))
    return players, np.array(rows, dtype=np.float32)


def team_sd(scores, players, team):
    rows = np.flatnonzero(((players["team"] == team) & (players["position"] != "DST")).to_numpy())
    return scores[rows].sum(axis=0).std(), scores[rows].sum(axis=0).mean()


def test_spread_is_shared_between_teams_as_fitted_and_players_keep_their_averages():
    players, scores = slate_scores()
    spread = {"level": 23.0, "power": 0.2}
    out, factors = teamspread.apply(scores, players, spread)
    assert factors["A"] < 1 < factors["B"]                    # the strong team drawn in, the weak one spread out
    assert abs(np.log(factors["A"]) + np.log(factors["B"])) < 1e-9          # the slate keeps its spread on average
    (sd_a, mean_a), (sd_b, mean_b) = team_sd(out, players, "A"), team_sd(out, players, "B")
    assert abs(sd_a / sd_b - (mean_a / mean_b) ** 0.2) < 0.03
    assert np.allclose(out.mean(axis=1), scores.mean(axis=1), rtol=1e-4)
    assert np.array_equal(out[10:], scores[10:])               # defences untouched
    assert (out >= 0).all()


def test_good_and_bad_slates_stay_good_and_bad():
    players, scores = slate_scores()
    out, _ = teamspread.apply(scores, players, {"level": 23.0, "power": 0.2})
    a = np.flatnonzero(((players["team"] == "A") & (players["position"] != "DST")).to_numpy())
    before, after = scores[a].sum(axis=0), out[a].sum(axis=0)
    assert np.corrcoef(np.argsort(np.argsort(before)), np.argsort(np.argsort(after)))[0, 1] > 0.999


def test_no_spread_leaves_scores_alone():
    players, scores = slate_scores()
    out, factors = teamspread.apply(scores, players, None)
    assert out is scores and factors == {}
