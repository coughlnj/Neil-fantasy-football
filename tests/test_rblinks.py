"""Lead backs' own links to their quarterbacks: measured from past games by how much of a
back's scoring is catches, shrunk for how uncertain the measure is, and applied only to a
team's lead back and its quarterback."""
import numpy as np
import pandas as pd

from ffsim import rblinks


def fake_pairs(slope: float, n: int, seed: int = 0, base: float = -0.05) -> pd.DataFrame:
    """Team-games whose quarterback and lead back are linked by base + slope x catch share."""
    rng = np.random.default_rng(seed)
    share = rng.uniform(0.05, 0.85, n)
    rho = np.clip(base + slope * share, -0.9, 0.9)
    zq = rng.standard_normal(n)
    zr = rho * zq + np.sqrt(1 - rho * rho) * rng.standard_normal(n)
    return pd.DataFrame({"t": 202001 + np.arange(n) // 32, "team": "A", "qb_id": "q", "rb_id": "r",
                         "zq": zq, "zr": zr, "share": share})


def test_a_real_relation_is_found_and_used_nearly_whole():
    fit = rblinks.relation(fake_pairs(0.4, 20000), 999999)
    assert abs(fit["slope"] - 0.4) < 0.08 and 0.85 * fit["slope"] < fit["used"] <= fit["slope"]
    assert abs(fit["typical"] - 0.45) < 0.02


def test_no_relation_or_too_few_games_changes_nothing():
    for seed in range(8):                                            # what chance gives is shrunk, never enlarged
        none = rblinks.relation(fake_pairs(0.0, 3000, seed=seed), 999999)
        assert abs(none["used"]) <= abs(none["slope"]) and abs(none["used"]) < 0.12
        if abs(none["slope"]) <= none["se"]:
            assert none["used"] == 0.0
    assert abs(rblinks.relation(fake_pairs(0.0, 40000, seed=1), 999999)["used"]) < 0.03
    assert rblinks.relation(fake_pairs(0.4, 200), 999999) is None    # too few games to tell
    assert rblinks.links(fake_pairs(0.4, 200), pd.DataFrame(columns=["gsis_id", "t", "after"]), 999999) == ({}, {})


def test_only_earlier_games_count():
    table = fake_pairs(0.4, 6400)
    early, late = rblinks.relation(table, 202051), rblinks.relation(table, 999999)
    assert early["games"] == 50 * 32 and late["games"] == 6400


def games(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["gsis_id", "t", "team", "position", "dk_points", "rec_points", "attempts"])


def test_catch_share_uses_only_earlier_games_before_kickoff():
    rows = [("rb", 202401 + k, "BUF", "RB", 20.0, 5.0, 0) for k in range(6)] + [("rb", 202407, "BUF", "RB", 20.0, 20.0, 0)]
    s = rblinks.catch_shares(games(rows)).set_index("t")
    assert np.isnan(s.loc[202403, "before"]) and np.isnan(s.loc[202404, "before"])   # fewer than four games yet
    assert s.loc[202405, "before"] == 0.25 and s.loc[202407, "before"] == 0.25       # the all-catches game is not in its own share
    assert abs(s.loc[202407, "after"] - 50 / 140) < 1e-9


def slate() -> pd.DataFrame:
    return pd.DataFrame({
        "name": ["QB A", "Catcher", "Change of pace", "WR A", "QB B", "Runner"],
        "position": ["QB", "RB", "RB", "WR", "QB", "RB"],
        "team": ["A", "A", "A", "A", "B", "B"],
        "mean": [20.0, 16.0, 7.0, 14.0, 18.0, 15.0],
        "gsis_id": ["qa", "catcher", "pace", "wa", "qb", "runner"]})


def test_only_each_teams_lead_back_gets_a_link():
    shift = {"catcher": 0.10, "pace": 0.20, "runner": -0.06, "wa": 0.5}
    out = rblinks.assign(slate(), shift, {"catcher": 0.7, "pace": 0.8, "runner": 0.15})
    assert out["rb_link"].round(2).tolist()[1] == 0.10 and out["rb_link"].round(2).tolist()[5] == -0.06
    assert out["rb_link"].isna().tolist() == [True, False, True, True, True, False]
    assert out["rb_catch_share"].tolist()[1] == 0.7


def test_the_link_changes_only_the_back_and_his_own_quarterback():
    game = rblinks.assign(slate(), {"catcher": 0.10, "runner": -0.06}, {})
    m = np.full((6, 6), 0.1)
    np.fill_diagonal(m, 1.0)
    out = rblinks.apply(m, game)
    assert np.isclose(out[0, 1], 0.20) and np.isclose(out[1, 0], 0.20)      # catcher with his quarterback
    assert np.isclose(out[4, 5], 0.04) and np.isclose(out[5, 4], 0.04)      # runner with his
    changed = np.argwhere(~np.isclose(out, m))
    assert sorted(map(tuple, changed)) == [(0, 1), (1, 0), (4, 5), (5, 4)]
    assert rblinks.apply(m, slate()) is m                                    # no column: nothing changes


def test_the_hybrid_simulator_follows_each_backs_link():
    import os

    from ffsim.hybrid import Profile, simulate_hybrid
    from ffsim.settings import load_settings

    path = "data/fitted/hybrid_profile.json"
    if not os.path.exists(path):
        return
    players = slate().assign(opponent=["B", "B", "B", "B", "A", "A"], game="A v B", salary=5000,
                             floor=lambda d: d["mean"] * 0.4, ceiling=lambda d: d["mean"] * 1.9, ownership=10.0)
    settings, profile = load_settings(), Profile.load(path)
    link = lambda s: np.corrcoef(s[0], s[1])[0, 1]
    plain = link(simulate_hybrid(players, profile, settings, 20000, seed=5))
    high = link(simulate_hybrid(rblinks.assign(players, {"catcher": 0.15}, {}), profile, settings, 20000, seed=5))
    low = link(simulate_hybrid(rblinks.assign(players, {"catcher": -0.08}, {}), profile, settings, 20000, seed=5))
    assert low < plain - 0.04 and high > plain + 0.08
