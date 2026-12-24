"""The hybrid simulator: shapes and links fitted from past games are recovered and reproduced."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtri

from ffsim.hybrid import Profile, fit_profile, marginal_scores, roles, simulate_hybrid
from ffsim.settings import load_settings

LINEUP = [("QB", 18.0), ("RB", 13.0), ("RB", 6.0), ("WR", 14.0), ("WR", 10.0), ("WR", 6.0), ("TE", 8.0), ("DST", 7.0)]


def synthetic_games(n_games: int, seed: int = 0) -> pd.DataFrame:
    """Past games where real scores are lognormal around the projection; a quarterback and
    his top receiver move together (0.5 on the normal scale) and a quarterback and the
    opposing defence against each other (-0.4)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_games):
        z = rng.standard_normal(16)
        z[3] = 0.5 * z[0] + np.sqrt(1 - 0.25) * z[3]           # home WR1 with home QB
        z[11] = 0.5 * z[8] + np.sqrt(1 - 0.25) * z[11]         # away WR1 with away QB
        z[15] = -0.4 * z[0] + np.sqrt(1 - 0.16) * z[15]        # away DST against home QB
        z[7] = -0.4 * z[8] + np.sqrt(1 - 0.16) * z[7]          # home DST against away QB
        for side, (team, opp) in enumerate((("H", "A"), ("A", "H"))):
            for k, (pos, base) in enumerate(LINEUP):
                mean = base * rng.uniform(0.8, 1.2)
                sd = 0.55
                med = mean * np.exp(-sd * sd / 2)              # lognormal with this mean
                rows.append(dict(game=f"g{g}", team=team, opponent=opp, position=pos, mean=mean,
                                 floor=med * np.exp(-1.2816 * sd), ceiling=med * np.exp(1.2816 * sd),
                                 actual=med * np.exp(sd * z[8 * side + k])))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def profile():
    return fit_profile(synthetic_games(1500), min_games=300)


def test_roles_by_projection():
    game = synthetic_games(1).sort_values("mean", ascending=False)
    labels = dict(zip(zip(game["team"], game["position"], game["mean"].round(6)), roles(game)))
    home = game[game["team"] == "H"]
    best_wr = home[home["position"] == "WR"]["mean"].max()
    assert labels[("H", "WR", round(best_wr, 6))] == "WR1"
    assert sorted(set(roles(game))) == ["DST", "QB", "RB1", "RB2", "TE1", "WR1", "WR2", "WR3"]


def test_fit_recovers_the_links_built_in(profile):
    assert profile.corr["same:QB-WR1"] == pytest.approx(0.5, abs=0.06)
    assert profile.corr["opp:DST-QB"] == pytest.approx(-0.4, abs=0.06)
    assert abs(profile.corr["same:WR1-WR2"]) < 0.07
    # These games move together the same way in their tails as overall, so both measures agree.
    assert profile.tail["same:QB-WR1"] == pytest.approx(0.5, abs=0.1)
    assert profile.tail["opp:DST-QB"] == pytest.approx(-0.4, abs=0.12)
    assert profile.links == "tail"
    assert profile.correlation(True, "WR1", "QB") == profile.tail["same:QB-WR1"]   # order does not matter
    profile.links = "all"
    assert profile.correlation(True, "WR1", "QB") == profile.corr["same:QB-WR1"]
    profile.links = "tail"


def test_upper_tail_links_catch_joint_booms():
    """Pairs that boom together more often than their overall link suggests (here: the
    receiver's big games come with the quarterback's) get a stronger upper-tail link."""
    games = synthetic_games(1500, seed=2)
    qb = games["position"] == "QB"
    wr1 = (games["position"] == "WR") & (games.groupby(["game", "team", "position"])["mean"].rank(ascending=False) == 1)
    q = games.loc[qb, ["game", "team", "actual", "ceiling"]].set_index(["game", "team"])
    boom = (q["actual"] > q["ceiling"]).reindex(pd.MultiIndex.from_frame(games.loc[wr1, ["game", "team"]])).to_numpy()
    games.loc[wr1[wr1].index[boom], "actual"] *= 1.8        # when the quarterback booms, so does his top receiver
    fitted = fit_profile(games, min_games=300)
    assert fitted.tail["same:QB-WR1"] > fitted.corr["same:QB-WR1"] + 0.05


def test_ranges_keep_projection_floor_and_ceiling_with_real_tails(profile):
    settings = load_settings()
    players = pd.DataFrame([dict(position="WR", mean=15.0, floor=4.0, ceiling=28.0),
                            dict(position="QB", mean=20.0, floor=12.0, ceiling=29.0)])
    z = np.random.default_rng(3).standard_normal((2, 200000))
    scores = marginal_scores(players, profile, settings, z)
    assert scores.mean(axis=1) == pytest.approx([15.0, 20.0], abs=0.1)
    assert np.percentile(scores, 10, axis=1) == pytest.approx([4.0, 12.0], abs=1.0)
    assert np.percentile(scores, 90, axis=1) == pytest.approx([28.0, 29.0], abs=1.5)
    # The fitted shape is lognormal: its 99th percentile sits well past a normal curve's.
    wr = scores[0]
    normal_99 = 15.0 + (28.0 - 15.0) / 1.2816 * 2.326
    assert np.percentile(wr, 99) > normal_99


def test_simulated_games_carry_the_fitted_links(profile):
    slate = synthetic_games(1, seed=5).drop(columns="actual")
    slate["game"] = "H v A"
    scores = simulate_hybrid(slate, profile, load_settings(), 20000, seed=1)
    z = ndtri((scores.argsort(axis=1).argsort(axis=1) + 0.5) / scores.shape[1])
    r = roles(slate)
    qb = np.flatnonzero((slate["team"] == "H") & (r == "QB"))[0]
    wr1 = np.flatnonzero((slate["team"] == "H") & (r == "WR1"))[0]
    opp_dst = np.flatnonzero((slate["team"] == "A") & (r == "DST"))[0]
    assert np.corrcoef(z[qb], z[wr1])[0, 1] == pytest.approx(profile.correlation(True, "QB", "WR1"), abs=0.03)
    assert np.corrcoef(z[qb], z[opp_dst])[0, 1] == pytest.approx(profile.correlation(False, "QB", "DST"), abs=0.03)


def test_profile_round_trips(tmp_path, profile):
    path = tmp_path / "profile.json"
    profile.save(str(path))
    back = Profile.load(str(path))
    assert back.corr == profile.corr and back.edges == {k: list(v) for k, v in profile.edges.items()}
    assert back.tail == profile.tail and back.links == "tail"
    assert np.allclose(back.shape("WR", 1), profile.shape("WR", 1), atol=1e-4)


def test_shapes_blend_between_projection_levels(profile):
    """A player's shape moves smoothly with his projection: at a band's typical projection
    it is that band's shape, halfway between two it is their average, so there is no jump
    at a band edge."""
    centers = profile.centers["WR"]
    assert len(centers) == 6 and all(a < b for a, b in zip(centers, centers[1:]))
    at = profile.shapes_for("WR", np.array([centers[1], centers[2], (centers[1] + centers[2]) / 2]))
    assert np.allclose(at[0], profile.shape("WR", 1)) and np.allclose(at[1], profile.shape("WR", 2))
    assert np.allclose(at[2], (profile.shape("WR", 1) + profile.shape("WR", 2)) / 2)
    edge = profile.edges["WR"][2]
    near = profile.shapes_for("WR", np.array([edge - 0.01, edge + 0.01]))
    assert np.abs(near[0] - near[1]).max() < 0.05


def test_every_pair_uses_its_upper_tail_link(profile):
    assert profile.links == "tail"
    assert profile.correlation(True, "RB1", "WR1") == profile.tail["same:RB1-WR1"]
    assert profile.correlation(True, "QB", "RB1") == profile.tail["same:QB-RB1"]
    assert profile.correlation(True, "RB2", "WR1") == profile.tail["same:RB2-WR1"]
    assert profile.correlation(False, "RB1", "WR1") == profile.tail["opp:RB1-WR1"]


def test_links_are_measured_within_each_role():
    """A role that booms more often than others at its position must not look linked to
    everyone. Here both of a team's backs have the same kind of projection, and the lead back
    alone has a much bigger day in four games of ten, on his own. Ranked among all backs he
    would land in the upper tail about twice as often as he should, and so would seem to boom
    together with players he has nothing to do with; ranked among lead backs he does not."""
    rng = np.random.default_rng(3)
    rows = []
    for g in range(2500):
        for team, opp in (("H", "A"), ("A", "H")):
            lead, second = np.sort(rng.uniform(8, 12, 2))[::-1]
            for pos, mean, boom in (("QB", 18.0, 1.0), ("RB", lead, 2.5 if rng.random() < 0.4 else 1.0), ("RB", second, 1.0),
                                    ("WR", 14.0, 1.0), ("DST", 7.0, 1.0)):
                med = mean * np.exp(-0.55 * 0.55 / 2)
                rows.append(dict(game=f"g{g}", team=team, opponent=opp, position=pos, mean=mean * rng.uniform(0.99, 1.01),
                                 floor=med * np.exp(-1.2816 * 0.55), ceiling=med * np.exp(1.2816 * 0.55),
                                 actual=boom * med * np.exp(0.55 * rng.standard_normal())))
    profile = fit_profile(pd.DataFrame(rows), min_games=300)
    for pair in ("opp:QB-RB1", "same:QB-RB1", "opp:RB1-WR1", "opp:RB1-RB1", "same:RB1-RB2"):
        assert abs(profile.tail[pair]) < 0.1, pair
