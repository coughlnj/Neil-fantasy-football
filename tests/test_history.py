"""The walk-forward test's building blocks: DraftKings scoring of real games, the scoring
rules for simulated ranges, and matching names to player IDs."""
import numpy as np
import pandas as pd
import pytest

from ffsim.history import defence_games, dk_points
from ffsim.ids import match_players, normalise
from ffsim.walkforward import crps, moneyline_check, normal_scores, pit, roles, score_week


def stats_row(**values):
    columns = ["passing_yards", "passing_tds", "passing_interceptions", "rushing_yards", "rushing_tds", "receptions",
               "receiving_yards", "receiving_tds", "sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost",
               "passing_2pt_conversions", "rushing_2pt_conversions", "receiving_2pt_conversions", "special_teams_tds",
               "fumble_recovery_tds"]
    return pd.DataFrame([{c: values.get(c, 0) for c in columns}])


def test_draftkings_points_from_real_stat_lines():
    qb = stats_row(passing_yards=310, passing_tds=3, passing_interceptions=1, rushing_yards=22, sack_fumbles_lost=1)
    assert dk_points(qb)[0] == pytest.approx(0.04 * 310 + 12 - 1 + 3 + 2.2 - 1)
    wr = stats_row(receptions=9, receiving_yards=104, receiving_tds=1, receiving_2pt_conversions=1, special_teams_tds=1)
    assert dk_points(wr)[0] == pytest.approx(9 + 10.4 + 6 + 3 + 2 + 6)


def test_defence_points_counted_like_the_simulator():
    """Home defence: two sacks, an interception returned for a touchdown, a punt return
    touchdown; away scored 10, so 3 count against the defence after the pick-six rule."""
    plays = pd.DataFrame([
        dict(game_id="G", season_type="REG", kind="dropback", down=1, posteam="A", defteam="H", sack=1, interception=0,
             fumble_lost=0, touchdown=0, td_team=None, safety=0),
        dict(game_id="G", season_type="REG", kind="dropback", down=2, posteam="A", defteam="H", sack=1, interception=0,
             fumble_lost=0, touchdown=0, td_team=None, safety=0),
        dict(game_id="G", season_type="REG", kind="dropback", down=3, posteam="A", defteam="H", sack=0, interception=1,
             fumble_lost=0, touchdown=1, td_team="H", safety=0),
        dict(game_id="G", season_type="REG", kind="punt", down=4, posteam="A", defteam="H", sack=0, interception=0,
             fumble_lost=0, touchdown=1, td_team="H", safety=0),
    ])
    schedule = pd.DataFrame([
        dict(season=2025, week=3, t=202503, game_id="G", team="H", opponent="A", points=24, opp_points=10, implied=24, opp_implied=20),
        dict(season=2025, week=3, t=202503, game_id="G", team="A", opponent="H", points=10, opp_points=24, implied=20, opp_implied=24),
    ])
    out = defence_games(plays, schedule).set_index("team")["dk_points"]
    # 2 sacks + 2 for the interception + 6 + 6 for the two touchdowns + 7-13 points allowed (4)
    assert out["H"] == pytest.approx(2 + 2 + 12 + 4)
    # The away defence allowed 24, of which 7 were the pick-six against its own offence: 17 allowed.
    assert out["A"] == pytest.approx(1)


def test_crps_and_pit_on_a_known_distribution():
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((1, 200000))
    # The CRPS of a standard normal at its centre is 2 * pdf(0) - 1 / sqrt(pi) = 0.2337.
    assert crps(samples, np.array([0.0]))[0] == pytest.approx(0.2337, abs=0.003)
    assert crps(samples, np.array([2.0]))[0] > crps(samples, np.array([0.0]))[0]
    assert pit(samples, np.array([0.0]))[0] == pytest.approx(0.5, abs=0.01)
    z = normal_scores(rng.random((3, 4000)))
    assert z.mean() == pytest.approx(0, abs=1e-9) and z.std() == pytest.approx(1, abs=0.02)


def toy_slate():
    rows = []
    for team, opp in (("H", "A"), ("A", "H")):
        for pos, mean in (("QB", 20), ("WR", 14), ("WR", 9), ("TE", 7), ("RB", 12), ("DST", 6)):
            rows.append(dict(name=f"{team}{pos}{mean}", position=pos, team=team, opponent=opp, mean=mean,
                             gsis_id=f"{team}{pos}{mean}", game="A v H"))
    return pd.DataFrame(rows)


def test_roles_and_weekly_scoring():
    slate = toy_slate()
    assert list(roles(slate)[:6]) == ["QB", "WR1", "WR2", "TE1", "RB1", "DST"]
    rng = np.random.default_rng(1)
    shared = rng.standard_normal(4000)
    scores = np.vstack([slate["mean"].to_numpy()[i] + (3 * shared if slate["position"][i] in ("QB", "WR") else 0)
                        + rng.standard_normal(4000) for i in range(len(slate))])
    actual = slate["mean"].astype(float).copy()
    actual.iloc[3] = np.nan          # one player did not play
    players, pairs, stacks = score_week(slate, actual, scores, "default", 2025, 3)
    assert len(players) == 11 and "H" in set(players["team"])
    assert np.allclose(players["sim_mean"], scores[actual.notna().to_numpy()].mean(axis=1))
    qb_wr = pairs[(pairs["pair"] == "QB-WR1")]["sim_corr"]
    assert len(qb_wr) == 2 and (qb_wr > 0.8).all()          # built to move together
    assert pairs[pairs["pair"] == "QB-TE1"]["team"].tolist() == ["A"]   # H's tight end did not play
    assert set(stacks["stack"]) >= {"QB+WR1+WR2", "QB+WR1+oWR1"}
    assert stacks["pit"].between(0, 1).all()


def test_names_match_player_ids():
    assert normalise("Kenneth Walker III") == "kenneth walker"
    assert normalise("Ja'Marr Chase") == "jamarr chase" and normalise("D.J. Moore") == "dj moore"
    roster = pd.DataFrame([
        dict(gsis_id="1", full_name="Kenneth Walker", football_name="Kenneth", last_name="Walker", team="SEA", position="RB"),
        dict(gsis_id="2", full_name="Zonovan Knight", football_name="Bam", last_name="Knight", team="ARI", position="RB"),
        dict(gsis_id="3", full_name="Josh Downs", football_name="Josh", last_name="Downs", team="KC", position="WR"),
        dict(gsis_id="4", full_name="Mike Williams", football_name="Mike", last_name="Williams", team="NYJ", position="WR"),
        dict(gsis_id="5", full_name="Garrett Williams", football_name="Garrett", last_name="Williams", team="NYJ", position="WR"),
        dict(gsis_id="6", full_name="Puka Nacua", football_name="Puka", last_name="Nacua", team="LA", position="WR"),
    ])
    slate = pd.DataFrame([
        dict(name="Kenneth Walker III", position="RB", team="SEA"),
        dict(name="Bam Knight", position="RB", team="ARI"),        # goes by a nickname
        dict(name="Josh Downs", position="WR", team="IND"),        # listed with his old team
        dict(name="M. Williams", position="WR", team="NYJ"),       # two Williamses: no guess
        dict(name="Puka Nacua", position="WR", team="LAR"),        # team spelled differently
        dict(name="Jets", position="DST", team="NYJ"),
    ])
    m = match_players(slate, roster)
    assert m["gsis_id"].tolist()[:3] == ["1", "2", "3"] and m["gsis_id"][4] == "6"
    assert pd.isna(m["gsis_id"][3]) and m["matched_by"][3] == "no match"
    assert m["matched_by"][2] == "name, other team" and m["matched_by"][5] == "defence"


def test_moneyline_check_by_the_moneylines_chance():
    """Two even games (one won at home, one tied) and two with the home side a big favourite."""
    games = pd.DataFrame({"ml_home_win": [0.45, 0.55, 0.8, 0.8], "sim_home_win": [0.5, 0.5, 0.9, 0.7],
                          "home_score": [24, 17, 30, 10], "away_score": [20, 17, 3, 13],
                          "spread_line": [-1.0, 1.0, 9.0, 9.0], "total_line": [44.0, 40.0, 46.0, 46.0],
                          "sim_home_pts": [22.0, 20.5, 28.0, 27.0], "sim_away_pts": [22.0, 19.5, 19.0, 18.0]})
    table = moneyline_check(games)
    assert table.loc["all", "games"] == 4
    assert table.loc["all", "home won"] == pytest.approx((1 + 0.5 + 1 + 0) / 4)
    assert table.loc["all", "simulated"] == pytest.approx(0.65)
    assert table.loc["all", "sim home pts over line"] == pytest.approx(((22 - 21.5) + (20.5 - 20.5) + 0.5 + -0.5) / 4)
    assert table.loc["all", "brier, simulated"] == pytest.approx(((0.5 - 1) ** 2 + 0 + (0.9 - 1) ** 2 + 0.7 ** 2) / 4)
    assert table["games"].iloc[:-1].sum() == 4
