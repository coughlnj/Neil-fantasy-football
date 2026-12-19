"""The walk-forward test's building blocks: DraftKings scoring of real games, the scoring
rules for simulated ranges, and matching names to player IDs."""
import numpy as np
import pandas as pd
import pytest

from ffsim.history import defence_games, dk_points
from ffsim.ids import match_players, normalise
from ffsim.pbp.slate import attach_ids
from ffsim.walkforward import (crps, moneyline_check, normal_scores, pit, projection_files, quantile_score,
                               real_slate, report, roles, score_week)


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
    # A game not yet played has a line but no score, and its defences have no points (not the
    # -4 of allowing 35 or more).
    later = pd.DataFrame([
        dict(season=2025, week=4, t=202504, game_id="U", team="H", opponent="A", points=np.nan, opp_points=np.nan,
             implied=24, opp_implied=20),
        dict(season=2025, week=4, t=202504, game_id="U", team="A", opponent="H", points=np.nan, opp_points=np.nan,
             implied=20, opp_implied=24),
    ])
    both = defence_games(plays, pd.concat([schedule, later], ignore_index=True))
    assert list(both["game_id"]) == ["G", "G"] and both.set_index("team")["dk_points"].equals(out)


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


def test_each_players_percentiles_kept_and_scored(tmp_path):
    rng = np.random.default_rng(4)
    y = rng.standard_normal(200000)
    grid = np.linspace(1.8, 2.9, 23)
    # The quantile score is lowest at the true 99th percentile, 2.3263 for a standard normal.
    best = grid[np.argmin([quantile_score(q, y, 0.99).mean() for q in grid])]
    assert best == pytest.approx(2.3263, abs=0.06)
    # A real score above the 99th costs 0.99 a point, one below it 0.01.
    assert np.allclose(quantile_score([2.0, 2.0], [3.0, 1.0], 0.99), [0.99, 0.01])

    slate = toy_slate()
    scores = slate["mean"].to_numpy(float)[:, None] + 4 * rng.standard_normal((len(slate), 3000))
    actual = slate["mean"].astype(float) + 5.0
    actual.iloc[3] = np.nan
    players, pairs, stacks = score_week(slate, actual, scores, "default", 2026, 14)
    played = actual.notna().to_numpy()
    assert np.allclose(players["q99"], np.quantile(scores[played], 0.99, axis=1))
    assert np.allclose(players["q10"], np.quantile(scores[played], 0.10, axis=1))
    assert set(players["game"]) == {"A v H"}
    for name, frame in (("players", players), ("pairs", pairs), ("stacks", stacks)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    overall = report(str(tmp_path))["overall"]
    assert overall.loc["default", "quantile score q99"] == pytest.approx(
        quantile_score(players["q99"], players["actual"], 0.99).mean())
    # A run from before the percentiles were kept still reports, without their scores.
    players.drop(columns=["q10", "q50", "q90", "q99"]).to_csv(tmp_path / "players.csv", index=False)
    assert "quantile score q99" not in report(str(tmp_path))["overall"]


def test_a_real_slates_other_quarterbacks_are_not_its_qb():
    backup = dict(name="HQB1", position="QB", team="H", opponent="A", mean=1.0, gsis_id="HQB1", game="A v H")
    slate = pd.concat([toy_slate(), pd.DataFrame([backup])], ignore_index=True)
    role = pd.Series(roles(slate), index=slate["gsis_id"])
    assert role["HQB20"] == "QB" and role["HQB1"] == "QB2" and role["AQB20"] == "QB"


def test_projection_files_by_week(tmp_path):
    pd.DataFrame({"season": 2026, "week": [10, 10, 11, 18], "game_type": ["REG", "REG", "REG", "WC"],
                  "gameday": ["2026-11-12", "2026-11-15", "2026-11-22", "2027-01-09"]}).to_csv(tmp_path / "games.csv")
    folder = tmp_path / "projections"
    folder.mkdir()
    for name in ("2026-11-15_v1.csv", "2026-11-15_v2.csv", "2026-11-22_v1.csv", "2026-11-29_v1.csv",
                 "2027-01-09_v1.csv", "notes.csv"):
        (folder / name).write_text("x\n")
    files = projection_files(str(folder), str(tmp_path / "games.csv"))
    assert files == {(2026, 10): str(folder / "2026-11-15_v2.csv"), (2026, 11): str(folder / "2026-11-22_v1.csv")}


def test_a_real_slate_matched_on_its_weeks_roster(tmp_path):
    pd.DataFrame([dict(season=2026, week=w, team=t, position="WR", full_name="Al Moves", gsis_id="00-1", status="ACT")
                  for w, t in ((9, "NYJ"), (10, "BUF"), (11, "MIA"))]
                 + [dict(season=2026, week=10, team="LA", position="QB", full_name="Ben Arm", gsis_id="00-2",
                         status="ACT"),
                    dict(season=2026, week=11, team="MIA", position="TE", full_name="Cy New", gsis_id="00-3",
                         status="ACT")]).to_csv(tmp_path / "roster_weekly_2026.csv", index=False)
    pd.DataFrame({"Player": ["Al Moves", "Ben Arm", "Rams"], "DK Pos": ["WR", "QB", "DST"], "Team": ["BUF", "LA", "LA"],
                  "Opp": ["@NYJ", "SEA", "SEA"], "DK Salary": ["$5,000", "$6,000", "$3,000"],
                  "DK Proj": [12.0, 18.0, 7.0]}).to_csv(tmp_path / "proj.csv", index=False)
    players = pd.DataFrame({"name": ["Al Moves", "Cy New"], "position": ["WR", "TE"], "team": ["NYJ", "MIA"]})
    assert attach_ids(players, 2026, str(tmp_path))["gsis_id"].tolist() == ["00-1", "00-3"]     # the latest roster
    week10 = attach_ids(players, 2026, str(tmp_path), week=10)["gsis_id"]                       # signed in week 11
    assert week10[0] == "00-1" and pd.isna(week10[1])

    class Played:                    # what History.points gives for the week
        def points(self, t):
            assert t == 202610
            return pd.Series({"00-1": 21.5, "LA_DST": 4.0})

    slate, actual = real_slate(str(tmp_path / "proj.csv"), Played(), 2026, 10, str(tmp_path))
    ids = dict(zip(slate["name"], slate["gsis_id"]))
    assert ids == {"Al Moves": "00-1", "Ben Arm": "00-2", "Rams": "LA_DST"}
    assert dict(zip(slate["gsis_id"], actual)) == pytest.approx({"00-1": 21.5, "00-2": np.nan, "LA_DST": 4.0},
                                                                nan_ok=True)
    assert set(slate["team"]) == {"BUF", "LAR"}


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
