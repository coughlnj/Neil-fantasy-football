"""Phase 8's measure (scrimmage/together.py): team-games from an event log, and the tables."""
import numpy as np
import pandas as pd

from scrimmage import together as TG

GAMES = pd.DataFrame({"game": ["2025_03_BBB_AAA", "2021_05_CCC_DDD"], "season": [2025, 2021], "week": [3, 5],
                      "home_team": ["AAA", "DDD"], "away_team": ["BBB", "CCC"], "spread_line": [3.0, -7.0],
                      "total_line": [45.0, 41.0]})


def _event(game, home_off, event, qtr=1, yards=0.0, complete=0, **kw):
    row = {"game": game, "home_off": home_off, "event": event, "qtr": qtr, "yards": yards, "complete": complete,
           "interception": 0, "first_down": 0, "touchdown": 0, "def_td": 0, "safety": 0, "fg_made": 0, "xp_good": 0,
           "two_pt_good": 0}
    row.update(kw)
    return row


def _sim_log():
    g = "2025_03_BBB_AAA#0"
    rows = [
        _event(g, 1, "kickoff"),
        # the home side: a catch whose own yards (12) differ from where the next snap is (17, a flag after it)
        _event(g, 1, "pass", yards=17, own_yards=12, complete=1, first_down=1, receiver="p1"),
        _event(g, 1, "pass", yards=0, own_yards=0, complete=0, receiver="p2"),
        _event(g, 1, "pass", yards=0, own_yards=0, complete=0),            # thrown away: no receiver
        _event(g, 1, "sack", yards=-7, own_yards=-7),
        _event(g, 1, "run", qtr=2, yards=5, own_yards=5),
        _event(g, 1, "pass", qtr=2, yards=30, own_yards=30, complete=1, touchdown=1, receiver="p1"),
        _event(g, 1, "extra_point", qtr=2, xp_good=1),
        # the away side
        _event(g, 0, "run", qtr=3, yards=4, own_yards=4),
        _event(g, 0, "pass", qtr=3, yards=8, own_yards=8, complete=1, receiver="p9"),
        _event(g, 0, "pass", qtr=4, yards=0, own_yards=0, interception=1, receiver="p9"),
        _event(g, 0, "field_goal", qtr=5, fg_made=1),
        _event(g, 0, "run", qtr=5, yards=3, own_yards=3),                  # an overtime play
    ]
    return pd.DataFrame(rows)


def test_team_games_counts_a_teams_passing_plays_and_points():
    tg = TG.team_games(_sim_log(), GAMES).set_index("team")
    home, away = tg.loc["AAA"], tg.loc["BBB"]
    assert (home["base"], home["season"], home["week"], home["opp"], home["home"]) == ("2025_03_BBB_AAA", 2025, 3,
                                                                                       "BBB", 1)
    assert home["implied"] == 24.0 and home["opp_implied"] == 21.0
    assert (home["attempts"], home["targets"], home["completions"], home["dropbacks"], home["sacks"]) == (4, 3, 2, 5, 1)
    assert home["pass_yards"] == 42.0                     # own yards: 12 + 30, the flag's 5 left out
    assert home["pass_sq"] == 12.0 ** 2 + 30.0 ** 2
    assert home["yards_a_pass"] == 42.0 / 4
    assert (home["plays"], home["plays_all"], home["first_downs"]) == (6, 6, 1)
    assert home["points"] == 7.0 and home["opp_points"] == 3.0
    assert away["points"] == 3.0 and away["opp_points"] == 7.0
    assert (away["attempts"], away["interceptions"], away["pass_yards"]) == (2, 1, 8.0)
    assert (away["plays"], away["plays_all"]) == (3, 4)        # the overtime run counts only in all
    assert away["opp_dropbacks"] == 5 and home["opp_dropbacks"] == 2
    assert home["overtime"] and away["overtime"]


def test_team_games_reads_real_logs_by_their_own_columns():
    log = _sim_log().drop(columns=["own_yards", "receiver"])
    log["game"] = "2025_03_BBB_AAA"
    log["target"] = [0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]
    tg = TG.team_games(log, GAMES).set_index("team")
    assert tg.loc["AAA", "pass_yards"] == 47.0            # a real game's yards are the play's own
    assert tg.loc["AAA", "targets"] == 3 and tg.loc["BBB", "targets"] == 2


def test_team_games_leaves_out_games_without_a_line():
    log = _sim_log()
    other = log.assign(game="2099_01_XXX_YYY#0")
    tg = TG.team_games(pd.concat([log, other], ignore_index=True), GAMES)
    assert set(tg["base"]) == {"2025_03_BBB_AAA"}


def _passing_frame(swing: float, seed: int, teams: int = 32, games: int = 17) -> pd.DataFrame:
    """Team-games whose yards a pass swing from game to game by `swing` (sd) about each team's
    own level, with each game's passes drawn around it."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(teams):
        level = rng.normal(6.5, 0.6)
        for _ in range(games):
            n = int(rng.integers(28, 42))
            mean = level + swing * rng.standard_normal()
            caught = rng.random(n) < 0.65
            yards = np.where(caught, rng.exponential(mean / 0.65, n), 0.0)
            rows.append({"team": f"T{t}", "season": 2025, "attempts": n, "pass_yards": yards.sum(),
                         "pass_sq": (yards ** 2).sum(), "completions": caught.sum(), "interceptions": 0,
                         "dropbacks": n + 2, "sacks": 2, "targets": n, "base": f"g{t}-{len(rows)}"})
    return pd.DataFrame(rows)


def test_passing_table_finds_the_swing_beyond_chance():
    swung, steady = _passing_frame(1.0, 1), _passing_frame(0.0, 2)
    table = TG.passing_table(swung, [steady, _passing_frame(0.0, 3)], boot=50)
    beyond = table.loc[("yards a pass", "sd beyond chance")]
    assert 0.8 < beyond["real"] < 1.2                    # the swing drawn: 1.0
    assert beyond["sim"] < 0.35                            # none drawn: what's left is noise
    assert beyond["real se"] > 0 and np.isfinite(beyond["sim se"])
    within = table.loc[("yards a pass", "sd within a team's season"), "real"]
    chance = table.loc[("yards a pass", "of which chance"), "real"]
    assert np.isclose(within ** 2 - chance ** 2, beyond["real"] ** 2)
    # completions were drawn at one rate throughout: their spread is chance's
    assert table.loc[("completion rate", "sd beyond chance"), "real"] < 0.03
    assert np.isclose(table.loc[("attempts", "a game"), "real"], swung["attempts"].mean())


def test_compare_gives_standard_errors_from_resamples_and_seeds():
    real = pd.DataFrame({"x": np.arange(100.0), "base": np.arange(100) // 2})
    sims = [pd.DataFrame({"x": np.arange(100.0) + k}) for k in range(3)]

    def figures(frame, w):
        return pd.Series({"mean": TG._mean(frame["x"], w)})

    table = TG.compare(real, sims, figures, "base", boot=100)
    assert table.loc["mean", "real"] == 49.5 and 1.5 < table.loc["mean", "real se"] < 4.5
    assert table.loc["mean", "sim"] == 50.5 and np.isclose(table.loc["mean", "sim se"], 1 / np.sqrt(3))
    assert np.isnan(TG.compare(real, sims[:1], figures, "base", boot=10).loc["mean", "sim se"])


def _two_sided(n: int, seed: int, link: float) -> pd.DataFrame:
    """Team-games of n games, home and away, whose two teams' plays go together by `link`."""
    rng = np.random.default_rng(seed)
    common, own = rng.standard_normal(n), rng.standard_normal((2, n))
    plays = 62 + 5 * (np.sqrt(abs(link)) * common * np.array([[1], [np.sign(link)]]) + np.sqrt(1 - abs(link)) * own)
    rows = []
    for side in (1, 0):
        rows.append(pd.DataFrame({"game": [f"g{i}#0" for i in range(n)], "base": [f"g{i}" for i in range(n)],
                                  "season": np.where(np.arange(n) % 2 == 0, 2022, 2025), "home": side,
                                  "plays": plays[1 - side], "plays_all": plays[1 - side],
                                  "first_downs": plays[1 - side] / 3, "points": 20.0,
                                  "overtime": np.arange(n) % 10 == 0}))
    return pd.concat(rows, ignore_index=True)


def test_plays_table_reads_how_the_two_teams_go_together():
    real = _two_sided(600, 1, -0.5)
    table = TG.plays_table(real, [_two_sided(600, 2, 0.0), _two_sided(600, 3, 0.0)], boot=50)
    corr = table.loc[("all", "the two teams' plays (correlation)")]
    assert -0.6 < corr["real"] < -0.4 and abs(corr["sim"]) < 0.1
    assert np.isclose(table.loc[("all", "overtime (%)"), "real"], 10.0)
    assert 61 < table.loc[("2025-26", "rush and pass plays a team, regulation"), "real"] < 63
    # one team's less the other's, and the game's total, as the games' own figures have them
    home, away = (real.loc[real["home"] == s, "plays_all"].to_numpy() for s in (1, 0))
    assert np.isclose(table.loc[("all", "one team's less the other's: sd"), "real"], np.std(home - away))
    assert np.isclose(table.loc[("all", "a game, overtime included: sd"), "real"], np.std(home + away))
    # the two going apart spread the difference more than the total: 2 sd² (1 ∓ r)
    assert np.std(home - away) > 1.4 * np.std(home + away)
    early = real["season"] < 2025
    assert np.isclose(table.loc[("2021-24", "a game, regulation"), "real"], 2 * real.loc[early, "plays"].mean())


def _roles(tg: pd.DataFrame, rng) -> pd.DataFrame:
    rows = []
    for r in tg.itertuples():
        rows.append({"game": r.game, "team": r.team, "role": "QB", "dk": 0.5 * r.dropbacks + rng.normal(0, 1)})
        rows.append({"game": r.game, "team": r.team, "role": "DST", "dk": 10.0 - 0.2 * r.opp_points})
    return pd.DataFrame(rows)


def _games_with_lines(n: int, seed: int, over_low: float) -> pd.DataFrame:
    """Team-games with implied points from 13 to 34, scoring their line, except those implied at
    16 or fewer, which score `over_low` over it."""
    rng = np.random.default_rng(seed)
    implied = rng.uniform(13, 34, (2, n))
    pts = implied + np.where(implied <= 16, over_low, 0.0) + rng.normal(0, 1, (2, n))
    drop = rng.normal(38, 6, (2, n))
    rows = []
    for side, i in ((1, 0), (0, 1)):
        rows.append(pd.DataFrame({"game": [f"g{k}#0" for k in range(n)], "base": [f"g{k}" for k in range(n)],
                                  "team": [f"t{k}{side}" for k in range(n)],
                                  "opp": [f"t{k}{1 - side}" for k in range(n)],
                                  "home": side, "implied": implied[i], "points": pts[i], "opp_points": pts[1 - i],
                                  "dropbacks": drop[i], "opp_dropbacks": drop[1 - i], "yards_a_pass": 6.5}))
    return pd.concat(rows, ignore_index=True)


def test_line_and_links_tables_read_bands_facing_defences_and_links():
    rng = np.random.default_rng(0)
    real, sim = _games_with_lines(400, 1, 0.0), _games_with_lines(400, 2, 1.5)
    real_roles, sim_roles = _roles(real, rng), _roles(sim, rng)
    lines = TG.line_table(real_roles, real, [sim_roles], [sim], boot=30)
    low = lines.loc[("16 or fewer", "points over the line")]
    assert abs(low["real"]) < 0.4 and 1.1 < low["sim"] < 1.9
    assert abs(lines.loc[("22-25", "points over the line"), "sim"]) < 0.4
    facing = lines.loc[("16 or fewer", "the defence facing them: points")]
    implied = lines.loc[("16 or fewer", "implied"), "real"]
    assert np.isclose(facing["real"], 10 - 0.2 * implied, atol=0.3)    # the defence's points: 10 − 0.2 × allowed
    assert lines.loc[("16 or fewer", "points over the line"), "real team-games"] == ((real["implied"] <= 16).sum())
    links = TG.links_table(real_roles, real, [sim_roles], [sim], boot=30)
    assert links.loc[("QB", "own dropbacks"), "real"] > 0.9
    assert abs(links.loc[("QB", "other side's dropbacks"), "real"]) < 0.15
    assert links.loc[("DST", "other side's points"), "real"] < -0.99


def test_quarterback_table_reads_both_tails():
    real = pd.DataFrame({"game": [f"g{i}" for i in range(1000)], "role": "QB", "dk": np.arange(1000) / 25.0})
    sim = real.assign(game=real["game"] + "#0", dk=real["dk"] / 2)
    table = TG.quarterback_table(real, [sim], boot=20)
    assert np.isclose(table.loc["under 5 points (%)", "real"], 12.5)
    assert np.isclose(table.loc["30 or more (%)", "real"], 25.0) and table.loc["30 or more (%)", "sim"] == 0.0
    assert np.isclose(table.loc["90th percentile", "real"], 35.96, atol=0.05)


def test_pool_seeds_names_each_seeds_games_apart():
    a = pd.DataFrame({"game": ["g1#0", "g1#1"], "dk": [1.0, 2.0]})
    pooled = TG.pool_seeds([a, a.assign(dk=[3.0, 4.0])])
    assert list(pooled["game"]) == ["g1#0@0", "g1#1@0", "g1#0@1", "g1#1@1"]
    assert TG.pool_seeds([a]) is a
    assert pooled["game"].str.split("#").str[0].eq("g1").all()     # each still names its real game first
