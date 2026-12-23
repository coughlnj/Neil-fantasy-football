import csv
import io
import json
import numpy as np
import pandas as pd
import pytest

from ffsim.candidates import build_candidates, search_candidates
from ffsim.contest import Contest, generated_payouts, load_contest, tail_payouts
from ffsim.draftkings import check_lineup, read_lineups, attach_dk, normalise_name, read_dk_entries, write_upload
from ffsim import live
from ffsim.field import LineupSampler, field_report, sample_field, sample_field_by_group, target_ownership
from ffsim.projections import diff_projections, load_projections
from ffsim.roi import (adjust_roi, describe_lineups, evaluate, lineup_scores, pick_portfolio,
                       pick_portfolio_for_growth, portfolio_summary)
from ffsim.sample import sample_slate
from ffsim.settings import load_settings
from ffsim.standings import read_standings, showdown_report, standings_report
from ffsim.simulate import load_simulation, save_simulation, simulate_slate


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def players(tmp_path_factory):
    path = tmp_path_factory.mktemp("slate") / "projections.csv"
    sample_slate(games=10, seed=3).to_csv(path, index=False)
    return load_projections(str(path))


@pytest.fixture(scope="module")
def sim(players, settings):
    return simulate_slate(players, settings, 20000, seed=1)


@pytest.fixture(scope="module")
def field(players, settings):
    return sample_field(players, settings, 8000, seed=1)


def check_legal(lineups, players, settings, min_salary):
    pos = players["position"].to_numpy()[lineups]
    assert all(len(set(row)) == 9 for row in lineups)
    assert ((pos == "QB").sum(axis=1) == 1).all() and ((pos == "DST").sum(axis=1) == 1).all()
    assert ((pos == "RB").sum(axis=1) >= 2).all() and ((pos == "WR").sum(axis=1) >= 3).all()
    assert ((pos == "TE").sum(axis=1) >= 1).all()
    salary = players["salary"].to_numpy()[lineups].sum(axis=1)
    assert (salary <= settings["site"]["salary_cap"]).all() and (salary >= min_salary).all()


def test_loader_accepts_other_column_names(tmp_path):
    path = tmp_path / "p.csv"
    pd.DataFrame(
        {"Player": ["A", "B"], "Pos": ["QB", "DEF"], "Team": ["x", "y"], "Opp": ["@y", "x"],
         "Salary": ["$6,000", "3000"], "Proj": [20, 7], "Own%": ["12%", "8%"]}
    ).to_csv(path, index=False)
    df = load_projections(str(path))
    assert list(df["position"]) == ["QB", "DST"] and list(df["salary"]) == [6000, 3000]
    assert df["game"].nunique() == 1 and df["ownership"].tolist() == [12, 8]


def test_loader_reads_provider_columns_and_picks_ownership(tmp_path, settings):
    path = tmp_path / "p.csv"
    pd.DataFrame(
        {"Player": ["A", "B", "C"], "DK Pos": ["QB", "WR", "TE"], "Team": ["LA", "LA", "ARI"],
         "Opp": ["@ARI", "@ARI", "LA"], "DK Salary": ["$6,000", "$5,000", "$3,000"], "DK Proj": [20, 12, 8],
         "Small Field": ["10%", "30%", "50%"], "Large Field": ["12%", "20%", "40%"],
         "DK Floor": [10, 4, 2], "DK Ceiling": [31, 22, 15], "id": [1, 2, 3]}
    ).to_csv(path, index=False)
    df = load_projections(str(path)).set_index("name")
    assert df.loc["A", ["team", "opponent", "ownership", "floor", "ceiling", "dk_id"]].tolist() == ["LAR", "ARI", 12, 10, 31, "1"]
    small = load_projections(str(path), ownership_column="Small Field").set_index("name")
    assert small["ownership"].to_dict() == {"A": 10, "B": 30, "C": 50}
    with pytest.raises(ValueError, match="Medium"):
        load_projections(str(path), ownership_column="Medium")
    # A fixed flex split rescales ownership within each position.
    fixed = load_settings()
    fixed["field"]["flex_split"] = {"RB": 0.4, "WR": 0.5, "TE": 0.1}
    slate = sample_slate(games=4, seed=1)
    pos = slate["position"].to_numpy()
    own = target_ownership(slate, fixed)
    assert own[pos == "TE"].sum() == pytest.approx(1.1) and own[pos == "WR"].sum() == pytest.approx(3.5)


def test_loader_names_the_missing_column(tmp_path):
    path = tmp_path / "p.csv"
    pd.DataFrame({"name": ["A"], "position": ["QB"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="team"):
        load_projections(str(path))


def test_simulation_reproduces_projections(players, sim, settings):
    scores, _ = sim
    mean = players["mean"].to_numpy()
    width = (players["ceiling"] - players["floor"]).to_numpy()
    assert np.abs(scores.mean(axis=1) - mean).max() < 0.3
    assert (np.abs(np.percentile(scores, 10, axis=1) - players["floor"]) < 0.05 * width + 0.3).all()
    assert (np.abs(np.percentile(scores, 90, axis=1) - players["ceiling"]) < 0.05 * width + 0.3).all()
    non_dst = (players["position"] != "DST").to_numpy()
    assert scores[non_dst].min() >= 0


def test_missing_floor_and_ceiling_still_simulate(players, settings):
    bare = players.assign(floor=np.nan, ceiling=np.nan)
    scores, fit = simulate_slate(bare, settings, 5000, seed=1)
    assert fit["used_fallback"].all()
    assert np.abs(scores.mean(axis=1) - bare["mean"]).max() < 0.5


def test_game_correlations(players, sim):
    scores, _ = sim
    row = {n: i for i, n in enumerate(players["name"])}
    corr = lambda a, b: np.corrcoef(scores[row[a]], scores[row[b]])[0, 1]
    assert corr("H01 QB1", "H01 WR1") > 0.25
    assert corr("H01 QB1", "A01 QB1") > 0.1
    assert corr("H01 QB1", "A01 DST") < -0.2
    assert 0.0 < corr("H01 RB1", "H01 DST") < 0.12      # a small link, as measured in real games
    assert corr("H01 QB1", "H01 DST") < -0.05            # a QB and his own defence move slightly apart
    assert corr("H01 DST", "A01 DST") < -0.08
    assert abs(corr("H01 QB1", "H02 WR1")) < 0.03


def test_rushing_quarterback_is_tied_less_to_his_receivers(players, settings):
    rusher = players.assign(rush_share=np.where(players["name"] == "H01 QB1", 0.45, np.nan))
    scores, _ = simulate_slate(rusher, settings, 20000, seed=1)
    row = {n: i for i, n in enumerate(players["name"])}
    corr = lambda a, b: np.corrcoef(scores[row[a]], scores[row[b]])[0, 1]
    assert corr("H01 QB1", "H01 WR1") < corr("H02 QB1", "H02 WR1") - 0.08
    assert corr("H01 QB1", "H01 WR1") > 0.1


def test_simulation_round_trip(tmp_path, players, sim):
    path = str(tmp_path / "s.npz")
    save_simulation(path, players, sim[0][:, :50])
    loaded, scores = load_simulation(path)
    assert list(loaded["name"]) == list(players["name"]) and scores.shape == (len(players), 50)


def test_generated_payouts():
    payouts = generated_payouts(20, 10000, rake=0.15, pct_paid=0.2)
    assert len(payouts) == 2000 and payouts.sum() == pytest.approx(170000)
    assert (np.diff(payouts) <= 1e-9).all() and payouts[-1] >= 20


def test_payouts_add_up_to_the_prize_pool():
    contest = Contest("t", 10, 1001, np.array([500.0, 300, 200, 100, 100]))
    for field_size in (99, 1000, 5000):
        above = np.arange(field_size + 1)
        prizes = contest.expected_payout(above, np.zeros_like(above), field_size)
        assert prizes.mean() == pytest.approx(contest.prize_pool / 1000)
    exact = contest.expected_payout(np.array([0, 1, 5]), np.array([0, 0, 0]), 1000)
    assert exact == pytest.approx([500, 300, 0], abs=1)
    # Two lineups tied for first share first and second prize.
    assert contest.expected_payout(np.array([0]), np.array([1]), 1000)[0] == pytest.approx(400, abs=1)


def test_sample_contests_load():
    for name in ("typical_gpp", "sample_small_gpp", "flea_flicker"):
        contest = load_contest(f"contests/{name}.json")
        assert 0.1 < contest.rake < 0.2


def test_flea_flicker_table():
    contest = load_contest("contests/flea_flicker.json")
    assert contest.entries == 118850 and len(contest.payouts) == 25250
    assert contest.payouts[:10].tolist() == [100000, 40000, 20000, 10000, 7500, 5000, 2500, 2500, 1500, 1500]
    assert contest.prize_pool == pytest.approx(500000)
    assert (np.diff(contest.payouts) <= 0).all() and contest.payouts[-1] == 8
    assert contest.payouts[10] == 1000 and contest.payouts[13499] == 10 and contest.payouts[13500] == 8


def test_tail_fills_in_missing_places():
    tail = tail_payouts(11, to=1000, total=30000, start=500, min_prize=8)
    assert len(tail) == 990 and tail.sum() == pytest.approx(30000)
    assert tail[0] == pytest.approx(500, rel=0.01) and tail[-1] == pytest.approx(8, abs=0.1)


def test_field_is_legal_and_matches_targets(players, settings, field):
    field, realised = field
    check_legal(field, players, settings, settings["field"]["min_salary"])
    # The made-up slate has an $8,400 running back projected at 57.5% owned, which no
    # field can fully reach (missed by 12-14 points); on real slates the largest miss is 1-2.
    assert np.abs(realised - target_ownership(players, settings)).max() < 0.15
    assert np.abs(realised - target_ownership(players, settings)).mean() < 0.0065      # game pairing pulls slightly against ownership on this made-up slate; on real slates the mean gap is 0.1-0.2 points
    assert realised.sum() == pytest.approx(9)
    report = field_report(field, players, settings).set_index("measure")["value"]
    assert report[["QB with no pass catcher", "QB with exactly 1 pass catcher", "QB with 2 or more pass catchers"]].sum() == pytest.approx(100, abs=0.2)
    assert report[["Flex is a RB", "Flex is a WR", "Flex is a TE"]].sum() == pytest.approx(100, abs=0.2)
    # Stacking is not set in advance; with the fitted weights it lands in the range real
    # contests show (no pass catcher 11-13%, two or more 33-45%, bring-back 33-46% of stacks).
    assert 5 < report["QB with no pass catcher"] < 25
    assert 25 < report["QB with 2 or more pass catchers"] < 55
    assert 20 < report["Stacks that add an opposing pass catcher"] < 55
    assert report["Median salary used"] >= 49700 and report["Defense facing its own QB"] < 5
    assert 100 < report["Average salary left unspent"] < 180


def test_field_stacks_follow_the_slate(players, settings, field):
    """Nobody is told how often to double-stack: when a quarterback's second receiver
    becomes more popular, the field doubles that quarterback up more often. Three of his
    pass catchers together stays rare, as in real contests."""
    lineups, _ = field
    pos, team = players["position"].to_numpy(), players["team"].to_numpy()

    def mates(sample):
        lp, lt = pos[sample], team[sample]
        q_team = lt[lp == "QB"]
        return q_team, (np.isin(lp, ["WR", "TE"]) & (lt == q_team[:, None])).sum(axis=1)

    assert (mates(lineups)[1] >= 3).mean() < 0.06
    quick = {**settings["field"], **QUICK_FIELD}
    qb = players.index[pos == "QB"][players["ownership"][pos == "QB"].argmax()]
    t = team[qb]
    receivers = players[(pos == "WR") & (team == t)].sort_values("ownership", ascending=False)
    second = receivers.index[1]

    def double_rate(slate):
        sample, _ = sample_field(slate, {**settings, "field": quick}, 6000, seed=4)
        q_team, m = mates(sample)
        stacked = (q_team == t) & (m >= 1)
        return (m[stacked] >= 2).mean()

    before = double_rate(players)
    after = double_rate(players.assign(ownership=players["ownership"].where(players.index != second, 30.0)))
    assert after > before + 0.08
    # The stacking weights act through the same draw: without them stacks become rare.
    flat = {**quick, "stacking": {"first_teammate": 1.0, "more_teammates": 1.0, "opponent": 1.0}}
    loose, _ = sample_field(players, {**settings, "field": flat}, 3000, seed=2)
    assert (mates(loose)[1] == 0).mean() > (mates(lineups)[1] == 0).mean() + 0.2


def test_best_of_selection_raises_lineup_quality(players, settings):
    sampler = LineupSampler(players, settings)
    own = target_ownership(players, settings)
    logw = np.where(own > 0, np.log(np.where(own > 0, own, 1.0)), -np.inf)
    value = players["mean"].to_numpy(float)
    rng = np.random.default_rng(0)
    tilted = sampler.salary_tilt(logw, rng)
    total = lambda best_of: value[sampler.sample(tilted, 1500, rng, best_of=best_of, value=value)].sum(axis=1).mean()
    plain, some, lots = total(1), total(2.5), total(12)
    assert plain < some - 1 < lots - 2
    picked = sampler.sample(tilted, 400, rng, best_of=12, value=value)
    check_legal(picked, players, settings, settings["field"]["min_salary"])


def test_field_groups_differ_in_quality_and_duplicate_more(players, settings):
    lineups, realised, group = sample_field_by_group(players, settings, 8000, seed=1)
    names = [g["name"] for g in settings["field"]["groups"]]
    assert list(dict.fromkeys(n.split(",")[0] for n in names)) == ["single entry", "2-19 entries", "20-149 entries",
                                                                   "150 entries"]
    style = np.array([n.split(", ")[1] if ", " in n else "own" for n in names])
    assert set(style) == {"own", "sharp", "optimizer"}
    shares = np.bincount(group, minlength=len(names)) / len(group)
    assert shares == pytest.approx([g["share"] for g in settings["field"]["groups"]], abs=0.01)
    total = players["mean"].to_numpy(float)[lineups].sum(axis=1)
    optimizer = np.isin(group, np.flatnonzero(style == "optimizer"))
    sharp = np.isin(group, np.flatnonzero(style == "sharp"))
    single, big = group == names.index("single entry"), group == names.index("150 entries")
    # Optimizer-style lineups sit higher and cluster tightly; single-entry players build the loosest lineups,
    # and those of them who build like 150-entry players build higher.
    assert total[optimizer].mean() > total[~optimizer].mean() + 5
    assert total[optimizer].std() < total[~optimizer].std()
    assert total[single].mean() < total[sharp].mean() and total[single].mean() < total[big].mean()
    uniform = load_settings()
    uniform["field"]["groups"] = None
    flat, _, labels = sample_field_by_group(players, uniform, 3000, seed=1)
    assert set(labels) == {0}
    assert players["mean"].to_numpy(float)[flat].sum(axis=1).std() < total.std()


def test_kinds_lean_toward_value_and_their_own_taste(players, settings):
    """Each kind of entrant leans from the field's ownership: toward points per $1,000
    (value_lean), and along a taste for some players over others (random_lean) that each field
    draws anew. Each lineup's value lean can also spread around its group's (value_spread).
    Without leans the field is drawn as before, draw for draw."""
    from ffsim.field import value_gap

    quick = {**settings["field"], **QUICK_FIELD}
    big = next(g for g in settings["field"]["groups"] if g["name"] == "150 entries")
    stacking, pairing = big["stacking"], big["pairing"]
    target = target_ownership(players, settings)
    gap, mean = value_gap(players, target), players["mean"].to_numpy(float)
    keep = target >= 0.01

    def field(a, b, seed=5, keys=True):
        groups = []
        for name, (value_lean, random_lean, *spread) in (("single entry", a), ("150 entries", b)):
            group = {"name": name, "share": 0.5, "sharpness": 1.0, "best_of": 1.0, "stacking": stacking,
                     "pairing": pairing}
            if keys:
                group.update(value_lean=value_lean, random_lean=random_lean, value_spread=(spread or [0.0])[0])
            groups.append(group)
        lineups, _, labels = sample_field_by_group(players, {**settings, "field": {**quick, "groups": groups}}, 6000,
                                                   seed=seed)
        return lineups, labels

    def first_kind(lineups, labels):
        """Group 0's lean from the field's ownership, its lineups' projection over group 1's."""
        def share(x):
            return np.bincount(x.ravel(), minlength=len(players)) / len(x)

        lean = np.log((share(lineups[labels == 0]) + 0.002) / (share(lineups) + 0.002))[keep]
        proj = mean[lineups].sum(axis=1)
        return lean, proj[labels == 0].mean() - proj[labels == 1].mean()

    def spreads(lineups, labels):
        """Group 0's spread of lineup projections over group 1's."""
        proj = mean[lineups].sum(axis=1)
        return proj[labels == 0].std() / proj[labels == 1].std()

    plain_field = field((0, 0), (0, 0))
    plain, plain_gap = first_kind(*plain_field)
    assert np.array_equal(plain_field[0], field((0, 0), (0, 0), keys=False)[0])
    assert plain.std() < 0.15 and abs(plain_gap) < 1.0 and spreads(*plain_field) < 1.06
    assert spreads(*field((0, 0, 2.0), (0, 0))) > 1.1         # about 1.2
    value, value_gap_ = first_kind(*field((1.5, 0), (-1.5, 0)))
    assert value_gap_ > 3.0                                   # about 4.7 points
    assert np.corrcoef(value, gap[keep])[0, 1] > 0.3          # about 0.46
    taste, _ = first_kind(*field((0, 0.6), (0, -0.6)))
    again, _ = first_kind(*field((0, 0.6), (0, -0.6), seed=6))
    assert taste.std() > 0.35 and again.std() > 0.35          # about 0.5 to 0.6
    assert abs(np.corrcoef(taste, gap[keep])[0, 1]) < 0.25
    assert np.corrcoef(taste, again)[0, 1] < 0.5              # each field draws its own taste


def test_field_built_once_and_rebuilt_when_inputs_change(players, settings):
    from ffsim import field as field_module
    from ffsim.field import _sample_field_by_group, sample_field_scenarios

    # The cache is what is tested here, so the fields get a quick calibration:
    # a full one takes about two minutes per field, and this test builds nine.
    quick = {**settings, "field": {**settings["field"], **QUICK_FIELD}}
    field_module._FIELD_CACHE.clear()
    first, _ = sample_field(players, quick, 2000, seed=3)
    assert len(field_module._FIELD_CACHE) == 1
    first[:] = 0                                  # callers get copies, so the stored field is untouched
    again, _ = sample_field(players, quick, 2000, seed=3)
    assert len(field_module._FIELD_CACHE) == 1
    assert np.array_equal(again, _sample_field_by_group(players, quick, 2000, seed=3)[0])
    moved = players.assign(ownership=players["ownership"] * 1.01)
    sample_field(moved, quick, 2000, seed=3)
    sample_field(players, quick, 2000, seed=4)
    # One setting changed, on copies: the fixture's settings stay as they are.
    pairing = {**quick["field"]["pairing"], "player_facing_dst": 0.5}
    other = {**quick, "field": {**quick["field"], "pairing": pairing}}
    sample_field(players, other, 2000, seed=3)
    assert len(field_module._FIELD_CACHE) == 4    # ownership, seed and settings each force a new field
    versions = sample_field_scenarios(players, quick, 2000, seed=3)
    assert len(versions) == settings["field"]["ownership_scenarios"]
    assert not any(np.array_equal(versions[0], v) for v in versions[1:])   # the ownership versions differ


def test_field_survives_ownership_it_cannot_match(players, settings):
    greedy = players.assign(ownership=np.where(players["salary"] > 7000, 60.0, 1.0))
    field, _ = sample_field(greedy, settings, 500, seed=1)
    check_legal(field, players, settings, settings["field"]["min_salary"])


def test_candidates_are_legal_stacked_and_distinct(players, sim, settings):
    lineups = build_candidates(players, sim[0][:, -40:], settings, 40, seed=1)
    check_legal(lineups, players, settings, settings["candidates"]["min_salary"])
    assert len({tuple(l) for l in lineups}) == len(lineups) > 20
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))
    for lineup in lineups:
        qb = lineup[pos[lineup] == "QB"][0]
        mates = [i for i in lineup if team[i] == team[qb] and pos[i] in ("WR", "TE")]
        dst = lineup[pos[lineup] == "DST"][0]
        assert mates and opp[dst] != team[qb]
    described = describe_lineups(lineups, players, np.full(len(players), 0.1))
    assert described["QB"].str.contains("QB1").all() and described["DST"].str.contains("DST").all()


def test_field_lineups_lose_the_rake(players, sim, field):
    """Lineups drawn like the field should, on average, earn back prizes minus rake."""
    field = field[0]
    contest = Contest("t", 20, 20000, generated_payouts(20, 20000))
    results = evaluate(field[:1500], field[1500:], sim[0], contest)
    assert results["roi_pct"].mean() == pytest.approx(-100 * contest.rake, abs=6)
    assert results["cash_pct"].mean() == pytest.approx(22, abs=1.5)
    assert results["top1_pct"].mean() == pytest.approx(1, abs=0.15)
    adjusted = adjust_roi(results)
    assert adjusted.mean() == pytest.approx(results["roi_pct"].mean(), abs=1e-6)
    assert adjusted.std() < results["roi_pct"].std()


def test_adjusted_roi_without_spread_beyond_the_noise():
    """When the raw ROIs spread no more than their noise, each lineup gets the finish rates'
    prediction, including one that never cashed (no noise at all), not 0/0."""
    rng = np.random.default_rng(3)
    rates = pd.DataFrame({"top01_pct": rng.uniform(0, 0.2, 30), "top1_pct": rng.uniform(0, 2, 30),
                          "cash_pct": rng.uniform(5, 30, 30)})
    roi = -100 + 40 * rates["top1_pct"] + 2 * rates["cash_pct"] + rng.normal(0, 1, 30)
    results = rates.assign(roi_pct=roi, roi_se_pct=50.0)
    results.loc[0, ["top01_pct", "top1_pct", "cash_pct", "roi_pct", "roi_se_pct"]] = [0, 0, 0, -100, 0]
    adjusted = adjust_roi(results)
    assert np.isfinite(adjusted).all()
    columns = results[["top01_pct", "top1_pct", "cash_pct"]].to_numpy().T
    x = np.column_stack([np.ones(30)] + [(c - c.mean()) / c.std() for c in columns])
    assert np.allclose(adjusted, x @ np.linalg.lstsq(x, results["roi_pct"], rcond=None)[0])


def test_duplicated_lineup_splits_its_prize(sim, field):
    pool = np.unique(field[0], axis=0)[:51]
    best = lineup_scores(pool, sim[0][:, :500]).mean(axis=1).argmax()
    mine, others = pool[best : best + 1], np.delete(pool, best, axis=0)
    contest = Contest("t", 10, 51, np.array([500.0]))
    solo = evaluate(mine, others, sim[0], contest)
    shared = evaluate(mine, np.vstack([others[1:], mine]), sim[0], contest)
    assert solo["win_pct"][0] > 2 and solo["expected_dupes"][0] == 0
    assert shared["expected_dupes"][0] == pytest.approx(1, abs=0.03)
    assert shared["roi_pct"][0] + 100 == pytest.approx((solo["roi_pct"][0] + 100) / 2, rel=0.1)


def test_wide_search_finds_better_lineups_than_it_started_with(players, sim, settings, field):
    contest = Contest("t", 20, 20000, generated_payouts(20, 20000))
    build, grade = sim[0][:, -4000:], sim[0][:, :6000]
    only_optimizer = search_candidates(players, build, field[0], contest, settings, 30, 0, 0, seed=1)
    found = search_candidates(players, build, field[0], contest, settings, 30, 6000, 200, seed=1)
    check_legal(found, players, settings, settings["candidates"]["min_salary"])
    assert len(only_optimizer) <= 30 < len(found) <= 230
    assert len(np.unique(found, axis=0)) == len(found)
    results, payouts = evaluate(found, field[0], grade, contest, keep_payouts=True)
    assert payouts.shape == (len(found), 6000)
    assert payouts.mean(axis=1) / 20 - 1 == pytest.approx(results["roi_pct"] / 100, abs=1e-4)
    # Graded on slates the search never saw, the field as a whole loses the rake.
    assert results["roi_pct"].mean() > -100 * contest.rake


def test_growth_portfolio_spreads_across_outcomes():
    # A and B win in the same slates; C wins in different ones and is slightly worse.
    payouts = np.zeros((3, 100), dtype=np.float32)
    payouts[0, :10] = 1000
    payouts[1, :10] = 990
    payouts[2, 50:60] = 900
    lineups = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    roi = 100 * (payouts.mean(axis=1) / 10 - 1)
    pick = lambda bankroll: sorted(pick_portfolio_for_growth(lineups, payouts, roi, 10, 2, bankroll, 1.0, 9))
    assert pick(200) == [0, 2]
    assert pick(10_000_000) == [0, 1]
    together = portfolio_summary(payouts[[0, 1]], roi[[0, 1]], 10)
    spread = portfolio_summary(payouts[[0, 2]], roi[[0, 2]], 10)
    assert spread["profit_chance_pct"] == 20 and together["profit_chance_pct"] == 10


def test_growth_portfolio_respects_limits():
    rng = np.random.default_rng(0)
    lineups = np.array([rng.choice(30, 9, replace=False) for _ in range(200)])
    payouts = rng.exponential(5, size=(200, 300)).astype(np.float32)
    roi = 100 * (payouts.mean(axis=1) / 5 - 1)
    chosen = pick_portfolio_for_growth(lineups, payouts, roi, 5, 20, 2000, 0.5, 6)
    assert len(set(chosen)) == len(chosen) <= 20
    assert np.bincount(lineups[chosen].ravel()).max() <= 10
    assert all(len(np.intersect1d(lineups[a], lineups[b])) <= 6 for a in chosen for b in chosen if a != b)


def test_one_player_can_have_his_own_exposure_limit():
    rng = np.random.default_rng(0)
    lineups = np.array([np.r_[0, rng.choice(np.arange(1, 40), 8, replace=False)] for _ in range(300)])   # player 0 in all
    payouts = rng.exponential(5, size=(300, 200)).astype(np.float32)
    roi = 100 * (payouts.mean(axis=1) / 5 - 1)
    for pick in (lambda **kw: pick_portfolio(lineups, roi, 20, 0.5, 8, **kw),
                 lambda **kw: pick_portfolio_for_growth(lineups, payouts, roi, 5, 20, 2000, 0.5, 8, **kw)):
        assert len(pick()) == 10                                    # capped at half by the shared player
        freed = pick(overrides={0: 1.0})
        assert len(freed) == 20 and np.bincount(lineups[freed][:, 1:].ravel()).max() <= 10
        assert len(pick(overrides={0: 0.25})) == 5


def test_portfolio_respects_limits():
    lineups = np.array([[0, 1, 2], [0, 1, 3], [0, 4, 5], [6, 7, 8], [0, 7, 9]])
    roi = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    chosen = pick_portfolio(lineups, roi, n=3, max_exposure=0.67, max_overlap=1)
    assert chosen.tolist() == [0, 2, 3]


def test_diff_reports_movers(players):
    new = players.copy()
    new.loc[new["name"] == "H01 WR1", "mean"] += 3
    new = new[new["name"] != "H02 TE1"]
    moved = diff_projections(players, new, min_change=0.5)
    assert moved.iloc[0]["status"] in ("changed", "removed")
    assert set(moved["name"]) == {"H01 WR1", "H02 TE1"}
    assert moved.set_index("name").loc["H01 WR1", "change"] == pytest.approx(3)


DK_EXPORT = """Entry ID,Contest Name,Contest ID,Entry Fee,QB,RB,RB,WR,WR,WR,TE,FLEX,DST,,Instructions
101,Big Contest [$1 to 1st],900,$5,,,,,,,,,,,1. Column A lists entries
102,Big Contest [$1 to 1st],900,$5,,,,,,,,,,,
103,Other,901,$1,,,,,,,,,,,Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame
,,,,,,,,,,,,,,RB,Kenneth Walker III (11),Kenneth Walker III,11,RB/FLEX,9200,KC@ATL 11/15/2026 01:00PM ET,KC,26.4
,,,,,,,,,,,,,,WR,Amon-Ra St. Brown (12),Amon-Ra St. Brown,12,WR/FLEX,8000,KC@ATL 11/15/2026 01:00PM ET,ATL,20
,,,,,,,,,,,,,,DST,Jaguars  (13),Jaguars ,13,DST,4000,JAX@TEN 11/15/2026 01:00PM ET,JAX,9
,,,,,,,,,,,,,,DST,Titans  (14),Titans ,14,DST,2000,JAX@TEN 11/15/2026 01:00PM ET,TEN,6
"""


def test_reads_draftkings_export(tmp_path):
    path = tmp_path / "DKEntries.csv"
    path.write_text(DK_EXPORT)
    entries, slate = read_dk_entries(str(path))
    assert entries["entry_id"].tolist() == ["101", "102", "103"]
    assert slate["dk_id"].tolist() == ["11", "12", "13", "14"]
    assert slate.loc[0, ["team", "opponent", "salary"]].tolist() == ["KC", "ATL", 9200]
    assert slate.loc[3, ["name", "team", "opponent"]].tolist() == ["Titans", "TEN", "JAX"]


def test_projections_match_the_draftkings_slate(tmp_path):
    dk = tmp_path / "DKEntries.csv"
    dk.write_text(DK_EXPORT)
    projections = tmp_path / "p.csv"
    pd.DataFrame(
        {"Player": ["Kenneth Walker", "Amon Ra St Brown", "Jacksonville DST", "Titans", "Not Playing"],
         "Pos": ["RB", "WR", "DEF", "DST", "WR"], "Team": ["KC", "ATL", "JAC", "", "XX"],
         "Proj": [20, 15, 8, 6, 9]}
    ).to_csv(projections, index=False)
    notes = []
    players = load_projections(str(projections), read_dk_entries(str(dk))[1], log=notes.append)
    assert sorted(players["dk_id"]) == ["11", "12", "13", "14"]
    assert players.set_index("dk_id").loc["13", ["team", "opponent", "salary"]].tolist() == ["JAX", "TEN", 4000]
    assert players["game"].nunique() == 2 and "Not Playing" in notes[1]
    assert normalise_name("Amon-Ra St. Brown Jr.") == "amon ra st brown"


def test_upload_file_has_one_lineup_per_entry(tmp_path):
    dk = tmp_path / "DKEntries.csv"
    dk.write_text(DK_EXPORT)
    entries, _ = read_dk_entries(str(dk))
    out = tmp_path / "upload.csv"
    filled = write_upload(str(out), entries[entries["contest_id"] == "900"], [list("abcdefghi"), list("jklmnopqr"), list("stuvwxyz!")])
    written = pd.read_csv(out, dtype=str)
    assert filled == 2 and written["Entry ID"].tolist() == ["101", "102"]
    assert written.columns.tolist()[4:] == ["QB", "RB", "RB.1", "WR", "WR.1", "WR.2", "TE", "FLEX", "DST"]
    assert written.iloc[1, 4:].tolist() == list("jklmnopqr")


STANDINGS = """Rank,EntryId,EntryName,TimeRemaining,Points,Lineup,,Player,Roster Position,%Drafted,FPTS
1,1,ann (1/2),0,200.5,DST Bears  FLEX Tom Tight QB Quinn Back RB Ron One RB Rex Two TE Ted End WR Will A WR Wes B WR Walt C,,Quinn Back,QB,75.00%,30
2,2,ann (2/2),0,180,DST Bears  FLEX Tom Tight QB Quinn Back RB Ron One RB Rex Two TE Ted End WR Will A WR Wes B WR Walt C,,Ted End,TE,100.00%,12
3,3,bob,0,150,DST Lions  FLEX Ray Three QB Quinn Back RB Ron One RB Rex Two TE Ted End WR Will A WR Wes B WR Xavi D,,Tom Tight,FLEX,50.00%,9
4,4,cat,0,120,DST Lions  FLEX Xavi D QB Other Guy RB Ray Three RB Rex Two TE Tom Tight WR Will A WR Wes B WR Walt C,,Will A,WR,100.00%,20
5,5,dan,0,0,,,,
"""


def test_contest_standings_report(tmp_path):
    path = tmp_path / "standings.csv"
    path.write_text(STANDINGS)
    entries, players = read_standings(str(path))
    assert len(entries) == 4 and entries["user_entries"].tolist() == [2, 2, 1, 1]
    assert entries.loc[0, ["QB", "FLEX", "DST"]].tolist() == ["Quinn Back", "Tom Tight", "Bears"]
    assert players.set_index("name").loc["Tom Tight", "position"] == "TE"
    slate = pd.DataFrame(
        {"name": ["Quinn Back", "Will A", "Wes B", "Ted End", "Tom Tight", "Xavi D", "Walt C", "Ron One", "Rex Two",
                  "Bears", "Lions", "Ray Three"],
         "team": ["AAA", "AAA", "BBB", "AAA", "CCC", "BBB", "CCC", "AAA", "CCC", "CCC", "BBB", "DDD"],
         "opponent": ["BBB", "BBB", "AAA", "BBB", "DDD", "AAA", "DDD", "BBB", "DDD", "DDD", "AAA", "CCC"],
         "salary": [7000, 6000, 6000, 4000, 3000, 5000, 5000, 6500, 6000, 3000, 3000, 4500]}
    )
    overall, groups, notes = standings_report(entries, players, slate)
    assert overall["Flex is a TE"] == 50 and overall["Flex is a RB"] == 25
    assert overall["Shares its lineup with another entry"] == 50
    # Quinn Back's lineups all pair him with Will A and Ted End; the fourth QB is unknown.
    assert overall["QB with 2 or more pass catchers"] == 100
    assert overall["Stacks that add an opposing pass catcher"] == 100
    assert overall["QB with his own RB"] == 100 and overall["Defense facing its own QB"] == pytest.approx(33.3)
    assert overall["Median salary used"] == 46500
    assert groups.loc["Share of entries", "1 entry"] == 50 and groups.loc["Average points", "2-19 entries"] == 190.25
    # A slate from another week (salaries over the cap) drops salary and opponent measures.
    overall, _, notes = standings_report(entries, players, slate.assign(salary=slate["salary"] * 2))
    assert "Median salary used" not in overall and "Stacks that add an opposing pass catcher" not in overall
    assert any("does not look like this contest" in n for n in notes)


def test_reads_supplied_lineups_in_several_forms(tmp_path, players, settings, field):
    letters = lambda i: chr(97 + i // 26) + chr(97 + i % 26)  # real names have no digits
    slate = players.assign(
        dk_id=[str(1000 + i) for i in range(len(players))],
        name=[f"Player {letters(i)}son" for i in range(len(players))],
    )
    good = field[0][0].tolist()
    name, ids = slate["name"].to_numpy(), slate["dk_id"].to_numpy()
    upload = tmp_path / "upload.csv"
    upload.write_text(
        "Entry ID,Contest Name,Contest ID,Entry Fee,QB,RB,RB,WR,WR,WR,TE,FLEX,DST\n"
        + "1,C,9,$5," + ",".join(ids[good]) + "\n"
        + "2,C,9,$5," + ",".join(f"{name[i]} ({ids[i]})" for i in good) + "\n"
        + "3,C,9,$5,,,,,,,,,\n"
        + "4,C,9,$5," + ",".join(["Nobody Atall"] + list(ids[good[1:]])) + "\n"
    )
    lineups, problems = read_lineups(str(upload), slate)
    assert [sorted(l) for l in lineups] == [good, good]
    assert len(problems) == 1 and "Nobody Atall" in problems[0] and "row 5" in problems[0]
    plain = tmp_path / "names.csv"
    plain.write_text(",".join(name[good]) + "\n")
    assert sorted(read_lineups(str(plain), slate.drop(columns="dk_id"))[0][0]) == good
    assert check_lineup(good, slate) is None
    qbs = slate.index[slate["position"] == "QB"][:2].tolist()
    assert check_lineup(qbs + good[2:], slate).startswith("positions are")
    assert "over the cap" in check_lineup(good, slate, cap=1000)


SHOWDOWN = """Rank,EntryId,EntryName,TimeRemaining,Points,Lineup,,Player,Roster Position,%Drafted,FPTS
1,1,ann (1/2),0,90,CPT Al Arm FLEX Bo Back FLEX Cy Catch FLEX Di End FLEX Home D  FLEX Ed Kick,,Al Arm,FLEX,25.00%,20
2,2,ann (2/2),0,80,CPT Al Arm FLEX Cy Catch FLEX Bo Back FLEX Di End FLEX Home D  FLEX Ed Kick,,Al Arm,CPT,75.00%,30
3,3,bob,0,70,CPT Bo Back FLEX Al Arm FLEX Cy Catch FLEX Di End FLEX Home D  FLEX Ed Kick,,Bo Back,FLEX,50.00%,10
4,4,cat,0,60,CPT Al Arm FLEX Bo Back FLEX Cy Catch FLEX Fy Far FLEX Gus Go FLEX Ed Kick,,Bo Back,CPT,25.00%,15
5,5,dan,0,0,,,,
"""


def test_captain_mode_standings_report(tmp_path):
    path = tmp_path / "showdown.csv"
    path.write_text(SHOWDOWN)
    entries, players = read_standings(str(path))
    assert entries.attrs["format"] == "showdown" and len(entries) == 4
    assert entries.loc[2, ["CPT", "FLEX1", "FLEX5"]].tolist() == ["Bo Back", "Al Arm", "Ed Kick"]
    arm = players.set_index("name").loc["Al Arm"]
    assert (arm["captain_ownership"], arm["flex_ownership"], arm["ownership"], arm["points"]) == (75, 25, 100, 20)
    slate = pd.DataFrame(
        {"name": ["Al Arm", "Bo Back", "Cy Catch", "Di End", "Home D", "Ed Kick", "Fy Far", "Gus Go"],
         "team": ["HOM", "HOM", "HOM", "AWY", "HOM", "AWY", "AWY", "AWY"],
         "position": ["QB", "RB", "WR", "TE", "DST", "K", "WR", "RB"],
         "salary": [10000, 9000, 8000, 5000, 4000, 4000, 6000, 5000]}
    )
    overall, groups, notes = showdown_report(entries, players, slate)
    # Entries 1 and 2 are the same lineup in a different order; entry 3 has the same six
    # players under a different captain, which is a different lineup.
    assert overall["Shares its lineup with another entry"] == 50
    assert overall["Same six players as another entry (any captain)"] == 75
    assert overall["4 from the captain's team, 2 from the other"] == 75
    assert overall["3 from the captain's team, 3 from the other"] == 25
    assert overall["Captain is a QB"] == 75 and overall["Captain is a RB"] == 25
    assert overall["Average salary left unspent"] == pytest.approx(50000 - (45000 * 2 + 44500 + 47000) / 4)
    assert groups.loc["Share of entries", "2-19 entries"] == 50
    assert "2 times" in notes[0]


def slot_lineup(players, rng, games=None):
    """A lineup in roster-slot order (QB, RB, RB, WR, WR, WR, TE, FLEX, DST)."""
    pool = players if games is None else players[players["game"].isin(games)]
    pick = lambda pos, n: rng.choice(pool.index[pool["position"] == pos], n, replace=False).tolist()
    wr = pick("WR", 4)
    return pick("QB", 1) + pick("RB", 2) + wr[:3] + pick("TE", 1) + wr[3:] + pick("DST", 1)


def test_time_left_in_each_game_is_recovered_from_player_minutes(players):
    rng = np.random.default_rng(0)
    games = sorted(players["game"].unique())
    truth = pd.Series([0.0, 0.0, 0.15, 0.15, 0.4, 1.0, 1.0, 1.0, 1.0, 1.0], index=games)
    lineups = np.array([slot_lineup(players, rng) for _ in range(400)])
    minutes = (60 * players["game"].map(truth).to_numpy()[lineups]).sum(axis=1)
    entries = pd.DataFrame({"minutes_remaining": minutes})
    assert live.game_time_left(entries, lineups, players).to_dict() == pytest.approx(truth.to_dict(), abs=1e-6)


def test_remaining_projection_shrinks_with_time_left(players):
    games = sorted(players["game"].unique())
    left = pd.Series([0.0, 0.25] + [1.0] * 8, index=games)
    rest = live.remaining_projections(players, left)
    done, part, fresh = (players["game"] == g for g in games[:3])
    assert (rest.loc[done, "mean"] == 0).all() and (rest.loc[done, "ceiling"] == 0).all()
    assert rest.loc[part, "mean"].to_numpy() == pytest.approx(players.loc[part, "mean"].to_numpy() / 4)
    spread = lambda df: (df["ceiling"] - df["mean"]).to_numpy()
    assert spread(rest[part]) == pytest.approx(spread(players[part]) / 2)
    cols = ["mean", "floor", "ceiling"]
    assert rest.loc[fresh, cols].to_numpy(float) == pytest.approx(players.loc[fresh, cols].to_numpy(float))


def test_finished_players_keep_their_score(players, settings):
    games = sorted(players["game"].unique())
    left = pd.Series([0.0] * 5 + [1.0] * 5, index=games)
    points = np.arange(len(players), dtype=float)
    scores = live.simulate_finish(players, points, left, settings, 300, seed=1)
    over = players["game"].isin(games[:5]).to_numpy()
    assert (scores[over] == points[over, None]).all()
    star = (~over) & (players["mean"] > 10).to_numpy()
    assert (scores[star].mean(axis=1) > points[star] + 5).all() and scores[star].std(axis=1).min() > 1


def test_swaps_stay_legal_and_find_the_better_player(players, settings):
    rng = np.random.default_rng(1)
    games = sorted(players["game"].unique())
    left = pd.Series([0.0] * 5 + [1.0] * 5, index=games)
    time_left = players["game"].map(left).to_numpy(float)
    slate = players.copy()
    late_wr = slate.index[(slate["position"] == "WR") & slate["game"].isin(games[5:])]
    dud, star = late_wr[0], late_wr[1]
    slate.loc[dud, ["mean", "floor", "ceiling", "salary"]] = [4.0, 1.0, 8.0, 5000]
    slate.loc[star, ["mean", "floor", "ceiling", "salary"]] = [30.0, 20.0, 42.0, 4000]
    mine = np.array(slot_lineup(slate.drop(index=[dud, star]), rng))
    mine[3] = dud  # a weak receiver who has not started, in the first WR slot
    cap = int(slate["salary"].to_numpy()[mine].sum()) + 500
    options = live.swap_options(mine, slate, time_left, cap, min_mean=4.0)
    pos, salary = slate["position"].to_numpy(), slate["salary"].to_numpy()
    assert options and (3, star) in options
    for slot, incoming in options:
        assert time_left[mine[slot]] == 1 and time_left[incoming] == 1 and incoming not in mine
        assert pos[incoming] in live.SLOT_POSITIONS[live.SLOTS[slot]]
        assert salary[incoming] - salary[mine[slot]] <= 500
    field = np.array([slot_lineup(slate.drop(index=[dud, star]), rng) for _ in range(60)])
    scores = live.simulate_finish(slate, np.zeros(len(slate)), left, settings, 600, seed=1)
    contest = Contest("t", 5, 61, np.array([150.0, 60, 30, 20, 10]))
    swapped, table = live.suggest_swaps(mine[None, :], field, scores, slate, time_left, contest, cap, rounds=1)
    assert table.loc[0, ["slot", "out", "in"]].tolist() == ["WR1", dud, star] and bool(table.loc[0, "made"])
    assert swapped[0].tolist() == mine[:3].tolist() + [star] + mine[4:].tolist()


def test_full_late_swap_pays_down_to_pay_up(players, settings):
    rng = np.random.default_rng(1)
    games = sorted(players["game"].unique())
    left = pd.Series([0.0] * 5 + [1.0] * 5, index=games)
    time_left = players["game"].map(left).to_numpy(float)
    slate = players.copy()
    late = lambda position: slate.index[(slate["position"] == position) & slate["game"].isin(games[5:])]
    dud, star = late("WR")[0], late("WR")[1]
    pricey, bargain = late("RB")[0], late("RB")[1]
    slate.loc[dud, ["mean", "floor", "ceiling", "salary"]] = [4.0, 1.0, 8.0, 5000]
    slate.loc[star, ["mean", "floor", "ceiling", "salary"]] = [34.0, 24.0, 46.0, 9000]      # $4,000 more than the dud
    slate.loc[pricey, ["mean", "floor", "ceiling", "salary"]] = [15.0, 7.0, 24.0, 8000]
    slate.loc[bargain, ["mean", "floor", "ceiling", "salary"]] = [15.0, 7.0, 24.0, 3500]    # as good, $4,500 less
    rest = slate.drop(index=[dud, star, pricey, bargain])
    rest = rest[rest["game"].isin(games[:5])]              # everyone else in the lineup has already played
    mine = np.array(slot_lineup(rest, rng))
    mine[3], mine[1] = dud, pricey
    cap = int(slate["salary"].to_numpy()[mine].sum())       # no salary to spare
    field = np.array([slot_lineup(rest, rng) for _ in range(60)])
    so_far = np.where(time_left < 1, slate["mean"].to_numpy(float) * rng.uniform(0.6, 1.4, len(slate)), 0.0)
    scores = live.simulate_finish(slate, so_far, left, settings, 800, seed=1)
    contest = Contest("t", 5, 61, np.array([150.0, 60, 30, 20, 10]))

    single, _ = live.suggest_swaps(mine[None, :], field, scores, slate, time_left, contest, cap, rounds=2)
    assert star not in single[0]                            # one-for-one swaps cannot afford him
    new, table = live.late_swap(mine[None, :], field, scores, slate, time_left, contest, cap, seed=1)
    assert new[0][3] == star and new[0][1] != pricey and slate["salary"].to_numpy()[new[0]].sum() <= cap
    assert len(set(new[0])) == 9 and (new[0][[0, 2, 4, 5, 6, 7, 8]] == mine[[0, 2, 4, 5, 6, 7, 8]]).all()
    assert table["made"].all() and (table["changes"] == 2).all() and table["gain"].iloc[0] > 0
    assert set(zip(table["slot"], table["in"])) >= {("WR1", star)}
    nothing, empty = live.late_swap(mine[None, :], field, scores, slate, np.zeros(len(slate)), contest, cap)
    assert (nothing == mine).all() and empty.empty          # every game under way: nothing to change


def test_hidden_players_are_handled(players, settings):
    rng = np.random.default_rng(3)
    games = sorted(players["game"].unique())
    truth = pd.Series([0.3] * 6 + [1.0] * 4, index=games)
    time_left = players["game"].map(truth).to_numpy(float)
    full = np.array([slot_lineup(players, rng) for _ in range(300)])
    shown = np.where(time_left[full] >= 1.0, -1, full)                 # late-game players are hidden
    minutes = (60 * time_left[full]).sum(axis=1)
    entries = pd.DataFrame({"minutes_remaining": minutes})
    assert live.game_time_left(entries, shown, players).to_dict() == pytest.approx(truth.to_dict(), abs=1e-6)

    weights = players["ownership"].to_numpy(float)
    filled = live.fill_hidden(shown, players, time_left, weights, rng)
    assert (filled >= 0).all() and (filled[shown >= 0] == shown[shown >= 0]).all()
    pos, salary = players["position"].to_numpy(), players["salary"].to_numpy()
    for row, was in zip(filled, shown):
        assert len(set(row)) == 9 and salary[row].sum() <= 50000
        for slot in np.flatnonzero(was < 0):
            assert time_left[row[slot]] == 1 and pos[row[slot]] in live.SLOT_POSITIONS[live.SLOTS[slot]]

    # My own entries: matched to the lineups I uploaded by their visible players.
    mine_full = full[:20]
    matched = live.match_my_lineups(shown[:20], mine_full[rng.permutation(20)])
    visible = shown[:20] >= 0
    assert (matched >= 0).all() and (matched[visible] == shown[:20][visible]).all()
    # Every uploaded lineup is used exactly once (lineups alike in their visible players may trade places).
    assert sorted(map(tuple, matched)) == sorted(map(tuple, mine_full))
    edited = shown[:1].copy()
    edited[0, np.flatnonzero(edited[0] >= 0)[0]] = int(np.setdiff1d(np.flatnonzero(time_left < 1), full[0])[0])
    assert (live.match_my_lineups(edited, mine_full)[0] < 0).any()    # an edited lineup matches nothing


def test_players_missing_from_the_slate_are_added(players):
    entries = pd.DataFrame([dict(zip(live.SLOTS, ["Somebody New", "LOCKED"] + ["LOCKED"] * 7))])
    grown = live.add_unlisted_players(entries, players.assign(dk_id="", kickoff=""))
    assert len(grown) == len(players) + 1 and grown.iloc[-1][["name", "position", "game"]].tolist() == ["Somebody New", "QB", "unlisted"]
    idx = live.lineup_indices(entries, grown)
    assert idx[0, 0] == len(players) and (idx[0, 1:] == -1).all()


def test_weekly_command_runs_every_step(tmp_path):
    from ffsim.cli import main
    from ffsim.sample import sample_slate

    first, second = tmp_path / "wednesday.csv", tmp_path / "thursday.csv"
    slate = sample_slate(4, seed=3)
    slate.to_csv(first, index=False)
    bumped = slate.copy()
    bumped.loc[0, ["mean", "floor", "ceiling"]] += 3.0
    bumped.to_csv(second, index=False)
    mine = tmp_path / "mine.csv"
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "ownership_scenarios": 2}}))
    small = ["--config", str(quick), "--engine", "classic", "--sims", "1500", "--sampled", "3000", "--candidates", "200", "--optimizer-lineups", "30",
             "--finalists", "100", "--portfolio", "10", "--field", "2000", "--contest", "contests/sample_small_gpp.json",
             "--archive", str(tmp_path / "kept"), "--seed", "1"]
    main(["week", str(first), "--out-dir", str(tmp_path / "run1")] + small)
    portfolio = pd.read_csv(tmp_path / "run1" / "classic" / "portfolio.csv")
    count = len(portfolio)
    assert 3 <= count <= 10
    portfolio[["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]].to_csv(mine, index=False)

    main(["week", str(second), "--out-dir", str(tmp_path / "run2"), "--my-lineups", str(mine)] + small)
    kept = sorted(p.name for p in (tmp_path / "kept").iterdir())
    assert len(kept) == 2 and kept[0].endswith("_v1.csv") and kept[1].endswith("_v2.csv")
    summary = (tmp_path / "run2" / "summary.txt").read_text()
    assert "1 players' projections moved" in summary and f"Your lineups in mine.csv: {count} graded" in summary
    assert "On fresh slates: expected ROI" in summary and "on the same fresh slates" in summary
    assert (tmp_path / "run2" / "classic" / "graded_portfolio_fresh.csv").exists()
    assert "Calibration:" in (tmp_path / "run2" / "run_log.txt").read_text()
    main(["week", str(second), "--out-dir", str(tmp_path / "run3")] + small)       # the same file again is not kept twice
    assert len(list((tmp_path / "kept").iterdir())) == 2


def test_sets_graded_together_meet_one_field(tmp_path, players, sim, settings):
    """Two sets that share ten lineups, graded together on two simulators' slates: a lineup
    in both sets gets one grade on each simulator, a set graded alone gets the grades it
    gets beside the other (only the adjusted ROI's fit is shared), and simulators with the
    same players share one opponent field."""
    from ffsim.draftkings import LINEUP_SLOTS
    from ffsim.grading import SLOT_COLUMNS, compare_sets, grade_lineups, portfolio_lineups, rank_set

    scores, _ = sim
    settings = {**settings, "field": {**settings["field"], **QUICK_FIELD, "ownership_scenarios": 2}}
    contest = load_contest("contests/sample_small_gpp.json")
    slate = players.assign(dk_id=[str(70000 + i) for i in range(len(players))])
    lineups, realised = sample_field(slate, settings, 30, seed=11)
    sets = {"first": str(tmp_path / "first.csv"), "second": str(tmp_path / "second.csv")}
    describe_lineups(lineups[:20], slate, realised).to_csv(sets["first"], index=False)
    describe_lineups(lineups[10:], slate, realised).to_csv(sets["second"], index=False)
    sims = {"one": str(tmp_path / "one.npz"), "two": str(tmp_path / "two.npz")}
    save_simulation(sims["one"], slate, scores[:, :800])
    save_simulation(sims["two"], slate, scores[:, 800:1600])
    quiet = {"log": lambda message: None}
    result = compare_sets(sets, sims, contest, settings, 1200, seed=5, **quiet)

    grades = ["roi_pct", "adj_roi_pct", "top1_pct", "cash_pct", "expected_dupes", "total_ownership_pct"]
    for one_sim in sims:
        first, second = result.graded[("first", one_sim)], result.graded[("second", one_sim)]
        assert len(first) == len(second) == 20
        both = first.iloc[10:].reset_index(drop=True), second.iloc[:10].reset_index(drop=True)
        pd.testing.assert_frame_equal(both[0][SLOT_COLUMNS + grades], both[1][SLOT_COLUMNS + grades])
        for name in sets:
            mean = result.graded[(name, one_sim)]["adj_roi_pct"].mean()
            assert result.table.loc[name, one_sim] == pytest.approx(mean)
    for name in sets:
        assert result.table.loc[name, "average"] == pytest.approx(result.table.loc[name, ["one", "two"]].mean())
        # Same players on both simulators, so one field: the same realised ownership on both.
        ownership = [result.graded[(name, one_sim)]["total_ownership_pct"] for one_sim in sims]
        assert ownership[0].equals(ownership[1])
    assert result.table.index.tolist() == ["first", "second"]
    assert result.table.columns.tolist() == ["one", "two", "average"]
    assert not np.allclose(result.graded[("first", "one")]["roi_pct"], result.graded[("first", "two")]["roi_pct"])

    first = portfolio_lineups(sets["first"], slate)
    alone = grade_lineups(first, slate, scores[:, :800], contest, settings, 1200, seed=5, **quiet)
    assert alone.factor == result.factors["one"]
    for column in ("roi_pct", "top1_pct", "cash_pct", "expected_dupes"):
        assert np.allclose(alone.table[column], result.graded[("first", "one")][column], rtol=0, atol=1e-9)

    ranked = rank_set(result, "second")
    grade_columns = ["adj_roi_one", "adj_roi_two", "avg_adj_roi", "portfolio_row", "QB_name"]
    assert ranked.columns.tolist() == LINEUP_SLOTS + grade_columns
    assert len(ranked) == 20 and ranked["avg_adj_roi"].is_monotonic_decreasing
    assert sorted(ranked["portfolio_row"]) == list(range(1, 21))
    position = slate.set_index("dk_id")["position"]
    ids = ranked.iloc[:, :9].to_numpy()
    held = position.loc[ids.ravel()].to_numpy().reshape(ids.shape)
    assert (held[:, 0] == "QB").all() and (held[:, 1:3] == "RB").all() and (held[:, 3:6] == "WR").all()
    assert (held[:, 6] == "TE").all() and np.isin(held[:, 7], ["RB", "WR", "TE"]).all() and (held[:, 8] == "DST").all()
    own = result.lineup_grades("second")
    picked = portfolio_lineups(sets["second"], slate)
    for j, row in ranked.iterrows():
        k = row["portfolio_row"] - 1
        assert set(ids[j]) == set(slate["dk_id"].to_numpy()[picked[k]])
        assert row["avg_adj_roi"] == pytest.approx(own["average"].iloc[k], abs=0.006)
        assert row["QB_name"] == result.graded[("second", "one")]["QB"].iloc[k]


HELD_EXPORT = """Entry ID,Contest Name,Contest ID,Entry Fee,QB,RB,RB,WR,WR,WR,TE,FLEX,DST,,Instructions
101,"Big Contest [$1 to 1st, 150 max]",900,$5,,,,,,,,,,,1. Column A lists entries
102,"Big Contest [$1 to 1st, 150 max]",900,$5,Q (1),R (2),R (3),W (4),W (5),W (6),T (7),F (8),D (9),,
103,"Big Contest [$1 to 1st, 150 max]",900,$5,,,,,,,,,,,
201,Other,901,$1,,,,,,,,,,,Position,Name + ID,Name,ID,Roster Position,Salary,Game Info,TeamAbbrev,AvgPointsPerGame
202,Other,901,$1,,,,,,,,,,,RB,Ken Walker (11),Ken Walker,11,RB/FLEX,9200,KC@ATL 11/15/2026 01:00PM ET,KC,26.4
203,Other,901,$1,,,,,,,,,,,
"""


def test_open_entries_are_filled_best_first(tmp_path):
    """Every contest's open entries get the best lineups first; an entry that already holds a
    lineup is left out of the file, so uploading it leaves that entry as it is."""
    from ffsim.draftkings import fill_open_entries

    export, out = tmp_path / "DKEntries.csv", tmp_path / "upload.csv"
    export.write_text(HELD_EXPORT)
    lineups = [[f"{letter}{slot}" for slot in range(9)] for letter in "abcde"]
    big = "Big Contest [$1 to 1st, 150 max]"
    report = fill_open_entries(str(export), lineups[:2], str(out))
    written = pd.read_csv(out, dtype=str)
    assert written.columns.tolist() == ["Entry ID", "Contest Name", "Contest ID", "Entry Fee",
                                        "QB", "RB", "RB.1", "WR", "WR.1", "WR.2", "TE", "FLEX", "DST"]
    assert written["Entry ID"].tolist() == ["101", "103", "201", "202"]         # 102 is held; 203 gets no lineup
    assert [row[4:].tolist() for _, row in written.iterrows()] == [lineups[0], lineups[1], lineups[0], lineups[1]]
    assert written.iloc[0, :4].tolist() == ["101", big, "900", "$5"]
    assert report == [{"contest": big, "contest_id": "900", "entries": 3, "open": 2, "filled": 2},
                      {"contest": "Other", "contest_id": "901", "entries": 3, "open": 3, "filled": 2}]
    report = fill_open_entries(str(export), lineups, str(out))
    written = pd.read_csv(out, dtype=str)
    assert written["Entry ID"].tolist() == ["101", "103", "201", "202", "203"]
    assert written.iloc[4, 4:].tolist() == lineups[2] and [row["filled"] for row in report] == [2, 3]


def dk_export(slate: pd.DataFrame, entries: list[list[str]]) -> str:
    """A DraftKings entries export for a sample slate with DraftKings IDs: the entries (ID,
    contest name, contest ID, fee, then nine players or none for an open entry), then the
    slate's players, as DraftKings lays them out."""
    from ffsim.draftkings import LINEUP_SLOTS

    rows = [["Entry ID", "Contest Name", "Contest ID", "Entry Fee"] + LINEUP_SLOTS + ["", "Instructions"]]
    rows += [entry + [""] * (13 - len(entry)) for entry in entries]
    header = ["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary", "Game Info", "TeamAbbrev",
              "AvgPointsPerGame"]
    rows.append([""] * 14 + header)
    for p in slate.itertuples():
        roster = p.position + "/FLEX" if p.position in ("RB", "WR", "TE") else p.position
        game = "@".join(sorted([p.team, p.opponent])) + " 11/15/2026 01:00PM ET"
        player = [p.position, f"{p.name} ({p.dk_id})", p.name, p.dk_id, roster, str(p.salary), game, p.team,
                  f"{p.mean:g}"]
        rows.append([""] * 14 + player)
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    return text.getvalue()


def test_weekly_run_grades_both_sets_against_one_field(tmp_path):
    """With both simulators, the weekly run grades both portfolios on each simulator's fresh
    slates against one opponent field (the one its other gradings meet too), reports the
    table, ranks the better set and fills every open entry in the export with it."""
    from ffsim.cli import main
    from ffsim.grading import SLOT_COLUMNS

    slate = sample_slate(4, seed=3)
    slate["dk_id"] = [str(50000 + i) for i in range(len(slate))]
    projections, export, out = tmp_path / "projections.csv", tmp_path / "DKEntries.csv", tmp_path / "week"
    slate.to_csv(projections, index=False)
    mine = [f"{name} ({dk_id})" for name, dk_id in zip(slate["name"][:9], slate["dk_id"][:9])]
    big, small = ["Big Contest", "900", "$10"], ["Small Contest", "901", "$1"]
    export.write_text(dk_export(slate, [["101"] + big, ["102"] + big + mine, ["103"] + big, ["104"] + big,
                                        ["201"] + small, ["202"] + small]))
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "ownership_scenarios": 2}}))
    main(["week", str(projections), "--entries", str(export), "--contest-id", "900", "--out-dir", str(out),
          "--archive", "", "--config", str(quick), "--engine", "both", "--sims", "1500", "--sampled", "3000",
          "--candidates", "200", "--optimizer-lineups", "30", "--finalists", "100", "--portfolio", "8",
          "--field", "2000", "--contest", "contests/sample_small_gpp.json", "--seed", "1"])

    summary = (out / "summary.txt").read_text()
    assert "Every set graded on every simulator's fresh slates against one opponent field (seed 2001)" in summary
    table = pd.read_csv(out / "same_field" / "comparison.csv", index_col="set")
    assert table.index.tolist() == ["default set", "hybrid set"]
    assert table.columns.tolist() == ["default simulator", "hybrid simulator", "average"]
    # Every figure is rounded to two decimals: the two columns' mean and the average can each be 0.005 out.
    assert np.allclose(table["average"], table.iloc[:, :2].mean(axis=1), atol=0.011)
    assert sum(line.lstrip().startswith(("default set", "hybrid set")) for line in summary.splitlines()) == 2
    sets = {"classic": "default", "hybrid": "hybrid"}
    for engine, label in sets.items():
        # Each set's own fresh grading met the same field as the comparison: the same grade.
        own = pd.read_csv(out / engine / "graded_portfolio_fresh.csv")
        together = pd.read_csv(out / "same_field" / f"{engine}_set_on_{engine}_fresh.csv")
        assert own[SLOT_COLUMNS].equals(together[SLOT_COLUMNS])
        for column in ("roi_pct", "top1_pct", "cash_pct"):
            assert np.allclose(own[column], together[column], rtol=0, atol=1e-9)
        for other, other_label in sets.items():
            graded = pd.read_csv(out / "same_field" / f"{engine}_set_on_{other}_fresh.csv")
            assert len(graded) == len(own)
            mean = graded["adj_roi_pct"].mean()
            assert table.loc[f"{label} set", f"{other_label} simulator"] == pytest.approx(mean, abs=0.006)

    best = {"default set": "classic", "hybrid set": "hybrid"}[table["average"].idxmax()]
    assert f"Better on average: the {table['average'].idxmax()}" in summary
    portfolio = pd.read_csv(out / best / "portfolio.csv")
    ranked = pd.read_csv(out / "ranked_set.csv", dtype=str)
    assert len(ranked) == len(portfolio) >= 3
    assert pd.to_numeric(ranked["avg_adj_roi"]).is_monotonic_decreasing
    ids = ranked.iloc[:, :9].to_numpy()
    label_id = dict(zip(slate["name"] + " (" + slate["team"] + ")", slate["dk_id"]))
    for j, k in enumerate(pd.to_numeric(ranked["portfolio_row"]) - 1):
        assert set(ids[j]) == {label_id[v] for v in portfolio.iloc[k][SLOT_COLUMNS]}
    assert (slate.set_index("dk_id").loc[ids[:, 0], "position"] == "QB").all()

    upload = pd.read_csv(out / "dk_upload_all_entries.csv", dtype=str)
    assert upload["Entry ID"].tolist() == ["101", "103", "104", "201", "202"]       # 102 already holds a lineup
    # Each contest takes the lineups in upload order: the best first, the set's mix of game stacks kept.
    first = ids[np.argsort(pd.to_numeric(ranked["upload_order"]).to_numpy())]
    assert sorted(pd.to_numeric(ranked["upload_order"])) == list(range(1, len(ranked) + 1)) and (first[0] == ids[0]).all()
    assert (upload.iloc[:, 4:].to_numpy() == np.vstack([first[:3], first[:2]])).all()
    assert "1 already holding a lineup left as it is" in summary and "Upload file for every open entry" in summary
    assert (out / "classic" / "dk_upload.csv").exists() and (out / "hybrid" / "dk_upload.csv").exists()


def test_weekly_run_with_every_simulator(tmp_path, monkeypatch):
    """`--engine all` builds a set on Scrimmage's slates as on the others' (the play-by-play
    simulator and Scrimmage stand in here with the default simulator's draws). Scrimmage's fresh
    run reuses the pick's share fit, and the season is let go after it. Every set meets every
    simulator's fresh slates against one field, though only the default and hybrid simulators'
    slates carry the quarterbacks' links."""
    import ffsim.cli as cli
    import ffsim.pbp.data
    import ffsim.pbp.slate
    import ffsim.qblinks
    from ffsim import scrimmage_engine as E

    slate = sample_slate(4, seed=3)
    slate["dk_id"] = [str(50000 + i) for i in range(len(slate))]
    projections, export, out = tmp_path / "projections.csv", tmp_path / "DKEntries.csv", tmp_path / "week"
    slate.to_csv(projections, index=False)
    export.write_text(dk_export(slate, [["101", "Big Contest", "900", "$10"]]))
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "ownership_scenarios": 2}}))
    pbp_dir, nflverse_dir = tmp_path / "pbp", tmp_path / "nflverse"
    pbp_dir.mkdir()
    nflverse_dir.mkdir()
    runs = []

    def drawn(players, settings, n, seed):
        return simulate_slate(players.reset_index(drop=True), settings, n, seed)[0]

    def pbp(players, data, settings, n, seed, log=print):
        report = players[["name", "mean"]].assign(from_games=True, simulator_own_mean=players["mean"])
        return drawn(players, settings, n, seed), report

    def scrimmage(players, settings, n, seed, pbp_folder, nflverse_folder, week=None, workers=None, plays=None,
                  fit_seed=None, log=print):
        runs.append({"n": n, "seed": seed, "fit_seed": fit_seed, "plays": plays, "data": (pbp_folder, nflverse_folder)})
        E._SEASON["readied"] = object()         # as season_for keeps it
        scores = drawn(players, settings, n, seed)
        report = players[["name", "mean"]].assign(drawn_by="scrimmage", sim_mean=scores.mean(axis=1))
        games = pd.DataFrame({"home": ["A01"], "away": ["H01"], "spread_line": [0.0], "total_line": [44.0],
                              "sim_home_pts": [22.0], "sim_away_pts": [22.0], "sim_home_win": [0.5],
                              "ml_home_win": [0.5]})
        return scores, report, games

    monkeypatch.setattr(ffsim.qblinks, "for_slate", lambda players, log=None: players.assign(
        qb_link=np.where(players["position"] == "QB", 1.2, np.nan)))
    monkeypatch.setattr(ffsim.pbp.data, "load_pbp", lambda folder: None)
    monkeypatch.setattr(ffsim.pbp.slate, "simulate_slate_pbp", pbp)
    monkeypatch.setattr(E, "simulate_scrimmage", scrimmage)
    monkeypatch.setattr(E, "_SEASON", {})
    monkeypatch.setattr(cli, "FIELD_CACHE", str(tmp_path / "fields"))
    cli.main(["week", str(projections), "--entries", str(export), "--contest-id", "900", "--out-dir", str(out),
              "--archive", "", "--config", str(quick), "--engine", "all", "--pbp-data", str(pbp_dir),
              "--nflverse-data", str(nflverse_dir), "--sims", "1500", "--sampled", "3000", "--candidates", "200",
              "--optimizer-lineups", "30", "--finalists", "100", "--portfolio", "8", "--field", "2000",
              "--contest", "contests/sample_small_gpp.json", "--seed", "1"])

    data = (str(pbp_dir), str(nflverse_dir))
    assert runs == [{"n": 1500, "seed": 1, "fit_seed": 1, "plays": None, "data": data},
                    {"n": 1500, "seed": 1001, "fit_seed": 1, "plays": None, "data": data}]
    assert E._SEASON == {}
    table = pd.read_csv(out / "same_field" / "comparison.csv", index_col="set")
    assert table.index.tolist() == ["default set", "hybrid set", "play-by-play set", "Scrimmage set"]
    assert table.columns.tolist() == ["default simulator", "hybrid simulator", "play-by-play simulator",
                                      "Scrimmage simulator", "average"]
    assert np.allclose(table["average"], table.iloc[:, :4].mean(axis=1), atol=0.011)    # of rounded cells
    summary = (out / "summary.txt").read_text()
    assert "Scrimmage simulator: " in summary and f"{out}/scrimmage/portfolio.csv" in summary
    assert "qb_link" in load_simulation(str(out / "classic" / "fresh" / "simulation.npz"))[0]
    assert "qb_link" not in load_simulation(str(out / "scrimmage" / "fresh" / "simulation.npz"))[0]
    # One field for each seed, whichever simulator's slates: the sets' picking and the grading.
    assert len(list((tmp_path / "fields").glob("fields_*.npz"))) == 2

    runs.clear()        # without a seed, the two runs share a fit seed drawn for them
    cli.main(["week", str(projections), "--out-dir", str(tmp_path / "alone"), "--archive", "", "--config", str(quick),
              "--engine", "scrimmage", "--pbp-data", str(pbp_dir), "--nflverse-data", str(nflverse_dir),
              "--sims", "1500", "--sampled", "1000", "--candidates", "100", "--optimizer-lineups", "10",
              "--finalists", "50", "--portfolio", "3", "--field", "500", "--contest", "contests/sample_small_gpp.json"])
    assert [run["seed"] for run in runs] == [None, None]
    assert runs[0]["fit_seed"] == runs[1]["fit_seed"] is not None
    assert not (tmp_path / "alone" / "same_field").exists()
    cli.main(["week", str(projections), "--out-dir", str(tmp_path / "none"), "--archive", "", "--engine", "scrimmage",
              "--nflverse-data", str(tmp_path / "missing"), "--pbp-data", str(pbp_dir)])
    assert "Skipping Scrimmage" in (tmp_path / "none" / "summary.txt").read_text() and len(runs) == 2


def test_the_usual_weekly_run_has_scrimmage(tmp_path, monkeypatch):
    """Scrimmage joined the usual run by phase 7's rule (the Scrimmage plan, phase 7 step 4), and the
    default simulator left it when the rule was taken again (phase 9 step 7); `--engine both` is the
    usual run before Scrimmage joined it. A simulator whose data are missing is skipped with a note."""
    from ffsim import cli

    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    seen = []
    monkeypatch.setattr(cli, "cmd_week", seen.append)
    cli.main(["week", "projections.csv", "--pbp-data", str(tmp_path), "--nflverse-data", str(tmp_path),
              "--profile", str(profile)])
    args, notes = seen[0], []
    assert args.engine == "usual"
    assert cli.week_engines(args, notes.append) == ["hybrid", "scrimmage"] and notes == []
    args.nflverse_data = str(tmp_path / "missing")
    assert cli.week_engines(args, notes.append) == ["hybrid"] and notes[0].startswith("Skipping Scrimmage")
    assert cli.WEEK_ENGINES["usual"] == ["hybrid", "scrimmage"]        # skipping left the choices alone
    args.engine, args.nflverse_data, args.profile = "both", str(tmp_path), str(tmp_path / "missing.json")
    assert cli.week_engines(args, notes.append) == ["classic"] and notes[1].startswith("Skipping the hybrid")
    args.engine, args.profile = "all", str(profile)
    assert cli.week_engines(args, notes.append) == ["classic", "hybrid", "pbp", "scrimmage"] and len(notes) == 2


QUICK_FIELD = {"calibration_rounds": 1, "calibration_lineups": 1000, "groups": None}


def test_ownership_scenarios(players, settings):
    from ffsim.field import sample_field_scenarios, shaken_ownership

    settings = {**settings, "field": {**settings["field"], **QUICK_FIELD}}

    rng = np.random.default_rng(0)
    shaken = shaken_ownership(players, settings, rng)
    own = players["ownership"].to_numpy(float)
    assert not np.allclose(shaken, own) and (shaken >= 0).all()
    for position in players["position"].unique():
        on = (players["position"] == position).to_numpy()
        assert shaken[on].sum() == pytest.approx(own[on].sum(), rel=1e-6)       # same total per position
    ratio = np.log(shaken[own > 1] / own[own > 1])
    assert 0.1 < ratio.std() < 0.7
    star, scrub = own >= 20, (own > 0.5) & (own < 3)
    seen = own > 0.5
    many = np.array([np.log(shaken_ownership(players, settings, rng)[seen] / own[seen]) for _ in range(200)])
    assert many[:, scrub[seen]].std() > 1.3 * many[:, star[seen]].std()               # popular players are pinned down better
    fields = sample_field_scenarios(players, settings, 1500, seed=2)
    assert len(fields) == settings["field"]["ownership_scenarios"] and all(f.shape == (1500, 9) for f in fields)
    one = sample_field_scenarios(players, {**settings, "field": {**settings["field"], "ownership_scenarios": 1}}, 1500, seed=2)
    assert len(one) == 1


def test_calibration_puts_a_typical_lineup_at_the_rake(players, sim, settings):
    from ffsim.field import sample_field_scenarios
    from ffsim.roi import calibrate, calibration_factor, calibration_lineups

    scores, _ = sim
    settings = {**settings, "field": {**settings["field"], **QUICK_FIELD, "ownership_scenarios": 4}}
    contest = load_contest("contests/sample_small_gpp.json")
    fields = sample_field_scenarios(players, settings, 1500, seed=3)
    assert calibration_lineups(players, settings, fields[:1], 3) is None     # one field: nothing to correct
    calib = calibration_lineups(players, settings, fields, 3)
    factor = calibration_factor(evaluate(calib, fields, scores[:, :2000], contest), contest)
    typical, _ = sample_field(players, settings, 600, seed=77)
    raw = evaluate(typical, fields, scores[:, :2000], contest)
    fixed = calibrate(raw, factor)
    assert fixed["roi_pct"].mean() == pytest.approx(-100 * contest.rake, abs=8)
    assert (np.argsort(fixed["roi_pct"].to_numpy()) == np.argsort(raw["roi_pct"].to_numpy())).all()   # ranking kept
    assert np.allclose(fixed["cash_pct"], raw["cash_pct"])
    assert calibrate(raw, 1.0) is raw


def test_grading_against_several_fields(players, sim, settings):
    scores, _ = sim
    settings = {**settings, "field": {**settings["field"], **QUICK_FIELD}}
    contest = load_contest("contests/sample_small_gpp.json")
    field, _ = sample_field(players, settings, 1500, seed=3)
    mine, _ = sample_field(players, settings, 40, seed=4)
    single = evaluate(mine, field, scores[:, :600], contest)
    same = evaluate(mine, [field, field, field], scores[:, :600], contest)
    assert np.allclose(single["roi_pct"], same["roi_pct"]) and np.allclose(single["cash_pct"], same["cash_pct"])
    other, _ = sample_field(players, settings, 1500, seed=5)
    mixed = evaluate(mine, [field, other], scores[:, :600], contest)
    assert not np.allclose(single["roi_pct"], mixed["roi_pct"])
    with pytest.raises(ValueError):
        evaluate(mine, [field, other[:100]], scores[:, :600], contest)


def test_field_builds_around_games(players, settings):
    """Players facing the lineup's own defense become rare; running backs lean toward their
    own defense and the quarterback's game, as in real contests."""
    quick = {**settings["field"], **QUICK_FIELD}
    off = {**quick, "pairing": {k: 1.0 for k in settings["field"]["pairing"]}}
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))

    def rates(field_settings):
        lineups, _ = sample_field(players, {**settings, "field": field_settings}, 6000, seed=4)
        lp, lt, lo = pos[lineups], team[lineups], opp[lineups]
        d_team = lt[lp == "DST"][:, None]
        q_team, q_opp = lt[lp == "QB"][:, None], lo[lp == "QB"][:, None]
        rb = lp == "RB"
        return {"facing": ((lp != "DST") & (lo == d_team)).any(axis=1).mean(),
                "rb_dst": (rb & (lt == d_team)).any(axis=1).mean(),
                "rb_game": (rb & ((lt == q_team) | (lt == q_opp))).any(axis=1).mean()}

    before, after = rates(off), rates(quick)
    assert after["facing"] < 0.6 * before["facing"]
    assert after["rb_dst"] > 1.3 * before["rb_dst"]
    assert after["rb_game"] > 1.2 * before["rb_game"]


def test_field_pairs_the_rest_of_the_lineup(players, settings):
    """The opponent field is built one pick at a time, each leaning toward or away from the
    players already in: a third pass catcher of the quarterback's, a second opposing one, a
    running back with his own pass catcher, the defense with its quarterback, and the two sides
    of a game away from the quarterback's (a second game built around). A bring-back needs a
    stack: the opposing pass catchers lean in only once the lineup holds one of his own."""
    quick = {**settings["field"], **QUICK_FIELD}
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))

    def rates(stacking=None, pairing=None):
        field_settings = {**quick, "stacking": {**quick["stacking"], **(stacking or {})},
                          "pairing": {**quick["pairing"], **(pairing or {})}}
        lineups, _ = sample_field(players, {**settings, "field": field_settings}, 5000, seed=4)
        lp, lt, lo = pos[lineups], team[lineups], opp[lineups]
        q_team, q_opp = lt[lp == "QB"][:, None], lo[lp == "QB"][:, None]
        catcher = np.isin(lp, ["WR", "TE"])
        mates, foes = (catcher & (lt == q_team)).sum(axis=1), (catcher & (lt == q_opp)).sum(axis=1)
        rb = lp == "RB"
        away = catcher & (lt != q_team) & (lt != q_opp)
        return {"triple": (mates[mates >= 2] >= 3).mean(), "second foe": (foes[(mates >= 1) & (foes >= 1)] >= 2).mean(),
                "alone with a foe": (foes[mates == 0] >= 1).mean(), "stack with a foe": (foes[mates >= 1] >= 1).mean(),
                "rb with catcher": (rb[:, :, None] & catcher[:, None, :] & (lt[:, :, None] == lt[:, None, :])).any(
                    axis=(1, 2)).mean(),
                "dst with qb": (lt[lp == "DST"] == q_team[:, 0]).mean(),
                "second game": (away[:, :, None] & away[:, None, :] & (lo[:, :, None] == lt[:, None, :])).any(
                    axis=(1, 2)).mean()}

    base = rates()
    assert rates({"third_teammate": 0.2})["triple"] < 0.5 * base["triple"]
    assert rates({"opponent_more": 0.2})["second foe"] < 0.5 * base["second foe"]
    strong = rates({"opponent": 20.0})
    assert strong["stack with a foe"] > base["stack with a foe"] + 0.15
    assert strong["alone with a foe"] < base["alone with a foe"] + 0.03
    assert rates(pairing={"rb_with_own_catcher": 0.2})["rb with catcher"] < 0.8 * base["rb with catcher"]
    assert rates(pairing={"dst_with_qb": 5.0})["dst with qb"] > 1.5 * base["dst with qb"]
    assert rates(pairing={"catchers_facing": 4.0})["second game"] > 1.3 * base["second game"]


def test_short_portfolio_is_topped_up(tmp_path, capsys):
    """One player so underpriced that every strong lineup uses him: with a 50% cap the
    first pick runs short, and the tool searches again without him to fill the set."""
    from ffsim.cli import main
    from ffsim.sample import sample_slate

    slate = sample_slate(8, seed=3)
    star = slate.index[slate["position"] == "WR"][3]
    slate.loc[star, ["salary", "mean", "floor", "ceiling", "ownership"]] = [3000, 30.0, 18.0, 44.0, 0.5]
    path = tmp_path / "slate.csv"
    slate.to_csv(path, index=False)
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "ownership_scenarios": 1}}))
    out = tmp_path / "out"
    main(["simulate", str(path), "--sims", "3000", "--seed", "1", "--out", str(out)])
    capsys.readouterr()
    main(["lineups", str(out / "simulation.npz"), "--config", str(quick), "--contest", "contests/sample_small_gpp.json",
          "--sampled", "4000", "--candidates", "300", "--optimizer-lineups", "40", "--finalists", "40", "--portfolio", "20",
          "--field", "2000", "--max-exposure", "0.5", "--show", "0", "--seed", "1",
          "--out", str(tmp_path / "lineups.csv"), "--portfolio-out", str(tmp_path / "portfolio.csv")])
    picked = pd.read_csv(tmp_path / "portfolio.csv")
    name = slate.loc[star, "name"]
    with_star = picked[["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]].apply(
        lambda row: row.str.startswith(name + " (")).any(axis=1)
    assert len(picked) == 20 and with_star.sum() <= 10
    assert "Searching for lineups without them" in capsys.readouterr().out      # the top-up was needed
    graded = pd.read_csv(tmp_path / "lineups.csv")
    # The set is drawn from the strong end: no worse on average than the top half of all graded lineups.
    assert picked["adj_roi_pct"].mean() >= graded["adj_roi_pct"].quantile(0.5)


def test_heavily_shared_lineups_can_be_left_out(tmp_path, capsys):
    from ffsim.cli import main
    from ffsim.sample import sample_slate

    path = tmp_path / "slate.csv"
    sample_slate(3, seed=5).to_csv(path, index=False)              # a short slate, so the field repeats itself
    # A double-up pays every place alike, so a lineup the field holds too loses nothing by it and the
    # picks take the field's favourites. In a top-heavy contest the split puts them off, and whether one
    # pick is shared anyway comes down to the seed.
    contest = tmp_path / "double_up.json"
    contest.write_text(json.dumps({"name": "Double-up", "entry_fee": 10, "entries": 1000,
                                   "payouts": [{"from": 1, "to": 450, "prize": 20}]}))
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "groups": load_settings()["field"]["groups"], "ownership_scenarios": 1}}))
    out = tmp_path / "out"
    main(["simulate", str(path), "--sims", "2000", "--seed", "1", "--out", str(out)])
    common = ["lineups", str(out / "simulation.npz"), "--config", str(quick), "--contest", str(contest),
              "--sampled", "3000", "--candidates", "300", "--optimizer-lineups", "30", "--finalists", "200", "--portfolio", "10",
              "--field", "3000", "--show", "0", "--seed", "1", "--out", str(tmp_path / "lineups.csv")]
    main(common + ["--portfolio-out", str(tmp_path / "free.csv")])
    free = pd.read_csv(tmp_path / "free.csv")
    cap = free["expected_dupes"].max() / 2
    assert cap > 0                                                   # without the cap some picks are shared
    main(common + ["--portfolio-out", str(tmp_path / "capped.csv"), "--max-dupes", str(cap)])
    capped = pd.read_csv(tmp_path / "capped.csv")
    assert len(capped) > 0 and (capped["expected_dupes"] <= cap).all()


def test_a_player_can_be_left_out(tmp_path, capsys):
    from ffsim.cli import main
    from ffsim.sample import sample_slate

    slate = sample_slate(8, seed=3)
    star = slate.index[slate["position"] == "WR"][3]
    slate.loc[star, ["salary", "mean", "floor", "ceiling", "ownership"]] = [3000, 30.0, 18.0, 44.0, 0.5]
    path = tmp_path / "slate.csv"
    slate.to_csv(path, index=False)
    quick = tmp_path / "quick.json"
    quick.write_text(json.dumps({"field": {**QUICK_FIELD, "ownership_scenarios": 1}}))
    out = tmp_path / "out"
    main(["simulate", str(path), "--sims", "3000", "--seed", "1", "--out", str(out)])
    capsys.readouterr()
    name = slate.loc[star, "name"]
    main(["lineups", str(out / "simulation.npz"), "--config", str(quick), "--contest", "contests/sample_small_gpp.json",
          "--sampled", "4000", "--candidates", "300", "--optimizer-lineups", "40", "--finalists", "40", "--portfolio", "20",
          "--field", "2000", "--show", "0", "--seed", "1", "--exposure", f"{name}=0",
          "--out", str(tmp_path / "lineups.csv"), "--portfolio-out", str(tmp_path / "portfolio.csv")])
    graded = pd.read_csv(tmp_path / "lineups.csv")
    used = graded[["QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST"]].apply(lambda c: c.str.startswith(name + " ("))
    assert not used.any().any() and len(pd.read_csv(tmp_path / "portfolio.csv")) == 20
    printed = capsys.readouterr().out
    assert not any(name in line for line in printed.splitlines() if line.startswith("Only "))   # never searched around
