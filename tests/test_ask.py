"""The construction tester: constructions are parsed, built exactly as asked, and compared."""
import numpy as np
import pandas as pd
import pytest

from ffsim import ask
from ffsim.field import sample_field_scenarios
from ffsim.projections import load_projections
from ffsim.sample import sample_slate
from ffsim.settings import load_settings


@pytest.fixture(scope="module")
def players(tmp_path_factory):
    path = tmp_path_factory.mktemp("ask") / "slate.csv"
    sample_slate(games=8, seed=3).to_csv(path, index=False)
    return load_projections(str(path))


@pytest.fixture(scope="module")
def settings():
    return load_settings()


def test_constructions_are_parsed():
    spec = ask.parse("qb=Joe Burrow stack=2 bringback=yes with=Ja'Marr Chase, Chase Brown without=Tee Higgins")
    assert spec == {"qb": "Joe Burrow", "stack": 2, "bringback": True,
                    "with": ["Ja'Marr Chase", "Chase Brown"], "without": ["Tee Higgins"]}
    assert ask.describe(spec) == "Joe Burrow, 2 pass catchers, bring-back, with Ja'Marr Chase, Chase Brown, without Tee Higgins"
    assert ask.describe(ask.parse("stack=0 label=Naked QBs")) == "Naked QBs"
    with pytest.raises(ValueError):
        ask.parse("stacks=2")
    with pytest.raises(ValueError):
        ask.parse("bringback=maybe")


def test_each_construction_is_built_exactly(players, settings):
    rng = np.random.default_rng(0)
    qb = players.sort_values("mean", ascending=False).query("position == 'QB'").iloc[0]
    pos, team, opp = (players[c].to_numpy() for c in ("position", "team", "opponent"))
    mates_of = lambda l: int((np.isin(pos[l], ["WR", "TE"]) & (team[l] == qb["team"])).sum())
    bring_of = lambda l: bool((np.isin(pos[l], ["WR", "TE"]) & (team[l] == qb["opponent"])).any())
    for stack, bring in ((1, False), (2, False), (2, True), (3, None)):
        spec = {"qb": qb["name"], "stack": stack} | ({} if bring is None else {"bringback": bring})
        lineups = ask.build(players, settings, spec, 60, 10, rng)
        assert len(lineups) == 60 and len({tuple(l) for l in lineups}) == 60
        for l in lineups:
            assert (players["name"].to_numpy()[l] == qb["name"]).any()
            assert mates_of(l) == stack
            if bring is not None:
                assert bring_of(l) == bring
            assert players["salary"].to_numpy()[l].sum() <= settings["site"]["salary_cap"]
    star = players[(players["team"] == qb["team"]) & (players["position"] == "WR")].sort_values("mean").iloc[-1]["name"]
    with_star = ask.build(players, settings, {"qb": qb["name"], "with": [star]}, 40, 10, rng)
    without_star = ask.build(players, settings, {"qb": qb["name"], "without": [star]}, 40, 10, rng)
    name = players["name"].to_numpy()
    assert all((name[l] == star).any() for l in with_star) and not any((name[l] == star).any() for l in without_star)
    with pytest.raises(ValueError):
        ask.build(players, settings, {"qb": star}, 10, 5, rng)        # not a quarterback


def test_comparison_table():
    table = pd.DataFrame({"construction": ["a"] * 4 + ["b"] * 4, "roi_pct": [10, 20, 30, 40, -5, 0, 5, 10],
                          "adj_roi_pct": [20, 21, 22, 23, 1, 2, 3, 4],
                          "win_pct": 0.0, "top01_pct": 0.1, "top1_pct": [1.4, 1.5, 1.5, 1.6, 1.0, 1.0, 1.1, 1.1], "cash_pct": 20.0,
                          "projection": 130.0, "total_ownership_pct": 120.0, "salary": 49900})
    out = ask.compare(table)
    assert list(out.index) == ["a", "b"]
    assert out.loc["a", "roi_pct"] == 25 and out.loc["b", "adj_roi_pct"] == 2.5
    assert out.loc["a", "roi_2se"] == pytest.approx(2 * np.std([10, 20, 30, 40], ddof=1) / 2)
    assert "clearly worse" in ask.verdict(out, "a", "b") and "clearly better" in ask.verdict(out, "b", "a")
    close = out.copy()
    close.loc["b", "top1_pct"] = close.loc["a", "top1_pct"]
    assert "not on top-1% finishes" in ask.verdict(close, "a", "b")


def test_opponent_fields_are_kept_on_disk(players, settings, tmp_path):
    quick = {**settings, "field": {**settings["field"], "calibration_rounds": 1, "calibration_lineups": 800, "ownership_scenarios": 2}}
    first = sample_field_scenarios(players, quick, 1500, seed=3, cache_dir=str(tmp_path))
    assert len(list(tmp_path.glob("fields_*.npz"))) == 1
    again = sample_field_scenarios(players, quick, 1500, seed=3, cache_dir=str(tmp_path))
    assert all((a == b).all() for a, b in zip(first, again))
    sample_field_scenarios(players, quick, 1500, seed=4, cache_dir=str(tmp_path))      # other inputs, another file
    assert len(list(tmp_path.glob("fields_*.npz"))) == 2


def test_calibration_lineups_are_kept_with_the_fields(players, settings, tmp_path):
    """Questions after a weekly run need not rebuild the calibration lineups, and a file
    saved before they were kept gets them added."""
    from ffsim import field as field_module
    from ffsim.field import FieldScenarios
    from ffsim.roi import calibration_lineups

    quick = {**settings, "field": {**settings["field"], "calibration_rounds": 1, "calibration_lineups": 800, "ownership_scenarios": 2}}
    field_module._FIELD_CACHE.clear()
    fields = sample_field_scenarios(players, quick, 1500, seed=3, cache_dir=str(tmp_path))     # no calibration kept
    want = calibration_lineups(players, quick, fields, 3)
    field_module._FIELD_CACHE.clear()                       # each command is a new process
    older = FieldScenarios(players, quick, 1500, seed=3, cache_dir=str(tmp_path), calibration=True)
    assert len(older.jobs) == 1                             # only the calibration lineups to build
    older.fields()
    field_module._FIELD_CACHE.clear()
    later = FieldScenarios(players, quick, 1500, seed=3, cache_dir=str(tmp_path), calibration=True)
    assert not later.jobs
    again = later.fields()
    assert all((a == b).all() for a, b in zip(fields, again))
    assert np.array_equal(calibration_lineups(players, quick, again, 3), want)
