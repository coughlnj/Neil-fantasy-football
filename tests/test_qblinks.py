"""Quarterback-specific links: measured from past starts, pulled toward typical by how
little the starts can tell, and applied only to a quarterback's own pass catchers."""
import numpy as np
import pandas as pd

from ffsim import qblinks


def fake_starts(true_links: dict, n: int, seed: int = 0) -> pd.DataFrame:
    """Starts for quarterbacks whose points move with their pass catchers' by a set
    correlation (each name's value), one start a week from 2024 on."""
    rng = np.random.default_rng(seed)
    rows = []
    for qb, rho in true_links.items():
        a = rng.standard_normal(n)
        b = rho * a + np.sqrt(1 - rho * rho) * rng.standard_normal(n)
        for k in range(n):
            season, week = 2024 + k // 17, 1 + k % 17
            rows.append(dict(qb_id=qb, season=season, week=week, t=season * 100 + week, team=qb,
                             qb_points=20 + 6 * a[k], catchers=30 + 8 * b[k]))
    return pd.DataFrame(rows)


def test_quarterbacks_who_differ_only_by_chance_stay_typical():
    s = fake_starts({f"qb{i}": 0.55 for i in range(30)}, 40)
    f = np.array(list(qblinks.factors(s, 202701).values()))
    # Thirty quarterbacks only roughly show how far real ones differ, so a few drift by chance.
    assert len(f) == 30 and np.abs(f - 1).mean() < 0.05 and np.abs(f - 1).max() < 0.2


def test_real_differences_show_through_in_the_right_direction():
    s = fake_starts({**{f"weak{i}": 0.25 for i in range(15)}, **{f"strong{i}": 0.8 for i in range(15)}}, 40)
    f = qblinks.factors(s, 202701)
    weak = np.mean([v for k, v in f.items() if k.startswith("weak")])
    strong = np.mean([v for k, v in f.items() if k.startswith("strong")])
    assert weak < 0.8 < 1.2 < strong


def test_only_earlier_starts_count():
    s = fake_starts({f"qb{i}": 0.5 for i in range(12)}, 40)
    assert qblinks.factors(s, 202401) == {}                       # nothing before the first start
    assert len(qblinks.factors(s, 202411)) == 12                  # ten starts in


def test_top_pass_catchers_are_chosen_by_earlier_targets():
    rows = []
    for week, targets in ((1, (10, 8, 6, 1)), (2, (10, 8, 6, 1)), (3, (0, 0, 0, 15))):
        for k, tg in enumerate(targets):
            rows.append(dict(gsis_id=f"wr{k}", t=202400 + week, team="BUF", position="WR",
                             dk_points=float(10 * (k + 1)), attempts=0, targets=tg))
        rows.append(dict(gsis_id="qb", t=202400 + week, team="BUF", position="QB", dk_points=20.0, attempts=30, targets=0))
    games = pd.DataFrame(rows)
    schedule = pd.DataFrame(dict(season=2024, week=[1, 2, 3], t=[202401, 202402, 202403], team="BUF", qb_id="qb"))
    s = qblinks.starts(games, schedule).set_index("week")
    # Week 3: the fourth receiver's 15 targets that day do not make him a top-three pick.
    assert s.loc[3, "catchers"] == 10 + 20 + 30


def test_factor_scales_only_the_quarterbacks_own_pass_catchers():
    game = pd.DataFrame(dict(position=["QB", "WR", "TE", "RB", "QB", "WR"], team=["A", "A", "A", "A", "B", "B"],
                             qb_link=[0.5, np.nan, np.nan, np.nan, np.nan, np.nan]))
    m = np.full((6, 6), 0.3)
    np.fill_diagonal(m, 1.0)
    out = qblinks.apply(m, game)
    assert out[0, 1] == out[1, 0] == out[0, 2] == 0.15          # his WR and TE
    assert out[0, 3] == 0.3 and out[0, 5] == 0.3                 # his RB, the opposing WR
    assert out[4, 5] == 0.3                                      # a quarterback with no factor
    assert np.array_equal(qblinks.apply(m, game.drop(columns="qb_link")), m)
