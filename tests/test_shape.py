"""How lineups are built (shape.py), and the limits on a portfolio's shapes."""
import numpy as np
import pandas as pd
import pytest

from ffsim.roi import pick_portfolio, pick_portfolio_for_growth
from ffsim.shape import (REAL_CONTESTS, exposure_table, format_report, free_of, game_kind, game_table, lineup_shapes,
                         pairing_by_chance, shape_groups, shape_report, shape_summary, spread_order)


def slate() -> pd.DataFrame:
    """Three games (AAA v BBB, CCC v DDD, EEE v FFF): a QB, three RBs, four WRs, two TEs and a
    defence for each team."""
    rows = []
    for team, opp in (("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "DDD"), ("DDD", "CCC"), ("EEE", "FFF"), ("FFF", "EEE")):
        for pos, count in (("QB", 1), ("RB", 3), ("WR", 4), ("TE", 2), ("DST", 1)):
            for k in range(1, count + 1):
                rows.append({"name": f"{team} {pos}{k}", "position": pos, "team": team, "opponent": opp,
                             "salary": 5000, "mean": 10.0 + k, "ownership": 10.0})
    return pd.DataFrame(rows)


def pick(players: pd.DataFrame, *names: str) -> list[int]:
    index = {n: i for i, n in enumerate(players["name"])}
    return [index[n] for n in names]


@pytest.fixture(scope="module")
def players():
    return slate()


def test_counts_the_stack_and_the_most_from_one_game(players):
    # Quarterback, two of his receivers, his back, an opposing receiver and an opposing back: six
    # from one game, four from one team. The defence of that game is not counted.
    big = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "AAA RB1", "BBB WR1", "BBB RB1", "CCC WR1", "CCC TE1", "AAA DST1")
    # Quarterback with one receiver, everyone else spread out.
    small = pick(players, "CCC QB1", "CCC WR1", "AAA RB1", "BBB RB1", "EEE WR1", "FFF WR1", "EEE TE1", "DDD RB1", "FFF DST1")
    s = lineup_shapes(np.array([big, small]), players)
    assert s.loc[0, ["own_catchers", "own_backs", "opp_catchers", "opp_backs", "max_game", "max_team"]].tolist() == [2, 1, 1, 1, 6, 4]
    assert s.loc[1, ["own_catchers", "own_backs", "opp_catchers", "opp_backs", "max_game", "max_team"]].tolist() == [1, 0, 0, 1, 3, 2]
    assert players["name"][s.loc[0, "qb"]] == "AAA QB1"


def test_a_stack_away_from_the_quarterback_counts_too(players):
    lineup = pick(players, "CCC QB1", "CCC WR1", "AAA RB1", "AAA WR1", "AAA WR2", "BBB WR1", "BBB TE1", "EEE RB1", "FFF DST1")
    s = lineup_shapes(np.array([lineup]), players)
    assert s.loc[0, "max_game"] == 5 and s.loc[0, "own_catchers"] == 1 and s.loc[0, "max_team"] == 3


def test_groups_follow_the_setting(players):
    big = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "AAA RB1", "BBB WR1", "BBB RB1", "CCC WR1", "CCC TE1", "AAA DST1")
    four = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "BBB WR1", "CCC RB1", "DDD RB1", "EEE WR1", "CCC TE1", "FFF DST1")
    small = pick(players, "CCC QB1", "CCC WR1", "AAA RB1", "BBB RB1", "EEE WR1", "FFF WR1", "EEE TE1", "DDD RB1", "FFF DST1")
    shapes = lineup_shapes(np.array([big, four, small]), players)
    groups = shape_groups(shapes, {"five_from_game": 0.2, "four_from_game": 0.4, "four_from_team": None}, 150)
    assert [(g[0].tolist(), g[1]) for g in groups] == [([True, False, False], 30), ([False, True, False], 60)]
    assert free_of(groups, 3).tolist() == [False, False, True]
    assert shape_groups(shapes, None, 150) == [] and shape_groups(shapes, {"five_from_game": 1.0}, 150) == []
    with pytest.raises(ValueError, match="unknown limit"):
        shape_groups(shapes, {"six_from_game": 0.1}, 150)


def test_both_picks_keep_the_limits():
    rng = np.random.default_rng(0)
    # 60 lineups over 200 players, no two sharing a player; the first 30 are the capped kind
    # and have the best ROI and prizes.
    lineups = np.arange(60 * 9).reshape(60, 9) % 540
    roi = np.linspace(100, 0, 60)
    capped = np.arange(60) < 30
    groups = [(capped, 4, "big stacks")]
    chosen = pick_portfolio(lineups, roi, 20, 1.0, 9, groups=groups)
    assert len(chosen) == 20 and capped[chosen].sum() == 4
    assert set(chosen[:4]) == {0, 1, 2, 3}          # the best four of the capped kind, then the rest
    payouts = (rng.random((60, 500)) < 0.02).astype(np.float32) * (2000 * (1 + roi[:, None] / 100)).astype(np.float32)
    grown = pick_portfolio_for_growth(lineups, payouts, roi, 5.0, 20, 2000.0, 1.0, 9, groups=groups)
    assert len(grown) == 20 and capped[grown].sum() == 4
    none = pick_portfolio_for_growth(lineups, payouts, roi, 5.0, 20, 2000.0, 1.0, 9, groups=[(capped, 0, "big stacks")])
    assert len(none) == 20 and capped[none].sum() == 0
    free = pick_portfolio(lineups, roi, 20, 1.0, 9)
    assert capped[free].sum() == 20


def test_report_lays_sets_beside_the_real_contests(players):
    big = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "AAA RB1", "BBB WR1", "BBB RB1", "CCC WR1", "CCC TE1", "AAA DST1")
    small = pick(players, "CCC QB1", "CCC WR1", "AAA RB1", "BBB RB1", "EEE WR1", "FFF WR1", "EEE TE1", "DDD RB1", "FFF DST1")
    table = shape_report({"ours": np.array([big, small]), "theirs": np.array([small])}, players)
    assert list(table.columns) == ["ours", "theirs", "real field", "real top 1%"]
    assert table.loc["Most from one game: 5 or more (%)", "ours"] == 50 and table.loc["Most from one game: 3 (%)", "theirs"] == 100
    assert table.loc["QB with two (%)", "ours"] == 50 and table.loc["With an opposing running back (%)", "ours"] == 100
    assert table.loc["Average total ownership (%)", "ours"] == pytest.approx(90.0)      # nine players at 10% each
    assert table.loc["Different quarterbacks", "ours"] == 2 and table.loc["Most-used quarterback (% of lineups)", "theirs"] == 100
    assert pd.isna(table.loc["Average projection", "real field"])
    text = format_report(table)
    assert "Most from one game: 5 or more (%)" in text and "$45,000" in text
    # The real contests' shares of each kind add up.
    for rows in (REAL_CONTESTS.index[:4], REAL_CONTESTS.index[7:11]):
        assert REAL_CONTESTS.loc[rows].sum().round().tolist() == [100, 100]
    assert shape_summary(np.array([big]), players, ownership=np.full(len(players), 0.2))["Average total ownership (%)"] == pytest.approx(180.0)


def test_exposures_and_games(players):
    big = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "AAA RB1", "BBB WR1", "BBB RB1", "CCC WR1", "CCC TE1", "AAA DST1")
    small = pick(players, "CCC QB1", "CCC WR1", "AAA RB1", "BBB RB1", "EEE WR1", "FFF WR1", "EEE TE1", "DDD RB1", "FFF DST1")
    table = exposure_table(np.array([big, small]), players)
    top = table.set_index("name")
    assert top.loc["AAA RB1", "our_pct"] == 100 and top.loc["AAA RB1", "leverage"] == 90
    assert top.loc["AAA QB1", "our_pct"] == 50 and "DDD QB1" not in top.index
    games = game_table(np.array([big, small]), players)
    assert games.loc["AAA v BBB", "qb_pct"] == 50 and games.loc["AAA v BBB", "four_or_more_pct"] == 50
    assert games.loc["CCC v DDD", "qb_pct"] == 50 and games.loc["CCC v DDD", "four_or_more_pct"] == 0


def test_entry_order_keeps_the_mix_in_every_leading_part():
    # A ranked set of 20: the best six are all the biggest stacks (kind 5), which are 30% of the set.
    kinds = np.array([5] * 6 + [4] * 6 + [3] * 8)
    order = spread_order(kinds)
    assert sorted(order) == list(range(20)) and order[0] == 0          # every lineup once, the best first
    for kind in (3, 4, 5):
        rows = order[kinds[order] == kind]
        assert (np.diff(rows) > 0).all()                                # the best of each kind first
        share = (kinds == kind).mean()
        for k in range(1, 21):
            assert (kinds[order[:k]] == kind).sum() <= np.ceil(share * k)
    assert (kinds[order[:10]] == 5).sum() == 3
    # One kind only: the ranking is left as it is.
    assert spread_order(np.full(7, 4)).tolist() == list(range(7))
    assert game_kind(pd.DataFrame({"max_game": [1, 3, 4, 5, 7]})).tolist() == [3, 3, 4, 5, 5]


def test_pairings_are_shown_beside_what_the_exposures_alone_would_give(players):
    # AAA's back is in every lineup, so he lands beside AAA's quarterback in both of that
    # quarterback's lineups with no leaning at all: 50% paired, 50% by chance.
    rest = ("CCC WR1", "CCC WR2", "DDD WR1", "EEE TE1", "FFF RB1", "EEE RB1", "EEE DST1")
    every = np.array([pick(players, qb, "AAA RB1", *rest) for qb in ("AAA QB1", "AAA QB1", "CCC QB1", "EEE QB1")])
    t = pairing_by_chance(every, players)
    own = t.loc["Quarterback with his own running back"]
    # AAA's two lineups hold their own back (2 of 4); EEE's holds EEE RB1 (1 of 4): 75% paired.
    # By chance: AAA (2/4 of the lineups) x 100% + CCC (1/4) x 0% + EEE (1/4) x 100% = 75%.
    assert own["paired_pct"] == 75.0 and own["by_chance_pct"] == 75.0
    # A set that leans: the back only ever beside his own quarterback.
    other = ("CCC WR1", "CCC WR2", "DDD WR1", "EEE TE1", "FFF RB1", "DDD RB1", "EEE DST1")
    leaning = np.array([pick(players, "AAA QB1", "AAA RB1", *other), pick(players, "AAA QB1", "AAA RB1", *other),
                        pick(players, "CCC QB1", "BBB RB2", *other), pick(players, "EEE QB1", "BBB RB2", *other)])
    own = pairing_by_chance(leaning, players).loc["Quarterback with his own running back"]
    assert own["paired_pct"] == 50.0 and own["by_chance_pct"] == 25.0
    faced = pairing_by_chance(leaning, players).loc["Quarterback with a running back he faces"]
    # CCC's quarterback faces DDD's back and EEE's faces FFF's, in every lineup: 50% paired (the
    # two AAA lineups face BBB, whose back they do not hold); by chance 2/4 x 50% + 1/4 + 1/4.
    assert faced["paired_pct"] == 50.0 and faced["by_chance_pct"] == 75.0


def test_the_own_back_limits_name_the_right_lineups(players):
    rest = ("CCC WR3", "DDD WR1", "EEE TE1", "FFF RB1", "EEE DST1")
    double_with_back = pick(players, "AAA QB1", "AAA WR1", "AAA WR2", "AAA RB1", *rest)
    single_with_back = pick(players, "AAA QB1", "AAA WR1", "BBB WR2", "AAA RB1", *rest)
    double_no_back = pick(players, "AAA QB1", "AAA WR1", "AAA TE1", "DDD RB1", *rest)
    shapes = lineup_shapes(np.array([double_with_back, single_with_back, double_no_back]), players)
    groups = shape_groups(shapes, {"own_back": 0.5, "own_back_with_two_catchers": 0.0}, 10)
    assert groups[0][0].tolist() == [True, True, False] and groups[0][1] == 5
    assert groups[1][0].tolist() == [True, False, False] and groups[1][1] == 0
